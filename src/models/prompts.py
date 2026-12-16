"""Prompts für die LLM-Vorhersage (Zero-Shot, Few-Shot), Few-Shot-Auswahl und Antwort-Parser.

Aufgabe für das LLM ist dieselbe wie für alle Methoden: Ein Aktie-Tag T bündelt alle
Meldungen vor der Eröffnung an T; vorherzusagen ist, ob Close(T) über
Close(T-1) liegt. Der Prompt enthält bewusst kein Datum und keinen Kurs, damit das Modell
nur aus dem Text schließt; Daten, die im Meldungstext selbst stehen, bleiben stehen.

Jede inhaltliche Änderung an Systemprompt, Vorlagen oder Kürzung erhöht PROMPT_VERSION;
die Version steht im Cache-Schlüssel, alte Antworten werden dann nicht wiederverwendet.
"""

import json
import re

import pandas as pd

from src.config import (LLM_CURATED_MIN_MOVE, LLM_FEWSHOT_K, LLM_FEWSHOT_MIN_MOVE,
                        LLM_MAX_ARTICLES, LLM_MAX_CHARS, SEED, TICKERS)
from src.data.entity_matching import pattern

PROMPT_VERSION = "v2"
ANON_NAME = "the company"
FEWSHOT_CONFIDENCE = 80  # Konfidenz in den Musterantworten der Few-Shot-Beispiele

SYSTEM = (
    "You are an experienced equity analyst. You receive the news about one company that "
    "were published after the opening bell of the previous trading session and before the "
    "opening bell of the next trading session, newest first. Predict whether the stock will "
    "close higher in the next trading session than at the previous close, based only on these "
    'news. Answer with JSON: {"direction": "up" or "down", "confidence": integer 0-100}, '
    "where confidence is your probability in percent that the direction is correct."
)

# Strukturierte Ausgabe über Ollamas format-Parameter (JSON-Schema)
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {"direction": {"type": "string", "enum": ["up", "down"]},
                   "confidence": {"type": "integer", "minimum": 0, "maximum": 100}},
    "required": ["direction", "confidence"],
}


def anonymize(text: str, ticker: str) -> str:
    """Ersetzt Name, Ticker, CEOs und Marken der Aktie (Aliase aus config) durch ANON_NAME."""
    return pattern(ticker).sub(ANON_NAME, text)


def articles_block(text: str) -> tuple[str, bool]:
    """Nummerierte Meldungsliste, jüngste zuerst, aus dem Tagestext der Modelltabelle.

    Der Tagestext enthält eine Meldung pro Zeile in zeitlicher Reihenfolge (aggregate.py).
    Höchstens LLM_MAX_ARTICLES Meldungen (die jüngsten) und je LLM_MAX_CHARS Zeichen, an
    einer Wortgrenze gekürzt. Zweiter Rückgabewert: wurde etwas gekürzt?
    """
    items = [a for a in reversed(text.split("\n")) if a.strip()]
    truncated = len(items) > LLM_MAX_ARTICLES
    lines = []
    for i, a in enumerate(items[:LLM_MAX_ARTICLES], 1):
        if len(a) > LLM_MAX_CHARS:
            a, truncated = a[:LLM_MAX_CHARS].rsplit(" ", 1)[0] + " ...", True
        lines.append(f"{i}. {a}")
    return "\n".join(lines), truncated


def user_message(ticker: str, text: str, anon: bool) -> tuple[str, bool]:
    company = ANON_NAME.capitalize() if anon else f"{TICKERS[ticker][0]} ({ticker})"
    if anon:
        text = anonymize(text, ticker)
    block, truncated = articles_block(text)
    return f"Company: {company}\nNews (newest first):\n{block}", truncated


def answer(direction: str, confidence: int = FEWSHOT_CONFIDENCE) -> str:
    return json.dumps({"direction": direction, "confidence": confidence})


def build_messages(ticker: str, text: str, anon: bool,
                   fewshot: list[dict] | None = None) -> tuple[list[dict], bool]:
    """Chat-Nachrichten für einen Aktie-Tag; Few-Shot-Beispiele als vorherige Dialogrunden.

    Zweiter Rückgabewert: wurde der Text dieses Aktie-Tags gekürzt (Beispiele zählen nicht)?
    """
    messages = [{"role": "system", "content": SYSTEM}]
    for ex in fewshot or []:
        content, _ = user_message(ex["ticker"], ex["text"], anon)
        messages += [{"role": "user", "content": content},
                     {"role": "assistant", "content": answer(ex["direction"])}]
    content, truncated = user_message(ticker, text, anon)
    messages.append({"role": "user", "content": content})
    return messages, truncated


def parse_response(content: str) -> tuple[int | None, float]:
    """(y_pred, P(steigt)) aus der JSON-Antwort; (None, 0.5), wenn nicht lesbar.

    Lesbar heißt: JSON-Objekt mit direction "up"/"down" und einer Zahl als confidence
    (auf 0-100 begrenzt). P(steigt) = c/100 bei "up", 1 - c/100 bei "down".
    """
    try:
        data = json.loads(content)
        direction = str(data["direction"]).strip().lower()
        conf = data["confidence"]
    except (json.JSONDecodeError, TypeError, KeyError):
        return None, 0.5
    if direction not in ("up", "down") or isinstance(conf, bool) or not isinstance(conf, int | float):
        return None, 0.5
    c = min(max(float(conf), 0.0), 100.0) / 100
    return (1, c) if direction == "up" else (0, 1 - c)


# --- Few-Shot-Beispiele (immer nur aus Train) -------------------------------------------


def example(row, direction: str | None = None) -> dict:
    return {"ticker": row["ticker"], "T": str(row["T"]), "text": row["text"],
            "direction": direction or ("up" if row["y"] == 1 else "down"), "ret": float(row["ret"])}


def interleave(ups: list[dict], downs: list[dict]) -> list[dict]:
    """Abwechselnd steigt/fällt, damit die Reihenfolge keine Tendenz vorgibt."""
    return [ex for pair in zip(ups, downs) for ex in pair]


def select_fewshot(obs: pd.DataFrame, k: int = LLM_FEWSHOT_K, seed: int = SEED) -> list[dict]:
    """Zufällige Beispiele (llm_few): k aus Train, je zur Hälfte steigt/fällt, |Rendite| >=
    LLM_FEWSHOT_MIN_MOVE, höchstens zwei Meldungen (kurze Beispiele), verschiedene Aktien.
    Deterministisch über den Seed."""
    pool = obs[(obs["split"] == "train") & (obs["n_articles"] <= 2)
               & (obs["ret"].abs() >= LLM_FEWSHOT_MIN_MOVE)].sample(frac=1, random_state=seed)
    chosen: dict[int, list[dict]] = {1: [], 0: []}
    used: set[str] = set()
    for y in (1, 0):
        for _, row in pool[pool["y"] == y].iterrows():
            if len(chosen[y]) == k // 2:
                break
            if row["ticker"] not in used:
                chosen[y].append(example(row))
                used.add(row["ticker"])
    return interleave(chosen[1], chosen[0])


# Rubrik für die ausgewählten Beispiele (llm_few_curated), streng und nur auf Train:
#  1. genau eine Meldung an diesem Aktie-Tag,
#  2. |Rendite| >= LLM_CURATED_MIN_MOVE (2 %),
#  3. keine Benzinga-Vorlage (TEMPLATES) in Headline oder Lead,
#  4. die Headline nennt die Firma (Alias aus config) und genau eine Ereignisrichtung aus
#     EVENTS (Rating-Änderung, Kursziel, Prognose, Quartalszahlen gegen Erwartung),
#  5. diese Richtung stimmt mit der Kursbewegung überein,
#  6. vier verschiedene Firmen, 2 steigt / 2 fällt.
# Auswahl: je Richtung die Kandidaten mit der größten |Rendite|, erste Firma gewinnt
# (select_curated). Ergebnis am 08.11.2026 eingefroren in CURATED_FEWSHOT; curated_fewshot
# prüft die Rubrik bei jedem Lauf erneut. Alle Kandidaten sind Analystenmeldungen.
EVENTS = {
    "up": re.compile(r"\b(upgrades|upgraded)\b"
                     r"|\braises\b[^,;]*\b(price target|guidance|outlook|forecast)\b"
                     r"|\bbeats\b[^,;]*\b(estimates|expectations)\b", re.I),
    "down": re.compile(r"\b(downgrades|downgraded)\b"
                       r"|\b(lowers|cuts|slashes)\b[^,;]*\b(price target|guidance|outlook|forecast)\b"
                       r"|\bmisses\b[^,;]*\b(estimates|expectations)\b", re.I),
}
TEMPLATES = re.compile("|".join([
    r"comparative study", r"whale", r"insiders are (selling|buying)", r"expert ratings for",
    r"analyst ratings for", r"\$\s?[\d,]+ invested", r"if you invested", r"unusual options",
    r"options activity", r"what's going on", r"here's how much", r"short interest",
    r"p/e ratio", r"price over earnings", r"a look into", r"peering into", r"smart money",
    r"earnings preview", r"wallstreetbets", r"wall street bets", r"market clubhouse",
    r"stocks to watch", r"bulls and bears"]), re.I)
CURATED_FEWSHOT = [("NVDA", "2021-11-04"), ("INTC", "2023-10-25"),
                   ("AVGO", "2023-05-25"), ("META", "2022-07-14")]


def event_direction(headline: str) -> str | None:
    """'up'/'down', wenn die Headline Ereignisse genau einer Richtung nennt, sonst None."""
    hits = [d for d, rx in EVENTS.items() if rx.search(headline)]
    return hits[0] if len(hits) == 1 else None


def rubric_violations(row) -> list[str]:
    """Verletzte Punkte der Rubrik für einen Aktie-Tag (Felder der Modelltabelle + headline)."""
    out = []
    if row["split"] != "train":
        out.append("nicht Train")
    if row["n_articles"] != 1:
        out.append("nicht genau eine Meldung")
    if abs(row["ret"]) < LLM_CURATED_MIN_MOVE:
        out.append("|Rendite| zu klein")
    if TEMPLATES.search(row["text"]):
        out.append("Benzinga-Vorlage")
    if not pattern(row["ticker"]).search(row["headline"]):
        out.append("Firma nicht in der Headline")
    direction = event_direction(row["headline"])
    if direction is None:
        out.append("kein eindeutiges Ereignis")
    elif (direction == "up") != (row["ret"] > 0):
        out.append("Ereignisrichtung passt nicht zur Kursbewegung")
    return out


def with_headline(obs: pd.DataFrame, art: pd.DataFrame) -> pd.DataFrame:
    """Aktie-Tage mit genau einer Meldung plus deren Headline (aus articles.parquet)."""
    one = obs[obs["n_articles"] == 1]
    return one.merge(art[["ticker", "T", "headline"]], on=["ticker", "T"], validate="one_to_many")


def curated_candidates(obs: pd.DataFrame, art: pd.DataFrame) -> pd.DataFrame:
    """Alle Train-Tage, die die Rubrik (Punkte 1-5) erfüllen."""
    rows = with_headline(obs[obs["split"] == "train"], art)
    return rows[[not rubric_violations(r) for _, r in rows.iterrows()]]


def select_curated(cands: pd.DataFrame, k: int = LLM_FEWSHOT_K) -> list[tuple[str, str]]:
    """Je Richtung k/2 Kandidaten mit der größten |Rendite|, alle Firmen verschieden."""
    cands = cands.assign(abs_ret=cands["ret"].abs()).sort_values(["abs_ret", "ticker"],
                                                                 ascending=[False, True])
    chosen: dict[bool, list[tuple[str, str]]] = {True: [], False: []}
    used: set[str] = set()
    for up in (True, False):
        for _, r in cands[(cands["ret"] > 0) == up].iterrows():
            if len(chosen[up]) < k // 2 and r["ticker"] not in used:
                chosen[up].append((r["ticker"], str(r["T"])))
                used.add(r["ticker"])
    return [x for pair in zip(chosen[True], chosen[False]) for x in pair]


def curated_fewshot(obs: pd.DataFrame, art: pd.DataFrame) -> list[dict]:
    """Die Beispiele aus CURATED_FEWSHOT; ValueError, wenn eines die Rubrik verletzt."""
    rows = with_headline(obs, art)
    out = []
    for ticker, day in CURATED_FEWSHOT:
        row = rows[(rows["ticker"] == ticker) & (rows["T"].astype(str) == day)]
        if len(row) != 1:
            raise ValueError(f"Few-Shot-Beispiel {ticker} {day}: kein Aktie-Tag mit genau einer Meldung")
        row = row.iloc[0]
        if bad := rubric_violations(row):
            raise ValueError(f"Few-Shot-Beispiel {ticker} {day} verletzt die Rubrik: {bad}")
        out.append({**example(row), "headline": row["headline"]})
    if len({ex["ticker"] for ex in out}) != len(out) or \
            [ex["direction"] for ex in out] != ["up", "down"] * (len(out) // 2):
        raise ValueError("Few-Shot-Beispiele: Firmen nicht verschieden oder nicht abwechselnd up/down")
    return out
