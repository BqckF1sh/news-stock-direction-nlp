"""Lexikon-Methoden: Loughran-McDonald (finanzspezifisch) und VADER (Nachbau des Videos).

Aufruf: python -m src.models.lexicon [--test]

Score je Meldung (Spalte text der Meldungstabelle: Headline + Lead), Mittelwert je Aktie-Tag.
Regel: Tages-Score > 0 -> steigt, < 0 -> fällt, genau 0 -> häufigste Klasse der Fit-Daten
(Train für die Validierung, Train + Validierung für den Test). score = Tages-Score.
Keine einstellbaren Parameter, also keine Auswahl auf der Validierung.

lexicon_lm: (P - N) / (P + N) mit P, N = Anzahl der Wörter aus der positiven bzw. negativen
LM-Liste; 0, wenn keines vorkommt. Bewusst ohne Negationsbehandlung, damit die
Fehleranalyse zeigt, wo reines Wortzählen scheitert.
lexicon_vader: compound-Wert von VADER in [-1, 1].
"""

import re
from collections.abc import Callable
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from src.config import ROOT
from src.evaluation.metrics import fmt, majority_label, scores
from src.models.common import (fit_eval, load_articles, load_stock_days, save_predictions,
                               test_flag)

LM_PATH = ROOT / "data" / "external" / "Loughran-McDonald_MasterDictionary_1993-2025.csv"
TOKEN = re.compile(r"[A-Za-z]+")


def lm_lists(d: pd.DataFrame) -> tuple[frozenset[str], frozenset[str]]:
    """Positive und negative Wörter des Master Dictionary.

    Die Spalten enthalten das Jahr der Aufnahme in die Liste: > 0 = Mitglied, 0 = nie
    aufgenommen, negatives Jahr = wieder entfernt (kein Mitglied).
    """
    words = d["Word"].str.upper()
    return frozenset(words[d["Positive"] > 0]), frozenset(words[d["Negative"] > 0])


@cache
def load_lm(path: Path = LM_PATH) -> tuple[frozenset[str], frozenset[str]]:
    if not path.exists():
        raise SystemExit(f"LM-Lexikon fehlt: {path} (siehe README, Setup)")
    # keep_default_na=False: Wörter wie "NA" oder "NULL" nicht als fehlend lesen
    return lm_lists(pd.read_csv(path, usecols=["Word", "Positive", "Negative"],
                                keep_default_na=False))


def lm_score(text: str, pos: frozenset[str], neg: frozenset[str]) -> float:
    tokens = [t.upper() for t in TOKEN.findall(text)]
    p, n = sum(t in pos for t in tokens), sum(t in neg for t in tokens)
    return (p - n) / (p + n) if p + n else 0.0


def day_scores(articles: pd.DataFrame, scorers: dict[str, Callable[[str], float]]) -> pd.DataFrame:
    """Score je Meldung, Mittelwert je Aktie-Tag; eine Spalte je Methode."""
    scored = articles[["ticker", "T"]].assign(
        **{m: [f(t) for t in articles["text"]] for m, f in scorers.items()})
    return scored.groupby(["ticker", "T"], as_index=False)[list(scorers)].mean()


def rule(score: pd.Series, majority: int) -> np.ndarray:
    """> 0 -> steigt (1), < 0 -> fällt (0), genau 0 -> häufigste Klasse der Fit-Daten."""
    return np.where(score > 0, 1, np.where(score < 0, 0, majority))


def main() -> None:
    eval_split = "test" if test_flag() else "val"
    fit, ev = fit_eval(load_stock_days(), eval_split)
    majority = majority_label(fit["y"])
    pos, neg = load_lm()
    vader = SentimentIntensityAnalyzer()
    articles = load_articles()
    day = day_scores(articles[articles["split"] == eval_split], {
        "lexicon_lm": lambda t: lm_score(t, pos, neg),
        "lexicon_vader": lambda t: vader.polarity_scores(t)["compound"],
    })
    ev = ev.merge(day, on=["ticker", "T"], how="left", validate="one_to_one")

    for method in ("lexicon_lm", "lexicon_vader"):
        s = ev[method]
        out = ev.assign(y_true=ev["y"], y_pred=rule(s, majority), score=s)
        save_predictions(out, method)
        print(f"{method:13s} [{eval_split}] n={len(out)} "
              f"{fmt(scores(out['y_true'], out['y_pred']))} "
              f"| Score = 0: {(s == 0).mean():.3f} (-> Klasse {majority})")


if __name__ == "__main__":
    main()
