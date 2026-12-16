"""Join von Meldungen und Kursen: eine Beobachtung pro Aktie x Handelstag.

Aufruf: python -m src.data.aggregate [--refresh]
  --refresh liest die Rohdateien neu ein (nötig nach jedem Nachabruf von News, sonst
  arbeitet der Join mit dem alten Cache articles_raw.parquet weiter).
Ausgaben:
  data/interim/articles_raw.parquet  alle Rohmeldungen mit Lead (Cache)
  data/interim/articles.parquet      Aktie x Meldung nach Filter und Deduplizierung
  data/processed/stock_days.parquet  Aktie x Handelstag mit Text, Label, Rendite, Split
  reports/tables/join_stats.csv      Trichter von den Rohmeldungen bis zu den Aktie-Tagen

Schritte: Handelstag T zuordnen -> Entity Matching -> Duplikate je
Aktie x T entfernen -> Meldungen je Aktie x T bündeln -> Label Close(T) vs. Close(T-1).
"""

import argparse
import gzip
import json
import re

import numpy as np
import pandas as pd

from src.config import (BENCHMARK, DATA_INTERIM, DATA_PROCESSED, DATA_RAW, END, ROOT,
                        START, TRAIN_END, VAL_END)
from src.data.calendar_mapping import assign_trading_day, trading_days
from src.data.entity_matching import mentions
from src.data.text import clean, lead

RAW_CACHE = DATA_INTERIM / "articles_raw.parquet"
DUP_JACCARD = 0.8  # Headlines mit so viel Wortüberlappung gelten als dieselbe Story
TABLES = ROOT / "reports" / "tables"


def load_articles(refresh: bool = False) -> pd.DataFrame:
    """Alle Rohmeldungen (Aktie x Meldung) mit bereinigter Headline und Lead."""
    if RAW_CACHE.exists() and not refresh:
        return pd.read_parquet(RAW_CACHE)
    rows, leads = [], {}
    for path in sorted((DATA_RAW / "news").glob("*.jsonl.gz")):
        ticker = path.name.split("_")[0]
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                n = json.loads(line)
                if n["id"] not in leads:  # Meldungen mit mehreren Tickern nur einmal parsen
                    leads[n["id"]] = lead(n.get("summary", ""), n.get("content", ""))
                text, source = leads[n["id"]]
                rows.append({"ticker": ticker, "id": n["id"], "created_at": n["created_at"],
                             "headline": clean(n["headline"]), "lead": text,
                             "lead_source": source, "n_symbols": len(n.get("symbols") or [])})
    df = pd.DataFrame(rows).drop_duplicates(["ticker", "id"]).reset_index(drop=True)
    RAW_CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(RAW_CACHE, index=False)
    return df


def _tokens(headline: str) -> frozenset[str]:
    return frozenset(re.findall(r"[a-z0-9]+", headline.lower()))


def duplicate_mask(df: pd.DataFrame) -> np.ndarray:
    """True für Meldungen, die eine frühere Meldung derselben Aktie am selben T wiederholen.

    Erwartet df sortiert nach ticker, T, created_at mit RangeIndex.
    """
    dup = np.zeros(len(df), dtype=bool)
    tokens = df["headline"].map(_tokens).to_numpy()
    for idx in df.groupby(["ticker", "T"], sort=False).indices.values():
        kept: list[frozenset[str]] = []
        for i in idx:
            t = tokens[i]
            if any(len(t & k) / max(len(t | k), 1) >= DUP_JACCARD for k in kept):
                dup[i] = True
            else:
                kept.append(t)
    return dup


def add_labels(obs: pd.DataFrame, bars: pd.DataFrame, days: list) -> pd.DataFrame:
    """Rendite und Label je Aktie x T: Close(T) gegen Close(T-1), plus Überrendite zu SPY."""
    close = bars.set_index(["date", "symbol"])["close"]
    prev_day = dict(zip(days[1:], days[:-1]))
    out = obs.copy()
    out["T_prev"] = out["T"].map(prev_day)

    def ret(symbols: pd.Series) -> np.ndarray:
        now = close.reindex(list(zip(out["T"], symbols))).to_numpy()
        before = close.reindex(list(zip(out["T_prev"], symbols))).to_numpy()
        return now / before - 1

    out["ret"] = ret(out["ticker"])
    out["ret_spy"] = ret(pd.Series(BENCHMARK, index=out.index))
    out["ret_excess"] = out["ret"] - out["ret_spy"]
    out["y"] = (out["ret"] > 0).astype(int)
    out["y_excess"] = (out["ret_excess"] > 0).astype(int)
    return out


def assign_split(T: pd.Series) -> pd.Series:
    d = pd.to_datetime(T)
    return pd.Series(np.select([d <= TRAIN_END, d <= VAL_END], ["train", "val"], "test"),
                     index=T.index)


def article_text(headline: str, lead_text: str) -> str:
    if not lead_text:
        return headline
    sep = " " if headline.endswith((".", "!", "?", ":")) else ". "
    return f"{headline}{sep}{lead_text}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="Rohmeldungen neu einlesen statt Cache")
    refresh = ap.parse_args().refresh
    stats: list[tuple[str, float]] = []
    bars = pd.read_parquet(DATA_RAW / "prices" / "daily_bars.parquet")
    days = trading_days(bars)

    art = load_articles(refresh=refresh)
    stats += [("Rohzuordnungen Aktie x Meldung", len(art)), ("eindeutige Meldungen", art["id"].nunique())]

    art["T"] = assign_trading_day(art["created_at"], days)
    start, end = pd.Timestamp(START).date(), pd.Timestamp(END).date()
    art = art[art["T"].notna() & (art["T"] >= start) & (art["T"] <= end) & (art["T"] > days[0])]
    stats.append(("im Zeitraum", len(art)))

    match = [mentions(t, f"{h} {l}") for t, h, l in zip(art["ticker"], art["headline"], art["lead"])]
    art = art[match]
    stats.append(("nach Entity Matching", len(art)))

    art = art.sort_values(["ticker", "T", "created_at"]).reset_index(drop=True)
    art = art[~duplicate_mask(art)].reset_index(drop=True)
    stats.append(("nach Deduplizierung", len(art)))

    art["text"] = [article_text(h, l) for h, l in zip(art["headline"], art["lead"])]
    art["split"] = assign_split(art["T"])

    obs = (art.groupby(["ticker", "T"], sort=True)
              .agg(n_articles=("id", "size"), text=("text", "\n".join),
                   first_news=("created_at", "min"), last_news=("created_at", "max"))
              .reset_index())
    obs = add_labels(obs, bars, days)
    obs["split"] = assign_split(obs["T"])
    assert obs["ret"].notna().all(), "fehlende Kurse für einzelne Aktie-Tage"
    stats.append(("Aktie-Tage", len(obs)))

    stats += [(f"Anteil Lead aus {s}", (art["lead_source"] == s).mean()) for s in ("summary", "content", "none")]
    stats += [("Anteil Meldungen mit mehreren Tickern", (art["n_symbols"] > 1).mean()),
              ("Meldungen je Aktie-Tag (Median)", obs["n_articles"].median()),
              ("Meldungen je Aktie-Tag (Mittel)", obs["n_articles"].mean())]
    for split in ("train", "val", "test"):
        s = obs[obs["split"] == split]
        stats += [(f"Aktie-Tage {split}", len(s)), (f"Anteil steigt {split}", s["y"].mean())]

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    art.to_parquet(DATA_INTERIM / "articles.parquet", index=False)
    obs.to_parquet(DATA_PROCESSED / "stock_days.parquet", index=False)
    pd.DataFrame(stats, columns=["schritt", "wert"]).round(4).to_csv(TABLES / "join_stats.csv", index=False)
    for name, value in stats:
        print(f"{name:42s} {value:,.3f}" if isinstance(value, float) else f"{name:42s} {value:,}")


if __name__ == "__main__":
    main()
