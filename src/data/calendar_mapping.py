"""Zuordnung von Meldungen zu Handelstagen (Kernregel des Joins).

Regel: Eine Meldung gehört zum Handelstag T, dem ersten Handelstag, dessen Eröffnung
(09:30 ET) strikt nach dem Veröffentlichungszeitpunkt liegt. Das Label vergleicht
Close(T) mit Close(T-1).

Als Handelskalender dienen die Tage, an denen der Benchmark (SPY) einen Tagesbar hat.
Das sind genau die NYSE-Handelstage (Feiertage fallen weg); die Eröffnung liegt an jedem
Handelstag um 09:30 ET (verkürzte Tage betreffen nur den Schluss).
"""

from collections.abc import Sequence
from datetime import date

import numpy as np
import pandas as pd

from src.config import BENCHMARK, MARKET_TZ

OPEN = pd.Timedelta(hours=9, minutes=30)


def trading_days(bars: pd.DataFrame) -> list[date]:
    """Sortierte Handelstage aus den Tagesbars des Benchmarks."""
    return sorted(bars.loc[bars["symbol"] == BENCHMARK, "date"].unique())


def assign_trading_day(published: pd.Series, days: Sequence[date]) -> pd.Series:
    """Ordnet UTC-Zeitstempel dem Handelstag T zu (NaT nach dem letzten bekannten Tag)."""
    days_idx = pd.DatetimeIndex(pd.to_datetime(list(days)))
    opens_utc = (days_idx.tz_localize(MARKET_TZ) + OPEN).tz_convert("UTC")
    ts = pd.to_datetime(published, utc=True)
    pos = opens_utc.searchsorted(ts, side="right")  # erste Eröffnung > Zeitstempel
    valid = pos < len(days_idx)
    out = np.full(len(ts), np.datetime64("NaT"), dtype="datetime64[ns]")
    out[valid] = days_idx.values[pos[valid]]
    return pd.Series(out, index=published.index).dt.date
