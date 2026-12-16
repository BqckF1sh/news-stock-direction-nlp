"""Echo-Test: Geben die Scores nur Kursbewegungen wieder, die bei der Vorhersage schon bekannt waren?

Kein eigener Aufruf (siehe src/evaluation/sensitivity.py). Meldungen zu T reichen bis 09:30 ET
an T und beschreiben oft eine bereits gelaufene Bewegung ("Aktie stieg gestern"). Je Aktie
x T drei Renditen (T-1, T-2 = vorige Handelstage des Kalenders, d. h. Tage mit SPY-Bar wie
in src.data.aggregate; Bars im Format von src.data.fetch_prices):
    r_past     = Close(T-1) / Close(T-2) - 1   Vortag, vor der Vorhersage bekannt
    r_gap      = Open(T)  / Close(T-1) - 1     Übernachtlücke, bis zur Eröffnung bekannt
    r_intraday = Close(T) / Open(T)   - 1      nach der Eröffnung, unbekannt
    r_label    = Close(T) / Close(T-1) - 1     Rendite des Labels = (1 + r_gap)(1 + r_intraday) - 1
Ein Score, der mit r_past oder r_gap
korreliert, aber kaum mit r_intraday, wiederholt eher Bekanntes, als dass er vorhersagt.

Kennzahl: gepoolte Spearman-Korrelation über alle Aktie-Tage, 95-%-Intervall aus dem
Bootstrap über ganze Handelstage. Dazu die Persistenz: Spearman von score(T) mit dem Score
derselben Aktie an ihrem vorigen beobachteten Aktie-Tag (return = "score_prev").
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from src.config import EVAL
from src.data.calendar_mapping import trading_days
from src.evaluation.significance import bootstrap_weights, percentile_ci

RETURNS = ["r_past", "r_gap", "r_intraday", "r_label"]
CHUNK = 1_000_000  # Ziehungen x Zeilen je Block, begrenzt den Speicher im Bootstrap


def _dates(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.date


def echo_returns(keys: pd.DataFrame, bars: pd.DataFrame) -> pd.DataFrame:
    """r_past, r_gap, r_intraday je Zeile von keys (ticker, T); NaN, wenn ein Kurs fehlt."""
    bars = bars.assign(date=_dates(bars["date"]))
    days = trading_days(bars)
    prev = dict(zip(days[1:], days[:-1]))
    T = _dates(keys["T"])
    T1 = T.map(prev)
    T2 = T1.map(prev)
    px = bars.set_index(["symbol", "date"])

    def get(col: str, when: pd.Series) -> np.ndarray:
        return px[col].reindex(list(zip(keys["ticker"], when))).to_numpy(float)

    close2, close1, open0, close0 = get("close", T2), get("close", T1), get("open", T), get("close", T)
    return pd.DataFrame({"r_past": close1 / close2 - 1, "r_gap": open0 / close1 - 1,
                         "r_intraday": close0 / open0 - 1, "r_label": close0 / close1 - 1},
                        index=keys.index)


def previous_score(scores: pd.DataFrame, col: str) -> pd.Series:
    """Score derselben Aktie an ihrem vorigen beobachteten Aktie-Tag (NaN beim ersten)."""
    return scores.sort_values(["ticker", "T"]).groupby("ticker")[col].shift(1).reindex(scores.index)


def _midranks(values: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Mittelränge (Bindungen gemittelt) je Ziehung, wenn Zeile i genau w[r, i]-mal vorkommt."""
    g = rankdata(values, method="dense").astype(int) - 1
    k = g.max() + 1
    size = np.bincount((k * np.arange(len(w))[:, None] + g).ravel(), weights=w.ravel(),
                       minlength=len(w) * k).reshape(len(w), k)
    below = np.cumsum(size, axis=1) - size
    return (below + (size + 1) / 2)[:, g]


def weighted_spearman(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Spearman je Zeile von w (Ziehungen x Zeilen), als käme Zeile i w[r, i]-mal vor.

    Entspricht spearmanr auf den vervielfachten Daten, ohne sie zu bilden.
    """
    w = np.atleast_2d(np.asarray(w, dtype=float))
    rx, ry = _midranks(x, w), _midranks(y, w)
    n = w.sum(axis=1, keepdims=True)
    dx = rx - (w * rx).sum(axis=1, keepdims=True) / n
    dy = ry - (w * ry).sum(axis=1, keepdims=True) / n
    with np.errstate(invalid="ignore", divide="ignore"):  # konstante Ziehung -> NaN
        return (w * dx * dy).sum(axis=1) / np.sqrt((w * dx**2).sum(axis=1) * (w * dy**2).sum(axis=1))


def spearman_ci(x: np.ndarray, y: np.ndarray, day: np.ndarray, n_draws: int = EVAL["n_draws"],
                seed: int = EVAL["seed"], level: float = EVAL["level"]) -> dict[str, float]:
    """Gepoolte Spearman-Korrelation mit Perzentil-Intervall aus dem Bootstrap über Tage."""
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y, day = x[ok], y[ok], pd.factorize(day[ok], sort=True)[0]
    if len(x) < 3:
        return {"rho": np.nan, "ci_low": np.nan, "ci_high": np.nan, "n": int(len(x))}
    w_days = bootstrap_weights(day.max() + 1, n_draws, np.random.default_rng(seed))
    step = max(1, CHUNK // len(x))
    boot = np.concatenate([weighted_spearman(x, y, w_days[i:i + step][:, day])
                           for i in range(0, n_draws, step)])
    lo, hi = percentile_ci(boot, level)
    return {"rho": float(spearmanr(x, y)[0]), "ci_low": lo, "ci_high": hi, "n": int(len(x))}


def echo_table(scores: pd.DataFrame, bars: pd.DataFrame, score_cols: Sequence[str] = ("score",),
               n_draws: int = EVAL["n_draws"], seed: int = EVAL["seed"],
               level: float = EVAL["level"]) -> pd.DataFrame:
    """Je Score: Spearman mit r_past, r_gap, r_intraday und score_prev, je mit Tagesintervall.

    scores: eine Zeile je Aktie x T (Spalten ticker, T und die Scores), z. B. die
    Validierungszeilen einer Vorhersagedatei. bars: Tagesbars inkl. SPY (Kalender).
    """
    scores = scores.reset_index(drop=True)
    rets = echo_returns(scores, bars)
    day = scores["T"].to_numpy()
    rows = []
    for col in score_cols:
        s = scores[col].to_numpy(float)
        others = {**{r: rets[r].to_numpy(float) for r in RETURNS},
                  "score_prev": previous_score(scores, col).to_numpy(float)}
        for name, other in others.items():
            rows.append({"score_name": col, "return": name,
                         **spearman_ci(s, other, day, n_draws, seed, level)})
    return pd.DataFrame(rows, columns=["score_name", "return", "rho", "ci_low", "ci_high", "n"])
