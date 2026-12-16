"""Unsicherheit und Vergleich gegen die Referenz auf Ebene der Handelstage.

Kein eigener Aufruf; die Tabellen schreibt python -m src.evaluation.metrics [--test].

Aktien am selben Tag bewegen sich gemeinsam, die Zeilen eines Tages sind nicht unabhängig.
Alle Zufallsverfahren ziehen deshalb ganze Handelstage T:
- Intervalle: Bootstrap über Tage (mit Zurücklegen, jeweils alle Zeilen eines gezogenen
  Tages), Perzentil-Intervall für Accuracy und MCC.
- Vergleich: ΔMCC = MCC(Methode) - MCC(Referenz) auf identischen Zeilen. p-Wert aus dem
  gepaarten Randomisierungstest: je Ziehung und Tag werden mit Wahrscheinlichkeit 0,5 die
  Vorhersagen beider Methoden für alle Zeilen des Tages getauscht, zweiseitig
  p = (1 + #{|Δ*| >= |Δ|}) / (R + 1). Dazu ein gepaartes Bootstrap-Intervall für ΔMCC
  (dieselben Tagesziehungen für beide Methoden) und die Holm-Korrektur über die Familie.
Schnell über Zähler je Tag (Tage x [tn, fp, fn, tp]): Eine Ziehung ist ein Gewichtsvektor
über die Tage, ihre Konfusionsmatrix das Produkt Gewichte @ Tageszähler.
Referenz, Familie, Ziehungen R, Niveau und Seed: EVAL in src/config.py.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.config import EVAL
from src.evaluation.metrics import evaluate, scores_from_counts

R, SEED, LEVEL = EVAL["n_draws"], EVAL["seed"], EVAL["level"]
RESULT_COLUMNS = ["n", "accuracy", "acc_ci_low", "acc_ci_high", "macro_f1", "mcc", "mcc_ci_low",
                  "mcc_ci_high", "share_pred_up", "tn", "fp", "fn", "tp"]
COMPARISON_COLUMNS = ["method", "reference", "mcc", "mcc_reference", "delta_mcc", "delta_ci_low",
                      "delta_ci_high", "p_raw", "p_holm"]


def day_counts(df: pd.DataFrame) -> np.ndarray:
    """Konfusionszähler je Handelstag, Form (Tage, 4), Spalten [tn, fp, fn, tp]."""
    day = pd.factorize(df["T"], sort=True)[0]  # Tage chronologisch, unabhängig von der Zeilenfolge
    code = 2 * df["y_true"].to_numpy(int) + df["y_pred"].to_numpy(int)
    return np.bincount(4 * day + code, minlength=4 * (day.max() + 1)).reshape(-1, 4).astype(float)


def bootstrap_weights(n_days: int, n_draws: int, rng: np.random.Generator) -> np.ndarray:
    """Wie oft jeder Tag in jeder Ziehung vorkommt, Form (Ziehungen, Tage), Zeilensumme n_days."""
    idx = rng.integers(0, n_days, size=(n_draws, n_days)) + n_days * np.arange(n_draws)[:, None]
    return np.bincount(idx.ravel(), minlength=n_draws * n_days).reshape(n_draws, n_days).astype(float)


def percentile_ci(values: np.ndarray, level: float = LEVEL) -> tuple[float, float]:
    lo, hi = np.nanpercentile(values, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def _mcc(c: np.ndarray) -> np.ndarray:
    return scores_from_counts(c)["mcc"]


def bootstrap_ci(df: pd.DataFrame, n_draws: int = R, seed: int = SEED,
                 level: float = LEVEL) -> dict[str, float]:
    """Perzentil-Intervalle für Accuracy und MCC, Bootstrap über ganze Handelstage."""
    c = day_counts(df)
    boot = scores_from_counts(bootstrap_weights(len(c), n_draws, np.random.default_rng(seed)) @ c)
    out = {}
    for short, key in (("acc", "accuracy"), ("mcc", "mcc")):
        out[f"{short}_ci_low"], out[f"{short}_ci_high"] = percentile_ci(boot[key], level)
    return out


def paired_day_counts(a: pd.DataFrame, b: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Tageszähler zweier Methoden auf denselben Zeilen, Tage in derselben Reihenfolge.

    Bricht ab, wenn die Methoden nicht genau dieselben Zeilen (ticker, T) abdecken oder
    y_true abweicht: Ein gepaarter Vergleich auf verschiedenen Zeilen wäre verzerrt.
    """
    key = ["ticker", "T"]
    ia, ib = pd.MultiIndex.from_frame(a[key]), pd.MultiIndex.from_frame(b[key])
    if len(ia) != len(ib) or not ia.sort_values().equals(ib.sort_values()):
        raise ValueError(f"Gepaarter Vergleich nur auf identischen Zeilen (ticker, T): "
                         f"{len(ia)} gegen {len(ib)} Zeilen, Mengen verschieden")
    b = b.set_index(key).loc[ia].reset_index()
    if (a["y_true"].to_numpy() != b["y_true"].to_numpy()).any():
        raise ValueError("y_true weicht zwischen den Methoden ab")
    return day_counts(a), day_counts(b)


def delta_mcc_test(a: pd.DataFrame, b: pd.DataFrame, n_draws: int = R, seed: int = SEED,
                   level: float = LEVEL) -> dict[str, float]:
    """ΔMCC = MCC(a) - MCC(b) mit gepaartem Tages-Bootstrap-Intervall und Randomisierungstest."""
    ca, cb = paired_day_counts(a, b)
    ta, tb = ca.sum(axis=0), cb.sum(axis=0)
    delta = float(_mcc(ta) - _mcc(tb))
    rng = np.random.default_rng(seed)
    w = bootstrap_weights(len(ca), n_draws, rng)
    lo, hi = percentile_ci(_mcc(w @ ca) - _mcc(w @ cb), level)
    # Tausch an Tag d: a bekommt die Zähler von b und umgekehrt, also Verschiebung cb_d - ca_d
    swap = (rng.random((n_draws, len(ca))) < 0.5).astype(float)
    shift = swap @ (cb - ca)
    null = _mcc(ta + shift) - _mcc(tb - shift)
    # Toleranz gegen Rundungsfehler: Gleichstand zählt als mindestens so extrem
    p = (1 + np.sum(np.abs(null) >= abs(delta) - 1e-12)) / (n_draws + 1)
    return {"mcc": float(_mcc(ta)), "mcc_reference": float(_mcc(tb)), "delta_mcc": delta,
            "delta_ci_low": lo, "delta_ci_high": hi, "p_raw": float(p)}


def holm(p: Sequence[float]) -> np.ndarray:
    """Holm-Korrektur (step-down): i-kleinster p-Wert mal (m - i + 1), monoton, höchstens 1."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.minimum(1.0, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))))
    out = np.empty_like(adj)
    out[order] = adj
    return out


def results_table(preds: dict[str, pd.DataFrame], n_draws: int = R, seed: int = SEED,
                  level: float = LEVEL) -> pd.DataFrame:
    """Je Methode Kennzahlen auf den eigenen Zeilen plus Intervalle aus dem Tages-Bootstrap."""
    rows = {m: {**evaluate(df["y_true"], df["y_pred"]), **bootstrap_ci(df, n_draws, seed, level)}
            for m, df in preds.items()}
    return pd.DataFrame.from_dict(rows, orient="index")[RESULT_COLUMNS].rename_axis("method")


def comparison_table(preds: dict[str, pd.DataFrame], family: Sequence[str] = tuple(EVAL["family"]),
                     reference: str = EVAL["reference"], n_draws: int = R, seed: int = SEED,
                     level: float = LEVEL) -> pd.DataFrame:
    """Jede Methode der Familie gegen die Referenz; p_holm korrigiert über die ganze Familie."""
    missing = [m for m in [reference, *family] if m not in preds]
    if missing:
        raise ValueError(f"Vorhersagen fehlen für: {missing}")
    rows = [{"method": m, "reference": reference,
             **delta_mcc_test(preds[m], preds[reference], n_draws, seed, level)} for m in family]
    out = pd.DataFrame(rows, columns=COMPARISON_COLUMNS[:-1])
    out["p_holm"] = holm(out["p_raw"])
    return out
