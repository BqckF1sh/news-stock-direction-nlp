"""Trennschärfe des Haupttests und wirksame Stichprobe für Anhang D des Papers.

Aufruf:
  python scripts/nachweisgrenze.py

Explorativ und ohne erneute Testauswertung: Das Skript liest nur die veröffentlichten
Intervalle in reports/tables/vergleich_test.csv und reports/tables/results_test.csv sowie die
Spalten T und y_true (Labels, keine Vorhersage) aus reports/predictions_test/baseline_majority.parquet.

1. Nachweisgrenze (MDE) je Textmethode für ΔMCC gegen den Ticker-Prior
   SE  = (delta_ci_high − delta_ci_low) / (2 · 1,96)  (Normalnäherung des Perzentil-Intervalls)
   MDE = (z_{1−α/2} + z_{0,8}) · SE                     (zweiseitig, Power 80 %)
   mit α = 5 % (ohne Mehrfachkorrektur) und α = 1 % (erster Holm-Schritt, 5 % / 5).
   Die MDE hängt nur vom Standardfehler ab, nicht vom beobachteten Effekt; die Clusterung nach
   Handelstagen steckt bereits in den Intervallen (Bootstrap über ganze Tage).
2. Wirksame Stichprobe n_eff = N / (1 + (m̄ − 1) · ICC), ICC aus der Einweg-Varianzanalyse der
   Test-Labels je Handelstag (unbalancierte Gruppen), m̄ = N / Zahl der Handelstage.
   Dieser Design-Effekt gilt nur für Größen, die allein von den Labels abhängen.
3. Gegenprobe für den MCC selbst: SE(MCC) = Breite des MCC-Intervalls / (2 · 1,96) aus
   results_test.csv, verglichen mit 1/√N (unabhängige Aktie-Tage, MCC nahe null). Das Verhältnis
   (SE(MCC) · √N)² ist der Design-Effekt, der im MCC tatsächlich wirkt.

Ausgabe: reports/tables/nachweisgrenze.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
VERGLEICH = ROOT / "reports" / "tables" / "vergleich_test.csv"
ERGEBNISSE = ROOT / "reports" / "tables" / "results_test.csv"
LABELS = ROOT / "reports" / "predictions_test" / "baseline_majority.parquet"
OUT_CSV = ROOT / "reports" / "tables" / "nachweisgrenze.csv"

POWER = 0.80
Z_CI = norm.ppf(0.975)


def mde(se: float, alpha: float) -> float:
    return float((norm.ppf(1 - alpha / 2) + norm.ppf(POWER)) * se)


def icc_anova(y: np.ndarray, gruppe: np.ndarray) -> tuple[float, int, int]:
    """ICC(1) aus der Einweg-Varianzanalyse; gibt (ICC, N, Zahl der Gruppen) zurück."""
    df = pd.DataFrame({"y": y, "g": gruppe})
    n_i = df.groupby("g")["y"].size().to_numpy(float)
    m_i = df.groupby("g")["y"].mean().to_numpy(float)
    N, k = len(df), len(n_i)
    gesamt = df["y"].mean()
    ssb = float((n_i * (m_i - gesamt) ** 2).sum())
    ssw = float(((df["y"] - df.groupby("g")["y"].transform("mean")) ** 2).sum())
    msb, msw = ssb / (k - 1), ssw / (N - k)
    n0 = (N - (n_i ** 2).sum() / N) / (k - 1)
    return (msb - msw) / (msb + (n0 - 1) * msw), N, k


def main() -> None:
    v = pd.read_csv(VERGLEICH)
    v["se"] = (v["delta_ci_high"] - v["delta_ci_low"]) / (2 * Z_CI)
    v["mde_05"] = v["se"].map(lambda s: mde(s, 0.05))
    v["mde_01"] = v["se"].map(lambda s: mde(s, 0.01))
    v = v.sort_values("se").reset_index(drop=True)

    lab = pd.read_parquet(LABELS, columns=["T", "y_true"])
    icc, N, k = icc_anova(lab["y_true"].to_numpy(float), lab["T"].to_numpy())
    m_quer = N / k
    deff = 1 + (m_quer - 1) * icc
    n_eff = N / deff

    erg = pd.read_csv(ERGEBNISSE).set_index("method")
    v["se_mcc"] = v["method"].map((erg["mcc_ci_high"] - erg["mcc_ci_low"]) / (2 * Z_CI))
    v["se_mcc_unabhaengig"] = 1 / np.sqrt(N)
    v["design_effekt_mcc"] = (v["se_mcc"] / v["se_mcc_unabhaengig"]) ** 2

    out = v[["method", "delta_mcc", "delta_ci_low", "delta_ci_high", "se", "mde_05", "mde_01",
             "se_mcc", "se_mcc_unabhaengig", "design_effekt_mcc"]].copy()
    out["icc_labels"], out["m_quer"], out["design_effekt"], out["n_eff"] = icc, m_quer, deff, n_eff
    out["status"] = "explorativ"
    out.round(4).to_csv(OUT_CSV, index=False, encoding="utf-8", lineterminator="\n")

    print(v[["method", "se", "mde_05", "mde_01", "se_mcc", "design_effekt_mcc"]].round(4)
          .to_string(index=False))
    print(f"1/sqrt(N) = {1 / np.sqrt(N):.4f}")
    print(f"ICC {icc:.3f}, N {N}, Handelstage {k}, m_quer {m_quer:.2f}, Design-Effekt {deff:.2f}, "
          f"n_eff {n_eff:.0f}")


if __name__ == "__main__":
    main()
