"""Baselines ohne Text: Majority-Class und Ticker-Prior.

Aufruf: python -m src.models.baselines [--test]

- baseline_majority: sagt immer die häufigste Klasse der Fit-Daten voraus.
- baseline_ticker_prior: sagt je Aktie die in den Fit-Daten häufigste Klasse voraus. Prüft,
  ob eine Textmethode mehr lernt als "diese Aktie ist in der Vergangenheit meist gestiegen"
  (TF-IDF sieht Firmennamen im Text und könnte genau das lernen).

Fit-Daten: Train für die Validierung, Train + Validierung für den Test.
Bei Gleichstand "steigt" (majority_label). score = Anteil "steigt" in den Fit-Daten
(gesamt bzw. je Aktie).
"""

import pandas as pd

from src.evaluation.metrics import fmt, majority_label, scores
from src.models.common import fit_eval, load_stock_days, save_predictions, test_flag


def majority(fit: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    return ev.assign(y_true=ev["y"], y_pred=majority_label(fit["y"]), score=fit["y"].mean())


def ticker_prior(fit: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    # Aktie ohne Fit-Daten (kommt im Datensatz nicht vor): Anteil über alle Aktien
    rate = ev["ticker"].map(fit.groupby("ticker")["y"].mean()).fillna(fit["y"].mean())
    return ev.assign(y_true=ev["y"], y_pred=(rate >= 0.5).astype(int), score=rate)


def main() -> None:
    eval_split = "test" if test_flag() else "val"
    fit, ev = fit_eval(load_stock_days(), eval_split)
    for method, predict in [("baseline_majority", majority),
                            ("baseline_ticker_prior", ticker_prior)]:
        out = predict(fit, ev)
        save_predictions(out, method)
        print(f"{method:22s} [{eval_split}] n={len(out)} "
              f"{fmt(scores(out['y_true'], out['y_pred']))}")


if __name__ == "__main__":
    main()
