"""Vorab festgelegte Zusatzauswertungen (docs/konfiguration.md), ohne neues Training.

Aufruf: python -m src.evaluation.sensitivity [--test]
Ausgaben in reports/tables/:
  results_{split}_ohne_ueberarbeitet.csv, vergleich_{split}_ohne_ueberarbeitet.csv
      alle Methoden nur auf Aktie-Tagen ohne nachträglich überarbeitete Meldung
      (Liste reports/tables/ueberarbeitete_tage.csv, vor dem Test erstellt)
  echo_{split}.csv
      Echo-Test für die Scores von lexicon_lm und der gewählten LLM-Variante
"""

import pandas as pd

from src.config import DATA_RAW, EVAL, TABLES
from src.evaluation.echo import echo_table
from src.evaluation.metrics import load_predictions
from src.evaluation.significance import comparison_table, results_table
from src.models.common import test_flag

ECHO_SCORES = ("lexicon_lm", EVAL["family"][-1])  # LM-Lexikon und gewählte LLM-Variante


def without_revised(preds: dict[str, pd.DataFrame], revised: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Entfernt aus jeder Vorhersagedatei die betroffenen Aktie-Tage (ticker, T)."""
    keys = set(zip(revised["ticker"], pd.to_datetime(revised["T"]).dt.date))
    out = {}
    for m, df in preds.items():
        hit = [(t, d) in keys for t, d in zip(df["ticker"], pd.to_datetime(df["T"]).dt.date)]
        out[m] = df[~pd.Series(hit, index=df.index)].reset_index(drop=True)
    return out


def echo_scores(preds: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Eine Zeile je Aktie-Tag mit den Scores der Echo-Methoden als Spalten."""
    frames = [preds[m][["ticker", "T", "score"]].rename(columns={"score": m}) for m in ECHO_SCORES]
    out = frames[0]
    for f in frames[1:]:
        out = out.merge(f, on=["ticker", "T"], how="inner", validate="one_to_one")
    return out


def main() -> None:
    split = "test" if test_flag() else "val"
    preds = load_predictions(split)
    revised = pd.read_csv(TABLES / "ueberarbeitete_tage.csv")
    revised = revised[revised["split"] == split]
    sub = without_revised(preds, revised)
    n_all, n_sub = len(next(iter(preds.values()))), len(next(iter(sub.values())))
    res = results_table(sub)
    comp = comparison_table(sub, list(EVAL["family"]))
    res.round(4).to_csv(TABLES / f"results_{split}_ohne_ueberarbeitet.csv")
    comp.round(4).to_csv(TABLES / f"vergleich_{split}_ohne_ueberarbeitet.csv", index=False)
    print(f"Ohne überarbeitete Meldungen: {n_sub} von {n_all} Aktie-Tagen")
    print(res[["n", "accuracy", "mcc", "mcc_ci_low", "mcc_ci_high"]].round(4))
    print(comp.round(4).to_string(index=False))

    bars = pd.read_parquet(DATA_RAW / "prices" / "daily_bars.parquet")
    echo = echo_table(echo_scores(preds), bars, score_cols=ECHO_SCORES)
    echo.round(4).to_csv(TABLES / f"echo_{split}.csv", index=False)
    print(echo.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
