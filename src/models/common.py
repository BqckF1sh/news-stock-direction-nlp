"""Gemeinsame Bausteine aller Methoden: Daten laden, Vorhersagen im Einheitsformat speichern.

Einheitsformat (eine Datei pro Methode, data/processed/predictions/{methode}.parquet):
    ticker, T, split, y_true, y_pred, score
score ist die Methode-eigene Kennzahl für "steigt" (Wahrscheinlichkeit oder Lexikon-Score).

Ablauf für jede Methode: Auswahl von Hyperparametern/Varianten nur auf der Validierung.
Testvorhersagen entstehen erst mit --test, einmalig, mit der gewählten Konfiguration,
trainiert auf Train + Validierung. save_predictions verweigert das Überschreiben
vorhandener Testzeilen (Ausnahme nur bewusst mit --force); write_test_manifest hält
SHA-256 und Zeilenzahl aller Testvorhersagen fest.
"""

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

from src.config import DATA_INTERIM, DATA_PROCESSED

PREDICTIONS = DATA_PROCESSED / "predictions"
COLUMNS = ["ticker", "T", "split", "y_true", "y_pred", "score"]


def load_stock_days() -> pd.DataFrame:
    return pd.read_parquet(DATA_PROCESSED / "stock_days.parquet")


def load_articles() -> pd.DataFrame:
    return pd.read_parquet(DATA_INTERIM / "articles.parquet")


def fit_eval(days: pd.DataFrame, eval_split: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit-Daten und auszuwertende Zeilen.

    Validierung: Fit auf Train. Test: Fit auf Train + Validierung.
    """
    fit_splits = ["train"] if eval_split == "val" else ["train", "val"]
    return days[days["split"].isin(fit_splits)], days[days["split"] == eval_split]


def save_predictions(df: pd.DataFrame, method: str, force: bool | None = None) -> None:
    """Speichert Vorhersagen; vorhandene Zeilen desselben Splits werden ersetzt.

    Vorhandene Testzeilen nur mit force=True (ohne Angabe: --force in der Kommandozeile),
    sonst FileExistsError: Jede Methode wird genau einmal auf dem Test ausgewertet.
    """
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    path = PREDICTIONS / f"{method}.parquet"
    new = df[COLUMNS]
    if path.exists():
        old = pd.read_parquet(path)
        force = force_flag() if force is None else force
        if (new["split"] == "test").any() and (old["split"] == "test").any() and not force:
            raise FileExistsError(
                f"{path} enthält bereits Testvorhersagen von '{method}'. Der Test wird je "
                "Methode nur einmal erzeugt; Überschreiben nur bewusst mit --force (force=True).")
        new = pd.concat([old[~old["split"].isin(new["split"].unique())], new])
    new.sort_values(["split", "ticker", "T"]).to_parquet(path, index=False)


def add_force_flag(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Ergänzt --force, z. B. für Methoden-Skripte mit eigenem Parser (llm_predict)."""
    ap.add_argument("--force", action="store_true",
                    help="vorhandene Testvorhersagen überschreiben (nur bewusst, im Protokoll vermerken)")
    return ap


def force_flag() -> bool:
    """True, wenn das Skript mit --force aufgerufen wurde (Default von save_predictions)."""
    return "--force" in sys.argv[1:]


def test_flag() -> bool:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true",
                    help="Testvorhersagen mit der gewählten Konfiguration erzeugen (einmalig)")
    return add_force_flag(ap).parse_args().test


def test_rows_sha256(df: pd.DataFrame) -> str:
    """SHA-256 der Testzeilen in fester Form (sortiert, feste Spalten, CSV mit festen Nachkommastellen).

    Unabhängig von Validierungszeilen und Parquet-Interna: Ein späterer Validierungslauf
    ändert den Hash nicht, eine geänderte Testvorhersage schon.
    """
    test = df[df["split"] == "test"].copy()
    test["T"] = pd.to_datetime(test["T"]).dt.strftime("%Y-%m-%d")
    cols = ["ticker", "T", "y_true", "y_pred", "score"]
    csv = test[cols].sort_values(["ticker", "T"]).to_csv(index=False, float_format="%.10g")
    return hashlib.sha256(csv.encode("utf-8")).hexdigest()


def write_test_manifest(path: Path, directory: Path | None = None) -> pd.DataFrame:
    """Schreibt method, file, sha256, n_rows für jede Vorhersagedatei mit Testzeilen als CSV.

    sha256 gilt nur für die Testzeilen (test_rows_sha256), n_rows zählt sie.
    """
    rows = []
    for f in sorted((directory or PREDICTIONS).glob("*.parquet")):
        df = pd.read_parquet(f)
        n = int((df["split"] == "test").sum())
        if n:
            rows.append({"method": f.stem, "file": f.name, "sha256": test_rows_sha256(df), "n_rows": n})
    out = pd.DataFrame(rows, columns=["method", "file", "sha256", "n_rows"])
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return out
