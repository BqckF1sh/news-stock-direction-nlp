"""FinBERT-Embeddings + logistische Regression je Aktie-Tag.

Aufruf: python -m src.models.finbert_logreg [--test]
Voraussetzung: python -m src.features.finbert_embed (data/interim/finbert_days.parquet)

Gleicher Klassifikator und gleicher Ablauf wie src.models.tfidf_logreg, damit
der Unterschied nur an der Textrepräsentation liegt. Die Vektoren sind dicht und
unterschiedlich skaliert, deshalb StandardScaler vor der LogReg; beide werden nur auf den
Fit-Daten gefittet (Train für die Validierung, Train + Validierung für den Test).
Ohne --test: Gittersuche über C, Auswahl nach MCC auf der Validierung, bei Gleichstand das
kleinere C (stärkere Regularisierung). Liegt das Optimum am Rand des Gitters, wird das Gitter
um einen Schritt nach außen erweitert (EXTEND) und das im Protokoll vermerkt. Schreibt die
Validierungsvorhersagen der gewählten Konfiguration und das Gitter nach
reports/tables/finbert_grid_val.csv.
Mit --test: gewählte Konfiguration (BEST unten, nach der Validierung eingetragen) auf
Train + Validierung trainieren und den Test einmalig vorhersagen. score = P(steigt).
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import SEED, TABLES
from src.evaluation.metrics import fmt, scores
from src.features.finbert_embed import DAYS as FINBERT_DAYS
from src.features.finbert_embed import emb_columns
from src.models.common import fit_eval, load_stock_days, save_predictions, test_flag

GRID_C = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 1e-2, 1e-1, 1.0]
EXTEND = {GRID_C[0]: 3e-6, GRID_C[-1]: 10.0}  # ein Schritt nach außen, falls Optimum am Rand
# Gewählt am 08.11.2026 nach MCC auf der Validierung (MCC +0,004, Accuracy 0,517, Anteil
# "steigt" 0,81; Optimum im Inneren des Gitters, keine Erweiterung; finbert_grid_val.csv)
BEST: dict | None = {"C": 3e-4}


def features(days: pd.DataFrame) -> pd.DataFrame:
    """Modelltabelle mit FinBERT-Vektor je Aktie-Tag; jeder Aktie-Tag braucht einen Vektor."""
    emb = pd.read_parquet(FINBERT_DAYS, columns=["ticker", "T", *emb_columns()])
    rows = days.merge(emb, on=["ticker", "T"], how="left", validate="one_to_one")
    missing = rows[emb_columns()[0]].isna().sum()
    if missing:
        raise ValueError(f"{missing} Aktie-Tage ohne FinBERT-Vektor: finbert_embed neu ausführen")
    return rows


def build(C: float):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=C, max_iter=5000, random_state=SEED))


def X(part: pd.DataFrame) -> np.ndarray:
    return part[emb_columns()].to_numpy(np.float32)


def predict(model, part: pd.DataFrame) -> pd.DataFrame:
    p_up = model.predict_proba(X(part))[:, 1]
    return part.assign(y_true=part["y"], y_pred=(p_up >= 0.5).astype(int), score=p_up)


def grid_search(fit: pd.DataFrame, val: pd.DataFrame, grid=GRID_C,
                extend: dict | None = EXTEND) -> tuple[dict, object, pd.DataFrame]:
    """Jedes C auf fit trainieren, auf val nach MCC bewerten; Randoptimum -> ein Schritt mehr.

    Gibt (gewählte Konfiguration, ihr Modell, Gittertabelle) zurück. Bei Gleichstand gewinnt
    das kleinere C (Tabelle aufsteigend nach C, idxmax nimmt das erste Maximum).
    """
    results: dict[float, tuple[dict, object]] = {}

    def run(C: float, extended: bool) -> None:
        model = build(C).fit(X(fit), fit["y"])
        out = predict(model, val)
        s = scores(out["y_true"], out["y_pred"])
        results[C] = ({"C": C, **s, "extended": extended}, model)
        print(f"C={C:<7g} [val] {fmt(s)}" + ("  (Erweiterung)" if extended else ""))

    for C in grid:
        run(C, extended=False)
    best = max(sorted(results), key=lambda c: results[c][0]["mcc"])
    if extend and best in extend:
        print(f"Optimum C = {best:g} am Rand des Gitters, erweitert um C = {extend[best]:g}")
        run(extend[best], extended=True)

    table = pd.DataFrame([results[C][0] for C in sorted(results)])
    i = int(table["mcc"].idxmax())
    table["selected"] = table.index == i
    C = float(table.loc[i, "C"])
    if extend and table.loc[i, "extended"]:
        print(f"Hinweis: Auch nach der Erweiterung liegt das Optimum am Rand (C = {C:g}).")
    return {"C": C}, results[C][1], table


def main() -> None:
    eval_split = "test" if test_flag() else "val"
    fit, ev = fit_eval(features(load_stock_days()), eval_split)

    if eval_split == "test":
        if BEST is None:
            raise SystemExit("BEST ist nicht gesetzt: erst die Validierung auswerten und eintragen.")
        model = build(**BEST).fit(X(fit), fit["y"])
        out = predict(model, ev)
        save_predictions(out, "finbert_logreg")
        print(f"finbert_logreg [test] {BEST} {fmt(scores(out['y_true'], out['y_pred']))}")
        return

    best, model, table = grid_search(fit, ev)
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / "finbert_grid_val.csv", index=False)
    print(f"\nBeste Konfiguration nach MCC auf der Validierung: C = {best['C']:g}")
    save_predictions(predict(model, ev), "finbert_logreg")


if __name__ == "__main__":
    main()
