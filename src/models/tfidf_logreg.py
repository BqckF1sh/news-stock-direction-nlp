"""TF-IDF + logistische Regression auf dem Tagestext je Aktie.

Aufruf: python -m src.models.tfidf_logreg [--test]

Ohne --test: Gittersuche (GRID) mit Fit auf Train, Auswahl nach MCC auf der Validierung,
bei Gleichstand das einfachere Modell (Unigramme vor Bigrammen, kleineres C). Schreibt die
Validierungsvorhersagen der gewählten Konfiguration, das ganze Gitter nach
reports/tables/tfidf_grid_val.csv und die stärksten Terme des gewählten Modells.
Mit --test: gewählte Konfiguration (BEST unten, nach der Validierung eingetragen) auf
Train + Validierung trainieren und den Test einmalig vorhersagen.

Vokabular, IDF-Gewichte und Modell werden nur auf den jeweiligen Fit-Daten gefittet.
score = P(steigt).
"""

from itertools import product

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src.config import SEED, TABLES
from src.evaluation.metrics import fmt, scores
from src.models.common import fit_eval, load_stock_days, save_predictions, test_flag

# Reihenfolge von einfach nach komplex: Bei gleichem MCC gewinnt die zuerst geprüfte
GRID = {"ngram_range": [(1, 1), (1, 2)], "C": [0.01, 0.1, 1.0, 10.0]}
# Gewählt am 08.11.2026 nach MCC auf der Validierung (MCC +0,035, Accuracy 0,530,
# Anteil "steigt" 0,83); Gitter in reports/tables/tfidf_grid_val.csv
BEST: dict | None = {"ngram_range": (1, 1), "C": 0.1}


def build(ngram_range: tuple[int, int], C: float):
    return make_pipeline(
        TfidfVectorizer(ngram_range=ngram_range, min_df=2, sublinear_tf=True, lowercase=True),
        LogisticRegression(C=C, max_iter=5000, random_state=SEED),
    )


def predict(model, part: pd.DataFrame) -> pd.DataFrame:
    p_up = model.predict_proba(part["text"])[:, 1]
    return part.assign(y_true=part["y"], y_pred=(p_up >= 0.5).astype(int), score=p_up)


def grid_search(fit: pd.DataFrame, val: pd.DataFrame, grid: dict = GRID) -> tuple[dict, object, pd.DataFrame]:
    """Jede Konfiguration auf fit trainieren, auf val bewerten; Auswahl nach MCC.

    Gibt (gewählte Konfiguration, ihr Modell, Gittertabelle) zurück. idxmax nimmt das erste
    Maximum, also bei Gleichstand die einfachere Konfiguration (Reihenfolge von GRID).
    """
    configs, models, rows = [], [], []
    for ngram_range, C in product(grid["ngram_range"], grid["C"]):
        model = build(ngram_range, C).fit(fit["text"], fit["y"])
        out = predict(model, val)
        s = scores(out["y_true"], out["y_pred"])
        n_terms = len(model.named_steps["tfidfvectorizer"].vocabulary_)
        configs.append({"ngram_range": ngram_range, "C": C})
        models.append(model)
        rows.append({"ngram_range": str(ngram_range), "C": C, "n_terms": n_terms, **s})
        print(f"ngram={ngram_range} C={C:<5} [val] {fmt(s)}")
    table = pd.DataFrame(rows)
    best = int(table["mcc"].idxmax())
    table["selected"] = table.index == best
    return configs[best], models[best], table


def top_terms(model, k: int = 15) -> tuple[pd.Series, pd.Series]:
    """Die k Terme mit den größten positiven ("steigt") und negativen ("fällt") Koeffizienten."""
    vec, clf = model.named_steps["tfidfvectorizer"], model.named_steps["logisticregression"]
    coef = pd.Series(clf.coef_[0], index=vec.get_feature_names_out()).sort_values()
    return coef.iloc[::-1][:k], coef[:k]


def main() -> None:
    eval_split = "test" if test_flag() else "val"
    fit, ev = fit_eval(load_stock_days(), eval_split)

    if eval_split == "test":
        if BEST is None:
            raise SystemExit("BEST ist nicht gesetzt: erst die Validierung auswerten und eintragen.")
        model = build(**BEST).fit(fit["text"], fit["y"])
        out = predict(model, ev)
        save_predictions(out, "tfidf_logreg")
        print(f"tfidf_logreg [test] {BEST} n={len(out)} {fmt(scores(out['y_true'], out['y_pred']))}")
        return

    params, model, table = grid_search(fit, ev)
    TABLES.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(TABLES / "tfidf_grid_val.csv", index=False)
    save_predictions(predict(model, ev), "tfidf_logreg")
    up, down = top_terms(model)
    print(f"\nGewählt nach MCC auf der Validierung: {params}")
    if params != BEST:
        print(f"Hinweis: BEST ({BEST}) weicht ab, für --test die Wahl oben eintragen.")
    print("stärkste 'steigt'-Terme:", ", ".join(f"{t} ({c:+.2f})" for t, c in up.items()))
    print("stärkste 'fällt'-Terme: ", ", ".join(f"{t} ({c:+.2f})" for t, c in down.items()))


if __name__ == "__main__":
    main()
