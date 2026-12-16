"""Kennzahlen, Ergebnis- und Vergleichstabelle für alle Methoden.

Aufruf: python -m src.evaluation.metrics [--test]
Liest alle Vorhersagen aus data/processed/predictions/ (Format: src/models/common.py) für die
Validierung, mit --test für den Test, und schreibt
  reports/tables/results_{split}.csv     je Methode n, Accuracy, Macro-F1, MCC, Konfusionsmatrix,
                                         95-%-Intervalle (Bootstrap über Handelstage)
  reports/tables/vergleich_{split}.csv   ΔMCC jeder Textmethode gegen die Referenz,
                                         Randomisierungstest, p-Werte nach Holm
  reports/figures/confusion_{split}.png  Konfusionsmatrizen, zeilenweise normiert
  reports/tables/manifest_test.csv       nur mit --test: SHA-256 der Testvorhersagen

Jede Methode wird in results auf ihren eigenen Zeilen bewertet (Stichprobenläufe haben
weniger Zeilen, Spalte n). Der Vergleich verlangt identische Zeilen (significance.py).
Referenz, Vergleichsfamilie, Ziehungen und Seed stehen in EVAL (src/config.py).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import EVAL, FIGURES, TABLES
from src.models.common import COLUMNS, PREDICTIONS, test_flag, write_test_manifest

# --- Kennzahlen -------------------------------------------------------------------------


def confusion_counts(y_true, y_pred) -> np.ndarray:
    """[tn, fp, fn, tp] mit Klasse 1 = steigt."""
    t, p = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    return np.bincount(2 * t + p, minlength=4)


def scores_from_counts(c: np.ndarray) -> dict[str, np.ndarray]:
    """Accuracy, Macro-F1, MCC aus Zählern [..., 4]; vektorisiert für Bootstrap und Test.

    Division durch null ergibt 0 (wie scikit-learn): MCC = 0 bei konstanter Vorhersage.
    """
    c = np.asarray(c, dtype=float)
    tn, fp, fn, tp = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
    n = tn + fp + fn + tp

    def div(a, b):
        return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)

    f1_pos, f1_neg = div(2 * tp, 2 * tp + fp + fn), div(2 * tn, 2 * tn + fn + fp)
    mcc = div(tp * tn - fp * fn, np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return {"accuracy": div(tp + tn, n), "macro_f1": (f1_pos + f1_neg) / 2, "mcc": mcc}


def evaluate(y_true, y_pred) -> dict[str, float]:
    c = confusion_counts(y_true, y_pred)
    out = {"n": int(c.sum()), **{k: float(v) for k, v in scores_from_counts(c).items()}}
    out.update(dict(zip(["tn", "fp", "fn", "tp"], map(int, c))))
    out["share_pred_up"] = float(np.mean(y_pred))
    return out


def scores(y_true, y_pred) -> dict[str, float]:
    """Kurzform für die Methoden-Skripte: Accuracy, Macro-F1, MCC, Anteil "steigt"."""
    m = evaluate(y_true, y_pred)
    return {k: m[k] for k in ("accuracy", "macro_f1", "mcc", "share_pred_up")}


def fmt(s: dict[str, float]) -> str:
    return (f"acc {s['accuracy']:.3f} | macro-F1 {s['macro_f1']:.3f} | MCC {s['mcc']:+.3f} "
            f"| Anteil 'steigt' vorhergesagt {s['share_pred_up']:.2f}")


def majority_label(y: pd.Series) -> int:
    """Häufigere Klasse; bei Gleichstand "steigt"."""
    return int(y.mean() >= 0.5)


# --- Daten ------------------------------------------------------------------------------


def check(df: pd.DataFrame, name: str) -> pd.DataFrame:
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: Spalten fehlen: {missing}")
    df = df[COLUMNS].copy()
    for col in ("y_true", "y_pred"):
        if not df[col].isin([0, 1]).all():
            raise ValueError(f"{name}: {col} muss 0/1 sein")
        df[col] = df[col].astype(int)
    if df.duplicated(["ticker", "T"]).any():
        raise ValueError(f"{name}: mehrere Vorhersagen für dieselbe Aktie x Tag")
    return df


def load_predictions(split: str, directory: Path = PREDICTIONS) -> dict[str, pd.DataFrame]:
    """Vorhersagen aller Methoden für einen Split als {methode: DataFrame}."""
    out = {}
    for path in sorted(directory.glob("*.parquet")):
        df = pd.read_parquet(path)
        df = df[df["split"] == split]
        if len(df):
            out[path.stem] = check(df, path.stem)
    return out


# --- Ausgabe ----------------------------------------------------------------------------


def plot_confusions(preds: dict[str, pd.DataFrame], path: Path) -> None:
    """Zeilenweise normierte Konfusionsmatrizen, eine Kachel je Methode (statisch, fürs Paper)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    # Einfarbige sequentielle Skala (blau, hell -> dunkel)
    cmap = LinearSegmentedColormap.from_list("seq_blue", ["#cde2fb", "#6da7ec", "#256abf", "#0d366b"])
    n = len(preds)
    cols = min(n, 4)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.6 * rows), squeeze=False)
    for ax, (method, df) in zip(axes.flat, preds.items()):
        c = confusion_counts(df["y_true"], df["y_pred"]).reshape(2, 2)
        share = c / np.maximum(c.sum(axis=1, keepdims=True), 1)
        ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{share[i, j]:.0%}\n({c[i, j]})", ha="center", va="center",
                        fontsize=8, color="white" if share[i, j] > 0.55 else "#1f1f1f")
        ax.set_title(method, fontsize=9)
        ax.set_xticks([0, 1], ["fällt", "steigt"], fontsize=8)
        ax.set_yticks([0, 1], ["fällt", "steigt"], fontsize=8)
        ax.set_xlabel("Vorhersage", fontsize=8)
        ax.set_ylabel("tatsächlich", fontsize=8)
        for side in ax.spines.values():
            side.set_visible(False)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    # erst hier importiert: significance baut auf den Kennzahlen dieses Moduls auf
    from src.evaluation.significance import comparison_table, results_table

    split = "test" if test_flag() else "val"
    preds = load_predictions(split)
    if not preds:
        raise SystemExit(f"Keine Vorhersagen für '{split}' in {PREDICTIONS}: erst die Methoden laufen lassen.")
    family = list(EVAL["family"])
    if split == "val":  # auf der Validierung dürfen Methoden noch fehlen, im Test nicht
        missing = [m for m in family if m not in preds]
        if missing:
            print(f"Ohne Vorhersagen, nicht im Vergleich: {missing}")
        family = [m for m in family if m in preds]
    results = results_table(preds)
    comparison = comparison_table(preds, family)

    TABLES.mkdir(parents=True, exist_ok=True)
    results.round(4).to_csv(TABLES / f"results_{split}.csv")
    comparison.round(4).to_csv(TABLES / f"vergleich_{split}.csv", index=False)
    plot_confusions(preds, FIGURES / f"confusion_{split}.png")
    if split == "test":
        write_test_manifest(TABLES / "manifest_test.csv")
    pd.set_option("display.width", 160)
    print(results[["n", "accuracy", "macro_f1", "mcc", "mcc_ci_low", "mcc_ci_high",
                   "share_pred_up"]].round(4))
    print(comparison.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
