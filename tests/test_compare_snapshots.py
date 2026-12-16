from datetime import date

import pandas as pd

from src.data.compare_snapshots import compare, waterfall

D1, D2, D3 = date(2025, 1, 2), date(2025, 1, 3), date(2025, 1, 6)


def articles(rows):
    cols = ["ticker", "id", "created_at", "headline", "lead", "lead_source", "n_symbols", "T"]
    df = pd.DataFrame(rows, columns=cols)
    df["text"] = df["headline"] + ". " + df["lead"].fillna("")
    df["split"] = "test"
    return df


def days(rows):
    cols = ["ticker", "T", "n_articles", "ret", "y", "split"]
    df = pd.DataFrame(rows, columns=cols)
    df["text"] = "t"
    df["y_excess"] = df["y"]
    return df


OLD_ART = articles([
    ("NVDA", 1, "2025-01-02T15:00:00Z", "Nvidia up", "x", "summary", 1, D1),
    ("NVDA", 2, "2025-01-02T16:00:00Z", "Nvidia chips", None, "none", 2, D1),
    ("AMD", 1, "2025-01-02T15:00:00Z", "Nvidia up", "x", "summary", 1, D1),
    ("AMD", 3, "2025-01-03T15:00:00Z", "AMD down", "z", "content", 1, D2),
])
NEW_ART = articles([
    ("NVDA", 1, "2025-01-02T15:00:00Z", "Nvidia up", "y", "summary", 1, D1),     # Lead geändert
    ("NVDA", 2, "2025-01-02T11:00:00-05:00", "Nvidia chips", None, "none", 2, D1),  # gleicher Zeitpunkt
    ("NVDA", 4, "2025-01-06T15:00:00Z", "Nvidia new", "w", "summary", 1, D3),    # neu
])
OLD_DAYS = days([
    ("NVDA", D1, 2, 0.01, 1, "test"),
    ("NVDA", D2, 1, -0.002, 0, "test"),
    ("NVDA", D3, 1, 0.03, 1, "test"),
    ("AMD", D1, 1, 0.02, 1, "val"),
])
NEW_DAYS = days([
    ("NVDA", D1, 2, 0.01 + 5e-7, 1, "test"),   # innerhalb der Toleranz
    ("NVDA", D2, 1, 0.004, 1, "test"),         # Label kippt
    ("NVDA", D3, 1, 0.03 + 1e-4, 1, "test"),   # außerhalb der Toleranz, Label gleich
    ("MU", D1, 1, -0.01, 0, "test"),
])


def test_articles_keys_and_field_diffs():
    r = compare(OLD_ART, OLD_DAYS, NEW_ART, NEW_DAYS)
    assert (r["art_n_old"], r["art_n_new"]) == (4, 3)
    assert (r["art_only_old"], r["art_only_new"], r["art_common"]) == (2, 1, 2)
    # Meldung 1 hängt noch an NVDA, nur Meldung 3 fehlt ganz
    assert (r["art_ids_only_old"], r["art_ids_only_new"]) == (1, 1)
    assert r["art_diff_lead"] == 1 and r["art_diff_text"] == 1
    # andere Zeitzonen-Schreibweise und zwei fehlende Leads zählen nicht als Abweichung
    assert r["art_diff_created_at"] == 0
    assert r["art_diff_headline"] == r["art_diff_T"] == r["art_diff_n_symbols"] == 0
    assert r["art_diff_lead_source"] == 0


def test_stock_days_labels_returns_and_splits():
    r = compare(OLD_ART, OLD_DAYS, NEW_ART, NEW_DAYS)
    assert (r["days_only_old"], r["days_only_new"], r["days_common"]) == (1, 1, 3)
    assert r["days_diff_y"] == 1 and r["days_diff_y_excess"] == 1
    assert r["days_diff_n_articles"] == r["days_diff_text"] == r["days_diff_split"] == 0
    assert r["days_ret_over_tol"] == 2
    assert abs(r["days_ret_max_abs_diff"] - 0.006) < 1e-12
    assert (r["days_test_old"], r["days_val_old"], r["days_test_new"], r["days_val_new"]) == (3, 1, 4, 0)
    flips = r["label_changes"]
    assert list(flips.columns) == ["ticker", "T", "ret_old", "ret_new", "y_old", "y_new"]
    assert flips[["ticker", "T", "y_old", "y_new"]].values.tolist() == [["NVDA", D2, 0, 1]]


def test_identical_snapshots_have_no_differences():
    r = compare(OLD_ART, OLD_DAYS, OLD_ART.copy(), OLD_DAYS.copy())
    assert len(r.pop("label_changes")) == 0
    diffs = {k: v for k, v in r.items()
             if k.startswith(("art_diff", "days_diff", "days_ret", "art_only", "days_only", "art_ids"))}
    assert set(diffs.values()) == {0}


def test_waterfall_one_row_per_transition(tmp_path):
    stages = []
    for name, art, d in [("a", OLD_ART, OLD_DAYS), ("b", OLD_ART, OLD_DAYS), ("c", NEW_ART, NEW_DAYS)]:
        art.to_parquet(tmp_path / f"{name}_art.parquet", index=False)
        d.to_parquet(tmp_path / f"{name}_days.parquet", index=False)
        stages.append((name, tmp_path / f"{name}_art.parquet", tmp_path / f"{name}_days.parquet"))
    table = waterfall(stages)
    assert list(zip(table["von"], table["nach"])) == [("a", "b"), ("b", "c")]
    assert list(table["days_diff_y"]) == [0, 1]
    assert list(table["art_diff_lead"]) == [0, 1]
    labels = table.attrs["label_changes"]
    assert labels[["von", "nach", "ticker"]].values.tolist() == [["b", "c", "NVDA"]]
