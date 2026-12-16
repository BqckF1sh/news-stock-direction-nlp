"""Tests der Evaluation: Kennzahlen, Tages-Bootstrap, Randomisierungstest, Holm, Test-Schutz, Echo.

Nur synthetische Daten; wenige Ziehungen, damit die Tests schnell bleiben.
"""

import hashlib
import sys
from datetime import date

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

from src.evaluation.echo import echo_returns, echo_table, weighted_spearman
from src.evaluation.metrics import evaluate, load_predictions, scores, scores_from_counts
from src.evaluation.significance import (COMPARISON_COLUMNS, RESULT_COLUMNS, bootstrap_ci,
                                         bootstrap_weights, comparison_table, delta_mcc_test, holm,
                                         results_table)
from src.models import common

D1 = date(2024, 7, 1)


def preds(y_true, y_pred, dates=None, tickers=None, split="val"):
    n = len(y_true)
    return pd.DataFrame({"ticker": tickers or [f"S{i}" for i in range(n)],
                         "T": dates or [D1] * n, "split": split,
                         "y_true": y_true, "y_pred": y_pred, "score": 0.5})


def synthetic(n_days=60, per_day=12, hit_rate=0.5, seed=0):
    """n_days x per_day Aktie-Tage; jede Vorhersage mit Wahrscheinlichkeit hit_rate richtig."""
    rng = np.random.default_rng(seed)
    n = n_days * per_day
    y = rng.integers(0, 2, n)
    pred = np.where(rng.random(n) < hit_rate, y, 1 - y)
    return pd.DataFrame({"ticker": [f"S{i % per_day}" for i in range(n)],
                         "T": np.repeat(pd.bdate_range("2024-07-01", periods=n_days).date, per_day),
                         "split": "val", "y_true": y, "y_pred": pred, "score": 0.5})


# --- Kennzahlen -------------------------------------------------------------------------


def test_evaluate_matches_hand_calculation_and_sklearn():
    y_true = [1, 1, 1, 0, 0, 1, 0, 1]
    y_pred = [1, 0, 1, 0, 1, 1, 0, 1]
    m = evaluate(y_true, y_pred)
    # tp=4, fn=1, fp=1, tn=2 -> Accuracy 6/8
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (4, 1, 1, 2)
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["macro_f1"] == pytest.approx((8 / 10 + 4 / 6) / 2)
    assert m["accuracy"] == pytest.approx(accuracy_score(y_true, y_pred))
    assert m["macro_f1"] == pytest.approx(f1_score(y_true, y_pred, average="macro"))
    assert m["mcc"] == pytest.approx(matthews_corrcoef(y_true, y_pred))
    assert m["share_pred_up"] == pytest.approx(5 / 8)
    assert scores(y_true, y_pred) == {k: m[k] for k in ("accuracy", "macro_f1", "mcc", "share_pred_up")}


def test_constant_prediction_has_zero_mcc():
    m = evaluate([1, 0, 1, 1], [1, 1, 1, 1])
    assert m["mcc"] == 0.0
    assert m["macro_f1"] == pytest.approx((6 / 7 + 0) / 2)
    # vektorisiert genauso: Zeile 2 ist konstant "fällt"
    c = np.array([[2, 1, 1, 4], [3, 0, 5, 0]])
    assert scores_from_counts(c)["mcc"][1] == 0.0


def test_load_predictions_filters_split_and_checks(tmp_path):
    pd.concat([preds([1, 0], [1, 1]), preds([1], [0], split="test")]).to_parquet(tmp_path / "m.parquet")
    preds([1, 2], [1, 1]).to_parquet(tmp_path / "bad.parquet")
    with pytest.raises(ValueError):
        load_predictions("val", tmp_path)
    (tmp_path / "bad.parquet").unlink()
    assert len(load_predictions("val", tmp_path)["m"]) == 2
    assert len(load_predictions("test", tmp_path)["m"]) == 1
    assert load_predictions("train", tmp_path) == {}


# --- Tages-Bootstrap --------------------------------------------------------------------


def test_bootstrap_weights_draw_whole_days():
    w = bootstrap_weights(7, 200, np.random.default_rng(0))
    assert w.shape == (200, 7) and (w.sum(axis=1) == 7).all()
    assert (w == np.round(w)).all() and (w == 0).any()  # mit Zurücklegen: manche Tage fehlen


def test_day_bootstrap_wider_than_row_bootstrap_when_days_move_together():
    # Alle Aktien eines Tages werden gemeinsam richtig oder falsch vorhergesagt
    rng = np.random.default_rng(1)
    df = synthetic(n_days=40, per_day=10, seed=1)
    day_hit = np.repeat(rng.random(40) < 0.6, 10)
    df["y_pred"] = np.where(day_hit, df["y_true"], 1 - df["y_true"])
    clustered = bootstrap_ci(df, n_draws=1000)
    naive = bootstrap_ci(df.assign(T=range(len(df))), n_draws=1000)  # jede Zeile ein eigener "Tag"
    for k in ("acc", "mcc"):
        assert clustered[f"{k}_ci_high"] - clustered[f"{k}_ci_low"] > 2 * (
            naive[f"{k}_ci_high"] - naive[f"{k}_ci_low"])
    point = evaluate(df["y_true"], df["y_pred"])
    assert clustered["mcc_ci_low"] < point["mcc"] < clustered["mcc_ci_high"]
    assert bootstrap_ci(df, n_draws=1000) == clustered  # fester Seed


def test_results_table_columns():
    table = results_table({"a": synthetic(seed=2), "b": synthetic(seed=3, hit_rate=0.7)}, n_draws=200)
    assert list(table.columns) == RESULT_COLUMNS and list(table.index) == ["a", "b"]
    assert (table["acc_ci_low"] <= table["accuracy"]).all()
    assert (table["accuracy"] <= table["acc_ci_high"]).all()


# --- Vergleich gegen die Referenz -------------------------------------------------------


def test_identical_predictions_give_zero_delta_and_p_one():
    df = synthetic(seed=4, hit_rate=0.6)
    out = delta_mcc_test(df, df.sample(frac=1, random_state=0), n_draws=500)  # Reihenfolge egal
    assert out["delta_mcc"] == 0.0 and out["p_raw"] == 1.0
    assert out["delta_ci_low"] == out["delta_ci_high"] == 0.0


def test_clearly_better_method_has_small_p():
    ref = synthetic(seed=5, hit_rate=0.5)
    good = ref.copy()
    hit = np.random.default_rng(6).random(len(ref)) < 0.75
    good["y_pred"] = np.where(hit, ref["y_true"], 1 - ref["y_true"])
    out = delta_mcc_test(good, ref, n_draws=2000)
    assert out["delta_mcc"] > 0.3 and out["delta_ci_low"] > 0
    assert out["p_raw"] < 0.01
    # Gegenrichtung: gleiches |Δ|, gleicher p-Wert
    back = delta_mcc_test(ref, good, n_draws=2000)
    assert back["delta_mcc"] == pytest.approx(-out["delta_mcc"]) and back["p_raw"] < 0.01


def test_different_row_sets_raise():
    a = synthetic(seed=7)
    with pytest.raises(ValueError):
        delta_mcc_test(a, a.iloc[1:], n_draws=10)
    other = a.copy()
    other.loc[0, "ticker"] = "XYZ"  # gleiche Länge, andere Zeile
    with pytest.raises(ValueError):
        delta_mcc_test(a, other, n_draws=10)


def test_holm_hand_example():
    # sortiert: 0.005*4 = 0.02, 0.01*3 = 0.03, 0.03*2 = 0.06, 0.04*1 = 0.04 -> monoton 0.06
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm([0.5, 0.6]) == pytest.approx([1.0, 1.0])


def test_comparison_table_family_and_columns():
    ref = synthetic(seed=8)
    p = {"ref": ref, "a": ref.assign(y_pred=ref["y_true"]), "b": synthetic(seed=9).assign(
        y_true=ref["y_true"])}
    table = comparison_table(p, family=["a", "b"], reference="ref", n_draws=300)
    assert list(table.columns) == COMPARISON_COLUMNS and list(table["method"]) == ["a", "b"]
    assert (table["p_holm"] >= table["p_raw"]).all()
    assert table["p_holm"].tolist() == pytest.approx(holm(table["p_raw"]).tolist())
    with pytest.raises(ValueError):
        comparison_table(p, family=["a", "fehlt"], reference="ref", n_draws=10)


# --- Test nur einmal: Schutz und Manifest -----------------------------------------------


def one_row(split, y_pred):
    return pd.DataFrame([{"ticker": "NVDA", "T": D1, "split": split, "y_true": 1,
                          "y_pred": y_pred, "score": 0.6}])


def test_save_predictions_refuses_to_overwrite_test_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "PREDICTIONS", tmp_path)
    monkeypatch.setattr(sys, "argv", ["prog", "--test"])
    common.save_predictions(one_row("test", 1), "m")
    with pytest.raises(FileExistsError):
        common.save_predictions(one_row("test", 0), "m")
    common.save_predictions(one_row("val", 0), "m")  # Validierung bleibt frei überschreibbar
    common.save_predictions(one_row("test", 0), "m", force=True)
    monkeypatch.setattr(sys, "argv", ["prog", "--test", "--force"])
    common.save_predictions(one_row("test", 1), "m")  # --force in der Kommandozeile
    out = pd.read_parquet(tmp_path / "m.parquet").set_index("split")["y_pred"]
    assert out.to_dict() == {"test": 1, "val": 0}


def test_write_test_manifest(tmp_path):
    pd.concat([one_row("val", 1), one_row("test", 1), one_row("test", 0).assign(ticker="AMD")]
              ).to_parquet(tmp_path / "m.parquet", index=False)
    one_row("val", 0).to_parquet(tmp_path / "nur_val.parquet", index=False)
    out = common.write_test_manifest(tmp_path / "tables" / "manifest.csv", tmp_path)
    assert list(out.columns) == ["method", "file", "sha256", "n_rows"]
    assert out["method"].tolist() == ["m"] and out.loc[0, "n_rows"] == 2
    from src.models.common import test_rows_sha256
    assert out.loc[0, "sha256"] == test_rows_sha256(pd.read_parquet(tmp_path / "m.parquet"))
    assert pd.read_csv(tmp_path / "tables" / "manifest.csv").equals(out)


# --- Echo-Test --------------------------------------------------------------------------


def bars_table():
    """SPY-Kalender Mi 02.07., Do 03.07., Mo 07.07., Di 08.07.2025 (Fr 04.07. Feiertag,
    dann Wochenende). Aktie B hat am 03.07. keinen Bar (z. B. Handelsaussetzung)."""
    rows = [("SPY", d, 500.0, 500.0) for d in (2, 3, 7, 8)]
    rows += [("A", 2, 99.0, 100.0), ("A", 3, 101.0, 110.0), ("A", 7, 121.0, 133.1),
             ("A", 8, 133.1, 119.79), ("B", 2, 50.0, 50.0), ("B", 7, 55.0, 60.0)]
    return pd.DataFrame([(s, date(2025, 7, d), o, c) for s, d, o, c in rows],
                        columns=["symbol", "date", "open", "close"])


def test_echo_returns_follow_trading_calendar():
    keys = pd.DataFrame({"ticker": ["A", "A", "A", "B"],
                         "T": [date(2025, 7, d) for d in (3, 7, 8, 7)]})
    r = echo_returns(keys, bars_table())
    # T = 03.07.: kein T-2 im Kalender
    assert np.isnan(r.loc[0, "r_past"])
    assert r.loc[0, "r_gap"] == pytest.approx(101 / 100 - 1)
    assert r.loc[0, "r_intraday"] == pytest.approx(110 / 101 - 1)
    # T = Mo 07.07.: T-1 = Do 03.07. (über Feiertag und Wochenende), T-2 = Mi 02.07.
    assert r.loc[1, ["r_past", "r_gap", "r_intraday"]].tolist() == pytest.approx([0.10, 0.10, 0.10])
    # T = Di 08.07.: T-1 = 07.07., T-2 = 03.07.
    assert r.loc[2, ["r_past", "r_gap", "r_intraday"]].tolist() == pytest.approx([133.1 / 110 - 1, 0.0, -0.10])
    # B ohne Bar am 03.07.: kein Rückgriff auf den 02.07., sondern NaN
    assert np.isnan(r.loc[3, "r_past"]) and np.isnan(r.loc[3, "r_gap"])
    assert r.loc[3, "r_intraday"] == pytest.approx(60 / 55 - 1)


def test_weighted_spearman_equals_spearman_on_repeated_rows():
    rng = np.random.default_rng(10)
    x, y = rng.integers(0, 5, 40).astype(float), rng.normal(size=40)  # x mit Bindungen
    w = rng.integers(0, 4, size=(3, 40))
    got = weighted_spearman(x, y, w)
    for r in range(3):
        assert got[r] == pytest.approx(spearmanr(np.repeat(x, w[r]), np.repeat(y, w[r]))[0])


def test_echo_table_detects_positive_echo_and_persistence():
    rng = np.random.default_rng(11)
    days = pd.bdate_range("2025-01-02", periods=40).date
    tickers = [f"S{i}" for i in range(6)]
    bars = pd.DataFrame([(s, d, *rng.uniform(90, 110, 2)) for s in [*tickers, "SPY"] for d in days],
                        columns=["symbol", "date", "open", "close"])
    keys = pd.DataFrame([(t, d) for d in days[2:] for t in tickers], columns=["ticker", "T"])
    gap = echo_returns(keys, bars)["r_gap"]
    offset = keys["ticker"].str[1:].astype(int)
    scores_df = keys.assign(echo=gap + rng.normal(0, 0.01, len(keys)),
                            sticky=offset + rng.normal(0, 0.3, len(keys)))
    out = echo_table(scores_df, bars, score_cols=["echo", "sticky"], n_draws=300).set_index(
        ["score_name", "return"])
    assert list(out.reset_index().columns) == ["score_name", "return", "rho", "ci_low", "ci_high", "n"]
    assert out.loc[("echo", "r_gap"), "rho"] > 0.8 and out.loc[("echo", "r_gap"), "ci_low"] > 0
    assert out.loc[("sticky", "score_prev"), "ci_low"] > 0.5
    assert out.loc[("echo", "r_past"), "n"] == 6 * 38
    assert out.loc[("echo", "score_prev"), "n"] == 6 * 37
    row = out.loc[("echo", "r_intraday")]
    assert row["ci_low"] <= row["rho"] <= row["ci_high"]


def test_echo_label_return_is_gap_times_intraday():
    import numpy as np
    import pandas as pd
    from src.evaluation.echo import echo_returns
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    bars = pd.DataFrame({"symbol": ["SPY"] * 4 + ["X"] * 4, "date": list(dates) * 2,
                         "open": [1, 1, 1, 1, 10, 11, 12, 13], "close": [1, 1, 1, 1, 10.5, 11.5, 12.2, 13.9]})
    r = echo_returns(pd.DataFrame({"ticker": ["X"], "T": ["2024-01-05"]}), bars).iloc[0]
    assert np.isclose(r["r_label"], 13.9 / 12.2 - 1)
    assert np.isclose(1 + r["r_label"], (1 + r["r_gap"]) * (1 + r["r_intraday"]))


def test_without_revised_drops_only_listed_days():
    import pandas as pd
    from src.evaluation.sensitivity import without_revised
    df = pd.DataFrame({"ticker": ["A", "A", "B"], "T": ["2025-01-02", "2025-01-03", "2025-01-02"],
                       "split": "test", "y_true": [1, 0, 1], "y_pred": [1, 1, 0], "score": [.6, .6, .4]})
    revised = pd.DataFrame({"ticker": ["A"], "T": ["2025-01-03"], "split": ["test"]})
    out = without_revised({"m": df}, revised)["m"]
    assert list(zip(out["ticker"], out["T"])) == [("A", "2025-01-02"), ("B", "2025-01-02")]
