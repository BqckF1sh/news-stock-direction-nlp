"""Tests der klassischen Methoden: Baselines, Lexika, TF-IDF + LogReg, Speicherformat.

Nur kleine synthetische Daten (Ausnahme: Rauchtest mit dem echten LM-Lexikon, falls vorhanden).
"""

from datetime import date

import pandas as pd
import pytest

from src.models import common
from src.models.baselines import majority, ticker_prior
from src.models.lexicon import LM_PATH, day_scores, load_lm, lm_lists, lm_score, rule
from src.models.tfidf_logreg import grid_search

D1, D2 = date(2024, 7, 1), date(2024, 7, 2)


def days(tickers, ys, split):
    return pd.DataFrame({"ticker": tickers, "T": D1, "y": ys, "split": split})


# --- Baselines ----------------------------------------------------------------------------


def test_fit_eval_uses_train_for_val_and_train_plus_val_for_test():
    d = pd.concat([days(["A"], [1], "train"), days(["A"], [0], "val"), days(["A"], [1], "test")])
    fit, ev = common.fit_eval(d, "val")
    assert list(fit["split"]) == ["train"] and list(ev["split"]) == ["val"]
    fit, ev = common.fit_eval(d, "test")
    assert list(fit["split"]) == ["train", "val"] and list(ev["split"]) == ["test"]


def test_baselines_on_toy_frame():
    # Gesamt 3 von 5 steigt -> Majority 1; Aktie A meist steigt, Aktie B meist fällt
    fit = days(["A", "A", "A", "B", "B"], [1, 1, 1, 0, 0], "train")
    ev = days(["A", "B", "B"], [0, 0, 1], "val")
    out = majority(fit, ev)
    assert list(out["y_pred"]) == [1, 1, 1]
    assert list(out["y_true"]) == [0, 0, 1]
    assert out["score"].eq(0.6).all()
    out = ticker_prior(fit, ev)
    assert list(out["y_pred"]) == [1, 0, 0]
    assert list(out["score"]) == [1.0, 0.0, 0.0]


def test_ticker_prior_tie_means_up():
    fit = days(["A", "A"], [1, 0], "train")
    assert list(ticker_prior(fit, days(["A"], [0], "val"))["y_pred"]) == [1]


# --- Lexika -------------------------------------------------------------------------------

# Spaltenwert = Jahr der Aufnahme; negatives Jahr = wieder entfernt
TOY_LM = pd.DataFrame({"Word": ["GAIN", "GAINS", "LOSS", "GREAT", "LATE"],
                       "Positive": [2009, 2009, 0, -2020, 0],
                       "Negative": [0, 0, 2009, 0, -2020]})


def test_lm_lists_exclude_removed_words():
    pos, neg = lm_lists(TOY_LM)
    assert pos == {"GAIN", "GAINS"}
    assert neg == {"LOSS"}


def test_lm_score_with_toy_dictionary():
    pos, neg = lm_lists(TOY_LM)
    assert lm_score("Strong gains, gain after gain", pos, neg) == 1.0
    assert lm_score("Loss widens", pos, neg) == -1.0
    assert lm_score("gain gain loss", pos, neg) == pytest.approx(1 / 3)  # (2 - 1) / 3
    assert lm_score("Great quarter, but late", pos, neg) == 0.0  # beide Wörter entfernt
    assert lm_score("", pos, neg) == 0.0


@pytest.mark.skipif(not LM_PATH.exists(), reason="LM-Lexikon nicht heruntergeladen")
def test_lm_score_with_real_dictionary():
    pos, neg = load_lm()
    assert lm_score("Strong gains and record profit", pos, neg) > 0
    assert lm_score("Losses widen amid lawsuit", pos, neg) < 0
    assert lm_score("Nvidia to report on Wednesday", pos, neg) == 0.0
    assert "GREAT" not in pos  # 2020 aus der positiven Liste entfernt


def test_day_scores_average_articles_per_stock_and_day():
    art = pd.DataFrame({"ticker": ["A", "A", "A", "B"], "T": [D1, D1, D2, D1],
                        "text": ["gain", "loss loss gain", "nothing", "loss"]})
    pos, neg = lm_lists(TOY_LM)
    out = day_scores(art, {"lm": lambda t: lm_score(t, pos, neg)}).set_index(["ticker", "T"])
    assert out.loc[("A", D1), "lm"] == pytest.approx((1.0 - 1 / 3) / 2)
    assert out.loc[("A", D2), "lm"] == 0.0
    assert out.loc[("B", D1), "lm"] == -1.0


def test_rule_zero_score_falls_back_to_majority():
    s = pd.Series([0.3, -0.1, 0.0])
    assert list(rule(s, majority=1)) == [1, 0, 1]
    assert list(rule(s, majority=0)) == [1, 0, 0]


# --- TF-IDF + LogReg ----------------------------------------------------------------------


def text_days(texts, ys, split):
    return pd.DataFrame({"ticker": "A", "T": D1, "text": texts, "y": ys, "split": split})


def test_tfidf_vocabulary_only_from_fit_rows():
    fit = text_days(["upgrade beats", "upgrade record", "downgrade misses", "downgrade lawsuit"],
                    [1, 1, 0, 0], "train")
    val = text_days(["upgrade zeppelin", "downgrade zeppelin"], [1, 0], "val")
    _, model, _ = grid_search(fit, val, grid={"ngram_range": [(1, 1)], "C": [1.0]})
    vocab = model.named_steps["tfidfvectorizer"].vocabulary_
    assert "zeppelin" not in vocab  # nur in Validierungszeilen
    assert set(vocab) == {"upgrade", "downgrade"}  # min_df=2: Einzelwörter fallen weg


def test_tfidf_grid_tie_picks_simpler_config():
    fit = text_days(["upgrade"] * 10 + ["downgrade"] * 10, [1] * 10 + [0] * 10, "train")
    val = text_days(["upgrade", "downgrade"] * 3, [1, 0] * 3, "val")
    params, _, table = grid_search(fit, val, grid={"ngram_range": [(1, 1), (1, 2)],
                                                   "C": [0.1, 1.0]})
    assert table["mcc"].eq(1.0).all()  # alle Konfigurationen gleich gut
    assert params == {"ngram_range": (1, 1), "C": 0.1}
    assert table["selected"].sum() == 1


# --- Speicherformat -----------------------------------------------------------------------


def test_save_predictions_replaces_only_same_split(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "PREDICTIONS", tmp_path)
    row = {"ticker": "NVDA", "T": pd.Timestamp("2024-07-01").date(), "y_true": 1, "score": 0.6}
    common.save_predictions(pd.DataFrame([{**row, "split": "val", "y_pred": 0}]), "m")
    common.save_predictions(pd.DataFrame([{**row, "split": "test", "y_pred": 1}]), "m")
    common.save_predictions(pd.DataFrame([{**row, "split": "val", "y_pred": 1}]), "m")
    out = pd.read_parquet(tmp_path / "m.parquet")
    assert sorted(out["split"]) == ["test", "val"]
    assert out.set_index("split").loc["val", "y_pred"] == 1


def test_test_rows_hash_ignores_val_rows():
    import pandas as pd
    from src.models.common import test_rows_sha256
    base = pd.DataFrame({"ticker": ["A", "A"], "T": ["2025-01-02", "2024-07-01"], "split": ["test", "val"],
                         "y_true": [1, 0], "y_pred": [1, 1], "score": [0.6, 0.7]})
    other_val = base.assign(y_pred=[1, 0], score=[0.6, 0.1])
    other_test = base.assign(y_pred=[0, 1])
    assert test_rows_sha256(base) == test_rows_sha256(other_val)
    assert test_rows_sha256(base) != test_rows_sha256(other_test)
