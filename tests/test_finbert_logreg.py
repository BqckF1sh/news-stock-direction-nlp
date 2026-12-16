from datetime import date

import numpy as np
import pandas as pd
import pytest

import src.models.finbert_logreg as fl
from src.features.finbert_embed import (day_embeddings, emb_columns, load_cache, pick_device,
                                        save_cache, text_key)
from src.models.finbert_logreg import features, grid_search, predict

D1, D2 = date(2024, 7, 1), date(2024, 7, 2)


def articles():
    # Text "b" ist für NVDA und AMD getaggt (Mehrfach-Ticker), "c" kommt an zwei Tagen vor
    return pd.DataFrame({"ticker": ["NVDA", "NVDA", "AMD", "NVDA", "NVDA"],
                         "T": [D1, D1, D1, D2, D2], "text": ["a", "b", "b", "c", "c"],
                         "split": "val"})


def vec(x):
    return np.full(768, x, dtype=np.float32)


def test_text_key_depends_on_model_and_text_not_on_id():
    assert text_key("a") == text_key("a")
    assert text_key("a") != text_key("a ")
    assert text_key("a", model="other/model") != text_key("a")
    assert len(text_key("a")) == 40  # SHA-1 hex


def test_day_embeddings_average_per_stock_and_day():
    cache = {text_key("a"): vec(1.0), text_key("b"): vec(3.0), text_key("c"): vec(5.0)}
    days = day_embeddings(articles(), cache)
    assert list(zip(days["ticker"], days["T"])) == [("AMD", D1), ("NVDA", D1), ("NVDA", D2)]
    assert list(days["n_articles"]) == [1, 2, 2]
    cols = emb_columns()
    assert np.allclose(days.loc[1, cols].to_numpy(float), 2.0)  # Mittel aus 1 und 3
    assert np.allclose(days.loc[0, cols].to_numpy(float), 3.0)


def test_day_embeddings_require_every_text_in_cache():
    with pytest.raises(KeyError):
        day_embeddings(articles(), {text_key("a"): vec(1.0)})


def test_cache_roundtrip(tmp_path):
    path = tmp_path / "c.npz"
    save_cache({text_key("x"): vec(1.0), text_key("y"): vec(2.0)}, path)
    loaded = load_cache(path)
    assert sorted(loaded) == sorted([text_key("x"), text_key("y")])
    assert np.allclose(loaded[text_key("x")], 1.0)


def test_pick_device_override():
    pytest.importorskip("torch")
    assert pick_device("cpu") == "cpu"


def stock_days(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 768))
    y = (X[:, 0] + 0.5 * rng.normal(size=n) > 0).astype(int)
    days = pd.DataFrame({"ticker": "NVDA", "T": pd.date_range("2021-01-01", periods=n).date,
                         "split": ["train"] * 300 + ["val"] * (n - 300), "y": y})
    emb = pd.concat([days[["ticker", "T"]], pd.DataFrame(X, columns=emb_columns())], axis=1)
    return days, emb


def test_features_join_and_missing_vectors(tmp_path, monkeypatch):
    days, emb = stock_days()
    path = tmp_path / "days.parquet"
    emb.to_parquet(path)
    monkeypatch.setattr(fl, "FINBERT_DAYS", path)
    rows = features(days)
    assert len(rows) == len(days) and np.allclose(rows[emb_columns()].to_numpy(), emb[emb_columns()])
    emb.iloc[1:].to_parquet(path)
    with pytest.raises(ValueError):
        features(days)


def test_grid_search_picks_best_mcc_and_predicts_in_common_format():
    days, emb = stock_days()
    rows = pd.concat([days, emb[emb_columns()]], axis=1)
    fit, val = rows[rows["split"] == "train"], rows[rows["split"] == "val"]
    best, model, table = grid_search(fit, val, grid=[1e-3, 1.0], extend=None)
    assert table.loc[table["selected"], "mcc"].item() == table["mcc"].max() > 0.2
    assert best["C"] == table.loc[table["selected"], "C"].item()
    out = predict(model, val)
    assert {"y_true", "y_pred", "score"} <= set(out.columns)
    assert ((out["score"] >= 0.5) == (out["y_pred"] == 1)).all()


def test_grid_search_extends_grid_at_edge():
    days, emb = stock_days()
    rows = pd.concat([days, emb[emb_columns()]], axis=1)
    fit, val = rows[rows["split"] == "train"], rows[rows["split"] == "val"]
    # Ein-Punkt-Gitter: Optimum liegt zwangsläufig am Rand -> ein Schritt mehr
    _, _, table = grid_search(fit, val, grid=[1e-3], extend={1e-3: 1e-2})
    assert list(table["C"]) == [1e-3, 1e-2]
    assert list(table["extended"]) == [False, True]
    assert table["selected"].sum() == 1


def test_grid_edges_and_extension():
    assert fl.GRID_C == sorted(fl.GRID_C)
    assert set(fl.EXTEND) == {fl.GRID_C[0], fl.GRID_C[-1]}
    assert fl.EXTEND[fl.GRID_C[0]] < fl.GRID_C[0] and fl.EXTEND[fl.GRID_C[-1]] > fl.GRID_C[-1]
    assert fl.BEST is not None and fl.BEST["C"] in fl.GRID_C + list(fl.EXTEND.values())
