from datetime import date

import pandas as pd

from src.data.aggregate import add_labels, assign_split, duplicate_mask

DAYS = [date(2025, 1, 23), date(2025, 1, 24), date(2025, 1, 27)]


def test_add_labels_compares_with_previous_trading_day():
    bars = pd.DataFrame({
        "symbol": ["NVDA"] * 3 + ["SPY"] * 3,
        "date": DAYS * 2,
        "close": [147.0, 142.6, 118.4, 609.8, 607.8, 599.4],
    })
    obs = pd.DataFrame({"ticker": ["NVDA", "NVDA"], "T": [DAYS[1], DAYS[2]]})
    out = add_labels(obs, bars, DAYS)
    # Mo 27.01. wird mit Fr 24.01. verglichen (Wochenende übersprungen)
    assert list(out["T_prev"]) == [DAYS[0], DAYS[1]]
    assert round(out["ret"].iloc[1], 4) == round(118.4 / 142.6 - 1, 4)
    assert list(out["y"]) == [0, 0]
    # Überrendite: NVDA fällt stärker als SPY
    assert list(out["y_excess"]) == [0, 0]


def test_unchanged_close_counts_as_not_rising():
    bars = pd.DataFrame({"symbol": ["NVDA", "NVDA", "SPY", "SPY"], "date": DAYS[:2] * 2,
                         "close": [100.0, 100.0, 500.0, 501.0]})
    out = add_labels(pd.DataFrame({"ticker": ["NVDA"], "T": [DAYS[1]]}), bars, DAYS[:2])
    assert out["y"].iloc[0] == 0


def test_duplicate_mask_only_within_same_ticker_and_day():
    df = pd.DataFrame({
        "ticker": ["NVDA", "NVDA", "NVDA", "AMD"],
        "T": [DAYS[0], DAYS[0], DAYS[1], DAYS[0]],
        "headline": ["Nvidia Shares Rise After Earnings Beat",
                     "Nvidia Shares Rise After Earnings Beat!",   # Duplikat
                     "Nvidia Shares Rise After Earnings Beat",    # anderer Tag: kein Duplikat
                     "Nvidia Shares Rise After Earnings Beat"],   # andere Aktie: kein Duplikat
    })
    assert list(duplicate_mask(df)) == [False, True, False, False]


def test_assign_split_boundaries():
    T = pd.Series([date(2024, 6, 28), date(2024, 7, 1), date(2024, 12, 31), date(2025, 1, 2)])
    assert list(assign_split(T)) == ["train", "val", "val", "test"]
