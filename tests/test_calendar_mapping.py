"""Tests der Zuordnung Meldung -> Handelstag (Zeitzonen, Wochenende, Feiertag, Sommerzeit)."""

from datetime import date

import pandas as pd
import pytest

from src.data.calendar_mapping import assign_trading_day

# Echte NYSE-Handelstage um zwei kritische Stellen herum:
# Sommerzeitbeginn So 09.03.2025 und Independence Day Fr 04.07.2025
# (Do 03.07.2025 ist ein verkürzter Tag mit Schluss um 13:00 ET).
DAYS = [date(2025, 3, d) for d in (6, 7, 10, 11)] + [date(2025, 7, d) for d in (2, 3, 7, 8)]


def T(utc: str) -> date:
    return assign_trading_day(pd.Series([utc]), DAYS).iloc[0]


@pytest.mark.parametrize("utc, expected, case", [
    # Winterzeit (EST = UTC-5)
    ("2025-03-07T13:20:00Z", date(2025, 3, 7), "08:20 ET vorbörslich -> selber Tag"),
    ("2025-03-07T14:20:00Z", date(2025, 3, 7), "09:20 ET vorbörslich -> selber Tag"),
    ("2025-03-07T14:40:00Z", date(2025, 3, 10), "09:40 ET Fr intraday -> Mo"),
    ("2025-03-07T22:00:00Z", date(2025, 3, 10), "17:00 ET Fr nach Schluss -> Mo"),
    # Wochenende mit Zeitumstellung dazwischen
    ("2025-03-08T17:00:00Z", date(2025, 3, 10), "Sa -> Mo"),
    # Sommerzeit (EDT = UTC-4): dieselbe UTC-Uhrzeit ist jetzt eine Stunde später in ET
    ("2025-03-10T13:20:00Z", date(2025, 3, 10), "09:20 ET vorbörslich -> selber Tag"),
    ("2025-03-10T13:40:00Z", date(2025, 3, 11), "09:40 ET intraday -> nächster Tag"),
    ("2025-03-10T14:20:00Z", date(2025, 3, 11), "10:20 ET intraday -> nächster Tag"),
    # Grenzfall: genau zur Eröffnung zählt als Handelszeit
    ("2025-03-10T13:30:00Z", date(2025, 3, 11), "09:30:00 ET -> nächster Tag"),
    ("2025-03-10T13:29:59Z", date(2025, 3, 10), "09:29:59 ET -> selber Tag"),
    # Feiertag und verkürzter Tag
    ("2025-07-03T18:00:00Z", date(2025, 7, 7), "Do 14:00 ET nach verkürztem Schluss -> Mo"),
    ("2025-07-04T15:00:00Z", date(2025, 7, 7), "Feiertag Fr -> Mo"),
    ("2025-07-07T12:00:00Z", date(2025, 7, 7), "Mo 08:00 ET -> Mo"),
])
def test_assign_trading_day(utc, expected, case):
    assert T(utc) == expected, case


def test_after_last_known_day_is_missing():
    assert pd.isna(T("2025-07-08T15:00:00Z"))


def test_keeps_index():
    s = pd.Series(["2025-03-07T13:20:00Z", "2025-03-07T22:00:00Z"], index=[10, 20])
    assert list(assign_trading_day(s, DAYS).index) == [10, 20]
