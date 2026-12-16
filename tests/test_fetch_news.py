from src.data.fetch_news import query_symbols


def test_query_symbols_alt_and_former():
    assert query_symbols("GOOGL", "2023-01-01T00:00:00Z") == ["GOOGL", "GOOG"]
    assert query_symbols("META", "2022-01-01T00:00:00Z") == ["META", "FB"]
    assert query_symbols("META", "2023-01-01T00:00:00Z") == ["META"]
    assert query_symbols("NVDA", "2021-01-01T00:00:00Z") == ["NVDA"]
