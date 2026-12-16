"""Lädt split- und dividendenbereinigte Tagesbars für alle Aktien und den Benchmark.

Aufruf: python -m src.data.fetch_prices [--force]
Ausgabe: data/raw/prices/daily_bars.parquet (eine Zeile pro Symbol und Handelstag)
"""

import argparse

import pandas as pd

from src.config import BENCHMARK, DATA_RAW, END, MARKET_TZ, START, TICKERS
from src.data.alpaca_client import AlpacaClient

OUT = DATA_RAW / "prices" / "daily_bars.parquet"
# Puffer vor START, damit für den ersten Handelstag ein Vortages-Close existiert
LOOKBACK_DAYS = 14


def fetch() -> pd.DataFrame:
    start = (pd.Timestamp(START) - pd.Timedelta(days=LOOKBACK_DAYS)).strftime("%Y-%m-%d")
    end = (pd.Timestamp(END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    params = {"symbols": ",".join([*TICKERS, BENCHMARK]), "timeframe": "1Day",
              "start": start, "end": end, "adjustment": "all", "feed": "sip",
              "limit": 10000}
    rows = []
    for page in AlpacaClient().paginate("/v2/stocks/bars", params):
        for symbol, bars in (page.get("bars") or {}).items():
            rows += [{"symbol": symbol, **b} for b in bars]
    df = pd.DataFrame(rows).rename(columns={"o": "open", "h": "high", "l": "low", "c": "close",
                                            "v": "volume", "n": "trades", "vw": "vwap"})
    # Bar-Zeitstempel ist Mitternacht ET in UTC ausgedrückt -> Handelstag in ET
    df["date"] = pd.to_datetime(df.pop("t")).dt.tz_convert(MARKET_TZ).dt.date
    return df.sort_values(["symbol", "date"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="vorhandene Datei überschreiben")
    if OUT.exists() and not ap.parse_args().force:
        print(f"{OUT} existiert bereits, --force zum Neuladen.")
        return
    df = fetch()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    summary = df.groupby("symbol")["date"].agg(["count", "min", "max"])
    print(f"{len(df)} Bars gespeichert in {OUT}\n{summary}")


if __name__ == "__main__":
    main()
