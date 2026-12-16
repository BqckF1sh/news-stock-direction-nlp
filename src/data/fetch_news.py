"""Lädt Benzinga-Meldungen über die Alpaca News API, je Aktie und Jahr eine Datei.

Aufruf: python -m src.data.fetch_news [--tickers NVDA AMD]
Ausgabe: data/raw/news/{TICKER}_{JAHR}.jsonl.gz (Rohantwort, eine Meldung pro Zeile)

Fertige Dateien werden übersprungen. Eine Datei entsteht erst nach vollständigem
Abruf (Schreiben in .tmp, dann Umbenennen), Abbruch und Neustart sind daher gefahrlos.
Meldungen mit mehreren Tickern stehen in mehreren Dateien; dedupliziert wird später
über die Meldungs-ID.
"""

import argparse
import gzip
import json

import pandas as pd

from src.config import ALT_SYMBOLS, DATA_RAW, END, FORMER_SYMBOLS, START, TICKERS
from src.data.alpaca_client import AlpacaClient

OUT = DATA_RAW / "news"


def year_windows() -> list[tuple[int, str, str]]:
    """(Jahr, Start, Ende exklusiv) in UTC, abgeschnitten auf START/END."""
    last = (pd.Timestamp(END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return [(y, max(START, f"{y}-01-01") + "T00:00:00Z", min(last, f"{y + 1}-01-01") + "T00:00:00Z")
            for y in range(int(START[:4]), int(END[:4]) + 1)]


def query_symbols(ticker: str, start: str) -> list[str]:
    """Abfragesymbole: Ticker, frühere Ticker (falls start vor dem Wechsel) und Alternativsymbole."""
    former = [s for s, until in FORMER_SYMBOLS.get(ticker, {}).items() if start[:10] <= until]
    return [ticker, *former, *ALT_SYMBOLS.get(ticker, [])]


def fetch_ticker_year(client: AlpacaClient, ticker: str, year: int, start: str, end: str) -> int:
    path = OUT / f"{ticker}_{year}.jsonl.gz"
    if path.exists():
        return -1
    tmp = path.with_suffix(".tmp")
    params = {"symbols": ",".join(query_symbols(ticker, start)), "start": start, "end": end, "limit": 50,
              "include_content": "true", "sort": "asc"}
    n = 0
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for page in client.paginate("/v1beta1/news", params):
            for item in page.get("news", []):
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                n += 1
    tmp.replace(path)
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="+", default=list(TICKERS))
    tickers = ap.parse_args().tickers
    OUT.mkdir(parents=True, exist_ok=True)
    client = AlpacaClient()
    for ticker in tickers:
        for year, start, end in year_windows():
            n = fetch_ticker_year(client, ticker, year, start, end)
            print(f"{ticker} {year}: " + ("vorhanden, übersprungen" if n < 0 else f"{n} Meldungen"),
                  flush=True)


if __name__ == "__main__":
    main()
