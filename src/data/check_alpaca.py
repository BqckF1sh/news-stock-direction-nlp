"""Zugangstest für die Alpaca News API und Market Data API.

Aufruf (nach Eintragen der Keys in .env):
    python -m src.data.check_alpaca

Prüft: Liefert das kostenlose Konto historische News (2019 und 2025)?
Wie oft ist `summary` gefüllt? Wie sieht `content` aus? Kommen
split-bereinigte Tagesbars?
"""

import requests

from src.data.alpaca_client import BASE, headers


def check_news(h: dict[str, str], start: str, end: str) -> None:
    r = requests.get(
        f"{BASE}/v1beta1/news",
        params={"symbols": "NVDA", "start": start, "end": end, "limit": 50,
                "include_content": "true", "sort": "asc"},
        headers=h, timeout=30,
    )
    print(f"\nNews {start} bis {end}: HTTP {r.status_code}")
    if r.status_code != 200:
        print(r.text[:300])
        return
    news = r.json().get("news", [])
    n_summary = sum(bool((n.get("summary") or "").strip()) for n in news)
    n_content = sum(bool((n.get("content") or "").strip()) for n in news)
    print(f"  Meldungen: {len(news)}, mit summary: {n_summary}, mit content: {n_content}")
    for n in news[:3]:
        print(f"  - {n['created_at']} | {n['headline'][:90]}")
        print(f"    symbols={n.get('symbols')} | summary={(n.get('summary') or '')[:120]!r}")
    if news and news[0].get("content"):
        print(f"  content (Anfang): {news[0]['content'][:300]!r}")


def check_bars(h: dict[str, str]) -> None:
    # NVDA-Split 10:1 am 10.06.2024: mit adjustment=all müssen die Closes
    # vor und nach dem Split in derselben Größenordnung liegen.
    for feed in ("sip", "iex"):
        r = requests.get(
            f"{BASE}/v2/stocks/bars",
            params={"symbols": "NVDA", "timeframe": "1Day", "start": "2024-06-05",
                    "end": "2024-06-14", "adjustment": "all", "feed": feed},
            headers=h, timeout=30,
        )
        print(f"\nBars feed={feed}: HTTP {r.status_code}")
        if r.status_code == 200:
            for b in r.json().get("bars", {}).get("NVDA", []):
                print(f"  {b['t'][:10]} close={b['c']}")
            return
        print(r.text[:300])


if __name__ == "__main__":
    h = headers()
    check_news(h, "2019-01-02", "2019-01-04")
    check_news(h, "2025-03-03", "2025-03-04")
    check_bars(h)
