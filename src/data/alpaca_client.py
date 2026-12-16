"""Schlanker Client für die Alpaca Data API: Auth aus .env, Rate-Limit, Retry, Pagination."""

import os
import sys
import time
from collections.abc import Iterator

import requests
from dotenv import load_dotenv

from src.config import ROOT

BASE = "https://data.alpaca.markets"
MIN_INTERVAL = 60 / 180  # Sekunden zwischen Calls, bleibt unter 200 Calls/min
RETRY_STATUS = {429, 500, 502, 503, 504}


def headers() -> dict[str, str]:
    load_dotenv(ROOT / ".env")
    key, secret = os.getenv("APCA_API_KEY_ID"), os.getenv("APCA_API_SECRET_KEY")
    if not key or not secret:
        sys.exit("Keine Keys gefunden: .env.example nach .env kopieren und ausfüllen.")
    return {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}


class AlpacaClient:
    def __init__(self) -> None:
        self.session = requests.Session()
        self.session.headers.update(headers())
        self._last_call = 0.0

    def get(self, path: str, params: dict, retries: int = 6) -> dict:
        error: object = None
        for attempt in range(retries):
            wait = self._last_call + MIN_INTERVAL - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()
            try:
                r = self.session.get(f"{BASE}{path}", params=params, timeout=60)
            except requests.RequestException as e:
                error = e
            else:
                if r.status_code == 200:
                    return r.json()
                if r.status_code not in RETRY_STATUS:
                    raise RuntimeError(f"{path}: HTTP {r.status_code} {r.text[:300]}")
                error = f"HTTP {r.status_code}"
            time.sleep(2**attempt)
        raise RuntimeError(f"{path}: nach {retries} Versuchen fehlgeschlagen ({error})")

    def paginate(self, path: str, params: dict) -> Iterator[dict]:
        """Liefert jede Seite einer paginierten Antwort."""
        token = None
        while True:
            page = self.get(path, {**params, "page_token": token} if token else params)
            yield page
            token = page.get("next_page_token")
            if not token:
                return
