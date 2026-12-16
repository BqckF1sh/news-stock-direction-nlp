"""Entity Matching: Kommt das getaggte Unternehmen in Headline oder Lead tatsächlich vor?

Benzinga taggt drei von vier Meldungen mit mehreren Tickern, oft nur weil eine Firma am
Rand vorkommt. Eine Meldung zählt für eine Aktie nur, wenn einer ihrer Aliase (config.py)
im sichtbaren Text steht. Aliase in Großbuchstaben (Ticker) und EXACT_ALIASES (config.py)
müssen exakt passen, alle anderen ohne Beachtung der Groß-/Kleinschreibung; jeweils mit Wortgrenzen.
"""

import re
from functools import cache

from src.config import EXACT_ALIASES, TICKERS


@cache
def pattern(ticker: str) -> re.Pattern:
    parts = []
    for alias in TICKERS[ticker]:
        p = rf"\b{re.escape(alias)}\b"
        exact = alias.isupper() or alias in EXACT_ALIASES
        parts.append(p if exact else f"(?i:{p})")
    return re.compile("|".join(parts))


def mentions(ticker: str, text: str) -> bool:
    return bool(pattern(ticker).search(text or ""))
