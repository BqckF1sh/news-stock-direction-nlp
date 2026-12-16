"""Textaufbereitung: Lead einer Meldung aus summary oder dem ersten Absatz von content."""

import html
import re

from bs4 import BeautifulSoup

MIN_PARAGRAPH_CHARS = 40  # kürzere Absätze sind meist Zwischenzeilen oder Bildunterschriften


def clean(text: str) -> str:
    """HTML-Entities auflösen, Leerraum normalisieren."""
    return re.sub(r"\s+", " ", html.unescape(text or "")).strip()


def first_paragraph(content_html: str) -> str:
    """Erster Absatz mit nennenswertem Text aus dem HTML-Content.

    Fallback für Content ohne <p>-Tags (reiner Text oder <br>-Zeilen): erste Zeile mit
    nennenswertem Text.
    """
    if not content_html or not content_html.strip():
        return ""
    soup = BeautifulSoup(content_html, "html.parser")
    paragraphs = soup.find_all("p")
    candidates = ([p.get_text() for p in paragraphs] if paragraphs
                  else soup.get_text("\n").split("\n"))
    for raw in candidates:
        text = clean(raw)
        if len(text) >= MIN_PARAGRAPH_CHARS:
            return text
    return ""


def lead(summary: str, content_html: str) -> tuple[str, str]:
    """(Lead, Quelle) mit Quelle in {"summary", "content", "none"}."""
    s = clean(summary)
    if s:
        return s, "summary"
    p = first_paragraph(content_html)
    return (p, "content") if p else ("", "none")
