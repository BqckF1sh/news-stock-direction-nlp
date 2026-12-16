"""Zentrale Konfiguration: Aktien, Zeiträume, Split, Modelle, Pfade, Seeds.

Alle Skripte lesen ihre Einstellungen von hier. Änderungen an Aktienauswahl oder
Split nur gemeinsam und vor dem Blick auf Testergebnisse.
"""

from pathlib import Path

# --- Pfade ---------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "reports" / "figures"
TABLES = ROOT / "reports" / "tables"

# --- Aktien ----------------------------------------------------------------
# Vorauswahl: US-Tech/Halbleiter mit hoher Benzinga-Abdeckung (final nach
# Abdeckungsprüfung im Trainingszeitraum, siehe src/data/coverage.py).
# Aliase dienen dem Entity Matching: Meldung zählt nur, wenn ein Alias in
# Headline oder Lead vorkommt. Matching mit Wortgrenzen; Aliase in
# Großbuchstaben (Ticker wie "MU", "META") und die Aliase in EXACT_ALIASES nur
# exakt, alle anderen ohne Beachtung der Groß-/Kleinschreibung.
# Regel für die Aliase: Firmenname, Ticker, CEOs im Zeitraum, Kernmarken.
# "Musk" fehlt bewusst: Meldungen über ihn betreffen überwiegend SpaceX, X oder Politik.
TICKERS: dict[str, list[str]] = {
    "NVDA": ["Nvidia", "NVDA", "Jensen Huang"],
    "AAPL": ["Apple", "AAPL", "iPhone", "Tim Cook"],
    "MSFT": ["Microsoft", "MSFT", "Azure", "Satya Nadella", "Nadella"],
    "GOOGL": ["Alphabet", "Google", "GOOGL", "GOOG", "YouTube", "Sundar Pichai", "Pichai"],
    "AMZN": ["Amazon", "AMZN", "AWS", "Andy Jassy", "Jassy"],
    "META": ["Meta Platforms", "Meta", "Facebook", "META", "FB", "Instagram", "WhatsApp",
             "Zuckerberg"],
    "TSLA": ["Tesla", "TSLA"],
    "AMD": ["AMD", "Advanced Micro Devices", "Lisa Su"],
    "INTC": ["Intel", "INTC", "Pat Gelsinger", "Gelsinger", "Lip-Bu Tan"],
    "AVGO": ["Broadcom", "AVGO", "Hock Tan"],
    "TSM": ["TSMC", "Taiwan Semiconductor", "TSM", "C.C. Wei"],
    "MU": ["Micron", "MU", "Sanjay Mehrotra", "Mehrotra"],
}
# Frühere Ticker, unter denen Meldungen bis zum angegebenen Datum getaggt sind
# (Facebook -> Meta Platforms: Tickerwechsel FB -> META am 09.06.2022).
# Kursdaten liefert Alpaca bereits durchgehend unter dem neuen Ticker.
# Aliase, die zugleich gewöhnliche Wörter sind, nur in exakter Schreibweise
# ("meta-analysis", "meta description").
EXACT_ALIASES: frozenset[str] = frozenset({"Meta"})
FORMER_SYMBOLS: dict[str, dict[str, str]] = {"META": {"FB": "2022-06-09"}}
# Weitere Symbole derselben Firma ohne Enddatum: Alphabet hat zwei Aktiengattungen,
# Benzinga taggt manche Meldungen nur mit GOOG. Abgerufen
# wird unter dem Ticker der Aktienliste, die Kurse kommen weiter von GOOGL.
ALT_SYMBOLS: dict[str, list[str]] = {"GOOGL": ["GOOG"]}
BENCHMARK = "SPY"  # Handelskalender und Bezug der Überrendite
# Auswahlkriterium, festgelegt vor der Abdeckungsprüfung: Eine Aktie bleibt im
# Datensatz, wenn im Trainingszeitraum an mindestens diesem Anteil der Handelstage
# mindestens eine (getaggte) Meldung vorliegt.
MIN_DAY_COVERAGE = 0.5

# --- Zeiträume und Split -------------------------------------------------
# Zeitlicher Split, kein Shuffle. Validierung und Test liegen nach dem
# Knowledge-Cutoff des LLMs (Llama 3.1: Dezember 2023).
# Start 2021, weil das Alpaca-Archiv davor sehr dünn ist (Zugangstest 03.11.2026:
# NVDA 2019/2020 nur 2-4 Meldungen pro Woche, fast ohne summary/content).
START = "2021-01-01"
END = "2026-09-30"
TRAIN_END = "2024-06-30"  # Train: START .. TRAIN_END
VAL_END = "2024-12-31"  # Validierung: 2. Halbjahr 2024 (Hyperparameter, Prompt-Auswahl)
# Test: 2025-01-01 .. END, wird pro Methode genau einmal ausgewertet

# --- Markt / Kalender ----------------------------------------------------
EXCHANGE_CALENDAR = "NYSE"
MARKET_TZ = "America/New_York"

# --- Modelle -------------------------------------------------------------
FINBERT_MODEL = "ProsusAI/finbert"
FINBERT_MAX_TOKENS = 256
FINBERT_BATCH = 64

LLM_MODEL = "llama3.1:8b"  # Ollama-Tag, Cutoff Dez. 2023 (vor Validierung und Test)
LLM_TEMPERATURE = 0.0
LLM_NUM_CTX = 8192  # Kontextfenster; passt mit dem 8B-Modell in 8 GB Grafikspeicher
LLM_MAX_ARTICLES = 20  # je Aktie-Tag höchstens so viele Meldungen (die jüngsten) im Prompt
LLM_MAX_CHARS = 600  # je Meldung höchstens so viele Zeichen (Headline + Lead)
LLM_FEWSHOT_K = 4  # Few-Shot-Beispiele aus Train, je zur Hälfte steigt/fällt
LLM_FEWSHOT_MIN_MOVE = 0.01  # nur Beispiele mit |Rendite| >= 1 %, damit das Label eindeutig ist
LLM_CURATED_MIN_MOVE = 0.02  # ausgewählte Beispiele (Rubrik in prompts.py): |Rendite| >= 2 %

# --- Reproduzierbarkeit --------------------------------------------------
SEED = 42

# --- Statistischer Vergleich (vor dem Testlauf eingefroren) --------------
# Jede Textmethode der Familie gegen die Referenz: ΔMCC mit Randomisierungstest über
# Handelstage, p-Werte nach Holm über die Familie (src/evaluation/significance.py).
EVAL = {
    "reference": "baseline_ticker_prior",
    "family": ["lexicon_lm", "lexicon_vader", "tfidf_logreg", "finbert_logreg",
               "llm_few"],  # LLM: die für den Test gewählte Variante (08.11.2026)
    "n_draws": 10_000,  # Ziehungen für Bootstrap und Randomisierungstest
    "level": 0.95,  # Niveau der Perzentil-Intervalle
    "seed": SEED,
}
