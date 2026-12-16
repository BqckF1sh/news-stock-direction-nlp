# Können Finanznachrichten Aktienkurse vorhersagen?

Code, Testvorhersagen und Ergebnistabellen zur Projektarbeit im Modul Natural Language
Processing (DHBW Ravensburg, 2026) von Frank Rieger und Maximilian Vogt.

Die Arbeit prüft, ob sich aus Überschrift und Anfang der vor Börseneröffnung erschienenen
Meldungen vorhersagen lässt, ob eine Aktie am Handelstag über dem Vortagesschluss schließt.
Untersucht werden zwölf US-Technologie- und Halbleiteraktien (NVDA, AAPL, MSFT, GOOGL, AMZN,
META, TSLA, AMD, INTC, AVGO, TSM, MU).

## Ergebnis

Kein Verfahren übertrifft den Ticker-Prior (je Aktie ihre häufigere Richtung in Training und
Validierung) nach Holm-Korrektur signifikant.

| Methode | Accuracy | MCC [95-%-Intervall] | ΔMCC gegen Ticker-Prior [95-%-Intervall] | p | p (Holm) |
|---|---|---|---|---|---|
| Mehrheitsklasse | 0,5260 | 0,0000 [0,0000; 0,0000] | – | – | – |
| Ticker-Prior | 0,5155 | −0,0067 [−0,0340; 0,0214] | Referenz | – | – |
| FinBERT + logistische Regression | 0,5312 | 0,0384 [0,0096; 0,0669] | 0,0451 [0,0081; 0,0812] | 0,0206 | 0,1030 |
| LLM (Few-Shot) | 0,5291 | 0,0328 [0,0016; 0,0625] | 0,0395 [−0,0001; 0,0782] | 0,0462 | 0,1848 |
| VADER | 0,5268 | 0,0223 [−0,0090; 0,0523] | 0,0290 [−0,0136; 0,0709] | 0,1790 | 0,5369 |
| LM-Lexikon | 0,5139 | 0,0170 [−0,0154; 0,0489] | 0,0236 [−0,0228; 0,0691] | 0,3922 | 0,7843 |
| TF-IDF + logistische Regression | 0,5110 | −0,0091 [−0,0390; 0,0215] | −0,0024 [−0,0404; 0,0363] | 0,9077 | 0,9077 |

Test: 4.791 Aktientage an 437 Handelstagen (01/2025–09/2026). Intervalle aus dem Bootstrap über
Handelstage, p aus dem gepaarten Randomisierungstest (zweiseitig), je 10.000 Ziehungen.

## Daten

Meldungen von Benzinga über die Alpaca News API, Tageskurse über die Alpaca Market Data API,
Januar 2021 bis September 2026. Aus 104.954 Meldungen entstehen 162.556 Zuordnungen von Meldung
und Aktie, davon 162.454 im Untersuchungszeitraum; nach Entity Matching und Deduplizierung
bleiben 89.068 Zuordnungen und 14.930 Aktientage (`reports/tables/join_stats.csv`).
Split: Training 01/2021–06/2024, Validierung 07/2024–12/2024, Test 01/2025–09/2026.

Meldungstexte und Kurse liegen aus Lizenzgründen nicht im Repository und lassen sich mit
eigenen Alpaca-Schlüsseln neu abrufen. Das Loughran-McDonald Master Dictionary 1993–2025 von
[sraf.nd.edu](https://sraf.nd.edu/loughranmcdonald-master-dictionary/) als
`data/external/Loughran-McDonald_MasterDictionary_1993-2025.csv` ablegen.

## Ergebnisse nachrechnen

Ergebnis- und Vergleichstabelle samt Manifest lassen sich ohne Rohdaten und ohne neuen
Modelllauf aus `reports/predictions_test/` nachrechnen. Den folgenden Code im Wurzelverzeichnis
speichern (etwa als `nachrechnen.py`) und mit `python nachrechnen.py` starten:

```python
from pathlib import Path
import pandas as pd
from src.config import EVAL
from src.evaluation.metrics import load_predictions
from src.evaluation.significance import comparison_table, results_table
from src.models.common import test_rows_sha256
pred_dir = Path("reports/predictions_test")
preds = load_predictions("test", pred_dir)
print(results_table(preds).round(4).to_string())
print(comparison_table(preds, EVAL["family"]).round(4).to_string(index=False))
manifest = pd.read_csv("reports/tables/manifest_test.csv")
for row in manifest.itertuples():
    same = test_rows_sha256(pd.read_parquet(pred_dir / row.file)) == row.sha256
    print(row.method, "SHA-256 gleich" if same else "SHA-256 abweichend")
```

Die Tabellen ohne überarbeitete Aktientage entstehen genauso, wenn `preds` vorher mit
`without_revised` aus `src/evaluation/sensitivity.py` und `reports/tables/ueberarbeitete_tage.csv`
gefiltert wird. `python scripts/nachweisgrenze.py` berechnet die Nachweisgrenzen (Anhang D).

## Pipeline neu ausführen

```text
pip install -r requirements.txt          (Python 3.11)
copy .env.example .env                   (Alpaca-Schlüssel und OLLAMA_HOST eintragen)
python -m src.data.fetch_prices
python -m src.data.fetch_news
python -m src.data.aggregate
python -m pytest
python -m src.models.baselines
python -m src.models.lexicon
python -m src.models.tfidf_logreg
python -m src.features.finbert_embed
python -m src.models.finbert_logreg
python -m src.models.llm_predict --variant few
python -m src.evaluation.metrics
```

Ohne `--test` entstehen nur Validierungsvorhersagen. `--test` wertet den Testzeitraum erneut
aus und überschreibt die Tabellen unter `reports/tables/`. Das LLM ist `llama3.1:8b` über
Ollama, Digest `46e0c10c039e…`.

## Struktur

```text
src/data/        Abruf, Handelstag-Zuordnung, Entity Matching, Join und Labels
src/features/    FinBERT-Vektoren
src/models/      Referenzen, Lexika, TF-IDF, FinBERT, LLM
src/evaluation/  Kennzahlen, Bootstrap, Randomisierungstest, Echo-Test, Sensitivität
src/config.py    Aktien, Zeiträume, Modelle, Seeds
tests/           Zeitzonen-, Kalender-, Label- und Evaluationslogik
scripts/         nachweisgrenze.py
docs/            konfiguration.md (Protokoll vor dem Testlauf), error_coding_scheme.md
reports/         Testvorhersagen und Ergebnistabellen
```

## Hinweise zu `docs/`

Beide Dokumente sind unverändert übernommen. Verweise darin auf Projektplan, Phasennotizen,
Versionsgeschichte oder Dateien der Fehleranalyse führen zu Dateien, die hier nicht liegen.

- Abweichung vom Protokoll: Vorgesehen war die Kodierung von je 50 Testfehlern für vier
  Methoden. Kodiert wurden nur die 20 gemeinsamen Fälle (κ = 0,16). Die Codes fließen nicht in
  die Ergebnisse ein.
- Erratum: Die gekürzte Prüfsumme in `konfiguration.md` (Abschnitt Daten) endet für
  `stock_days.parquet` richtig auf `…d73328`; die Endung `…aa3f6` gehört zu `articles.parquet`.
