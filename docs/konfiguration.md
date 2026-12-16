# Eingefrorene Konfiguration und Evaluationsprotokoll (vor dem Testlauf)

Stand: 08.11.2026, Gate 2. Alles hier wurde **ausschließlich auf Train und Validierung**
festgelegt. Der Commit mit dieser Datei liegt im Git-Log vor jedem Testlauf. Danach wird der
Testzeitraum (01/2025–09/2026, 4.791 Aktie-Tage) pro Methode genau einmal ausgewertet; nichts
in dieser Datei wird nach dem Testlauf geändert.

## Daten

Eingefrorener Stand aus Gate 1 (`docs/phasen/1_daten.md`): `stock_days.parquet` SHA-256
`fc14dd6a…aa3f6`, HF-Tag `v2-2026-11-08`. Label y = 1, wenn Close(T) > Close(T−1).

## Methoden (gewählt nach MCC auf der Validierung, PLAN §1.3)

Für den Test wird jede lernende Methode mit der gewählten Einstellung auf **Train + Validierung**
neu angepasst; Few-Shot-Beispiele bleiben aus Train.

| Methode | Einstellung für den Test | Begründung / Validierung |
|---|---|---|
| `baseline_majority` | häufigste Klasse von Train + Val („steigt“) | Referenz ohne Text |
| `baseline_ticker_prior` | je Aktie häufigste Klasse von Train + Val | **Referenz der Vergleiche**: Textmethoden sehen Firmennamen und könnten sonst nur den Firmen-Prior lernen |
| `lexicon_lm` | Loughran-McDonald 1993–2025, Artikel-Score (P−N)/(P+N), Tagesmittel; > 0 steigt, < 0 fällt, = 0 Mehrheitsklasse | keine Parameter; Val-MCC +0,021, Score 0 an 21,5 % der Tage |
| `lexicon_vader` | VADER-Compound je Artikel, Tagesmittel, gleiche Regel | keine Parameter; Nachbau des Video-Ansatzes; Val-MCC +0,006 |
| `tfidf_logreg` | Unigramme, min_df = 2, sublinear tf, LogReg C = 0,1 | bestes Val-MCC im Raster 2 × 4 (+0,035), `reports/tables/tfidf_grid_val.csv` |
| `finbert_logreg` | ProsusAI/finbert, Mean-Pooling, 256 Token, Tagesmittel; StandardScaler + LogReg C = 3·10⁻⁴ | bestes Val-MCC im Raster 10⁻⁵…1 (+0,004), nicht am Rand, `reports/tables/finbert_grid_val.csv` |
| `llm_few` | llama3.1:8b, Digest `46e0c10c039e…`, Prompt `v2`, Temperatur 0, Seed 42, Few-Shot mit vier zufälligen Train-Beispielen (Seed 42, je 2 steigt/fällt, \|r\| ≥ 1 %), höchstens 20 jüngste Meldungen à 600 Zeichen | höchstes Val-MCC der drei Varianten (Zero-Shot +0,030, Few-Shot zufällig +0,036, Few-Shot ausgewählt +0,031); Unterschiede im Rauschen, Regel gilt trotzdem |

Hinweis zur LLM-Wahl: Die zufälligen Beispiele sind überwiegend Benzinga-Vorlagen ohne
Ereignis („$100 Invested…“, „Whale Trades“). Dass diese Variante gleichauf mit den inhaltlich
ausgewählten Beispielen liegt, ist selbst ein Befund (Beispiele beeinflussen das Ergebnis kaum)
und wird so berichtet. Die Auswahlregel wurde vor dem Vergleich festgelegt und nicht nachträglich
geändert.

## Reproduzierbarkeit der Modelle

- Ollama 0.40.15, Modell `llama3.1:8b` mit Digest
  `46e0c10c039e019119339687c3c1757cc81b9da49709a3b3924863ba87ca666e` (in jedem Cache-Eintrag).
- FinBERT: Hugging-Face-Snapshot `ProsusAI/finbert` @ `0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031`.
- Few-Shot-Beispiele `llm_few` (zufällig aus Train, Seed 42; `data/processed/fewshot_random.json`):
  NVDA 20.10.2022 (+1,2 %), MU 27.10.2021 (−1,0 %), AMZN 03.01.2023 (+2,2 %), MSFT 11.04.2022
  (−3,9 %). Ausgewählte Beispiele `llm_few_curated` (nur Validierung): NVDA 04.11.2021,
  INTC 25.10.2023, AVGO 25.05.2023, META 14.07.2022.

## Evaluation (src/evaluation/, Einstellungen `EVAL` in src/config.py)

- **Kennzahlen:** Accuracy, Macro-F1, MCC, Konfusionsmatrix, Anteil „steigt“ je Methode.
- **Intervalle:** 95-%-Perzentil-Intervall aus dem Bootstrap über ganze Handelstage, R = 10.000,
  Seed 42.
- **Frage „sagen News überhaupt etwas vorher?“:** beschreibend über das MCC-Intervall gegen 0.
- **Vergleichsfamilie (k = 5):** `lexicon_lm`, `lexicon_vader`, `tfidf_logreg`,
  `finbert_logreg`, `llm_few`, jeweils gegen `baseline_ticker_prior`. Kennzahl ΔMCC auf
  identischen Zeilen; p-Wert aus dem gepaarten Randomisierungstest auf Tagesebene
  (je Tag Vorhersagen beider Methoden mit Wahrscheinlichkeit 0,5 vertauscht,
  p = (1 + #{|Δ*| ≥ |Δ|}) / (R + 1), zweiseitig, R = 10.000); Holm-Korrektur, α = 0,05.
  Dazu gepaartes Bootstrap-Intervall für ΔMCC. Weitere paarweise Tests werden nicht gerechnet.
- **Bericht:** MCC von Methode und Ticker-Prior stehen immer nebeneinander.
- **Grenze:** Das Ziehen ganzer Tage berücksichtigt die Abhängigkeit zwischen Aktien am selben
  Tag, nicht aber eine zeitliche Abhängigkeit innerhalb einer Aktie.

## Sensitivitätscheck: nachträglich überarbeitete Meldungen

Benzinga überarbeitet manche Meldungen nach ihrer Veröffentlichung; Headline und Lead stammen aus
der letzten Fassung. Ein Aktie-Tag gilt als **betroffen**, wenn mindestens eine seiner Meldungen
ein `updated_at` ab 09:30 ET an T hat (Liste: `reports/tables/ueberarbeitete_tage.csv`, vor dem
Test erstellt, ohne Label-Information; Test: 160 von 4.791 Tagen). Zusätzlich zur
Hauptauswertung werden alle Methoden **ohne neues Training** auf den nicht betroffenen
Testtagen ausgewertet (MCC mit Tagesintervall, ΔMCC gegen den Ticker-Prior). Lesart: Ändern sich
MCC und ΔMCC nur innerhalb ihrer Intervalle, ist der Effekt klein; das Ergebnis wird als Grenze
berichtet, nicht als Hauptergebnis.

## Echo-Test (src/evaluation/echo.py)

Gepoolte Spearman-Korrelation über alle Test-Aktie-Tage, 95-%-Intervall aus dem Tages-Bootstrap
(R = 10.000, Seed 42), zwischen dem Tages-Score und

- r_past = Close(T−1)/Close(T−2) − 1 (Vortag),
- r_gap = Open(T)/Close(T−1) − 1 (Übernachtlücke),
- r_intraday = Close(T)/Open(T) − 1 (Handelstag, liegt strikt nach allen Meldungen),
- r_label = Close(T)/Close(T−1) − 1 (Rendite des Labels).

Scores: `lexicon_lm` (primär, nie auf das Label gefittet) und `llm_few` (P(steigt), als
Richtungsprognose benannt). TF-IDF und FinBERT nicht, weil auf das Label trainiert. Dazu die
Persistenz ρ(Score_T, Score der vorigen Beobachtung derselben Aktie). Lesart: Echo, wenn ρ mit
r_past (und r_gap) deutlich größer ist als mit r_intraday. Probelauf auf der Validierung
(LM): ρ_past = 0,15 [0,09; 0,21], ρ_gap = −0,02 [−0,09; 0,04], ρ_intraday = 0,02 [−0,04; 0,08].

## Fehleranalyse (Phase 4)

- Stichprobe aus **Testfehlern** von `lexicon_lm`, `tfidf_logreg`, `finbert_logreg`, `llm_few`,
  je 50, Seed 42; nur echte Textentscheidungen (keine LM-Tage mit Score 0; beim LLM keine nicht
  auswertbaren Antworten). 20 gemeinsame κ-Fälle = 5 je Methode aus diesen 200.
- Kodierschema `docs/error_coding_scheme.md` wird vorher an Validierungsfehlern geschärft und
  eingefroren; EXT-Regel (|SPY| > 1 % gleichgerichtet) im Bogen vorausgefüllt.

## Testintegrität

- `save_predictions` verweigert das Überschreiben von Testzeilen ohne `--force`.
- Nach dem Testlauf: Manifest mit SHA-256 der Testzeilen (`reports/tables/manifest_test.csv`)
  wird committet; der Reproduktionslauf vergleicht nur Hashes.

## Freigabe

Gate 2 freigegeben von Frank am 08.11.2026 (inkl. Sensitivitätscheck). Danach Testlauf.
