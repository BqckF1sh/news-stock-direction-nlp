# Kodierschema Fehleranalyse, Version 2 (Neufassung vom 22.11.2026)

Gilt als eingefroren, sobald die erste Person mit dem Kodieren beginnt. Danach wird hier nichts
mehr geändert; Unklarheiten kommen als Grenze ins Paper.

## Was kodiert wird

Ein Fall ist ein Aktie-Tag aus dem Test, an dem mindestens eine Textmethode die Kursrichtung
falsch vorhergesagt hat. Kodiert wird, **warum eine Vorhersage aus den Meldungen dieses Tages
scheitert**. Grundlage sind nur die Angaben im Bogen: die Meldungen, die falsche Vorhersage, die
tatsächliche Richtung, die Rendite der Aktie und die Rendite des Gesamtmarkts (SPY). Die Methode
ist nicht sichtbar.

Je Fall genau **ein Hauptcode** nach den Regeln unten. Weitere zutreffende Codes kommen als
Nebencodes dazu.

## Begriffe

- **Substanzmeldung:** Meldung mit einer konkreten, neuen Information über das Unternehmen selbst.
  Das sind Ereignisse (Produkt, Übernahme, Vertrag, Klage, Rückruf, Personalie, Entscheidung einer
  Behörde), Geschäftszahlen und Prognosen sowie Analystenaktionen (Rating, Kursziel).
- **Keine Substanzmeldungen** sind Vorlagen-Meldungen, reine Kursberichte, Meinung und
  Spekulation sowie Meldungen, die eigentlich eine andere Firma betreffen.
- **Kursbericht mit Ursache:** Ein Kursbericht zählt nur dann als Substanzmeldung, wenn er ein
  konkretes Firmenereignis als Ursache nennt („… recalls nearly 700,000 vehicles“). Allgemeine
  Gründe wie „concerns“, „pressure“ oder „momentum“ reichen nicht („This decline follows recent
  earnings pressures and concerns about potential new restrictions“ bleibt ein Kursbericht).
- **Analystenaktion:** Ein Rating oder Kursziel wird genannt, geändert oder erstmals vergeben.
  Äußert sich ein Analyst nur allgemein, ohne Rating oder Kursziel, ist das Meinung (CLICK).
- **Mehrfach gemeldet:** Berichten mehrere Meldungen dasselbe Ereignis, zählt es einmal.
- **Tendenz:** Würde ein Leser am Morgen des Handelstags, ohne den Kurs zu kennen, die Meldung als
  gut oder schlecht für den Firmenwert einschätzen?
- **Leitmeldung:** die Substanzmeldung, die ein Leser für den Firmenwert am wichtigsten nimmt.

## Codes

| Gruppe | Code | Kategorie | Definition | Beispiel |
|---|---|---|---|---|
| B Markt | EXT | Externer Treiber | Der Gesamtmarkt bewegt sich um mehr als 1 % in dieselbe Richtung wie die Aktie, und keine Substanzmeldung erklärt die Richtung | Aktie −3 %, SPY −2 %, Meldungen ohne Firmenereignis |
| A Kein Signal | IRR | Nebenerwähnung | Das Unternehmen ist nur am Rand genannt, die Meldungen betreffen andere Firmen oder Sammelthemen | „Broadcom, Micron Traders Get New Tools With Direxion's Latest Leveraged … ETFs“ |
| A Kein Signal | ECHO | Kursbericht | Die Meldungen berichten nur eine bereits erfolgte Kursbewegung, ohne Ursache | „What's Going On With Intel Stock?“ |
| A Kein Signal | TMPL | Vorlagen-Meldung | Automatisch erzeugte Meldungen nach festem Muster ohne neue Firmeninformation | „Comparative Study: Meta Platforms And Industry Competitors …“, „Alphabet Unusual Options Activity“, „Market Clubhouse Morning Memo“ |
| A Kein Signal | CLICK | Meinung und Spekulation | Fragende, spekulative oder meinungsbetonte Beiträge und Listen ohne Ereignis | „Is Nvidia the next $5 trillion company?“ |
| C Signal gegenläufig oder uneindeutig | MIX | Gemischte Signale | Substanzmeldungen mit gegensätzlicher Tendenz, keine überwiegt klar | Verbot von WhatsApp auf Behördenrechnern und „Top AI Pick“ am selben Tag |
| C Signal gegenläufig oder uneindeutig | NUM | Zahlen und Erwartungen | Leitmeldung sind Geschäftszahlen oder Prognosen, deren Bewertung den Vergleich mit Erwartungen verlangt | „Reported 33% Topline Growth YoY …, Net Revenue Declined 2.4% QoQ“ |
| C Signal gegenläufig oder uneindeutig | ANA | Analystenmeldung | Leitmeldung ist eine Analystenaktion (Rating, Kursziel, Aufnahme der Beobachtung) | „Maintains Buy on Micron Technology, Lowers Price Target to $115“ |
| C Signal gegenläufig oder uneindeutig | GEG | Gegenläufige Reaktion | Substanzmeldungen mit klarer Tendenz, der Kurs bewegt sich entgegengesetzt, der Markt erklärt es nicht | Partnerschaft gemeldet, Aktie −4,7 %, SPY −0,1 % |
| D Signal lesbar | SIG | Lesbares Signal verfehlt | Die Tendenz der Substanzmeldungen stimmt mit der tatsächlichen Richtung überein; ein Leser hätte richtig gelegen | Rückruf von 700.000 Fahrzeugen, Aktie fällt, Vorhersage „steigt“ |
| – | OTH | Sonstiges | Passt in keine Kategorie, zum Beispiel Substanzmeldung ohne erkennbare Tendenz. Notiz ist Pflicht | |

## Entscheidungsregeln

Die Regeln werden in dieser Reihenfolge geprüft. **Die erste Regel, die zutrifft, bestimmt den
Hauptcode.**

1. **EXT:** Im Bogen steht „EXT-Vorschlag: ja“ (Betrag der SPY-Rendite über 1 %, gleiche Richtung
   wie die Aktie), und keine Substanzmeldung hat eine Tendenz in die tatsächliche Richtung.
2. **Keine Substanzmeldung am Tag:** Hauptcode ist die häufigste Art der Meldungen, also IRR, ECHO,
   TMPL oder CLICK. Bei Gleichstand gilt diese Reihenfolge. Passt keine der vier, dann OTH.
3. **MIX:** Die Substanzmeldungen widersprechen sich in der Tendenz, und keine überwiegt klar.
4. **NUM:** Die Leitmeldung sind Geschäftszahlen oder Prognosen.
5. **ANA:** Die Leitmeldung ist eine Analystenaktion.
6. **SIG:** Die Tendenz der Substanzmeldungen stimmt mit der tatsächlichen Richtung überein.
7. **GEG:** Die Tendenz der Substanzmeldungen ist der tatsächlichen Richtung entgegengesetzt.
8. **OTH:** alles Übrige, mit Notiz.

Ist unklar, welche Meldung die Leitmeldung ist, gilt die frühere Regel (NUM vor ANA vor SIG und
GEG).

**Nebencodes:** alle weiteren Codes, die auf den Tag zutreffen, durch Komma getrennt. Typisch
sind ECHO, TMPL, IRR und CLICK, wenn solche Meldungen neben Substanzmeldungen stehen.

## Begründung der Kategorien

Das Schema trennt vier Lagen, weil sie für die Forschungsfrage Verschiedenes bedeuten:

- **A Kein Signal:** Der Text enthält nichts, woraus sich eine Richtung ableiten lässt. Keine
  Textmethode kann hier richtig liegen, außer zufällig.
- **B Markt:** Die Bewegung kommt von außen. Sie steht nicht in den Firmenmeldungen.
- **C Signal gegenläufig oder uneindeutig:** Der Text enthält Information, aber der Kurs folgt ihr
  nicht, oder ihre Bewertung verlangt Wissen, das nicht im Text steht (Erwartungen, Einordnung
  einer Analystenstimme).
- **D Signal lesbar:** Die Information war da und zeigte in die richtige Richtung. Hier scheitert
  die Methode, nicht die Datenlage.

## Änderungen gegenüber Version 1 (Entwurf vom 03.11.2026)

Die erste Fassung von Version 2 (11.11.2026) ist durch einen Datenverlust nicht erhalten. Diese
Neufassung übernimmt deren Codeliste, soweit bekannt (TMPL und ANA statt NEG und PRIC), und
ergänzt SIG und GEG.

- **NEG (Negation) entfällt.** Der Code setzt Wissen über die Arbeitsweise der Methode voraus. Die
  Kodierenden sehen die Methode nicht. Fälle, in denen der Text richtig lesbar war, erfasst SIG.
- **PRIC (bereits eingepreist) entfällt.** „Eingepreist“ ist eine Deutung, die sich am Text nicht
  prüfen lässt und auf jede gegenläufige Bewegung passt. GEG beschreibt denselben Befund ohne die
  Deutung.
- **TMPL und ANA sind neu.** Vorlagen-Meldungen und Analystenmeldungen sind im Datensatz häufig
  (`PLAN.md`, Abschnitt 1.2).
- **SIG und GEG sind neu.** In einem Probelauf mit 26 zufälligen Validierungsfehlern von TF-IDF
  hätten ohne diese beiden Codes rund zwei von fünf Fällen unter OTH gestanden.

## Probelauf auf der Validierung

Das eingefrorene Protokoll (`docs/konfiguration.md`) verlangt, das Schema an Validierungsfehlern
zu schärfen. Probelauf am 22.11.2026: 26 zufällige Validierungsfehler von `tfidf_logreg`
(Seed 7), kodiert von einem KI-Agenten nach diesen Regeln: ANA 6, SIG 5, MIX 5, GEG 4, NUM 2,
ECHO 1, IRR 1, TMPL 1, OTH 1. Der Probelauf diente nur der Prüfung, ob die Codes die Fälle
abdecken. Er geht in keine Auswertung ein. Testfälle wurden dafür nicht angesehen.

## Zuverlässigkeit

Beide Kodierenden kodieren 20 gemeinsame Fälle unabhängig. Berichtet werden die prozentuale
Übereinstimmung und Cohen's κ mit 95-%-Intervall (Bootstrap über die Fälle), jeweils für die elf
Codes und für die fünf Gruppen (A, B, C, D, OTH). Bei 20 Fällen ist κ ungenau; das Intervall
gehört deshalb in den Bericht. Diese Auswertung ist hiermit vor dem Kodieren festgelegt.

Die Doppelkodierung ist eine ergänzende Prüfung der Zuverlässigkeit. Sie ist kein Gold-Set im
Sinn der Validierungsroute A. Die Gültigkeit der Ergebnisse stützt sich auf Route B (externe
Wahrheit aus den Kursdaten).

Die Absprachen aus der Besprechung der Abweichungen werden notiert und im Paper berichtet. κ
beschreibt den Stand vor dieser Besprechung.

## Auswertungsplan (vor dem Kodieren festgelegt)

Kodiert wird blind, der Code beschreibt deshalb den Tag und nicht die Methode. Die Frage „Wo
scheitert jede Methode, und warum?“ beantwortet erst die Verbindung der Codes mit den
gespeicherten Testvorhersagen (`reports/predictions_test/`). Dafür wird kein Modell neu
gerechnet und der Test nicht neu ausgewertet.

1. **Verteilung je Methode:** Anteil jedes Codes und jeder Gruppe unter den 50 gezogenen Fehlern
   der vier Methoden, als Tabelle und Abbildung.
2. **Tabelle „falsch bei“:** je kodiertem Aktie-Tag die Methoden, die an diesem Tag falsch lagen
   (LM-Lexikon, VADER, TF-IDF, FinBERT, LLM). VADER erhält so ein Fehlerprofil ohne eigene
   Stichprobe.
3. **Richtig gegen falsch:** je Methode die Codeverteilung an kodierten Tagen mit falscher und
   mit richtiger Vorhersage. Die Tage sind als Fehler anderer Methoden gezogen; die Auswertung
   ist deshalb explorativ und wird so bezeichnet.
4. **Fehlerüberlappung:** Anzahl der Test-Aktie-Tage, an denen keine, einige oder alle fünf
   Methoden falsch liegen.
5. **Unschärfe des Labels:** Codeverteilung getrennt für Tage mit einem Betrag der Rendite unter
   1 % und ab 1 %.
6. **Mechanismus bei SIG:** Nach Abschluss des Kodierens und mit bekannter Methode wird an den
   SIG-Fällen geprüft, woran die jeweilige Methode gescheitert ist (gezählte Wörter des
   Lexikons, stärkste Terme von TF-IDF, Antwort des LLM). Daraus stammen die Beispiele im Paper.

## Fassung 2.1 (Klarstellungen nach der ersten Runde, 04.12.2026)

**Anlass.** In der ersten Runde haben beide Kodierenden 20 gemeinsame Fälle unabhängig nach
Fassung 2 kodiert. Sie stimmten in 5 von 20 Hauptcodes überein, κ = 0,16 [−0,01; 0,35] für die
elf Codes und κ = 0,27 [0,03; 0,51] für die fünf Gruppen (`reports/fehleranalyse/kappa.csv`). Von
den 15 Abweichungen gehen sieben auf eine falsch angewendete Regel zurück; beide haben das in der
Besprechung bestätigt. Acht gehen auf eine Lücke im Schema zurück
(`reports/fehleranalyse/besprechung_abweichungen.csv`, `docs/pruefbericht_2026-12-04.md`,
Abschnitt D).

**Verhältnis zu Fassung 2.** Fassung 2 steht oben unverändert. Sie ist die Grundlage des ersten κ.
Der Satz „Danach wird hier nichts mehr geändert“ gilt für sie weiter: Dieser Nachtrag ändert keinen
Code, keine Definition und nicht die Reihenfolge der Regeln. Er legt fest, wie die Begriffe in den
Fällen anzuwenden sind, die Fassung 2 offen ließ. Er gilt für die zweite Runde und für alle
Kodierungen danach. Das Paper berichtet ihn als Nachtrag.

### K1 Substanzmeldung

Substanzmeldung ist **jede** Meldung mit einem konkreten, neuen Ereignis des Unternehmens,
unabhängig von seiner Bedeutung für den Firmenwert. Konkret heißt: Es ist benannt, was geschehen
ist. Neu heißt: Das Ereignis wird im Fenster des Tages gemeldet und nicht nur rückblickend erwähnt.
Auch kleine Ereignisse zählen. Beispiele aus der ersten Runde, allgemein beschrieben: eine neue App
einer Konzernmarke für ein weiteres Gerät, ein Sponsoring- oder Dienstleistungsvertrag einer Sparte,
das Ausscheiden eines Aufsichtsratsmitglieds, ein angekündigtes Update zu einem Produkt.

Wie wichtig ein Ereignis ist, spielt erst danach eine Rolle: bei der Wahl der Leitmeldung und bei
der Frage, ob eine Tendenz klar überwiegt (Regel 3).

### K2 Zuordnung der Meldungsarten, die Fassung 2 offen ließ

| Meldungsart | Substanzmeldung? | Art für Regel 2 |
|---|---|---|
| Meldung über Wettbewerber, Kunden oder Zulieferer | nein, außer das Unternehmen ist selbst Vertragspartner (dann ja) | IRR |
| Branchen-, Makro- oder Politikmeldung | nein | IRR (Sammelthema) |
| Kauf oder Verkauf von Aktien durch Investoren oder Insider (Fonds verkauft, Vorstand kauft) | nein, außer das Unternehmen ist selbst Vertragspartner, etwa bei einer direkten Beteiligung oder Kapitalerhöhung mit genanntem Betrag (dann ja) | CLICK |
| Rückblick oder Vorschau ohne neues Ereignis | nein | CLICK; Vorlagen nach festem Muster bleiben TMPL |
| Aussage der Geschäftsführung ohne konkretes Ereignis (Erwartungen, Ankündigungen ohne Inhalt) | nein | CLICK |
| Substanzmeldung ohne erkennbare Tendenz | ja | – |

Zur letzten Zeile: Eine Substanzmeldung ohne erkennbare Tendenz zeigt nicht in die tatsächliche
Richtung, sperrt also EXT nicht (Regel 1), und sie zählt bei MIX, SIG und GEG nicht mit (Regeln 3,
6, 7). Regeln 4 und 5 hängen nicht an der Tendenz. Ist sie die einzige Substanzmeldung und greifen
weder Regel 4 noch Regel 5, ist der Hauptcode OTH mit Notiz (Regel 8).

### K3 Tendenz einer Analystenmeldung

Die Tendenz einer Analystenmeldung ist die Richtung der Änderung:

- Hochstufung oder Kursziel angehoben: positiv.
- Herabstufung oder Kursziel gesenkt: negativ.
- Rating bestätigt bei gesenktem Kursziel: negativ (bei angehobenem Kursziel: positiv).
- „Bestätigt“ ohne Änderung von Rating und Kursziel: keine Tendenz.

Regel 5 (ANA) hängt nicht an der Tendenz. Die Tendenz entscheidet, ob SIG oder GEG als Nebencode
zutrifft und ob sich Substanzmeldungen widersprechen (Regel 3).

### K4 Merksätze zu den Regelfehlern der ersten Runde

Die sieben Regelfehler der ersten Runde verteilen sich auf sechs Merksätze:

1. **EXT hat Vorrang.** Steht „EXT-Vorschlag: ja“ im Bogen, wird Regel 1 zuerst geprüft. Zeigt
   keine Substanzmeldung in die tatsächliche Richtung, ist EXT der Hauptcode, auch wenn der Tag nur
   aus Kursberichten besteht; die Art der Meldungen kommt als Nebencode dazu.
2. **EXT entfällt**, sobald eine Substanzmeldung in die tatsächliche Richtung zeigt. Dann geht es
   mit Regel 2 weiter.
3. **Kursbericht mit genanntem Ereignis zählt über das Ereignis.** Nennt ein Kursbericht ein
   konkretes Firmenereignis als Ursache, ist dieses Ereignis eine Substanzmeldung (Fassung 2,
   „Kursbericht mit Ursache“).
4. **ANA heißt Analystenmeldung** (Rating, Kursziel, Aufnahme der Beobachtung), nicht Analyse.
   Automatische Vergleichs-Vorlagen („Comparative Study“, „Competitor Analysis“, „… In Comparison
   To Competitors“) sind TMPL.
5. **MIX (Regel 3) steht vor NUM (Regel 4).** Widersprechen sich Substanzmeldungen und überwiegt
   keine klar, ist MIX der Hauptcode, auch wenn Geschäftszahlen darunter sind; NUM wird Nebencode.
6. **ANA (Regel 5) steht vor SIG und GEG (Regeln 6 und 7).** Ist die Leitmeldung eine
   Analystenaktion, ist ANA der Hauptcode; SIG oder GEG kommen als Nebencode dazu, wenn sie
   zutreffen.

### K5 Zuverlässigkeit in zwei Runden

Das κ der ersten Runde bezieht sich auf Fassung 2, das der zweiten auf Fassung 2.1. Beide werden
berichtet, je mit Fallzahl, Übereinstimmung und κ mit 95-%-Intervall, für die elf Codes und die
fünf Gruppen (`kappa.csv`, `kappa_runde2.csv`, Zusammenfassung `kappa_runden.csv`). Das erste κ
wird durch das zweite nicht ersetzt.

Vor dem Kodieren der zweiten Runde festgelegt: 30 Fälle, die beide unabhängig kodieren, gezogen
mit festem Seed aus den 173 Fällen der Stichprobe, die in der ersten Runde nicht doppelt kodiert
wurden, je Methode möglichst gleich viele (`scripts/fehleranalyse_boegen.py --runde2`). Der Bogen
zeigt Vorhersage, tatsächliche Richtung, Renditen und EXT-Vorschlag erst unter den Meldungen,
direkt über der Kodierzeile; die Tendenz wird vor dem Blick auf den Kurs eingeschätzt (Prüfbericht
D4 und W1). Auswertung wie im Abschnitt „Zuverlässigkeit“ (`scripts/fehleranalyse_auswertung.py
--runde 2`).

Ein höheres κ in der zweiten Runde belegt nicht allein, dass die Klarstellungen wirken: Fälle,
Fallzahl und Übung der Kodierenden unterscheiden sich zwischen den Runden.
