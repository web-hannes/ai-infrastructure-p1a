# Improvements

## Kurzfassung

**Prediction-Notebook**
- **P-01** Neu ins Bild kommende Fahrzeuge mit Durchschnitt statt typischem Wert schätzen. *Warum: Der typische Wert ist meist 0 → Vorhersage liegt immer unter dem echten Wert.*
- **P-02** Längere Vergangenheit als Eingabe testen (1–3 s statt 0,4 s). *Warum: Mit 0,4 s sieht das Netz nicht mehr als die CA-Formel und ist bis 5 s schlechter als sie (Stand vor CA-Fix 13.12., neu prüfen).*

**Allgemein**
- **G-01** Python-Cache-Datei aus dem Repo entfernen. *Warum: wurde versehentlich mitcommittet und ändert sich bei jedem Testlauf.*

**Dashboard**
- **D-01** Umschalter: Modell nur auf Fahrzeugen bewerten, die bei t0 schon sichtbar sind. *Warum: Sonst ist der Fehler des Modells mit dem der festen Schätzregel vermischt.*
- **D-02** Abspielen ohne Flimmern, mit weichen Übergängen. *Warum: Jedes Bild lädt die Karte neu → kurzes schwarzes Aufblitzen.*
- **D-03** Alles mit Bounding Box als Rechteck zeichnen, Farbe nach Auto / Lkw. *Warum: Als Punkt sieht man nicht, was Auto und was Lkw ist.*
- **D-04** Neben der Vorhersage: aktueller Fehler in % und bisheriger Fehler in % bis zum aktuellen Zeitpunkt. *Warum: Bisher sieht man den Fehler nur gemittelt über den ganzen Datensatz.*
- **D-05** Klickpunkt der Zone an die Stelle des Namensschilds; Namensschild etwas weiter weg. *Warum: Der Punkt in der Zonenmitte sieht aus wie ein Fahrzeug.*
- **D-06** Glossar: CV und LSTM ergänzen, alle Modelle genauer erklären. *Warum: Zwei Modelle fehlen, und man erfährt nicht, was die Modelle sehen.*
- **D-07** Hintergrundbild ohne Fahrzeuge (betrifft CVUTD). *Warum: Eingebrannte Fahrzeuge und Boxen im Bild verwechselt man mit den echten.*
- **D-08** *(zum Nachdenken)* Zonen evtl. nach Genauigkeit einer wählbaren Variable färben. *Warum: Die jetzige Färbung (vorhergesagte Dichte) ist unintuitiv.*
- **D-09** Fahrzeugpunkte klickbar machen → Infokarte rechts; Klick auf Fahrzeug ersetzt die Zonenkarte, Klick auf Zone wieder die Fahrzeugkarte (immer nur eine sichtbar) mit Klasse, Geschwindigkeit, Beschleunigung, Größe, Zeit im Bild, aktueller Zone und Vorhersagefehler des Fahrzeugs. *Warum: Man sieht bisher nur Werte pro Zone, nicht zu einzelnen Fahrzeugen.*

---

## Details (für KI)

Format: `- [ ] **ID** `Ort` — Was ändern. *Warum.*` · Status: `[ ]` offen, `[x]` erledigt, `[-]` verworfen.
IDs: `P` = Prediction-Notebook (`inD_prediction_notebook.ipynb`), `D` = Dashboard (`dashboard/app.py`), `G` = allgemein.

### Prediction-Notebook
- [ ] **P-01** `inD_prediction_notebook` 6 (`level2_recording`, Inflow) — Inflow nicht als Median der letzten 10 min schätzen, sondern als Mittelwert bzw. Ankunftsrate × h. *Median ist bei kurzen Fenstern meist 0 → GRU sagt 0 vorher, obwohl Verkehr kommt (inD 00 Dichte: 19 % / 29 % der Fenster bei 3 / 5 s, dort im Mittel 18 / 15 Fz/km); bei 10–15 s ist er > 0 und wird immer addiert → 23 % / 12 % der Fenster vorhergesagt > 0 bei tatsächlich leerer Zone. Hauptgrund, warum GRU im Time-Series-Tab immer unter „actual“ liegt: Zerlegung inD 00 Dichte (Mittel, veh/km, h = 3/5/10 s): sichtbare Fahrzeuge echt 7,7/6,0/4,0 vs. GRU 7,6/5,9/4,1 (fast perfekt); neue Fahrzeuge echt 5,5/7,2/9,3 vs. Schätzung 0,8/0,8/5,6. Zonen liegen am Bildrand → neue Fahrzeuge machen 40–70 % der Dichte aus. Skript: Session-Scratchpad `gru_low.py`.*

- [ ] **P-02** `inD_prediction_notebook` 1 (`HIST_STEPS = 3`) — Längere Vergangenheit als Eingabe testen (z. B. 1–3 s). Fahrzeuge mit kürzerer Historie weiter mit CA/CV vorhersagen (oder Eingabe mit Maske auffüllen), damit sie in Level 2 nicht fehlen. *GRU/LSTM sehen nur 0,4 s, gleich viel wie CA, und verlieren bis 5 s gegen CA (inD 00 FDE 1/3/5 s: GRU 0,44/2,80/10,9 m, CA 0,21/2,49/8,6 m; Zahlen vom Lauf 11.12., vor dem CA-Fix vom 13.12. → nach neuem Lauf prüfen); Bremsen/Anfahren über längere Zeit nicht erkennbar. Unser altes Notebook (3 s Historie, anderer Split, daher nur grob vergleichbar): GRU bei 5 s klar besser als CV und CA.*

### Dashboard
- [ ] **D-01** `dashboard/app.py` + Export (Abschnitt 10) — Umschalter „nur Fahrzeuge, die bei t0 sichtbar sind“ (ohne Inflow-Schätzung) neben „+ inflow“. *Sonst sieht man im Dashboard nur Modell + feste Regel gemischt; der gelernte Teil ist nicht getrennt bewertbar.*
- [ ] **D-02** `dashboard/app.py` `map_view` — Abspielen im Browser statt per Streamlit-Neuladen: Plotly-Animation (`frames` + Play-Button, `transition`) für einen Zeitausschnitt (z. B. ±60 s um t0); Hintergrundbild bleibt stehen. *Jetzt baut Streamlit pro Frame die ganze Karte neu, das Luftbild lädt neu → kurz dunkelgrauer Hintergrund (`plot_bgcolor`) = Flimmern; Übergänge sind Sprünge.*
- [ ] **D-03** Export (Abschnitt 10) + `dashboard/app.py` `map_figure` — Alles, was eine Bounding Box hat, als gedrehtes Rechteck (Länge, Breite, Richtung) statt Punkt zeichnen, Farbe nach Klasse (car / truck_bus); nur Objekte ohne Box (Größe 0) bleiben Punkte. Export muss dafür `class`, `length`, `width`, `heading` in `tracks.csv.gz` schreiben (jetzt nur Position). Quellen: inD/exiD/uniD `width`/`length`/`heading`; highD `width` = Länge, `height` = Breite, x/y = linke obere Ecke, Richtung aus `drivingDirection`; CVUTD `estimated_length`/`estimated_width`/`world_yaw`. *Auto vs. Lkw auf der Karte nicht erkennbar.*
- [ ] **D-04** `dashboard/app.py` `zone_panel` — Neben der Modell-Vorhersage pro Flow-Variable: (a) aktueller Fehler absolut + in % (nur wenn echter Wert > 0, sonst „–“); (b) Fehler bisher: Summe |Fehler| / Summe echte Werte über alle t0 vom Start bis zum aktuellen t0 (gewichteter Prozentfehler, WAPE). *Fehler bisher nur als Mittel über den ganzen Testdatensatz sichtbar; WAPE statt Mittel der Einzelprozente, weil 40 % der Fenster echten Wert 0 haben; „bis t0“ statt „abgespielte Frames“, damit der Wert beim Springen gleich bleibt.*
- [ ] **D-05** `dashboard/app.py` `map_figure` — Klickpunkt der Zone von der Zonenmitte an die Stelle des Namenslabels verschieben: erster Punkt der Zähllinie `arm["line"][0]` (= Zonenecke). Das gelbe Namenslabel ein Stück weiter weg setzen, damit es den Punkt nicht überdeckt. *Punkt in der Mitte liegt mitten im Verkehr und sieht aus wie ein Fahrzeug.*
- [ ] **D-06** `dashboard/app.py` `GLOSSARY` — CV und LSTM ergänzen, alle Modelle genauer erklären. Vorschlag:
  - **CV** (constant velocity): Formel, keine KI. Geschwindigkeit aus den letzten zwei Positionen (0,2 s), fährt damit geradeaus weiter.
  - **CA** (constant acceleration): Formel, keine KI. Wie CV, aber zusätzlich mit der letzten Beschleunigung (aus drei Positionen, 0,4 s); schießt bei langen Horizonten über.
  - **GRU** (Hauptmodell): gelerntes neuronales Netz. Liest die letzten 0,4 s eines Fahrzeugs (Position, Geschwindigkeit, Pkw oder Lkw/Bus) und sagt die nächsten 15 s Schritt für Schritt voraus. Sieht weder Karte noch andere Fahrzeuge noch Ampeln. Trainiert auf inD (highD: eigenes Modell).
  - **LSTM**: dasselbe wie GRU, nur eine andere Bauart des Netzes (mit zusätzlichem Gedächtnis). Zum Vergleich.
  *CV und LSTM fehlen; „learned neural network“ erklärt nicht, was das Modell sieht und was nicht.*
- [ ] **D-07** Notebook 9.2 `cvutd_background` + Dashboard — CVUTD-Hintergrund ohne Fahrzeuge: Median über viele Frames aus `drone.mp4` (z. B. 1 Frame alle 5 s; HF, 1,95 GB) statt erstem Frame. Fahrende Fahrzeuge und ihre eingebrannten Boxen verschwinden; parkende/lange wartende bleiben. *Erstes Frame zeigt Autos, Radfahrer, Fußgänger mit Boxen und ID-Nummern → verwechselbar mit den Dashboard-Fahrzeugen. inD-Hintergründe sind schon leer (nur Parker), nicht betroffen.*
- [ ] **D-08** *(offen, zum Nachdenken)* `dashboard/app.py` `map_figure` — Neues System für die Zonenfarben. Jetzt: Farbe = vorhergesagte Dichte (grün = frei, rot = voll), wirkt unintuitiv. Idee: Farbe = wie genau die Vorhersage war, für eine wählbare Variable (Dichte / Flow / Speed), z. B. grün = kleiner Fehler, rot = großer. Offene Fragen: Fehler absolut oder relativ (Problem: echter Wert oft 0, siehe D-04)? Nur aktueller Moment oder bisheriger Schnitt? Umschalter zwischen „Verkehrslage“ und „Genauigkeit“? *Was die Farbe bedeutet, ist beim Draufschauen nicht klar.*
- [ ] **D-09** `dashboard/app.py` `map_figure` / `map_view` + Export (Abschnitt 10) — Fahrzeugmarker klickbar (`customdata` = trackId, wie bei den Zonenpunkten); Klick ersetzt rechts die Zonenkarte (`zone_panel`) durch eine Fahrzeugkarte (Auswahl in `session_state`, z. B. `selected = ("vehicle", trackId)` bzw. `("zone", arm)`; Klick auf Zone ersetzt die Fahrzeugkarte wieder durch die Zonenkarte; es ist immer genau eine Karte sichtbar). Inhalt: trackId, Klasse (car / truck_bus bzw. Originalklasse), Länge × Breite, Geschwindigkeit [km/h], Beschleunigung [m/s²] (längs), Zeit im Bild bisher, aktuelle Zone bzw. Zufahrt, und je Modell der Fehler der Vorhersage nach h s (Abstand vorhergesagt ↔ tatsächlich, „–“ wenn Fahrzeug bis dahin das Bild verlässt). Export muss dafür pro Punkt `class`, `length`, `width`, Geschwindigkeit und Beschleunigung in `tracks.csv.gz` schreiben (jetzt nur Position; zusammen mit D-03 umsetzen). *Dashboard zeigt nur Zonenwerte; einzelne gute/schlechte Vorhersagen sind nicht nachvollziehbar.*

### Allgemein
- [ ] **G-01** Repo — `tests/__pycache__/*.pyc` aus Git entfernen (`git rm --cached`) und `__pycache__/` in `.gitignore`. *Commit 5bbe86c hat eine kompilierte Python-Cache-Datei eingecheckt; ändert sich bei jedem Testlauf → unnötige Diffs/Konflikte.*
