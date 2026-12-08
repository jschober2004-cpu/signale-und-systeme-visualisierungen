# Signale und Systeme – Visualisierungen

Interaktive Python-Programme zu *Signale und Systeme*.
Funktionen werden frei als Formel eingegeben – per Tastatur oder über ein Bildschirm-Tastenfeld
wie bei GeoGebra – und Schritt für Schritt visualisiert.

![Fourierreihe: rotierende Zeiger und Teilsumme](bilder/for_zeiger.gif)

## Schnellstart

1. [Python 3](https://www.python.org/downloads/) installieren (unter Windows bei der Installation
   „Add python.exe to PATH“ anhaken).
2. Oben auf **Code → Download ZIP** klicken und das Archiv entpacken.
3. **Windows:** `start.bat` doppelklicken. Beim ersten Start werden die benötigten Pakete
   automatisch installiert, danach öffnet sich die Startseite.
   **macOS/Linux:** im entpackten Ordner `pip3 install -r requirements.txt` und
   `python3 start.py` ausführen.

Auf der Startseite ein Thema wählen – jedes öffnet sich in einem eigenen Fenster.

## Programme

### Startseite (`start.py`)

![Startseite mit allen Themen](bilder/startseite.png)

```bash
python start.py
```

Die Startseite listet die Themen in einer sinnvollen Lernreihenfolge, jeweils mit
Kürzel, Kernformel und kurzer Erklärung. „Öffnen“ (oder ein Klick auf die Karte) startet das
Thema in einem eigenen Fenster; die Startseite bleibt offen, mehrere Themen können gleichzeitig
laufen. Die diskrete Faltung ist als Einstieg markiert: Sie erklärt anschaulich, warum man
überhaupt faltet, und steht deshalb vor der zeitkontinuierlichen Faltung.

| Nr. | Kürzel | Thema | Programm |
|---|---|---|---|
| 1 | VSS | Verschiebung und Skalierung von Signalen | `vss_verschiebung_skalierung.py` |
| 2 | LZI | Linearität und Zeitinvarianz | `lzi_linearitaet_zeitinvarianz.py` |
| 3a | FAL | Diskrete Faltung – Faltungssumme (Einstieg) | `fal_faltungssumme.py` |
| 3b | FAL | Zeitkontinuierliche Faltung – Faltungsintegral | `fal_faltungsintegral.py` |
| 4 | FOR | Fourierreihen | `for_fourierreihen.py` |

### VSS – Verschiebung und Skalierung von Signalen (`vss_verschiebung_skalierung.py`)

![VSS: Rampe gespiegelt und verschoben](bilder/vss.png)

Verschieben, Strecken, Stauchen, Spiegeln und Skalieren eines Signals:

$$
y(t) = A \cdot x\!\left(\frac{t-t_0}{T}\right) + a_0
$$

Links wird $x(t)$ als ganze Formel eingegeben (z. B. `2(-2-t)rect(t+2)`), rechts werden
$A$, $t_0$, $T$ und $a_0$ mit Reglern, Mausrad oder als Zahl/Ausdruck (`1/2`, `pi/4`) eingestellt:

| Parameter | Wirkung |
|---|---|
| $A$ | Amplitude, $A < 0$ spiegelt an der $t$-Achse |
| $t_0$ | Verschiebung, $t_0 > 0$ nach rechts |
| $T$ | $\lvert T \rvert > 1$ streckt, $\lvert T \rvert < 1$ staucht, $T < 0$ spiegelt an $t = 0$ |
| $a_0$ | Offset (Verschiebung in Amplitudenrichtung) |

Die Knöpfe „Spiegeln $y(-t)$“ ($T \to -T$, $t_0 \to -t_0$) und „Spiegeln $-y(t)$“
($A \to -A$, $a_0 \to -a_0$) spiegeln das aktuelle Ergebnis an $t = 0$ bzw. an der $t$-Achse.

Die Formel wird in beiden Schreibweisen $x\!\left(\frac{t-t_0}{T}\right)$ und $x(at-b)$ angezeigt
und zusätzlich eingesetzt, z. B. $y(t) = \mathrm{rect}(2t-1)$. Ein einziges Diagramm zeigt
$x(t)$ gestrichelt und $y(t)$ farbig; Dirac-Impulse werden mit korrektem Gewicht gezeichnet,
$\delta(at) = \frac{1}{\lvert a \rvert}\delta(t)$. Die Seitenleiste „Operationen kurz erklärt“
ist zuklappbar und hebt die gerade wirksamen Operationen hervor.

Selbsttest: `python vss_verschiebung_skalierung.py --test`.

### LZI – Linearität und Zeitinvarianz (`lzi_linearitaet_zeitinvarianz.py`)

![LZI: Prüfung von y(t) = x(2t)](bilder/lzi.png)

Prüft ein System $y(t) = \mathcal{T}\{x(t)\}$ auf Linearität und Zeitinvarianz. Eingegeben wird die
Systemgleichung; $x$ ist nur der Platzhalter für ein beliebiges Eingangssignal, z. B. `x(2t)`,
`x(t)^2` oder `∫(-∞; t-1; x(τ-2))`. SymPy rechnet das übliche Prüfschema durch:

1. **ZIZO:** $x(t) = 0 \Rightarrow y(t) = 0$? Verletzt heißt sicher nichtlinear.
2. **LKE = LKA:** $\mathcal{T}\{a\,x_1 + b\,x_2\} \overset{?}{=} a\,\mathcal{T}\{x_1\} + b\,\mathcal{T}\{x_2\}$
3. **ZVE = ZVA:** $\mathcal{T}\{x(t - t_0)\} \overset{?}{=} y(t - t_0)$, bei Integralen mit der Substitution
   $\tau' = \tau - t_0$

Lässt sich die Gleichheit nicht allgemein zeigen, setzt das Programm konkrete
Werte ein und zeigt ein Gegenbeispiel, z. B. $x(t) = t,\ t = 0,\ t_0 = 1$. Neben jedem Schritt
steht eine Theoriebox mit Blockschaltbild. Die letzte Karte erklärt, woran es beim eingegebenen
System liegt: Potenz von $x$, $t$ außerhalb von $x$, gestauchtes Argument, feste
Integrationsgrenze usw.

| Eingabe | Bedeutung |
|---|---|
| `x(t)`, `x[n]` | Eingangssignal (Platzhalter), zeitdiskret mit `n` |
| `x'(t)` | Ableitung |
| `conj(x(t))` | konjugiert $x^*(t)$; dann sind $a, b$ komplex |
| `∫(unten; oben; Integrand)` | Integral über $\tau$, z. B. `∫(-∞; t; x(τ))` |
| `Σ(unten; oben; Summand)` | Summe über $k$, z. B. `Σ(n-2; n; x[k])` |
| `j`, `∞` | imaginäre Einheit, unendlich |
| `u(t)`, `u[n]` | fest vorgegebenes Signal (kein Eingang), z. B. `x(t)·u(t)` → linear, zeitvariant |

Typische Beispielsysteme sind als Knöpfe hinterlegt.
Selbsttest mit 30 Systemen: `python lzi_linearitaet_zeitinvarianz.py --test`.
### Diskrete Faltung – Faltungssumme (`fal_faltungssumme.py`)

![Diskrete Faltung am Beispiel zweier Würfel](bilder/fal_faltungssumme.png)

Die Verteilung der Augensumme $S = X + Y$ zweier fairer Würfel ist die diskrete Faltung der
Einzelverteilungen:

$$
P(S = n) = \sum_{k=1}^{6} P(X = k)\, P(Y = n-k) = (P_X \ast P_Y)[n]
$$

Links steht immer die 6×6-Tabelle aller Paare; sie markiert farbig, was die Schritt-Karte unter
dem Mauszeiger gerade macht. Rechts die Schritte untereinander:

1. Einzelverteilungen $P(X = k)$ und $P(Y = k)$ mit je $\tfrac{1}{6}$
2. Spiegeln $P(Y = k) \to P(Y = -k)$: die Würfelreihe läuft rückwärts (Regler 0 … 100 %)
3. Verschieben um $n$: die gespiegelte Reihe gleitet an Würfel 1 vorbei
4. Multiplizieren $P(X = k)\, P(Y = n-k)$ für jedes Paar, das übereinander steht
5. Summieren: laufende Summe über $k$, Endwert z. B. $P(S = 7) = \tfrac{6}{36}$
6. Ergebnis: Dreiecksverteilung von 2 bis 12
7. Würfeln: Simulation mit echten Zufallswürfen, Vergleich mit der exakten Verteilung

Alle $n$-Regler sind gekoppelt, „Abspielen“ lässt $n$ durchlaufen, Anzeige wahlweise als Bruch
oder Dezimalzahl.

Im Reiter **„Eigene Würfel“** lassen sich bis zu 8 Würfe $X_1, \dots, X_m$ selbst eingeben: Werte $k$
sind ganze Zahlen (auch 0 oder negativ), Wahrscheinlichkeiten exakt als Bruch wie `1/6`.
Vorlagen: fairer Würfel mit $N$ Seiten, Münze 0/1, gezinkter Würfel; „Gewichte normieren“ teilt
z. B. `1, 1, 2` durch die Summe. Das Ergebnis jeder Faltung ist wieder eine Verteilung und wird
mit dem nächsten Wurf gefaltet:

$$
P(S_m = n) = \sum_k P(S_{m-1} = k)\, P(X_m = n-k), \qquad S_1 = X_1
$$

Jeder Schritt bekommt eine Karte mit Tabelle, Stabdiagramm und der ausgeschriebenen Summe, z. B.
$P(S_3 = 10) = \tfrac{3}{36}\cdot\tfrac{1}{6} + \dots = \tfrac{27}{216}$. Die letzte Karte zeigt
das Endergebnis mit $\sum = 1$ und dem Erwartungswert.

Selbsttest gegen die exakten Werte: `python fal_faltungssumme.py --test`.

### FAL – Zeitkontinuierliche Faltung – Faltungsintegral (`fal_faltungsintegral.py`)

![Faltungsintegral: Integration und Ergebnis](bilder/fal_faltungsintegral.png)

Visualisiert die Faltung

$$
y(t) = (x \ast h)(t) = \int_{-\infty}^{\infty} x(\tau)\, h(t-\tau)\, \mathrm{d}\tau
$$

in sechs Schritten untereinander, jeder mit eigenem Schieberegler:

1. Ausgangsfunktionen $x(t)$ und $h(t)$ (Regler: Zeitbereich)
2. Spiegelung $h(\tau) \to h(-\tau)$ (Regler: 0 … 100 %)
3. Verschiebung um $t$: $h(-\tau) \to h(t-\tau)$
4. Multiplikation $x(\tau)\, h(t-\tau)$
5. Integration – positive und negative Fläche, laufendes Integral
6. Ergebnis $y(t)$

Die $t$-Regler sind gekoppelt, „Abspielen“ animiert $t$. Dirac-Impulse werden als Pfeile
gezeichnet, die Pfeilhöhe ist das Gewicht.

### FOR – Fourierreihen (`for_fourierreihen.py`)

![Fourierreihen: rotierende Zeiger, Teilsumme und Koeffizientenrechnung](bilder/for_zeiger.png)

Zerlegt ein periodisches Signal in seine Fourierreihe

$$
x(t) = \sum_{k=-\infty}^{\infty} X_k\, e^{\mathrm{j} k \omega_0 t},
\qquad
X_k = \frac{1}{T} \int_{T} x(t)\, e^{-\mathrm{j} k \omega_0 t}\, \mathrm{d}t
$$

und baut sie Summand für Summand auf – als rotierende Zeiger in der komplexen Ebene und als
Teilsumme $S_N(t)$ im Zeitbereich. Darunter wird für den jeweils neuesten Summanden $k = N$
vorgerechnet, wie $c_N$ entsteht und warum manche Zeiger wegfallen.

Der Reiter „Reell – Rechenweg“ rechnet die reelle Fourierreihe mit SymPy allgemein aus:
Ansatz, Symmetrie, Stammfunktion, Grenzen einsetzen, Vereinfachen mit $\sin(k\pi) = 0$ und
$\cos(k\pi) = (-1)^k$, Fallunterscheidung gerade/ungerade und die fertige Reihe. Eine Tabelle
vergleicht die Formel mit den numerischen Koeffizienten.

![Fourierreihen: reeller Rechenweg](bilder/for_rechenweg.png)

## Eingabe

| Funktion | Bedeutung |
|---|---|
| `rect(t)` | Rechteck: $1$ für $\lvert t \rvert < \tfrac{1}{2}$ |
| `tri(t)` | Dreieck: $1 - \lvert t \rvert$ für $\lvert t \rvert < 1$ |
| `sinc(t)` | $\dfrac{\sin(\pi t)}{\pi t}$ |
| `σ(t)` / `sigma(t)` | Sprungfunktion: $1$ für $t \ge 0$ |
| `δ(t)` / `delta(t)` | Dirac-Impuls |
| `sgn(t)` | Vorzeichenfunktion |

Außerdem `sin`, `cos`, `tan`, `arcsin`, `arccos`, `arctan`, `sinh`, `cosh`, `tanh`, `exp`, `ln`,
`log`, `√`, `|…|` sowie die Konstanten `π` und `e`. Malpunkte dürfen fehlen (`2t`, `3sin(t)`),
offene Klammern am Ende werden automatisch geschlossen.

Beispiele: `rect(t/2)`, `e^(-t)σ(t)`, `2tri(t-1)`, `δ(t)+0.5δ(t-2)`, `sin(2πt)σ(t)`

## Installation und Start

Benötigt Python 3 mit Tkinter (unter Windows dabei). Ausführlich, z. B. für einzelne Programme:

```bash
pip install -r requirements.txt
python start.py              # Startseite mit allen Themen

# oder einzeln:
python vss_verschiebung_skalierung.py
python lzi_linearitaet_zeitinvarianz.py
python fal_faltungssumme.py
python fal_faltungsintegral.py
python for_fourierreihen.py
```

## Lizenz

MIT – siehe [LICENSE](LICENSE).
