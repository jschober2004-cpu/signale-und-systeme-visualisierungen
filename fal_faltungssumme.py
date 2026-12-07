"""
Diskrete Faltung – Faltungssumme am Beispiel von Würfelsummen

    P(S = n) = Σ_k  P(X = k) · P(Y = n − k)        (wie  y[n] = Σ_k x[k] · h[n − k])

Links steht die 6×6-Tabelle aller Würfelpaare. Sie bleibt immer sichtbar und
markiert farbig, was die Schritt-Karte unter dem Mauszeiger gerade macht.
Rechts wird die Faltung in Schritten untereinander aufgebaut:

    1  Einzelverteilungen       P(X = k), P(Y = k)
    2  Spiegeln                 P(Y = k) → P(Y = −k)      (Regler: 0 … 100 %)
    3  Verschieben um n         P(Y = n − k)              (Regler: n)
    4  Multiplizieren           P(X = k) · P(Y = n − k)   (Regler: n)
    5  Summieren                laufende Summe über k     (Regler: n)
    6  Ergebnis                 Histogramm P(S = n)       (Regler: n)
    7  Würfeln                  Simulation mit echten Zufallswürfen

Alle n-Regler sind gekoppelt; „Abspielen“ lässt n von 2 bis 12 laufen.

Reiter „Eigene Würfel“: links ein Editor pro Wurf X_i (Wert | Wahrscheinlichkeit,
exakt als Bruch), rechts pro Faltungsschritt eine Karte

    P(S_m = n) = Σ_k P(S_{m−1} = k) · P(X_m = n − k),    S_1 = X_1

und am Ende das Endergebnis mit Σ = 1 und Erwartungswert.

Start:       python fal_faltungssumme.py
Selbsttest:  python fal_faltungssumme.py --test
"""
from __future__ import annotations

import ctypes
import math
import sys
import tkinter as tk
from fractions import Fraction
from tkinter import ttk
from functools import reduce

import numpy as np

import fal_faltungsintegral as FR          # Design, Schieberegler, Tasten, Scroll-Bereich
from fal_faltungsintegral import (BG, BORDER, CARD, GRID, H_COL, MUTED, P_COL, PANEL, S_COL,  # noqa: E402
                             TEXT, UI, UI_SEMI, X_COL, Y_COL, KeyButton, ScrollFrame, Slider,
                             round_rect, tag)
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.path import Path  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator  # noqa: E402

INPUT_BG, N_COL = FR.INPUT_BG, FR.N_COL
from matplotlib.transforms import offset_copy  # noqa: E402

# --------------------------------------------------------------------------- #
#  Farben der Operationen (in Tabelle und Karten gleich)
# --------------------------------------------------------------------------- #
SPIEGEL_COL = "#C026D3"   # spiegeln       – fuchsia
SCHIEB_COL = "#0891B2"    # verschieben    – türkis
MULT_COL = P_COL          # multiplizieren – grün
SUM_COL = "#D97706"       # summieren      – bernstein
ERG_COL = Y_COL           # Ergebnis       – violett
SIM_COL = "#475569"       # Simulation     – schiefergrau

FARBE = {
    "einzel": S_COL, "spiegeln": SPIEGEL_COL, "verschieben": SCHIEB_COL,
    "multiplizieren": MULT_COL, "summieren": SUM_COL, "ergebnis": ERG_COL, "wuerfeln": SIM_COL,
}
HELL = {   # helle Füllfarben für die Tabellenfelder
    "spiegeln": ("#FAE8FF", "#F5D0FE"), "verschieben": "#ECFEFF", "multiplizieren": "#D1FAE5",
    "summieren": "#FEF3C7", "ergebnis": ("#F3E8FF", "#DDD6FE"),
}
FAINT = "#CBD5E1"


def px(v: float) -> int:
    return FR.px(v)


# --------------------------------------------------------------------------- #
#  Rechnung (exakt mit Brüchen)
# --------------------------------------------------------------------------- #
def faltung(p: dict, q: dict) -> dict:
    """Diskrete Faltung zweier Verteilungen – wörtlich die Faltungssumme

        P(S = n) = Σ_k p[k] · q[n − k]
    """
    nmin, nmax = min(p) + min(q), max(p) + max(q)
    return {n: sum((p[k] * q.get(n - k, 0) for k in p), Fraction(0))
            for n in range(nmin, nmax + 1)}


def fairer_wuerfel(seiten: int = 6) -> dict:
    return {k: Fraction(1, seiten) for k in range(1, seiten + 1)}


def _kgv(zahlen):
    return reduce(lambda a, b: a * b // math.gcd(a, b), zahlen, 1)


class FaltungsModell:
    """Augensumme S = X + Y zweier unabhängiger Zufallsgrößen mit ganzzahligen Werten."""

    def __init__(self, px_: dict, py_: dict):
        self.px = {k: Fraction(v) for k, v in sorted(px_.items())}
        self.py = {k: Fraction(v) for k, v in sorted(py_.items())}
        self.kx, self.ky = list(self.px), list(self.py)
        self.ps = faltung(self.px, self.py)
        self.nmin, self.nmax = min(self.ps), max(self.ps)
        # Gemeinsame Nenner für die Anzeige: 1/6 bei den Würfeln, x/36 bei Paaren und Summen
        self.nenner_x = _kgv(v.denominator for v in self.px.values())
        self.nenner_y = _kgv(v.denominator for v in self.py.values())
        self.nenner_s = _kgv([a.denominator * b.denominator // math.gcd(a.denominator, b.denominator)
                              for a in self.px.values() for b in self.py.values()]
                             + [v.denominator for v in self.ps.values()])
        # k-Achse, auf der die gespiegelte Reihe für alle n Platz hat
        self.kmin = min(self.nmin - max(self.ky), min(self.kx))
        self.kmax = max(self.nmax - min(self.ky), max(self.kx))
        self.pmax_s = max(self.ps.values())
        self.pmax_prod = max(a * b for a in self.px.values() for b in self.py.values())

    def produkte(self, n):
        """Alle Paare (k, n − k) mit Wahrscheinlichkeit ≠ 0 und ihr Produkt."""
        return [(k, n - k, self.px[k] * self.py[n - k]) for k in self.kx if (n - k) in self.py]

    def P(self, n):
        return self.ps.get(n, Fraction(0))

    def ziehen(self, rng, anzahl):
        xs = rng.choice(self.kx, size=anzahl, p=[float(v) for v in self.px.values()])
        ys = rng.choice(self.ky, size=anzahl, p=[float(v) for v in self.py.values()])
        return xs, ys


def fmt_p(p, nenner, dez=False):
    """Wahrscheinlichkeit als Bruch mit festem Nenner (6/36 statt 1/6) oder als Dezimalzahl."""
    p = Fraction(p)
    if dez:
        return "0" if p == 0 else f"{float(p):.4f}"
    if p == 0:
        return "0"
    if nenner % p.denominator == 0:
        return f"{p.numerator * (nenner // p.denominator)}/{nenner}"
    return f"{p.numerator}/{p.denominator}"


def tex_p(p, nenner, dez=False):
    s = fmt_p(p, nenner, dez)
    if "/" in s:
        a, b = s.split("/")
        return rf"\frac{{{a}}}{{{b}}}"
    return s


# --------------------------------------------------------------------------- #
#  Zeichen-Helfer
# --------------------------------------------------------------------------- #
def _rund_quadrat(r=0.3, n=7):
    pts = []
    for cx, cy, a0 in ((1 - r, 1 - r, 0), (-1 + r, 1 - r, 90), (-1 + r, -1 + r, 180),
                       (1 - r, -1 + r, 270)):
        for a in np.linspace(a0, a0 + 90, n):
            pts.append((cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a))))
    pts.append(pts[0])
    return Path(pts, [Path.MOVETO] + [Path.LINETO] * (len(pts) - 2) + [Path.CLOSEPOLY])


WUERFEL_MARKER = _rund_quadrat()
AUGEN = {
    1: [(0, 0)],
    2: [(-1, 1), (1, -1)],
    3: [(-1, 1), (0, 0), (1, -1)],
    4: [(-1, 1), (1, 1), (-1, -1), (1, -1)],
    5: [(-1, 1), (1, 1), (0, 0), (-1, -1), (1, -1)],
    6: [(-1, 1), (1, 1), (-1, 0), (1, 0), (-1, -1), (1, -1)],
}


def zeichne_wuerfel(ax, xs, ys, augen, groesse, farbe, voll=True, alpha=1.0, z=6, dy_pt=0.0):
    """Würfel als Marker zeichnen – sie bleiben quadratisch, egal wie die Achse skaliert ist.

    groesse: Kantenlänge in Punkt,  dy_pt: Versatz nach oben in Punkt.
    """
    if not len(xs):
        return
    fig = ax.figure
    basis = offset_copy(ax.transData, fig=fig, x=0, y=dy_pt, units="points")
    fc, pc = (farbe, "white") if voll else ("white", farbe)
    ax.plot(xs, ys, ls="none", marker=WUERFEL_MARKER, ms=groesse, mfc=fc, mec=farbe,
            mew=max(1.2, groesse / 20), alpha=alpha, zorder=z, transform=basis, clip_on=False)
    d = groesse * 0.25
    pos = {}
    for x, y, a in zip(xs, ys, augen):
        if a in AUGEN:
            for dx, dy in AUGEN[a]:
                pos.setdefault((dx, dy), []).append((x, y))
        else:
            ax.text(x, y, str(a), transform=basis, ha="center", va="center", color=pc,
                    fontsize=groesse * 0.42, fontweight="bold", zorder=z + 1, alpha=alpha,
                    clip_on=False)
    for (dx, dy), pts in pos.items():
        tr = offset_copy(ax.transData, fig=fig, x=dx * d, y=dy * d + dy_pt, units="points")
        xx, yy = zip(*pts)
        ax.plot(xx, yy, ls="none", marker="o", ms=groesse * 0.17, mfc=pc, mec=pc, mew=0,
                alpha=alpha, zorder=z + 1, transform=tr, clip_on=False)


def wuerfel_groesse(ax, dx=1.0, dy=None, anteil=0.8, max_pt=40.0):
    """Würfelgröße (Punkt), sodass ein Würfel dx Einheiten breit / dy Einheiten hoch Platz hat."""
    bb = ax.bbox
    x0, x1 = ax.get_xlim()
    u = bb.width / max(abs(x1 - x0), 1e-9) * dx
    if dy is not None:
        y0, y1 = ax.get_ylim()
        u = min(u, bb.height / max(abs(y1 - y0), 1e-9) * dy)
    return float(max(6.0, min(u * anteil * 72.0 / ax.figure.dpi, max_pt)))


def achse(ax, xlabel=None, y=True, null=True):
    ax.set_facecolor(CARD)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(FAINT)
    if not y:
        ax.spines["left"].set_visible(False)
        ax.set_yticks([])
    ax.tick_params(colors=MUTED, labelsize=9, length=3, width=0.8, color=FAINT)
    ax.grid(True, axis="y", color=GRID, lw=0.9)
    ax.set_axisbelow(True)
    if null:
        ax.axhline(0, color="#94A3B8", lw=1.0, zorder=1)
    if xlabel:
        ax.set_xlabel(xlabel, loc="right", color=MUTED, fontsize=12, labelpad=0)


def p_ticks(ax, werte, nenner, dez):
    ax.yaxis.set_major_locator(FixedLocator([float(w) for w in werte]))
    ax.yaxis.set_major_formatter(FuncFormatter(
        lambda v, _: fmt_p(Fraction(v).limit_denominator(100000), nenner, dez)))


def vielfache(pmax, nenner, max_ticks=7):
    c = int(round(pmax * nenner))
    step = max(1, math.ceil(c / (max_ticks - 1)))
    return [Fraction(i, nenner) for i in range(0, c + 1, step)]


def mische(c1, c2, t):
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02X}" for x, y in zip(a, b))


# --------------------------------------------------------------------------- #
#  Schritt-Karten
# --------------------------------------------------------------------------- #
class Karte:
    num, title, desc = 0, "", ""
    schritt = "einzel"
    plot_h = 230
    ncols = 1
    margins = (62, 24, 14, 44)      # links, rechts, oben, unten (px)
    legend = ()
    regler = True
    regler_label = "Summe  n"

    def __init__(self, tab, parent):
        self.tab, self.dirty = tab, True
        self.accent = FARBE[self.schritt]
        f = self.frame = tk.Frame(parent, bg=CARD, highlightthickness=px(2),
                                  highlightbackground=BORDER, highlightcolor=BORDER)
        head = tk.Frame(f, bg=CARD)
        head.pack(fill="x", padx=px(20), pady=(px(16), px(2)))
        b = tk.Canvas(head, width=px(36), height=px(36), bg=CARD, highlightthickness=0)
        b.create_oval(px(1), px(1), px(35), px(35), fill=self.accent, outline="")
        b.create_text(px(18), px(18), text=str(self.num), fill="white", font=(UI, 13, "bold"))
        b.pack(side="left", anchor="n")
        right = tk.Frame(head, bg=CARD)
        right.pack(side="right", anchor="n")
        tx = tk.Frame(head, bg=CARD)
        tx.pack(side="left", fill="x", expand=True, padx=(px(12), px(10)))
        tk.Label(tx, text=self.title, font=(UI_SEMI, 14), fg=TEXT, bg=CARD,
                 anchor="w").pack(fill="x")
        self.desc_lbl = tk.Label(tx, text=self.desc, font=(UI, 10), fg=MUTED, bg=CARD,
                                 anchor="w", justify="left")
        self.desc_lbl.pack(fill="x")
        tx.bind("<Configure>", lambda e: self.desc_lbl.configure(wraplength=max(e.width - 4, 50)))
        self.info = tk.Label(right, text="", font=(UI_SEMI, 13), fg=self.accent, bg=CARD)
        self.info.pack(anchor="e")
        if self.legend:
            lg = tk.Frame(right, bg=CARD)
            lg.pack(anchor="e", pady=(px(2), 0))
            for color, text, dashed in self.legend:
                c = tk.Canvas(lg, width=px(24), height=px(12), bg=CARD, highlightthickness=0)
                kw = dict(dash=(4, 3)) if dashed else {}
                c.create_line(px(2), px(6), px(22), px(6), fill=color, width=px(3), **kw)
                c.pack(side="left", padx=(px(12), px(4)))
                tk.Label(lg, text=text, font=(UI, 10), fg=TEXT, bg=CARD).pack(side="left")

        self.fig = Figure(figsize=(9, px(self.plot_h) / FR.DPI), dpi=FR.DPI, facecolor=CARD)
        self.canvas = FigureCanvasTkAgg(self.fig, master=f)
        w = self.canvas.get_tk_widget()
        w.configure(height=px(self.plot_h), highlightthickness=0, bg=CARD)
        w.pack(fill="x", padx=px(6))
        self.canvas.mpl_connect("resize_event", lambda e: self.render())

        self.slider = None
        if self.regler:
            row = tk.Frame(f, bg=CARD)
            row.pack(fill="x", padx=px(20), pady=(px(4), px(16)))
            spec = self.slider_spec()
            tk.Label(row, text=self.regler_label, font=(UI_SEMI, 10), fg=TEXT, bg=CARD,
                     width=13, anchor="w").pack(side="left")
            self.value_lbl = tk.Label(row, text="", font=("Consolas", 12, "bold"),
                                      fg=self.accent, bg=CARD, width=9, anchor="e")
            self.value_lbl.pack(side="right")
            self.slider = Slider(row, spec["frm"], spec["to"], spec["value"],
                                 command=self.on_slider, color=self.accent, resolution=spec["res"])
            self.slider.pack(side="left", fill="x", expand=True, padx=px(10))
            self.show_value(spec["value"])
        self.extra(f)

    # -- Hooks ---------------------------------------------------------------
    def slider_spec(self):
        m = self.tab.model
        return dict(frm=m.nmin, to=m.nmax, value=self.tab.n, res=1)

    def on_slider(self, v):
        self.tab.set_n(int(round(v)), source=self)

    def show_value(self, v):
        self.value_lbl.config(text=f"n = {int(round(v))}")

    def extra(self, f):
        pass

    def zeichne(self):
        raise NotImplementedError

    # -- Hilfen --------------------------------------------------------------
    def render(self):
        self.fig.clear()
        self.zeichne()
        self.dirty = False
        self.canvas.draw_idle()

    def set_aktiv(self, on):
        c = self.accent if on else BORDER
        self.frame.configure(highlightbackground=c, highlightcolor=c)

    def neue_achsen(self):
        axs = self.fig.subplots(1, self.ncols)
        self._margins()
        return axs

    def _margins(self):
        w, h = self.fig.get_size_inches() * self.fig.dpi
        if w < 50 or h < 30:
            return
        l, r, t, b = self.margins
        kw = dict(left=px(l) / w, right=1 - px(r) / w, top=1 - px(t) / h, bottom=px(b) / h)
        if self.ncols > 1:
            gap = px(70)
            axw = (w * (kw["right"] - kw["left"]) - gap * (self.ncols - 1)) / self.ncols
            kw["wspace"] = gap / max(axw, 1)
        self.fig.subplots_adjust(**kw)

    def k_achse(self, ax):
        m = self.tab.model
        ax.set_xlim(m.kmin - 0.8, m.kmax + 0.8)
        ax.set_xticks(range(m.kmin, m.kmax + 1))


class EinzelKarte(Karte):
    num, title = 1, "Einzelverteilungen   P(X = k)  und  P(Y = k)"
    desc = ("Ein fairer Würfel zeigt jede Augenzahl mit derselben Wahrscheinlichkeit 1/6. "
            "Das sind die beiden „Signale“ der Faltung:  x[k] = P(X = k)  und  h[k] = P(Y = k).")
    schritt = "einzel"
    ncols = 2
    regler = False
    plot_h = 220

    def zeichne(self):
        m, dez = self.tab.model, self.tab.dez
        axs = self.neue_achsen()
        for ax, p, farbe, name, nen in ((axs[0], m.px, X_COL, "X", m.nenner_x),
                                        (axs[1], m.py, H_COL, "Y", m.nenner_y)):
            ks, ps = list(p), [float(v) for v in p.values()]
            pmax = max(ps)
            achse(ax, "$k$")
            ax.set_xlim(min(ks) - 0.8, max(ks) + 0.8)
            ax.set_ylim(0, pmax * 2.35)
            ax.set_xticks(ks)
            p_ticks(ax, [0, max(p.values())], nen, dez)
            ax.vlines(ks, 0, ps, color=farbe, lw=3, zorder=4)
            g = wuerfel_groesse(ax, 1.0, pmax * 0.75)
            zeichne_wuerfel(ax, ks, ps, ks, g, farbe, voll=True, dy_pt=g * 0.5 + 1.5)
            tag(ax, rf"$P({name}=k)$", farbe)
        self.info.config(text=f"je {fmt_p(m.px[m.kx[0]], m.nenner_x, dez)}")


class SpiegelKarte(Karte):
    num, title = 2, "Spiegeln   P(Y = k)  →  P(Y = −k)"
    desc = ("Würfel 2 wird an k = 0 gespiegelt: Augenzahl j steht danach bei −j, die Reihe läuft "
            "also rückwärts (6 … 1). Das entspricht  h[k] → h[−k]  beim Faltungsintegral.")
    schritt = "spiegeln"
    regler_label = "Spiegelung"
    legend = ((H_COL, "Würfel 2  P(Y = k)", True), (H_COL, "gespiegelt  P(Y = −k)", False))

    def slider_spec(self):
        return dict(frm=0, to=1, value=self.tab.alpha, res=0.01)

    def on_slider(self, v):
        self.tab.set_alpha(v)

    def show_value(self, v):
        self.value_lbl.config(text=f"{round(v * 100):d} %")

    def zeichne(self):
        m, a = self.tab.model, self.tab.alpha
        ky = m.ky
        M = max(abs(k) for k in ky)
        ax = self.neue_achsen()
        achse(ax, "$k$", y=False, null=False)
        ax.set_xlim(-M - 0.9, M + 0.9)
        ax.set_ylim(-0.25, 2.3)
        ax.set_xticks(range(-M, M + 1))
        ax.axvline(0, color=SPIEGEL_COL, lw=1.4, ls=(0, (4, 3)), alpha=0.7, zorder=1)
        ax.text(0.08, 2.25, "Spiegelachse  k = 0", ha="left", va="top", color=SPIEGEL_COL,
                fontsize=9)
        y0, hub = 0.42, 1.3
        g = wuerfel_groesse(ax, 1.0, 0.7)
        zeichne_wuerfel(ax, ky, [y0] * len(ky), ky, g, H_COL, voll=False, alpha=0.22, z=3)
        zeichne_wuerfel(ax, [-k for k in ky], [y0] * len(ky), ky, g, H_COL, voll=False,
                        alpha=0.22, z=3)
        phi = math.pi * a
        th = np.linspace(0, phi, 40)
        for k in ky:
            ax.plot(k * np.cos(th), y0 + hub * abs(k) / M * np.sin(th), color=H_COL, lw=1,
                    alpha=0.35, ls=":", zorder=2)
        xs = [k * math.cos(phi) for k in ky]
        ys = [y0 + hub * abs(k) / M * math.sin(phi) for k in ky]
        zeichne_wuerfel(ax, xs, ys, ky, g, H_COL, voll=True)
        tag(ax, r"$P(Y=k)\;\rightarrow\;P(Y=-k)$", SPIEGEL_COL)
        self.info.config(text=f"{round(a * 100)} % gespiegelt")


class SchiebKarte(Karte):
    num, title = 3, "Verschieben um n   P(Y = −k)  →  P(Y = n − k)"
    desc = ("Die gespiegelte Reihe gleitet um n nach rechts. Übereinander stehen genau die Paare "
            "(k, n − k), deren Augensumme n ist – in der Tabelle links ist das eine Gegendiagonale.")
    schritt = "verschieben"
    plot_h = 250
    legend = ((X_COL, "Würfel 1  P(X = k)", False), (H_COL, "Würfel 2  P(Y = n − k)", False))

    def zeichne(self):
        m, n = self.tab.model, self.tab.n
        ax = self.neue_achsen()
        achse(ax, "$k$", y=False, null=False)
        self.k_achse(ax)
        ax.set_ylim(-1.05, 1.75)
        paare = m.produkte(n)
        on = {k for k, _, _ in paare}
        for k in on:
            ax.axvspan(k - 0.47, k + 0.47, color=SCHIEB_COL, alpha=0.12, lw=0, zorder=1)
        g = wuerfel_groesse(ax, 1.0, 0.85)
        xa = [k for k in m.kx if k in on]
        xb = [k for k in m.kx if k not in on]
        zeichne_wuerfel(ax, xa, [1] * len(xa), xa, g, X_COL, voll=True)
        zeichne_wuerfel(ax, xb, [1] * len(xb), xb, g, X_COL, voll=False, alpha=0.45)
        ya = [j for j in m.ky if n - j in on]
        yb = [j for j in m.ky if n - j not in on]
        zeichne_wuerfel(ax, [n - j for j in ya], [0] * len(ya), ya, g, H_COL, voll=True)
        zeichne_wuerfel(ax, [n - j for j in yb], [0] * len(yb), yb, g, H_COL, voll=False,
                        alpha=0.45)
        c0 = -sum(m.ky) / len(m.ky)
        ax.annotate("", xy=(c0 + n, -0.75), xytext=(c0, -0.75),
                    arrowprops=dict(arrowstyle="-|>", color=SCHIEB_COL, lw=1.8, shrinkA=0,
                                    shrinkB=0, mutation_scale=14))
        ax.plot([c0], [-0.75], "o", color=SCHIEB_COL, ms=4)
        ax.text(c0 + n / 2, -0.66, f"verschoben um n = {n}", ha="center", va="bottom",
                color=SCHIEB_COL, fontsize=9)
        tag(ax, rf"$n = {n}$", SCHIEB_COL)
        self.info.config(text=f"{len(paare)} Paare übereinander")


class MultKarte(Karte):
    num, title = 4, "Multiplizieren   P(X = k) · P(Y = n − k)"
    desc = ("Für jedes Paar, das übereinander steht, werden die beiden Wahrscheinlichkeiten "
            "multipliziert (die Würfel sind unabhängig). Wo nichts übereinander steht, ist das "
            "Produkt 0.")
    schritt = "multiplizieren"
    ncols = 2
    legend = ((X_COL, "P(X = k)", False), (H_COL, "P(Y = n − k)", False),
              (MULT_COL, "Produkt", False))

    def zeichne(self):
        m, n, dez = self.tab.model, self.tab.n, self.tab.dez
        a, b = self.neue_achsen()
        paare = m.produkte(n)
        on = [k for k, _, _ in paare]
        for ax in (a, b):
            achse(ax, "$k$")
            self.k_achse(ax)
            for k in on:
                ax.axvspan(k - 0.47, k + 0.47, color=SCHIEB_COL, alpha=0.08, lw=0, zorder=1)
        pm = float(max(max(m.px.values()), max(m.py.values())))
        a.set_ylim(0, pm * 1.5)
        p_ticks(a, [0, max(m.px.values())], m.nenner_x, dez)
        a.vlines([k - 0.13 for k in m.kx], 0, [float(v) for v in m.px.values()], color=X_COL,
                 lw=3, zorder=4)
        a.vlines([n - j + 0.13 for j in m.ky], 0, [float(v) for v in m.py.values()],
                 color=H_COL, lw=3, zorder=4)
        tag(a, rf"$P(X=k)\ \ \mathrm{{und}}\ \ P(Y={n}-k)$", S_COL)

        b.set_ylim(0, float(m.pmax_prod) * 1.6)
        p_ticks(b, [0, m.pmax_prod], m.nenner_s, dez)
        vs = [float(v) for _, _, v in paare]
        b.vlines(on, 0, vs, color=MULT_COL, lw=3.2, zorder=4)
        b.plot(on, vs, "o", color=MULT_COL, ms=7, mec="white", mew=1.5, zorder=5)
        werte = {v for _, _, v in paare}
        if len(werte) == 1:      # alle Produkte gleich → eine Beschriftung über der Gruppe
            b.annotate(f"je {fmt_p(paare[0][2], m.nenner_s, dez)}", xy=(sum(on) / len(on), vs[0]),
                       xytext=(0, 8), textcoords="offset points", ha="center", va="bottom",
                       color=MULT_COL, fontsize=9, fontweight="bold")
        else:
            for k, _, v in paare:
                b.annotate(fmt_p(v, m.nenner_s, dez), xy=(k, float(v)), xytext=(0, 6),
                           textcoords="offset points", ha="center", va="bottom", rotation=90,
                           color=MULT_COL, fontsize=8, fontweight="bold")
        tag(b, rf"$P(X=k)\cdot P(Y={n}-k)$", MULT_COL)
        if len(werte) == 1:
            self.info.config(text=f"{len(paare)} × {fmt_p(paare[0][2], m.nenner_s, dez)}")
        else:
            self.info.config(text=f"{len(paare)} Produkte")


class SumKarte(Karte):
    num, title = 5, "Summieren   Σₖ P(X = k) · P(Y = n − k)"
    desc = ("Die Produkte werden über alle k addiert. Die Treppe zeigt die laufende Summe – "
            "ihr Endwert ist die gesuchte Wahrscheinlichkeit P(S = n).")
    schritt = "summieren"
    legend = ((SUM_COL, "Produkte", False), (SUM_COL, "laufende Summe", False))

    def zeichne(self):
        m, n, dez = self.tab.model, self.tab.n, self.tab.dez
        ax = self.neue_achsen()
        achse(ax, "$k$")
        self.k_achse(ax)
        ax.set_ylim(0, float(m.pmax_s) * 1.4)
        p_ticks(ax, vielfache(m.pmax_s, m.nenner_s), m.nenner_s, dez)
        paare = m.produkte(n)
        ks = [k for k, _, _ in paare]
        ax.bar(ks, [float(v) for _, _, v in paare], width=0.5, color=SUM_COL, alpha=0.3,
               zorder=3, lw=0)
        xs, cum, s = list(range(m.kmin, m.kmax + 1)), [], Fraction(0)
        prod = {k: v for k, _, v in paare}
        for k in xs:
            s += prod.get(k, 0)
            cum.append(float(s))
        ax.step(xs, cum, where="post", color=SUM_COL, lw=2.6, zorder=5)
        ax.plot(ks, [cum[xs.index(k)] for k in ks], "o", color=SUM_COL, ms=6, mec="white",
                mew=1.5, zorder=6)
        P = m.P(n)
        ax.axhline(float(P), color=SUM_COL, lw=1, ls=(0, (3, 3)), alpha=0.6, zorder=2)
        ax.annotate(f"P(S = {n}) = {fmt_p(P, m.nenner_s, dez)}", xy=(m.kmax + 0.8, float(P)),
                    xytext=(-4, 4), textcoords="offset points", ha="right", va="bottom",
                    color=SUM_COL, fontsize=10, fontweight="bold")
        terme = [tex_p(v, m.nenner_s, dez) for _, _, v in paare]
        if len(terme) > 7:
            terme = terme[:3] + [r"\dots"] + terme[-2:]
        mitte = " + ".join(terme) + " = " if len(paare) > 1 else ""
        tag(ax, rf"$P(S={n}) = {mitte}{tex_p(P, m.nenner_s, dez)}$", SUM_COL)
        self.info.config(text=f"P(S = {n}) = {fmt_p(P, m.nenner_s, dez)}")


class ErgebnisKarte(Karte):
    num, title = 6, "Ergebnis   P(S = n)"
    desc = ("Jede Summe n liefert einen Balken. Zusammen ergibt sich die Dreiecksverteilung "
            "von 2 bis 12 – am wahrscheinlichsten ist n = 7 mit 6 von 36 Paaren.")
    schritt = "ergebnis"
    plot_h = 260

    def zeichne(self):
        m, n, dez = self.tab.model, self.tab.n, self.tab.dez
        ax = self.neue_achsen()
        achse(ax, "$n$")
        ns = list(range(m.nmin, m.nmax + 1))
        vs = [float(m.P(k)) for k in ns]
        ax.set_xlim(m.nmin - 0.7, m.nmax + 0.7)
        ax.set_xticks(ns)
        ax.set_ylim(0, float(m.pmax_s) * 1.35)
        p_ticks(ax, vielfache(m.pmax_s, m.nenner_s), m.nenner_s, dez)
        fc = [to_rgba(ERG_COL, 0.28 if k < n else 1.0 if k == n else 0.0) for k in ns]
        ec = [to_rgba(ERG_COL, 1.0 if k <= n else 0.35) for k in ns]
        ax.bar(ns, vs, width=0.72, color=fc, edgecolor=ec, linewidth=1.3, zorder=3)
        for k, v in zip(ns, vs):
            if k <= n:
                ax.annotate(fmt_p(m.P(k), m.nenner_s, dez), xy=(k, v), xytext=(0, 4),
                            textcoords="offset points", ha="center", va="bottom", color=ERG_COL,
                            fontsize=9 if k == n else 8,
                            fontweight="bold" if k == n else "normal")
        P = m.P(n)
        tag(ax, rf"$P(S={n}) = {tex_p(P, m.nenner_s, dez)}$", ERG_COL)
        self.info.config(text=f"P(S = {n}) = {fmt_p(P, m.nenner_s, dez)}")


class SimKarte(Karte):
    num, title = 7, "Würfeln   –   Simulation"
    desc = ("Echte Zufallswürfe mit zwei Würfeln. Je mehr Würfe, desto genauer nähern sich die "
            "relativen Häufigkeiten der berechneten Verteilung an.")
    schritt = "wuerfeln"
    regler = False
    plot_h = 250
    legend = ((SIM_COL, "relative Häufigkeit", False), (ERG_COL, "exakt berechnet", True))

    def extra(self, f):
        row = tk.Frame(f, bg=CARD)
        row.pack(fill="x", padx=px(20), pady=(px(6), px(16)))
        tk.Label(row, text="Würfeln", font=(UI_SEMI, 10), fg=TEXT, bg=CARD, width=13,
                 anchor="w").pack(side="left")
        for anz in (1, 10, 100, 1000, 10000):
            KeyButton(row, f"{anz:,}×".replace(",", "."), lambda a=anz: self.tab.wuerfeln(a),
                      kind="chip", width=86, height=36, font=(UI, 10), bg=CARD).pack(
                side="left", padx=px(3))
        KeyButton(row, "Zurücksetzen", self.tab.sim_reset, kind="clr", width=120, height=36,
                  font=(UI, 10), bg=CARD).pack(side="right", padx=px(3))

    def zeichne(self):
        t = self.tab
        m, dez = t.model, t.dez
        ax = self.neue_achsen()
        achse(ax, "$n$")
        ns = list(range(m.nmin, m.nmax + 1))
        vs = [float(m.P(k)) for k in ns]
        N = int(t.sim.sum())
        rel = []
        for k in ns:
            c = sum(int(t.sim[a, b]) for a, i in enumerate(m.kx) for b, j in enumerate(m.ky)
                    if i + j == k)
            rel.append(c / N if N else 0.0)
        ax.set_xlim(m.nmin - 0.7, m.nmax + 0.7)
        ax.set_xticks(ns)
        top = max(float(m.pmax_s), max(rel)) * 1.35
        ax.set_ylim(0, top)
        p_ticks(ax, vielfache(Fraction(top / 1.1).limit_denominator(m.nenner_s), m.nenner_s),
                m.nenner_s, dez)
        ax.bar(ns, rel, width=0.72, color=SIM_COL, alpha=0.5, zorder=3, lw=0)
        ax.plot(ns, vs, color=ERG_COL, lw=1.2, ls=(0, (3, 3)), alpha=0.6, zorder=4)
        bw = wuerfel_groesse(ax, 0.72, anteil=1.0, max_pt=60)
        ax.plot(ns, vs, ls="none", marker="_", ms=bw, mew=3, color=ERG_COL, zorder=5)
        if t.letzter is not None:
            i, j = t.letzter
            txt = f"Letzter Wurf:  {i} + {j} = {i + j}"
        else:
            txt = "Noch nicht gewürfelt – unten einen Knopf wählen"
        tag(ax, txt, SIM_COL)
        if N:
            fehler = max(abs(r - v) for r, v in zip(rel, vs))
            self.info.config(text=f"{N:,} Würfe   ·   größte Abweichung {fehler:.4f}"
                             .replace(",", "."))
        else:
            self.info.config(text="0 Würfe")


# --------------------------------------------------------------------------- #
#  Tabelle aller Paare (links, immer sichtbar)
# --------------------------------------------------------------------------- #
class TabellenPanel:
    def __init__(self, tab, parent):
        self.tab = tab
        m = tab.model
        p = self.frame = tk.Frame(parent, bg=PANEL)
        tk.Label(p, text=f"TABELLE ALLER {len(m.kx) * len(m.ky)} PAARE", font=(UI_SEMI, 9),
                 fg=MUTED, bg=PANEL, anchor="w").pack(fill="x", padx=px(20), pady=(px(16), 0))

        # --- unten: Regler und Knöpfe (zuerst packen, damit sie immer Platz haben)
        knoepfe = tk.Frame(p, bg=PANEL)
        knoepfe.pack(side="bottom", fill="x", padx=px(18), pady=(px(4), px(18)))
        self.play_btn = KeyButton(knoepfe, "▶   Abspielen", tab.toggle_play, kind="enter",
                                  width=150, height=40, font=(UI_SEMI, 11), bg=PANEL)
        self.play_btn.pack(side="left")
        self.dez_btn = KeyButton(knoepfe, "Anzeige:  Brüche", tab.toggle_dez, kind="chip",
                                 width=170, height=40, font=(UI, 10), bg=PANEL)
        self.dez_btn.pack(side="right")

        row = tk.Frame(p, bg=PANEL)
        row.pack(side="bottom", fill="x", padx=px(20), pady=(px(6), 0))
        tk.Label(row, text="Summe  n", font=(UI_SEMI, 10), fg=TEXT, bg=PANEL).pack(side="left")
        self.n_lbl = tk.Label(row, text="", font=("Consolas", 12, "bold"), fg=ERG_COL, bg=PANEL,
                              width=7, anchor="e")
        self.n_lbl.pack(side="right")
        self.slider = Slider(row, m.nmin, m.nmax, tab.n, command=lambda v: tab.set_n(
            int(round(v)), source=self), color=ERG_COL, resolution=1, bg=PANEL)
        self.slider.pack(side="left", fill="x", expand=True, padx=px(10))
        tk.Label(p, text="Alle n-Regler sind gekoppelt", font=(UI, 9), fg=MUTED, bg=PANEL,
                 anchor="w").pack(side="bottom", fill="x", padx=px(20))

        self.erg = tk.Label(p, text="", font=(UI_SEMI, 14), bg=PANEL, anchor="w", justify="left")
        self.erg.pack(side="bottom", fill="x", padx=px(20), pady=(px(2), px(8)))
        self.cap = tk.Label(p, text="", font=(UI, 10), fg=S_COL, bg=PANEL, anchor="w",
                            justify="left")
        self.cap.pack(side="bottom", fill="x", padx=px(20))
        self.schritt_lbl = tk.Label(p, text="", font=(UI_SEMI, 10), bg=PANEL, anchor="w")
        self.schritt_lbl.pack(side="bottom", fill="x", padx=px(20), pady=(px(6), px(2)))

        self.c = tk.Canvas(p, bg=PANEL, highlightthickness=0)
        self.c.pack(fill="both", expand=True, padx=px(10), pady=px(4))
        self.c.bind("<Configure>", lambda e: self.zeichne())
        p.bind("<Configure>", lambda e: (self.cap.configure(wraplength=max(e.width - px(40), 80)),
                                         self.erg.configure(wraplength=max(e.width - px(40), 80))))
        self.show_n(tab.n)

    def show_n(self, n):
        self.n_lbl.config(text=f"n = {n}")

    # ---------------------------------------------------------------- Zeichnen
    def _wuerfel(self, cx, cy, s, a, farbe, voll):
        c = self.c
        round_rect(c, cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2, s * 0.22,
                   fill=farbe if voll else "white", outline=farbe, width=max(1.5, s / 22))
        pc = "white" if voll else farbe
        if a in AUGEN:
            r, d = s * 0.085, s * 0.25
            for dx, dy in AUGEN[a]:
                x, y = cx + dx * d, cy - dy * d
                c.create_oval(x - r, y - r, x + r, y + r, fill=pc, outline="")
        else:
            c.create_text(cx, cy, text=str(a), fill=pc, font=(UI_SEMI, -int(s * 0.45)))

    def _zelle(self, i, j, a, b):
        """Aussehen eines Feldes (Würfel 1 = i, Würfel 2 = j) im aktuellen Schritt."""
        t, m = self.tab, self.tab.model
        st, n, s = t.schritt, t.n, i + j
        on = s == n
        fill, outline, width, txt, fg, bold = CARD, BORDER, 1, str(s), MUTED, False
        prod = m.px[i] * m.py[j]
        if st == "spiegeln":
            hell = HELL["spiegeln"]
            fill, txt, fg = hell[s % 2], str(s), SPIEGEL_COL
        elif st in ("verschieben", "multiplizieren", "summieren"):
            if on:
                col = FARBE[st]
                fill, outline, width, bold, fg = HELL[st], col, 3, True, col
                if st != "verschieben":
                    txt = fmt_p(prod, m.nenner_s, t.dez)
            else:
                fg = FAINT
        elif st == "ergebnis":
            if s < n:
                fill, fg = HELL["ergebnis"][0], "#A78BFA"
            elif on:
                fill, outline, width, fg, bold = HELL["ergebnis"][1], ERG_COL, 3, ERG_COL, True
            else:
                fg = FAINT
        elif st == "wuerfeln":
            cnt = int(t.sim[a, b])
            mx = int(t.sim.max())
            q = cnt / mx if mx else 0.0
            fill = mische("#FFFFFF", SIM_COL, 0.85 * q)
            txt, fg = f"{cnt}", "white" if q > 0.55 else S_COL
        return fill, outline, width, txt, fg, bold

    def zeichne(self):
        c, t, m = self.c, self.tab, self.tab.model
        c.delete("all")
        W, H = c.winfo_width(), c.winfo_height()
        if W < 60 or H < 60:
            return
        nx, ny = len(m.kx), len(m.ky)
        lab = px(26)
        cell = min((W - lab - px(6)) / (nx + 1), (H - lab - px(6)) / (ny + 1), px(84))
        gw, gh = cell * (nx + 1), cell * (ny + 1)
        x0 = lab + (W - lab - gw) / 2
        y0 = lab + (H - lab - gh) / 2
        st, n = t.schritt, t.n
        paare = m.produkte(n)
        kon = {k for k, _, _ in paare}
        jon = {j for _, j, _ in paare}

        c.create_text(x0 + cell + nx * cell / 2, y0 - px(12), text="Würfel 1   (X = k)",
                      fill=X_COL, font=(UI_SEMI, 10))
        c.create_text(x0 - px(12), y0 + cell + ny * cell / 2, text="Würfel 2   (Y = j)",
                      fill=H_COL, font=(UI_SEMI, 10), angle=90)
        c.create_text(x0 + cell / 2, y0 + cell / 2, text="+", fill=MUTED,
                      font=(UI, -int(cell * 0.45)))

        diag = st in ("verschieben", "multiplizieren", "summieren")
        for a, k in enumerate(m.kx):
            voll = (k in kon) if diag else st != "spiegeln"
            self._wuerfel(x0 + cell * (a + 1.5), y0 + cell * 0.5, cell * 0.62, k, X_COL, voll)
        for b, j in enumerate(m.ky):
            voll = (j in jon) if diag else True
            self._wuerfel(x0 + cell * 0.5, y0 + cell * (b + 1.5), cell * 0.62, j, H_COL, voll)

        texte = []
        g, r = max(2, cell * 0.05), cell * 0.16
        for a, i in enumerate(m.kx):
            for b, j in enumerate(m.ky):
                fill, outline, width, txt, fg, bold = self._zelle(i, j, a, b)
                x1, y1 = x0 + cell * (a + 1), y0 + cell * (b + 1)
                round_rect(c, x1 + g, y1 + g, x1 + cell - g, y1 + cell - g, r, fill=fill,
                           outline=outline, width=px(width))
                lang = len(txt) > 3
                size = -int(cell * (0.22 if lang else 0.3))
                texte.append((x1 + cell / 2, y1 + cell / 2, txt, fg,
                              (UI_SEMI if bold else UI, size)))
        for x, y, txt, fg, font in texte:
            c.create_text(x, y, text=txt, fill=fg, font=font)
        self.texte()

    def texte(self):
        t, m = self.tab, self.tab.model
        st, n, dez = t.schritt, t.n, t.dez
        paare = m.produkte(n)
        P = m.P(n)
        ns = m.nenner_s
        ptxt = "  ".join(f"({k}, {j})" for k, j, _ in paare)
        nfeld = len(m.kx) * len(m.ky)
        namen = {"einzel": "1  Einzelverteilungen", "spiegeln": "2  Spiegeln",
                 "verschieben": "3  Verschieben", "multiplizieren": "4  Multiplizieren",
                 "summieren": "5  Summieren", "ergebnis": "6  Ergebnis",
                 "wuerfeln": "7  Würfeln"}
        if st == "einzel":
            p1 = fmt_p(m.px[m.kx[0]], m.nenner_x, dez)
            cap = (f"Spalten = Augenzahl von Würfel 1, Zeilen = Augenzahl von Würfel 2. Jedes der "
                   f"{nfeld} Felder ist ein mögliches Paar, im Feld steht die Augensumme.")
            erg = f"jedes Feld:  {p1} · {p1} = {fmt_p(m.pmax_prod, ns, dez)}"
        elif st == "spiegeln":
            cap = ("Gleiche Augensummen liegen auf Gegendiagonalen (von links unten nach rechts "
                   "oben). Geht Würfel 1 einen Schritt nach rechts, muss Würfel 2 einen Schritt "
                   "zurück: n − k. Deshalb wird Würfel 2 gespiegelt.")
            erg = "Farbstreifen = gleiche Augensumme"
        elif st == "verschieben":
            cap = (f"n = {n} wählt die Gegendiagonale k + j = {n}. Das sind genau die Paare, die "
                   f"in Karte 3 übereinanderstehen:  {ptxt}")
            erg = f"{len(paare)} Paare mit Summe {n}"
        elif st == "multiplizieren":
            if paare and len({v for _, _, v in paare}) == 1:
                k, j, v = paare[0]
                cap = (f"Jedes markierte Feld hat die Wahrscheinlichkeit  P(X = k) · P(Y = {n} − k)"
                       f" = {fmt_p(m.px[k], m.nenner_x, dez)} · {fmt_p(m.py[j], m.nenner_y, dez)}"
                       f" = {fmt_p(v, ns, dez)}.")
                erg = f"{len(paare)} × {fmt_p(v, ns, dez)}"
            else:
                cap = f"Jedes markierte Feld hat die Wahrscheinlichkeit  P(X = k) · P(Y = {n} − k)."
                erg = f"{len(paare)} Produkte"
        elif st == "summieren":
            terme = [fmt_p(v, ns, dez) for _, _, v in paare]
            if len(terme) > 7:
                terme = terme[:3] + ["…"] + terme[-2:]
            cap = "Alle Felder auf der Gegendiagonale werden addiert."
            erg = f"P(S = {n}) = {' + '.join(terme)} = {fmt_p(P, ns, dez)}"
        elif st == "ergebnis":
            nbest = max(m.ps, key=lambda k: m.ps[k])
            cap = (f"Jede Gegendiagonale wird zu einem Balken im Histogramm: kurze Diagonalen am "
                   f"Rand, die längste bei n = {nbest}.")
            erg = f"P(S = {n}) = {fmt_p(P, ns, dez)}"
        else:
            N = int(t.sim.sum())
            cap = (f"Jedes Feld zählt, wie oft genau dieses Paar gewürfelt wurde. Bei vielen "
                   f"Würfen werden alle {nfeld} Felder etwa gleich oft getroffen.")
            erg = f"{N:,} Würfe".replace(",", ".")
        col = FARBE[st]
        self.schritt_lbl.config(text=f"Schritt {namen[st]}", fg=col)
        self.cap.config(text=cap)
        self.erg.config(text=erg, fg=col)


# --------------------------------------------------------------------------- #
#  Reiter „Zwei Würfel“
# --------------------------------------------------------------------------- #
class ErklaerKarte:
    def __init__(self, tab, parent):
        m = tab.model
        f = self.frame = tk.Frame(parent, bg=CARD, highlightthickness=px(2),
                                  highlightbackground=BORDER, highlightcolor=BORDER)
        tk.Label(f, text="Worum geht es?", font=(UI_SEMI, 14), fg=TEXT, bg=CARD,
                 anchor="w").pack(fill="x", padx=px(20), pady=(px(16), px(4)))
        text = ("Die Augensumme S = X + Y zweier Würfel ist genau dann n, wenn Würfel 1 irgendeine "
                "Zahl k zeigt und Würfel 2 die Zahl n − k. Weil die Würfel unabhängig sind, "
                "multipliziert man für jedes solche Paar die beiden Wahrscheinlichkeiten und "
                "addiert über alle Paare. Das ist genau die diskrete Faltung der beiden "
                "Einzelverteilungen.")
        lb = tk.Label(f, text=text, font=(UI, 11), fg=TEXT, bg=CARD, anchor="w", justify="left")
        lb.pack(fill="x", padx=px(20))
        f.bind("<Configure>", lambda e: (lb.configure(wraplength=max(e.width - px(44), 80)),
                                         ex.configure(wraplength=max(e.width - px(44), 80))))

        h = px(70)
        ffig = Figure(figsize=(9, h / FR.DPI), dpi=FR.DPI, facecolor=CARD)
        ffig.text(0.012, 0.5,
                  rf"$P(S=n) \;=\; \sum_{{k={min(m.kx)}}}^{{{max(m.kx)}}} P(X=k)\,P(Y=n-k)"
                  r"\;=\;(P_X \ast P_Y)[n]$", fontsize=17, va="center", color=TEXT)
        fc = FigureCanvasTkAgg(ffig, master=f)
        fc.get_tk_widget().configure(height=h, bg=CARD, highlightthickness=0)
        fc.get_tk_widget().pack(fill="x", padx=px(10), pady=px(4))
        fc.draw()

        erkl = ("•  k  läuft über alle Augenzahlen von Würfel 1 (1 … 6).\n"
                "•  n − k  ist die Augenzahl, die Würfel 2 dann zeigen muss. Liegt sie nicht "
                "zwischen 1 und 6, ist P(Y = n − k) = 0 und der Summand fällt weg.\n"
                "•  Vergleich mit dem Faltungsintegral:  y[n] = Σₖ x[k] · h[n − k]  mit  "
                "x[k] = P(X = k),  h[k] = P(Y = k) – eine Summe statt eines Integrals.\n"
                "•  Beim Überfahren einer Karte mit der Maus zeigt die Tabelle links denselben Schritt.")
        ex = tk.Label(f, text=erkl, font=(UI, 10), fg=S_COL, bg=CARD, anchor="w", justify="left")
        ex.pack(fill="x", padx=px(20), pady=(0, px(16)))


class ZweiWuerfelTab(tk.Frame):
    KARTEN = (EinzelKarte, SpiegelKarte, SchiebKarte, MultKarte, SumKarte, ErgebnisKarte,
              SimKarte)

    def __init__(self, app, master, model: FaltungsModell):
        super().__init__(master, bg=BG)
        self.app, self.model = app, model
        self.n = (model.nmin + model.nmax) // 2
        self.alpha = 1.0
        self.schritt = "verschieben"
        self.dez = False
        self.playing = False
        self.rng = np.random.default_rng()
        self.sim = np.zeros((len(model.kx), len(model.ky)), dtype=np.int64)
        self.letzter = None
        self._n_job = None

        self.panel = TabellenPanel(self, self)
        self.panel.frame.configure(width=px(560))
        self.panel.frame.pack_propagate(False)
        self.panel.frame.pack(side="left", fill="y")
        tk.Frame(self, bg=BORDER, width=1).pack(side="left", fill="y")
        self.right = ScrollFrame(self, bg=BG, on_view=self._draw_dirty)
        self.right.pack(side="left", fill="both", expand=True)

        intro = ErklaerKarte(self, self.right.inner)
        intro.frame.pack(fill="x", padx=px(24), pady=(px(18), px(8)))
        self.karten = []
        for cls in self.KARTEN:
            k = cls(self, self.right.inner)
            k.frame.pack(fill="x", padx=px(24), pady=px(8))
            self.karten.append(k)
        tk.Frame(self.right.inner, bg=BG, height=px(16)).pack()
        self._frame2karte = {str(k.frame): k for k in self.karten}
        self.n_karten = [k for k in self.karten
                         if isinstance(k, (SchiebKarte, MultKarte, SumKarte, ErgebnisKarte))]
        self.set_schritt(self.schritt, force=True)
        self.after(50, self.alles_neu)

    # ------------------------------------------------------------ Zustand
    def set_n(self, n, source=None):
        n = int(min(max(n, self.model.nmin), self.model.nmax))
        for k in self.n_karten:
            if k is not source:
                k.slider.set(n)
            k.show_value(n)
        if source is not self.panel:
            self.panel.slider.set(n)
        self.panel.show_n(n)
        if n == self.n:
            return
        self.n = n
        if self._n_job is None:
            self._n_job = self.after_idle(self._apply_n)

    def _apply_n(self):
        self._n_job = None
        for k in self.n_karten:
            self.request_draw(k)
        self.panel.zeichne()

    def set_alpha(self, v):
        self.alpha = float(v)
        k = self.karten[1]
        k.show_value(v)
        self.request_draw(k)

    def set_schritt(self, s, force=False):
        if s == self.schritt and not force:
            return
        self.schritt = s
        for k in self.karten:
            k.set_aktiv(k.schritt == s)
        self.panel.zeichne()

    def toggle_dez(self):
        self.dez = not self.dez
        self.panel.dez_btn.set_text("Anzeige:  Dezimal" if self.dez else "Anzeige:  Brüche")
        self.alles_neu()

    def wuerfeln(self, anzahl):
        xs, ys = self.model.ziehen(self.rng, anzahl)
        ix = np.searchsorted(self.model.kx, xs)
        iy = np.searchsorted(self.model.ky, ys)
        np.add.at(self.sim, (ix, iy), 1)
        self.letzter = (int(xs[-1]), int(ys[-1]))
        self.set_schritt("wuerfeln")
        self.request_draw(self.karten[-1])
        self.panel.zeichne()

    def sim_reset(self):
        self.sim[:] = 0
        self.letzter = None
        self.request_draw(self.karten[-1])
        self.panel.zeichne()

    def hover(self, widget):
        w = widget
        while w is not None:
            k = self._frame2karte.get(str(w))
            if k is not None:
                self.set_schritt(k.schritt)
                return
            w = w.master

    # ------------------------------------------------------------ Zeichnen
    def alles_neu(self):
        for k in self.karten:
            self.request_draw(k)
        self.panel.zeichne()

    def _card_visible(self, card):
        c = self.right.canvas
        if c.winfo_height() <= 1:
            return True
        top = c.canvasy(0)
        bot = top + c.winfo_height()
        y0 = card.frame.winfo_y()
        return y0 + card.frame.winfo_height() >= top and y0 <= bot

    def request_draw(self, card):
        if self._card_visible(card):
            card.render()
        else:
            card.dirty = True

    def _draw_dirty(self):
        for k in getattr(self, "karten", ()):
            if k.dirty and self._card_visible(k):
                k.render()

    # ------------------------------------------------------------ Animation
    def toggle_play(self):
        self.playing = not self.playing
        self.panel.play_btn.set_text("❚❚   Pause" if self.playing else "▶   Abspielen")
        if self.playing:
            if self.n >= self.model.nmax:
                self.set_n(self.model.nmin)
            self.after(700, self._tick)

    def _tick(self):
        if not self.playing:
            return
        n = self.n + 1
        if n > self.model.nmax:
            n = self.model.nmin
        self.set_n(n)
        self.after(900, self._tick)


# --------------------------------------------------------------------------- #
#  Reiter „Eigene Würfel“: beliebig viele Würfe X_1 … X_m nacheinander falten
#
#      P(S_m = n) = Σ_k P(S_{m−1} = k) · P(X_m = n − k),    S_1 = X_1
# --------------------------------------------------------------------------- #
WURF_FARBEN = (X_COL, H_COL, P_COL, SPIEGEL_COL, SCHIEB_COL, SUM_COL, "#DB2777", "#65A30D")
MAX_WUERFE = 8
MAX_SEITEN = 60
_TIEF = str.maketrans("0123456789-", "₀₁₂₃₄₅₆₇₈₉₋")


def tief(z) -> str:
    """Zahl als tiefgestellte Unicode-Ziffern (für Fenstertexte: X₁, S₃ …)."""
    return str(z).translate(_TIEF)


def wurf_farbe(i: int) -> str:
    return WURF_FARBEN[(i - 1) % len(WURF_FARBEN)]


def vorlage_muenze() -> dict:
    return {0: Fraction(1, 2), 1: Fraction(1, 2)}


def vorlage_gezinkt() -> dict:
    """Gezinkter Würfel: die Sechs fällt in der Hälfte aller Würfe."""
    return {**{k: Fraction(1, 10) for k in range(1, 6)}, 6: Fraction(1, 2)}


def _saeubern(text: str) -> str:
    return text.replace(" ", "").replace("−", "-").replace(",", ".").strip()


def parse_verteilung(zeilen, summe_pruefen=True):
    """Liest Zeilen (Wert-Text, Wahrscheinlichkeit-Text) exakt als Brüche ein.

    Rückgabe (verteilung, fehler, summe). Bei einem Fehler ist verteilung None.
    Wahrscheinlichkeit 0 wird weggelassen, ganz leere Zeilen werden übersprungen.
    """
    vert = {}
    for nr, (kt, pt) in enumerate(zeilen, 1):
        kt, pt = _saeubern(kt), _saeubern(pt)
        if not kt and not pt:
            continue
        try:
            k = int(kt)
        except ValueError:
            return None, f"Zeile {nr}: Wert „{kt}“ ist keine ganze Zahl.", None
        if not pt:
            return None, f"Zeile {nr}: Wahrscheinlichkeit fehlt.", None
        try:
            p = Fraction(pt)
        except (ValueError, ZeroDivisionError):
            return None, f"Zeile {nr}: „{pt}“ ist keine Zahl (z. B. 1/6 oder 0.25).", None
        if p < 0:
            return None, f"Zeile {nr}: Wahrscheinlichkeit darf nicht negativ sein.", None
        if k in vert:
            return None, f"Der Wert {k} kommt doppelt vor.", None
        vert[k] = p
    if not vert:
        return None, "Keine Werte eingetragen.", None
    summe = sum(vert.values(), Fraction(0))
    if summe == 0:
        return None, "Alle Wahrscheinlichkeiten sind 0.", summe
    if summe_pruefen and summe != 1:
        return None, (f"Σ = {summe} ≠ 1 – Werte anpassen oder „Gewichte normieren“ "
                      f"klicken."), summe
    return {k: p for k, p in sorted(vert.items()) if p != 0}, None, summe


def normiere(gewichte: dict) -> dict:
    """Gewichte (z. B. 1, 1, 2) so teilen, dass die Summe genau 1 ist."""
    s = sum((Fraction(v) for v in gewichte.values()), Fraction(0))
    if s <= 0:
        raise ValueError("Summe der Gewichte muss positiv sein")
    return {k: Fraction(v) / s for k, v in gewichte.items()}


def faltungskette(verteilungen) -> list:
    """[S_1, S_2, …, S_m] mit S_1 = X_1 und p_{S_m} = p_{S_{m−1}} ∗ p_m."""
    s = [dict(verteilungen[0])]
    for x in verteilungen[1:]:
        s.append(faltung(s[-1], x))
    return s


def erwartungswert(p: dict) -> Fraction:
    return sum((k * Fraction(v) for k, v in p.items()), Fraction(0))


def modus(p: dict) -> int:
    mx = max(p.values())
    ks = [k for k, v in p.items() if v == mx]
    return ks[len(ks) // 2]


def fmt_e(e: Fraction, dez=False) -> str:
    if dez or e.denominator > 10000:
        return fmt_p_dez(e)
    return str(e)


def fmt_p_dez(v) -> str:
    s = f"{float(v):.4f}".rstrip("0").rstrip(".")
    return s if s not in ("", "-0") else "0"


def tex_e(e: Fraction, dez=False) -> str:
    if dez or e.denominator > 10000:
        return fmt_p_dez(e)
    if e.denominator == 1:
        return str(e.numerator)
    sgn = "-" if e < 0 else ""
    return rf"{sgn}\frac{{{abs(e.numerator)}}}{{{e.denominator}}}"


def p_achse(ax, pmax, nenner, dez):
    """y-Achse für Wahrscheinlichkeiten – Brüche bei handlichen Nennern, sonst Dezimalzahlen."""
    if dez or nenner > 1000:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_p_dez(v)))
    else:
        p_ticks(ax, vielfache(pmax, nenner, 6), nenner, dez)


def setze_formel(fig, canvas, text, fs=15.0, min_fs=8.0):
    """Mathtext-Zeile zeichnen und so verkleinern, dass sie in die Breite passt."""
    fig.clear()
    t = fig.text(0.01, 0.5, text, fontsize=fs, va="center", ha="left", color=TEXT)
    try:
        canvas.draw()
        bb = t.get_window_extent(canvas.get_renderer())
        w = fig.bbox.width
        if bb.width > 0.98 * w:
            t.set_fontsize(max(min_fs, fs * 0.98 * w / bb.width))
            canvas.draw()
    except Exception:
        t.set_text(text.replace("$", ""))
        t.set_fontsize(10)
        canvas.draw()


def raender(fig, l, r, t, b):
    w, h = fig.get_size_inches() * fig.dpi
    if w > 50 and h > 30:
        fig.subplots_adjust(left=px(l) / w, right=1 - px(r) / w, top=1 - px(t) / h,
                            bottom=px(b) / h)


class WerteTabelle(tk.Frame):
    """Kompakte Tabelle  n | P(S = n)  mit eigener Bildlaufleiste."""

    def __init__(self, master, zeilen=11, on_click=None, breite=24):
        super().__init__(master, bg=CARD)
        self.on_click, self.ns = on_click, []
        self.kopf = tk.Label(self, text="", font=("Consolas", 10, "bold"), fg=MUTED, bg=CARD,
                             anchor="w")
        self.kopf.pack(fill="x", padx=px(6))
        box = tk.Frame(self, bg=INPUT_BG)
        box.pack(fill="both", expand=True)
        self.text = tk.Text(box, width=breite, height=zeilen, font=("Consolas", 10), bg=INPUT_BG,
                            fg=TEXT, relief="flat", bd=0, wrap="none", cursor="arrow",
                            highlightthickness=0, padx=px(6), pady=px(4))
        sb = ttk.Scrollbar(box, orient="vertical", command=self.text.yview,
                           style="Slim.Vertical.TScrollbar")
        self.text.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.text.pack(side="left", fill="both", expand=True)
        self.text.tag_configure("akt", background="#EDE9FE", foreground=ERG_COL)
        self.text.tag_configure("null", foreground=FAINT)
        self.text.bind("<MouseWheel>", self._wheel)
        if on_click:
            self.text.bind("<Button-1>", self._klick)
        self.text.configure(state="disabled")

    def fuellen(self, kopf, zeilen):
        self.kopf.config(text=kopf)
        t = self.text
        oben = t.yview()[0]
        t.configure(state="normal")
        t.delete("1.0", "end")
        self.ns = []
        for n, s, null in zeilen:
            t.insert("end", s + "\n", ("null",) if null else ())
            self.ns.append(n)
        t.configure(state="disabled")
        t.yview_moveto(oben)

    def markiere(self, n):
        t = self.text
        t.tag_remove("akt", "1.0", "end")
        if n in self.ns:
            i = self.ns.index(n) + 1
            t.tag_add("akt", f"{i}.0", f"{i}.end+1c")
            t.see(f"{i}.0")

    def _wheel(self, e):
        if e.delta:
            self.text.yview_scroll(-1 if e.delta > 0 else 1, "units")
        return "break"          # nur die Tabelle scrollen, nicht die ganze Seite

    def _klick(self, e):
        i = int(self.text.index(f"@{e.x},{e.y}").split(".")[0]) - 1
        if 0 <= i < len(self.ns):
            self.on_click(self.ns[i])
        return "break"


class WurfEditor:
    """Eingabe einer Verteilung P(X_i = k): Tabelle Wert | Wahrscheinlichkeit."""

    def __init__(self, tab, parent, i, vert):
        self.tab, self.i, self.zeilen = tab, i, []
        self.verteilung, self._laden = None, False
        f = self.frame = tk.Frame(parent, bg=CARD, highlightthickness=px(2),
                                  highlightbackground=BORDER, highlightcolor=BORDER)
        head = tk.Frame(f, bg=CARD)
        head.pack(fill="x", padx=px(14), pady=(px(10), px(4)))
        self.dot = tk.Canvas(head, width=px(14), height=px(14), bg=CARD, highlightthickness=0)
        self.dot.pack(side="left")
        self.titel = tk.Label(head, text="", font=(UI_SEMI, 12), fg=TEXT, bg=CARD)
        self.titel.pack(side="left", padx=px(7))
        KeyButton(head, "✕  Wurf entfernen", lambda: tab.entferne(self), kind="clr", width=130,
                  height=28, font=(UI, 9), bg=CARD).pack(side="right")
        self.status = tk.Label(head, text="", font=(UI_SEMI, 10), bg=CARD)
        self.status.pack(side="right", padx=px(8))

        vor = tk.Frame(f, bg=CARD)
        vor.pack(fill="x", padx=px(14), pady=(px(2), px(6)))
        tk.Label(vor, text="Vorlage", font=(UI, 9), fg=MUTED, bg=CARD).pack(side="left")
        KeyButton(vor, "fair", self.vorlage_fair, kind="chip", width=46, height=30,
                  font=(UI, 9), bg=CARD).pack(side="left", padx=(px(6), px(3)))
        self.seiten = tk.StringVar(value="6")
        tk.Entry(vor, textvariable=self.seiten, width=3, font=(UI, 10), relief="flat",
                 bg=INPUT_BG, fg=TEXT, justify="center", highlightthickness=0).pack(
            side="left", ipady=px(4))
        tk.Label(vor, text="Seiten", font=(UI, 9), fg=MUTED, bg=CARD).pack(side="left",
                                                                          padx=(px(3), px(8)))
        KeyButton(vor, "Münze 0/1", lambda: self.set_verteilung(vorlage_muenze()), kind="chip",
                  width=84, height=30, font=(UI, 9), bg=CARD).pack(side="left", padx=px(2))
        KeyButton(vor, "gezinkt", lambda: self.set_verteilung(vorlage_gezinkt()), kind="chip",
                  width=70, height=30, font=(UI, 9), bg=CARD).pack(side="left", padx=px(2))

        kopf = tk.Frame(f, bg=CARD)
        kopf.pack(fill="x", padx=px(14))
        tk.Label(kopf, text="Wert k", font=(UI_SEMI, 9), fg=MUTED, bg=CARD, width=9,
                 anchor="e").pack(side="left")
        self.p_kopf = tk.Label(kopf, text="", font=(UI_SEMI, 9), fg=MUTED, bg=CARD, anchor="w")
        self.p_kopf.pack(side="left", padx=px(10))
        self.box = tk.Frame(f, bg=CARD)
        self.box.pack(fill="x", padx=px(14))

        unten = tk.Frame(f, bg=CARD)
        unten.pack(fill="x", padx=px(14), pady=(px(6), px(4)))
        KeyButton(unten, "+  Zeile", self.neue_zeile, kind="chip", width=80, height=30,
                  font=(UI, 9), bg=CARD).pack(side="left")
        KeyButton(unten, "Gewichte normieren", self.normieren, kind="chip", width=150, height=30,
                  font=(UI, 9), bg=CARD).pack(side="right")
        self.fehler = tk.Label(f, text="", font=(UI, 9), fg=N_COL, bg=CARD, anchor="w",
                               justify="left", wraplength=px(420))
        self.fehler.pack(fill="x", padx=px(14), pady=(0, px(10)))
        self.set_index(i)
        self.set_verteilung(vert)

    # ---------------------------------------------------------------- Zeilen
    def zeile(self, k="", p=""):
        r = tk.Frame(self.box, bg=CARD)
        r.pack(fill="x", pady=px(1))
        kv, pv = tk.StringVar(value=k), tk.StringVar(value=p)
        eintrag = (r, kv, pv)
        farbe = wurf_farbe(self.i)
        kw = dict(font=("Consolas", 11), relief="flat", bg=INPUT_BG, fg=TEXT, insertbackground=farbe,
                  highlightthickness=px(1), highlightbackground=INPUT_BG, highlightcolor=farbe)
        tk.Entry(r, textvariable=kv, width=8, justify="right", **kw).pack(side="left", ipady=px(3))
        tk.Entry(r, textvariable=pv, width=14, **kw).pack(side="left", fill="x", expand=True,
                                                          padx=(px(10), px(6)), ipady=px(3))
        KeyButton(r, "✕", lambda e=eintrag: self.zeile_weg(e), kind="act", width=28, height=26,
                  font=(UI, 9), bg=CARD).pack(side="right")
        self.zeilen.append(eintrag)
        kv.trace_add("write", lambda *a: self.geaendert())
        pv.trace_add("write", lambda *a: self.geaendert())

    def neue_zeile(self):
        ks = []
        for _, kv, _ in self.zeilen:
            try:
                ks.append(int(_saeubern(kv.get())))
            except ValueError:
                pass
        self.zeile(str(max(ks) + 1) if ks else "0", "")
        self.geaendert()

    def zeile_weg(self, eintrag):
        if eintrag in self.zeilen:
            self.zeilen.remove(eintrag)
            eintrag[0].destroy()
            self.geaendert()

    def roh(self):
        return [(kv.get(), pv.get()) for _, kv, pv in self.zeilen]

    # ---------------------------------------------------------------- Inhalt
    def set_verteilung(self, vert):
        self._laden = True
        for r, _, _ in self.zeilen:
            r.destroy()
        self.zeilen = []
        for k, p in sorted(vert.items()):
            self.zeile(str(k), str(Fraction(p)))
        self._laden = False
        self.geaendert()

    def set_index(self, i):
        self.i = i
        self.dot.delete("all")
        self.dot.create_oval(1, 1, px(13), px(13), fill=wurf_farbe(i), outline="")
        self.titel.config(text=f"Wurf  X{tief(i)}")
        self.p_kopf.config(text=f"Wahrscheinlichkeit  P(X{tief(i)} = k)")

    def vorlage_fair(self):
        try:
            n = int(_saeubern(self.seiten.get()))
        except ValueError:
            n = 0
        if not 1 <= n <= MAX_SEITEN:
            self.fehler.config(text=f"Seitenzahl bitte als ganze Zahl von 1 bis {MAX_SEITEN}.")
            return
        self.set_verteilung(fairer_wuerfel(n))

    def normieren(self):
        vert, fehler, _ = parse_verteilung(self.roh(), summe_pruefen=False)
        if vert is None:
            self.fehler.config(text=fehler)
            return
        self.set_verteilung(normiere(vert))

    def geaendert(self):
        if self._laden:
            return
        self.pruefe()
        self.tab.planen()

    def pruefe(self):
        vert, fehler, summe = parse_verteilung(self.roh())
        self.verteilung = vert
        if fehler:
            s = f"Σ = {summe}  ✗" if summe is not None else "✗  Fehler"
            self.status.config(text=s, fg=N_COL)
            self.fehler.config(text=fehler)
            self.frame.configure(highlightbackground=N_COL, highlightcolor=N_COL)
        else:
            self.status.config(text="Σ = 1  ✓", fg=P_COL)
            self.fehler.config(text="")
            self.frame.configure(highlightbackground=BORDER, highlightcolor=BORDER)


class EigeneKarte:
    """Gemeinsamer Kopf der Karten im Reiter „Eigene Würfel“."""

    def __init__(self, tab, parent):
        self.tab, self.dirty = tab, True
        f = self.frame = tk.Frame(parent, bg=CARD, highlightthickness=1,
                                  highlightbackground=BORDER)
        head = tk.Frame(f, bg=CARD)
        head.pack(fill="x", padx=px(20), pady=(px(16), px(6)))
        self.badge = tk.Canvas(head, width=px(36), height=px(36), bg=CARD, highlightthickness=0)
        self.badge.pack(side="left", anchor="n")
        right = tk.Frame(head, bg=CARD)
        right.pack(side="right", anchor="n")
        tx = tk.Frame(head, bg=CARD)
        tx.pack(side="left", fill="x", expand=True, padx=(px(12), px(10)))
        self.titel = tk.Label(tx, text="", font=(UI_SEMI, 14), fg=TEXT, bg=CARD, anchor="w")
        self.titel.pack(fill="x")
        self.desc = tk.Label(tx, text="", font=(UI, 10), fg=MUTED, bg=CARD, anchor="w",
                             justify="left")
        self.desc.pack(fill="x")
        tx.bind("<Configure>", lambda e: self.desc.configure(wraplength=max(e.width - 4, 50)))
        self.info = tk.Label(right, text="", font=(UI_SEMI, 13), fg=ERG_COL, bg=CARD)
        self.info.pack(anchor="e")

    def set_badge(self, text, farbe):
        b = self.badge
        b.delete("all")
        b.create_oval(px(1), px(1), px(35), px(35), fill=farbe, outline="")
        b.create_text(px(18), px(18), text=text, fill="white", font=(UI, 13, "bold"))

    def plot_verteilung(self, ax, ps, nenner, dez, n=None, erw=None):
        ns = list(ps)
        vs = [float(v) for v in ps.values()]
        pmax = max(ps.values())
        lw = max(1.0, min(4.0, 260 / len(ns)))
        achse(ax, "$n$")
        ax.vlines(ns, 0, vs, color=ERG_COL, alpha=0.4 if n is not None else 0.8, lw=lw, zorder=3)
        if len(ns) <= 40:
            ax.plot(ns, vs, "o", color=ERG_COL, alpha=0.4 if n is not None else 0.8, ms=4,
                    zorder=3)
        if n is not None:
            P = float(ps[n])
            ax.vlines([n], 0, [P], color=ERG_COL, lw=lw + 1.5, zorder=5)
            ax.plot([n], [P], "o", color=ERG_COL, ms=8, mec="white", mew=1.8, zorder=6)
        if erw is not None:
            ax.axvline(float(erw), color=SUM_COL, lw=1.4, ls=(0, (4, 3)), zorder=4)
            ax.annotate(f"E = {fmt_e(erw, dez)}", xy=(float(erw), float(pmax) * 1.22),
                        xytext=(5, 0), textcoords="offset points", ha="left", va="center",
                        color=SUM_COL, fontsize=9, fontweight="bold")
        ax.set_xlim(ns[0] - 0.8, ns[-1] + 0.8)
        ax.set_ylim(0, float(pmax) * 1.35)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=14))
        p_achse(ax, pmax, nenner, dez)


class SchrittKarte(EigeneKarte):
    """Ein Faltungsschritt  S_m = S_{m−1} + X_m."""
    plot_h = 230

    def __init__(self, tab, parent):
        super().__init__(tab, parent)
        self.m = self.mod = self.n = None
        body = tk.Frame(self.frame, bg=CARD)
        body.pack(fill="x", padx=px(20))
        self.tabelle = WerteTabelle(body, zeilen=11, on_click=self.set_n)
        self.tabelle.pack(side="left", fill="y")
        self.fig = Figure(figsize=(6, px(self.plot_h) / FR.DPI), dpi=FR.DPI, facecolor=CARD)
        self.canvas = FigureCanvasTkAgg(self.fig, master=body)
        w = self.canvas.get_tk_widget()
        w.configure(height=px(self.plot_h), highlightthickness=0, bg=CARD)
        w.pack(side="left", fill="both", expand=True, padx=(px(10), 0))
        self.canvas.mpl_connect("resize_event", lambda e: self.render())

        row = tk.Frame(self.frame, bg=CARD)
        row.pack(fill="x", padx=px(20), pady=(px(6), px(2)))
        tk.Label(row, text="Summe  n", font=(UI_SEMI, 10), fg=TEXT, bg=CARD, width=13,
                 anchor="w").pack(side="left")
        self.value_lbl = tk.Label(row, text="", font=("Consolas", 12, "bold"), fg=ERG_COL,
                                  bg=CARD, width=9, anchor="e")
        self.value_lbl.pack(side="right")
        self.slider = Slider(row, 0, 1, 0, command=lambda v: self.set_n(int(round(v))),
                             color=ERG_COL, resolution=1)
        self.slider.pack(side="left", fill="x", expand=True, padx=px(10))
        self.gen = tk.Label(self.frame, text="", font=(UI, 10), fg=S_COL, bg=CARD, anchor="w")
        self.gen.pack(fill="x", padx=px(20), pady=(px(4), 0))
        self.ffig = Figure(figsize=(9, px(64) / FR.DPI), dpi=FR.DPI, facecolor=CARD)
        self.fcan = FigureCanvasTkAgg(self.ffig, master=self.frame)
        fw = self.fcan.get_tk_widget()
        fw.configure(height=px(64), highlightthickness=0, bg=CARD)
        fw.pack(fill="x", padx=px(14), pady=(0, px(14)))
        self._ftext = ""
        self.fcan.mpl_connect("resize_event", lambda e: setze_formel(self.ffig, self.fcan,
                                                                     self._ftext))

    def setze(self, m, mod):
        self.m, self.mod = m, mod
        if self.n is None or self.n not in mod.ps:
            self.n = modus(mod.ps)
        self.slider.set_range(mod.nmin, mod.nmax)
        self.slider.set(self.n)
        links = f"S{tief(m - 1)}" if m > 2 else "X₁"
        self.titel.config(text=f"Schritt {m - 1}:   S{tief(m)} = {links} + X{tief(m)}")
        if m == 2:
            self.desc.config(text="Die ersten beiden Würfe werden gefaltet (S₁ = X₁). Das "
                                  "Ergebnis ist wieder eine Verteilung.")
        else:
            self.desc.config(text=f"Die bisherige Summe S{tief(m - 1)} wird wie ein einzelner "
                                  f"Wurf mit X{tief(m)} gefaltet.")
        self.set_badge(str(m - 1), wurf_farbe(m))
        self.dirty = True

    def set_n(self, n):
        if self.mod is None:
            return
        n = int(min(max(n, self.mod.nmin), self.mod.nmax))
        self.slider.set(n)
        if n != self.n:
            self.n = n
            self.render()

    def render(self):
        mod, m, n, dez = self.mod, self.m, self.n, self.tab.dez
        if mod is None:
            return
        self.dirty = False
        ps, nen = mod.ps, mod.nenner_s
        Sm = f"S{tief(m)}"
        self.tabelle.fuellen(f"{'n':>5}   P({Sm} = n)",
                             [(k, f"{k:>5}   {fmt_p(v, nen, dez)}", v == 0) for k, v in ps.items()])
        self.tabelle.markiere(n)
        self.value_lbl.config(text=f"n = {n}")
        P = ps[n]
        self.info.config(text=f"P({Sm} = {n}) = {fmt_p(P, nen, dez)}")

        self.fig.clear()
        ax = self.fig.add_subplot()
        raender(self.fig, 62, 16, 14, 40)
        self.plot_verteilung(ax, ps, nen, dez, n=n)
        tag(ax, rf"$P(S_{{{m}}}=n)$", ERG_COL)
        self.canvas.draw_idle()

        links = f"S{tief(m - 1)}" if m > 2 else "X₁"
        terme = [(mod.px[k], mod.py[j]) for k, j, _ in mod.produkte(n)
                 if mod.px[k] and mod.py[j]]
        self.gen.config(text=f"P({Sm} = {n})  =  Σₖ P({links} = k) · P(X{tief(m)} = {n} − k)"
                             f"        –  {len(terme)} Summand{'en' if len(terme) != 1 else ''} ≠ 0")
        tex = [rf"{tex_p(a, mod.nenner_x, dez)}\cdot{tex_p(b, mod.nenner_y, dez)}"
               for a, b in terme]
        if len(tex) > 5:
            tex = tex[:2] + [r"\dots"] + tex[-2:]
        mitte = " + ".join(tex) + " = " if tex else ""
        self._ftext = rf"$P(S_{{{m}}}={n}) = {mitte}{tex_p(P, nen, dez)}$"
        setze_formel(self.ffig, self.fcan, self._ftext)


class EndKarte(EigeneKarte):
    plot_h = 250

    def __init__(self, tab, parent):
        super().__init__(tab, parent)
        self.dists = self.mod = None
        self.set_badge("Σ", ERG_COL)
        body = tk.Frame(self.frame, bg=CARD)
        body.pack(fill="x", padx=px(20))
        self.tabelle = WerteTabelle(body, zeilen=13)
        self.tabelle.pack(side="left", fill="y")
        self.fig = Figure(figsize=(6, px(self.plot_h) / FR.DPI), dpi=FR.DPI, facecolor=CARD)
        self.canvas = FigureCanvasTkAgg(self.fig, master=body)
        w = self.canvas.get_tk_widget()
        w.configure(height=px(self.plot_h), highlightthickness=0, bg=CARD)
        w.pack(side="left", fill="both", expand=True, padx=(px(10), 0))
        self.canvas.mpl_connect("resize_event", lambda e: self.render())
        self.ffig = Figure(figsize=(9, px(64) / FR.DPI), dpi=FR.DPI, facecolor=CARD)
        self.fcan = FigureCanvasTkAgg(self.ffig, master=self.frame)
        fw = self.fcan.get_tk_widget()
        fw.configure(height=px(64), highlightthickness=0, bg=CARD)
        fw.pack(fill="x", padx=px(14), pady=(px(6), 0))
        self._ftext = ""
        self.fcan.mpl_connect("resize_event", lambda e: setze_formel(self.ffig, self.fcan,
                                                                     self._ftext))
        self.lbl = tk.Label(self.frame, text="", font=(UI, 10), fg=S_COL, bg=CARD, anchor="w",
                            justify="left")
        self.lbl.pack(fill="x", padx=px(20), pady=(0, px(16)))
        self.frame.bind("<Configure>", lambda e: self.lbl.configure(
            wraplength=max(e.width - px(44), 80)))

    def setze(self, dists, mod):
        self.dists, self.mod = dists, mod
        M = len(dists)
        summe = " + ".join(f"X{tief(i)}" for i in range(1, M + 1)) if M <= 4 else \
            f"X₁ + … + X{tief(M)}"
        self.titel.config(text=f"Endergebnis   S{tief(M)} = {summe}")
        self.desc.config(text=f"Verteilung der Summe aller {M} Würfe: {len(mod.ps)} mögliche "
                              f"Werte von {mod.nmin} bis {mod.nmax}.")
        self.dirty = True

    def render(self):
        if self.mod is None:
            return
        self.dirty = False
        dez, ps, nen, M = self.tab.dez, self.mod.ps, self.mod.nenner_s, len(self.dists)
        Sm = f"S{tief(M)}"
        self.tabelle.fuellen(f"{'n':>5}   P({Sm} = n)",
                             [(k, f"{k:>5}   {fmt_p(v, nen, dez)}", v == 0) for k, v in ps.items()])
        E = erwartungswert(ps)
        summe = sum(ps.values(), Fraction(0))
        self.info.config(text=f"E[{Sm}] = {fmt_e(E, dez)}")
        self.fig.clear()
        ax = self.fig.add_subplot()
        raender(self.fig, 62, 16, 14, 40)
        self.plot_verteilung(ax, ps, nen, dez, erw=E)
        tag(ax, rf"$P(S_{{{M}}}=n)$", ERG_COL)
        self.canvas.draw_idle()
        ok = r"\ \checkmark" if summe == 1 else ""
        self._ftext = (rf"$\sum_n P(S_{{{M}}}=n) = {tex_e(summe)}{ok} \qquad "
                       rf"E[S_{{{M}}}] = \sum_n n\,P(S_{{{M}}}=n) = {tex_e(E, dez)}$")
        setze_formel(self.ffig, self.fcan, self._ftext, fs=14)
        es = [erwartungswert(d) for d in self.dists]
        teile = " + ".join(f"E[X{tief(i)}]" for i in range(1, M + 1))
        werte = " + ".join(fmt_e(e, dez) for e in es)
        pruef = "✓ Die Verteilung ist vollständig (Σ = 1)." if summe == 1 else \
            f"✗ Σ = {summe} – das darf nicht passieren!"
        self.lbl.config(text=f"{pruef}   Der Erwartungswert addiert sich:  E[{Sm}] = {teile} = "
                             f"{werte} = {fmt_e(E, dez)}")


class EinleitungEigene:
    def __init__(self, tab, parent):
        f = self.frame = tk.Frame(parent, bg=CARD, highlightthickness=px(2),
                                  highlightbackground=BORDER, highlightcolor=BORDER)
        tk.Label(f, text="Beliebig viele Würfe falten", font=(UI_SEMI, 14), fg=TEXT, bg=CARD,
                 anchor="w").pack(fill="x", padx=px(20), pady=(px(16), px(4)))
        text = ("Das Ergebnis der Faltung zweier Würfe ist wieder eine Verteilung. Die faltet man "
                "einfach mit dem nächsten Wurf – und so geht es beliebig weiter. Wir sprechen von "
                "Zufallsgrößen (Würfen) X₁, X₂, …, Xₘ mit ganzzahligen Werten k (auch 0 oder "
                "negativ) und Verteilungen pᵢ(k) = P(Xᵢ = k). Das Zwischenergebnis heißt "
                "Sₘ = X₁ + … + Xₘ und wird rekursiv berechnet:")
        lb = tk.Label(f, text=text, font=(UI, 11), fg=TEXT, bg=CARD, anchor="w", justify="left")
        lb.pack(fill="x", padx=px(20))
        h = px(104)
        ffig = Figure(figsize=(9, h / FR.DPI), dpi=FR.DPI, facecolor=CARD)
        ffig.text(0.012, 0.72, r"$P(S_m=n) \;=\; \sum_{k} P(S_{m-1}=k)\,P(X_m=n-k)$",
                  fontsize=17, va="center", color=TEXT)
        ffig.text(0.012, 0.2, r"$p_{S_m} = p_{S_{m-1}} \ast p_m, \qquad S_1 = X_1 \qquad"
                              r"\left(\mathrm{wie}\;\; y[n] = \sum_{k=-\infty}^{\infty} x[k]\,h[n-k]\right)$",
                  fontsize=14, va="center", color=TEXT)
        fc = FigureCanvasTkAgg(ffig, master=f)
        fc.get_tk_widget().configure(height=h, bg=CARD, highlightthickness=0)
        fc.get_tk_widget().pack(fill="x", padx=px(10), pady=px(4))
        fc.draw()
        erkl = ("•  Die Würfel lassen sich durch beliebige diskrete Verteilungen ersetzen – es ist "
                "dieselbe Formel wie die diskrete Faltung y[n] = Σₖ x[k] · h[n − k].\n"
                "•  Voraussetzung: Die Würfe sind unabhängig. Die Reihenfolge ist egal, weil die "
                "Faltung kommutativ und assoziativ ist.\n"
                "•  Links werden die Würfe eingegeben; jede Karte unten ist ein Faltungsschritt. "
                "Aus Rechteck und Dreieck wird dabei allmählich eine Glocke.")
        ex = tk.Label(f, text=erkl, font=(UI, 10), fg=S_COL, bg=CARD, anchor="w", justify="left")
        ex.pack(fill="x", padx=px(20), pady=(0, px(16)))
        f.bind("<Configure>", lambda e: (lb.configure(wraplength=max(e.width - px(44), 80)),
                                         ex.configure(wraplength=max(e.width - px(44), 80))))


class EigeneWuerfelTab(tk.Frame):
    def __init__(self, app, master):
        super().__init__(master, bg=BG)
        self.app, self.dez, self._job = app, False, None
        self.editoren, self.schritt_karten = [], []
        self.dists, self.modelle = [], []

        self.links = ScrollFrame(self, bg=PANEL, width=px(500))
        self.links.pack(side="left", fill="y")
        tk.Frame(self, bg=BORDER, width=1).pack(side="left", fill="y")
        self.right = ScrollFrame(self, bg=BG, on_view=self._draw_dirty)
        self.right.pack(side="left", fill="both", expand=True)

        p = self.links.inner
        top = tk.Frame(p, bg=PANEL)
        top.pack(fill="x", padx=px(20), pady=(px(14), px(4)))
        tk.Label(top, text="WÜRFE  X₁ … Xₘ", font=(UI_SEMI, 9), fg=MUTED,
                 bg=PANEL).pack(side="left")
        self.dez_btn = KeyButton(top, "Anzeige:  Brüche", self.toggle_dez, kind="chip",
                                 width=150, height=32, font=(UI, 9), bg=PANEL)
        self.dez_btn.pack(side="right")
        self.banner = tk.Label(p, text="", font=(UI_SEMI, 10), fg=N_COL, bg=PANEL, anchor="w",
                               justify="left", wraplength=px(440))
        self.banner.pack(fill="x", padx=px(20))
        self.ed_box = tk.Frame(p, bg=PANEL)
        self.ed_box.pack(fill="x")
        self.add_btn = KeyButton(p, "+   Wurf hinzufügen", self.hinzufuegen, kind="enter",
                                 height=40, font=(UI_SEMI, 11), bg=PANEL)
        self.add_btn.pack(fill="x", padx=px(18), pady=(px(8), px(2)))
        self.add_hint = tk.Label(p, text=f"höchstens {MAX_WUERFE} Würfe", font=(UI, 9),
                                 fg=MUTED, bg=PANEL)
        self.add_hint.pack(pady=(0, px(8)))
        tk.Label(p, text=("Eingabe:  Werte k sind ganze Zahlen (auch 0 oder negativ). "
                          "Wahrscheinlichkeiten als Bruch wie 1/6 oder als Dezimalzahl wie 0.25 – "
                          "gerechnet wird exakt. Auch Gewichte wie 1, 1, 2 sind möglich; "
                          "„Gewichte normieren“ rechnet sie um."),
                 font=(UI, 9), fg=S_COL, bg=PANEL, justify="left", anchor="w",
                 wraplength=px(440)).pack(fill="x", padx=px(20), pady=(0, px(20)))

        intro = EinleitungEigene(self, self.right.inner)
        intro.frame.pack(fill="x", padx=px(24), pady=(px(18), px(8)))
        self.karten_box = tk.Frame(self.right.inner, bg=BG)
        self.karten_box.pack(fill="x")
        self.end = EndKarte(self, self.right.inner)
        self.end.frame.pack(fill="x", padx=px(24), pady=px(8))
        tk.Frame(self.right.inner, bg=BG, height=px(16)).pack()

        for _ in range(2):
            self._neuer_editor(fairer_wuerfel())
        self.neu_berechnen()

    # ------------------------------------------------------------ Würfe
    def _neuer_editor(self, vert):
        e = WurfEditor(self, self.ed_box, len(self.editoren) + 1, vert)
        e.frame.pack(fill="x", padx=px(18), pady=px(6))
        self.editoren.append(e)
        return e

    def hinzufuegen(self):
        if len(self.editoren) >= MAX_WUERFE:
            self.banner.config(text=f"Höchstens {MAX_WUERFE} Würfe.")
            return
        self._neuer_editor(fairer_wuerfel())
        self.planen()

    def entferne(self, editor):
        if len(self.editoren) <= 2:
            self.banner.config(text="Mindestens zwei Würfe – sonst gibt es nichts zu falten.")
            return
        self.editoren.remove(editor)
        editor.frame.destroy()
        for i, e in enumerate(self.editoren, 1):
            e.set_index(i)
        self.planen()

    def planen(self):
        if self._job:
            self.after_cancel(self._job)
        self._job = self.after(450, self.neu_berechnen)

    # ------------------------------------------------------------ Rechnen
    def neu_berechnen(self):
        self._job = None
        if len(self.editoren) < 2:
            return
        schlecht = [e for e in self.editoren if e.verteilung is None]
        if schlecht:
            namen = ", ".join(f"X{tief(e.i)}" for e in schlecht)
            self.banner.config(text=f"⚠  Ungültige Eingabe bei {namen} – die Karten rechts "
                                    f"zeigen noch den letzten gültigen Stand.")
            return
        self.banner.config(text="")
        self.dists = [e.verteilung for e in self.editoren]
        self.modelle, s = [], self.dists[0]
        for x in self.dists[1:]:
            mod = FaltungsModell(s, x)
            self.modelle.append(mod)
            s = mod.ps
        while len(self.schritt_karten) < len(self.modelle):
            k = SchrittKarte(self, self.karten_box)
            k.frame.pack(fill="x", padx=px(24), pady=px(8))
            self.schritt_karten.append(k)
        while len(self.schritt_karten) > len(self.modelle):
            self.schritt_karten.pop().frame.destroy()
        for m, (k, mod) in enumerate(zip(self.schritt_karten, self.modelle), 2):
            k.setze(m, mod)
        self.end.setze(self.dists, self.modelle[-1])
        self.alles_neu()

    def toggle_dez(self):
        self.dez = not self.dez
        self.dez_btn.set_text("Anzeige:  Dezimal" if self.dez else "Anzeige:  Brüche")
        self.alles_neu()

    # ------------------------------------------------------------ Zeichnen
    def karten(self):
        return [*self.schritt_karten, self.end]

    def alles_neu(self):
        for k in self.karten():
            k.dirty = True
        self.update_idletasks()
        self._draw_dirty()

    def _card_visible(self, card):
        c = self.right.canvas
        if c.winfo_height() <= 1:
            return True
        top = c.canvasy(0)
        bot = top + c.winfo_height()
        y0 = card.frame.winfo_rooty() - self.right.inner.winfo_rooty()
        return y0 + card.frame.winfo_height() >= top and y0 <= bot

    def _draw_dirty(self):
        for k in self.karten() if hasattr(self, "end") else ():
            if k.dirty and self._card_visible(k):
                k.render()

    def hover(self, _widget):
        pass


# --------------------------------------------------------------------------- #
#  Anwendung
# --------------------------------------------------------------------------- #
FR.KEY_STYLES["tab_on"] = dict(bg="#EDE9FE", hover="#EDE9FE", down="#DDD6FE", fg="#5B21B6",
                               border="#C4B5FD")
FR.KEY_STYLES["tab_off"] = dict(bg=CARD, hover="#F5F3FF", down="#EDE9FE", fg="#334155",
                                border=BORDER)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        FR.SCALE = max(1.0, self.winfo_fpixels("1i") / 96.0)
        FR.DPI = 96.0 * FR.SCALE
        self.title("Diskrete Faltung – Faltungssumme (am Beispiel Würfelsummen)")
        self.configure(bg=BG)
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"{min(px(1560), sw - 40)}x{min(px(980), sh - 80)}+10+10")
        self.minsize(px(1100), px(640))
        try:
            self.state("zoomed")
        except tk.TclError:
            pass
        FR.App._style(self)
        self._build()
        self.protocol("WM_DELETE_WINDOW", self._quit)
        self.bind_all("<MouseWheel>", self._wheel)
        self.bind_all("<Motion>", self._motion, add="+")

    def _build(self):
        hdr = tk.Frame(self, bg=CARD)
        hdr.pack(fill="x")
        tk.Frame(self, bg=BORDER, height=1).pack(fill="x")
        logo = tk.Canvas(hdr, width=px(46), height=px(46), bg=CARD, highlightthickness=0)
        round_rect(logo, 2, 2, px(44), px(44), px(12), fill=ERG_COL, outline=ERG_COL)
        for dx, dy in AUGEN[5]:
            x, y = px(23) + dx * px(10), px(23) - dy * px(10)
            logo.create_oval(x - px(4), y - px(4), x + px(4), y + px(4), fill="white", outline="")
        logo.pack(side="left", padx=(px(20), px(12)), pady=px(12))
        tt = tk.Frame(hdr, bg=CARD)
        tt.pack(side="left")
        tk.Label(tt, text="Diskrete Faltung – Faltungssumme", font=(UI_SEMI, 18), fg=TEXT, bg=CARD,
                 anchor="w").pack(fill="x")
        tk.Label(tt, text="am Beispiel Würfelsummen:  spiegeln  ·  verschieben  ·  multiplizieren  ·  "
                          "summieren", font=(UI, 10), fg=MUTED, bg=CARD, anchor="w").pack(fill="x")
        ffig = Figure(figsize=(px(430) / FR.DPI, px(72) / FR.DPI), dpi=FR.DPI, facecolor=CARD)
        ffig.text(0.02, 0.5, r"$y[n] = (x \ast h)[n] = \sum_{k=-\infty}^{\infty} x[k]\,h[n-k]$", fontsize=14,
                  va="center", color=TEXT)
        fc = FigureCanvasTkAgg(ffig, master=hdr)
        fc.get_tk_widget().configure(width=px(430), height=px(72), bg=CARD, highlightthickness=0)
        fc.get_tk_widget().pack(side="left", padx=px(30))
        fc.draw()

        # Reiter
        self.reiter_btn = {
            "eigene": KeyButton(hdr, "Eigene Würfel", lambda: self.zeige("eigene"),
                                kind="tab_off", width=150, height=40, font=(UI_SEMI, 10), bg=CARD),
            "zwei": KeyButton(hdr, "Zwei Würfel", lambda: self.zeige("zwei"), kind="tab_on",
                              width=140, height=40, font=(UI_SEMI, 10), bg=CARD),
        }
        self.reiter_btn["eigene"].pack(side="right", padx=(px(6), px(24)))
        self.reiter_btn["zwei"].pack(side="right")

        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True)
        self.tab = ZweiWuerfelTab(self, body, FaltungsModell(fairer_wuerfel(), fairer_wuerfel()))
        self.tab.pack(fill="both", expand=True)
        self.eigene = EigeneWuerfelTab(self, body)       # zunächst verborgen
        self.reiter = {"zwei": self.tab, "eigene": self.eigene}
        self.aktiv = "zwei"

    def zeige(self, name):
        """Reiter umschalten; die Anzeige Bruch/Dezimal wird mitgenommen."""
        if name == self.aktiv:
            return
        alt, neu = self.reiter[self.aktiv], self.reiter[name]
        if self.tab.playing:
            self.tab.toggle_play()
        alt.pack_forget()
        if neu.dez != alt.dez:
            neu.toggle_dez()
        neu.pack(fill="both", expand=True)
        self.aktiv = name
        for key, b in self.reiter_btn.items():
            b.st = FR.KEY_STYLES["tab_on" if key == name else "tab_off"]
            b._draw()
        self.after(60, neu.alles_neu)

    def _wheel(self, e):
        w = self.winfo_containing(e.x_root, e.y_root)
        while w is not None and not isinstance(w, ScrollFrame):
            w = w.master
        if w is not None and e.delta:
            steps = max(1, abs(e.delta) // 120)
            w.scroll(-steps if e.delta > 0 else steps)
            self.after(30, self._hover_at_pointer)

    def _motion(self, e):
        try:
            w = self.winfo_containing(e.x_root, e.y_root)
        except (KeyError, tk.TclError):
            return
        self.reiter[self.aktiv].hover(w)

    def _hover_at_pointer(self):
        try:
            x, y = self.winfo_pointerxy()
            self.reiter[self.aktiv].hover(self.winfo_containing(x, y))
        except (KeyError, tk.TclError):
            pass

    def _quit(self):
        self.tab.playing = False
        self.quit()
        self.destroy()


# --------------------------------------------------------------------------- #
#  Selbsttest:  python fal_faltungssumme.py --test
# --------------------------------------------------------------------------- #
def selbsttest():
    w = fairer_wuerfel()
    m = FaltungsModell(w, w)
    erwartet = {n: Fraction(6 - abs(n - 7), 36) for n in range(2, 13)}
    assert m.ps == erwartet, m.ps
    assert sum(m.ps.values()) == 1
    assert m.P(7) == Fraction(6, 36) and m.P(2) == Fraction(1, 36) and m.P(12) == Fraction(1, 36)
    assert m.P(1) == 0 and m.P(13) == 0
    assert [(k, j) for k, j, _ in m.produkte(7)] == [(1, 6), (2, 5), (3, 4), (4, 3), (5, 2), (6, 1)]
    assert all(v == Fraction(1, 36) for _, _, v in m.produkte(4))
    assert m.nenner_s == 36 and m.nenner_x == 6
    assert fmt_p(m.P(7), 36) == "6/36" and fmt_p(m.P(7), 36, True) == "0.1667"
    # Vergleich mit numpy
    ref = np.convolve(np.full(6, 1 / 6), np.full(6, 1 / 6))
    assert np.allclose([float(m.P(n)) for n in range(2, 13)], ref)
    # Struktur für später: drei Würfel, gezinkte und 8-seitige Würfel
    drei = faltung(faltung(w, w), w)
    assert drei[10] == Fraction(27, 216) and drei[3] == Fraction(1, 216) and sum(drei.values()) == 1
    gez = {1: Fraction(1, 10), 2: Fraction(1, 10), 3: Fraction(1, 10), 4: Fraction(1, 10),
           5: Fraction(1, 10), 6: Fraction(1, 2)}
    mg = FaltungsModell(gez, w)
    assert sum(mg.ps.values()) == 1 and mg.P(12) == Fraction(1, 12)
    m8 = FaltungsModell(fairer_wuerfel(8), w)
    assert m8.nmin == 2 and m8.nmax == 14 and m8.P(9) == Fraction(6, 48)
    # Simulation nähert sich an
    rng = np.random.default_rng(1)
    xs, ys = m.ziehen(rng, 200_000)
    rel = np.bincount(xs + ys, minlength=13)[2:13] / len(xs)
    fehler = np.max(np.abs(rel - ref))
    assert fehler < 0.005, fehler

    # ---- Reiter „Eigene Würfel“ ------------------------------------------
    kette = faltungskette([w, w, w])
    assert kette[0] == w and kette[1] == m.ps
    assert kette[2][10] == Fraction(27, 216) and sum(kette[2].values()) == 1
    assert FaltungsModell(m.ps, w).P(10) == Fraction(27, 216)
    # Summand für Summand wie in der Karte:  P(S₃=10) = Σ P(S₂=k)·P(X₃=10−k)
    m3 = FaltungsModell(m.ps, w)
    assert sum(m3.px[k] * m3.py[j] for k, j, _ in m3.produkte(10)) == Fraction(27, 216)
    assert fmt_p(m3.px[7], m3.nenner_x) == "6/36" and m3.nenner_s == 216
    # Würfel + Münze: Randwerte 1/12, Mitte 2/12
    wm = faltungskette([w, vorlage_muenze()])[-1]
    assert list(wm) == list(range(1, 8))
    assert wm[1] == wm[7] == Fraction(1, 12)
    assert all(wm[n] == Fraction(2, 12) for n in range(2, 7))
    # 8-seitiger + 6-seitiger Würfel
    w86 = faltungskette([fairer_wuerfel(8), w])[-1]
    assert w86 == {n: Fraction(min(n - 1, 6, 15 - n), 48) for n in range(2, 15)}
    assert sum(w86.values()) == 1 and erwartungswert(w86) == Fraction(8)
    # negative Werte und Lücken
    neg = faltungskette([{-1: Fraction(1, 2), 1: Fraction(1, 2)}] * 2)[-1]
    assert neg == {-2: Fraction(1, 4), -1: 0, 0: Fraction(1, 2), 1: 0, 2: Fraction(1, 4)}
    # Erwartungswert addiert sich
    assert erwartungswert(kette[2]) == Fraction(21, 2)
    # Normieren und Einlesen
    assert normiere({1: 1, 2: 1, 3: 2}) == {1: Fraction(1, 4), 2: Fraction(1, 4), 3: Fraction(1, 2)}
    assert normiere({0: Fraction(1, 3), 1: Fraction(1, 3)}) == vorlage_muenze()
    v, f, s = parse_verteilung([("1", "1/2"), ("2", "0,25"), (" −3 ", "1 / 4"), ("", "")])
    assert f is None and v == {-3: Fraction(1, 4), 1: Fraction(1, 2), 2: Fraction(1, 4)}
    assert parse_verteilung([("1", "1/2"), ("1", "1/2")])[1].startswith("Der Wert 1")
    assert parse_verteilung([("1", "-1/2"), ("2", "3/2")])[1] is not None
    assert parse_verteilung([("a", "1")])[1] is not None
    assert parse_verteilung([("1", "x")])[1] is not None
    v, f, s = parse_verteilung([("1", "1"), ("2", "1")])
    assert v is None and s == 2 and "≠ 1" in f
    v, f, s = parse_verteilung([("1", "1"), ("2", "1")], summe_pruefen=False)
    assert normiere(v) == {1: Fraction(1, 2), 2: Fraction(1, 2)}
    assert sum(vorlage_gezinkt().values()) == 1

    print("n   P(S=n)   dezimal   exakt (6−|n−7|)/36")
    for n in range(2, 13):
        print(f"{n:<3} {fmt_p(m.P(n), 36):>6}   {float(m.P(n)):.4f}    {erwartet[n]}")
    print(f"Summe = {sum(m.ps.values())}")
    print(f"Simulation 200 000 Würfe: größte Abweichung {fehler:.4f}")
    print(f"Drei Würfel: P(S3=10) = {kette[2][10]} = 27/216,  E[S3] = {erwartungswert(kette[2])}")
    print("Würfel + Münze:", "  ".join(f"{n}:{fmt_p(p, 12)}" for n, p in wm.items()))
    print("8er + 6er:", "  ".join(f"{n}:{fmt_p(p, 48)}" for n, p in w86.items()))
    print("Alle Tests bestanden.")


def main():
    if "--test" in sys.argv:
        selbsttest()
        return
    if sys.platform == "win32":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    App().mainloop()


if __name__ == "__main__":
    main()
