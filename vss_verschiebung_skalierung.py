"""
Verschiebung und Skalierung von Signalen – verschieben, strecken, stauchen, spiegeln, skalieren

    y(t) = A · x((t − t₀) / T) + a₀

Links wird x(t) frei als Formel eingegeben (Tastatur oder Bildschirm-Tastenfeld, wie bei der
zeitkontinuierlichen Faltung). Rechts wird die Transformation mit Reglern oder Eingabefeldern eingestellt:

    A   Amplitude        (A < 0 spiegelt an der t-Achse)
    t₀  Verschiebung     (t₀ > 0 schiebt nach rechts)
    T   Zeitskalierung   (|T| > 1 streckt, |T| < 1 staucht, T < 0 spiegelt an t = 0)
    a₀  Offset           (Verschiebung in Amplitudenrichtung: hebt an bzw. senkt ab)

Ein einziges Diagramm zeigt x(t) gestrichelt und y(t) farbig. Dirac-Impulse werden als
Pfeile gezeichnet, ihr Gewicht wird beim Stauchen/Strecken korrekt mitskaliert:
δ(at) = δ(t) / |a|.

Start:  python vss_verschiebung_skalierung.py
Test:   python vss_verschiebung_skalierung.py --test
"""
from __future__ import annotations

import ctypes
import math
import sys
import tkinter as tk

import numpy as np

import fal_faltungsintegral as FR          # Parser, Design, Tastenfeld, Widgets
from fal_faltungsintegral import (BG, BORDER, CARD, MUTED, PANEL, S_COL, TEXT, UI,  # noqa: E402
                             UI_SEMI, X_COL, KeyButton, ScrollFrame, Slider, round_rect)
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

Y_COL = "#EA580C"                    # Ergebnis y(t) – orange
HI_BG = "#FFF7ED"                    # Hervorhebung im Erklärfenster
HI_BORDER = "#FDBA74"
N_COL = FR.N_COL
T_MIN = 0.1                          # kleinster zulässiger Betrag von T


def px(v: float) -> int:
    return FR.px(v)


def fmt(v: float, digits: int = 4) -> str:
    return FR.fmt(v, digits, "-")


# --------------------------------------------------------------------------- #
#  Formel-Umformung:  x(t)  →  A·x(a·t − b) + c   als Syntaxbaum
# --------------------------------------------------------------------------- #
def _num(v: float):
    return ("num", float(abs(v)), fmt(abs(v)))


def _signed(node, negative: bool):
    return ("neg", node) if negative else node


def has_t(n) -> bool:
    if n[0] == "t":
        return True
    return any(isinstance(c, tuple) and has_t(c) for c in n[1:])


def linear(n):
    """(k, d) mit n = k·t + d, falls n in t linear ist – sonst None."""
    kind = n[0]
    if kind == "num":
        return 0.0, n[1]
    if kind == "const":
        return 0.0, math.pi if n[1] == "pi" else math.e
    if kind == "t":
        return 1.0, 0.0
    if kind == "neg":
        r = linear(n[1])
        return None if r is None else (-r[0], -r[1])
    if kind in ("add", "sub", "mul", "div"):
        a, b = linear(n[1]), linear(n[2])
        if a is None or b is None:
            return None
        if kind == "add":
            return a[0] + b[0], a[1] + b[1]
        if kind == "sub":
            return a[0] - b[0], a[1] - b[1]
        if kind == "mul":
            if a[0] == 0:
                return a[1] * b[0], a[1] * b[1]
            if b[0] == 0:
                return b[1] * a[0], b[1] * a[1]
            return None
        if b[0] == 0 and b[1] != 0:                      # div durch Konstante
            return a[0] / b[1], a[1] / b[1]
        return None
    if kind == "pow":
        a, b = linear(n[1]), linear(n[2])
        if a is not None and b is not None and a[0] == 0 and b[0] == 0:
            try:
                return 0.0, float(a[1] ** b[1])
            except (OverflowError, ValueError, ZeroDivisionError):
                return None
        return None
    return None


def _close(v, w):
    return abs(v - w) < 1e-9


def lin_node(k: float, d: float):
    """Schöner Baum für k·t + d, z. B. 2t − 2,  −t + 1,  (t − 1)/4."""
    if _close(k, 0):
        return _signed(_num(d), d < 0)
    m = 1
    if abs(k) < 1:
        inv = 1 / abs(k)
        if _close(inv, round(inv)) and round(inv) > 1:
            m = int(round(inv))
    kk, dd = k * m, d * m
    if _close(abs(kk), 1):
        tt = ("t",)
    else:
        tt = ("mul", _num(kk), ("t",), True)
    node = _signed(tt, kk < 0)
    if not _close(dd, 0):
        node = ("add" if dd > 0 else "sub", node, _num(dd))
    if m > 1:
        node = ("div", node, _num(m))
    return node


def substitute(n, inner):
    """Ersetzt t durch den Baum inner und schreibt lineare Teilausdrücke schön um."""
    if n[0] == "t":
        return inner
    if has_t(n) and n[0] != "num":
        lin = linear(n)
        if lin is not None:
            # lineare Teilausdrücke direkt mit dem neuen Argument zusammenfassen
            li = linear(inner)
            if li is not None:
                return lin_node(lin[0] * li[0], lin[0] * li[1] + lin[1])
    out = [n[0]]
    for c in n[1:]:
        out.append(substitute(c, inner) if isinstance(c, tuple) else c)
    return tuple(out)


def transformed_tree(ast, A, t0, T, c):
    """Syntaxbaum von y(t) = A·x((t − t0)/T) + c."""
    a, b = 1.0 / T, t0 / T
    node = ast if (_close(a, 1) and _close(b, 0)) else substitute(ast, lin_node(a, -b))
    if _close(A, 0):
        node = _num(0)
    elif _close(A, -1):
        node = ("neg", node)
    elif not _close(A, 1):
        node = _signed(("mul", _num(A), node, True), A < 0)
    if not _close(c, 0):
        if _close(A, 0):
            node = _signed(_num(c), c < 0)
        else:
            node = ("add" if c > 0 else "sub", node, _num(c))
    return node


def lin_tex(k: float, d: float) -> str:
    s = "t" if _close(k, 1) else "-t" if _close(k, -1) else f"{fmt(k)}t"
    if not _close(d, 0):
        s += f" + {fmt(d)}" if d > 0 else f" - {fmt(-d)}"
    return s


def arg_tex(t0: float, T: float) -> str:
    """LaTeX für das Argument (t − t0)/T in der Lehrbuch-Form."""
    num = "t" if _close(t0, 0) else (f"t - {fmt(t0)}" if t0 > 0 else f"t + {fmt(-t0)}")
    if _close(T, 1):
        return num
    if _close(T, -1):
        return "-t" if _close(t0, 0) else rf"-\left({num}\right)"
    return r"\frac{" + num + "}{" + fmt(T) + "}"


def frame_tex(A, t0, T, c, arg):
    pre = "" if _close(A, 1) else "-" if _close(A, -1) else rf"{fmt(A)}\cdot "
    post = "" if _close(c, 0) else (f" + {fmt(c)}" if c > 0 else f" - {fmt(-c)}")
    return rf"{pre}x\left({arg}\right){post}"


# --------------------------------------------------------------------------- #
#  Numerik
# --------------------------------------------------------------------------- #
N_GRID = 6000


def impulses_on(ast, lo: float, hi: float):
    """Dirac-Impulse (Ort, Gewicht) von x(u) für u in [lo, hi]."""
    if not FR.has_delta(ast):
        return []
    dt = (hi - lo) / N_GRID
    tau = lo + (np.arange(N_GRID) + 0.5) * dt
    return FR.Signal(ast, 1e12, tau, dt).impulses


def regular(ast, u):
    v = FR.evaluate(ast, u)
    with np.errstate(invalid="ignore"):
        v[~np.isfinite(v) | (np.abs(v) > 1e6)] = np.nan
    return v


class Model:
    """x(t) und y(t) = A·x((t − t0)/T) + c auf dem Zeitfenster [−V, V]."""

    def __init__(self, ast, V):
        self.ast, self.V = ast, V
        self.t = np.linspace(-V, V, 4001)
        self.x = regular(ast, self.t)
        self.x_imps = [(p, w) for p, w in impulses_on(ast, -V, V) if abs(p) <= V]

    def y(self, A, t0, T, c):
        u = (self.t - t0) / T
        y = A * regular(self.ast, u) + c
        u1, u2 = sorted(((-self.V - t0) / T, (self.V - t0) / T))
        pad = (u2 - u1) * 0.002
        imps = []
        for p, w in impulses_on(self.ast, u1 - pad, u2 + pad):
            pos = t0 + T * p                           # δ((t−t0)/T − p) = |T|·δ(t − t0 − pT)
            wy = A * abs(T) * w
            if abs(pos) <= self.V * (1 + 1e-9) and abs(wy) > 1e-9:
                imps.append((pos, wy))
        return y, imps

    def base(self, A, t0, T, c, pos):
        """Wert des regulären Anteils an der Stelle pos (Fußpunkt eines Pfeils)."""
        v = A * regular(self.ast, np.array([(pos - t0) / T]))[0] + c
        return 0.0 if not np.isfinite(v) else float(v)


# --------------------------------------------------------------------------- #
#  Zeichnen
# --------------------------------------------------------------------------- #
def draw_arrows(ax, imps, bases, color, alpha=1.0, label=True, lw=2.4, zorder=7):
    arts = []
    for (pos, w), b in zip(imps, bases):
        arts.append(ax.annotate(
            "", xy=(pos, b + w), xytext=(pos, b), zorder=zorder,
            arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, alpha=alpha,
                            shrinkA=0, shrinkB=0, mutation_scale=16)))
        if label and abs(w - 1) > 1e-6:
            arts.append(ax.annotate(
                f"({fmt(w, 3).replace('-', '−')})", xy=(pos, b + w), xytext=(6, -2 if w > 0 else 2),
                textcoords="offset points", va="top" if w > 0 else "bottom",
                color=color, alpha=alpha, fontsize=10, fontweight="bold", zorder=zorder))
    return arts


def tick_step(V):
    return 0.5 if V <= 3 else 1 if V <= 8 else 2 if V <= 16 else 5


def fit_text(canvas, fig, txt, size):
    """Text so verkleinern, dass er in die Figur passt."""
    txt.set_fontsize(size)
    try:
        canvas.draw()
        bb = txt.get_window_extent(canvas.get_renderer())
        W = fig.bbox.width
        if bb.width > 0.97 * W:
            txt.set_fontsize(max(7.0, size * 0.97 * W / bb.width))
            canvas.draw()
    except Exception:
        txt.set_text("")
        canvas.draw()


# --------------------------------------------------------------------------- #
#  Erklärfenster
# --------------------------------------------------------------------------- #
OPS = [
    ("shift", "Verschieben", "x(t − t₀)", "t₀ > 0: nach rechts,  t₀ < 0: nach links"),
    ("stretch", "Strecken", "x(t / T),  |T| > 1", "Funktion wird um den Faktor |T| breiter"),
    ("compress", "Stauchen", "x(t / T),  |T| < 1", "Funktion wird schmaler;  Dirac: δ(at) = δ(t) / |a|"),
    ("mirror_t", "Spiegeln an t = 0", "x(−t)", "T < 0: links und rechts werden vertauscht"),
    ("amp", "Skalieren", "A · x(t)", "|A| > 1: höher,  |A| < 1: flacher"),
    ("mirror_a", "Spiegeln an der t-Achse", "−x(t)", "A < 0: oben und unten werden vertauscht"),
    ("offset", "Offset", "x(t) + a₀", "a₀ > 0: nach oben,  a₀ < 0: nach unten"),
    ("order", "Achtung", "x(at − b) = x(a(t − b/a))", "verschoben wird um b/a, nicht um b!"),
]


def active_ops(A, t0, T, c):
    act = set()
    if not _close(t0, 0):
        act.add("shift")
    if abs(T) > 1 + 1e-9:
        act.add("stretch")
    if abs(T) < 1 - 1e-9:
        act.add("compress")
    if T < 0:
        act.add("mirror_t")
    if not _close(abs(A), 1):
        act.add("amp")
    if A < 0:
        act.add("mirror_a")
    if not _close(c, 0):
        act.add("offset")
    if "shift" in act and not _close(abs(T), 1):
        act.add("order")
    return act


def describe(A, t0, T, c):
    """Kurze Liste der wirksamen Operationen in Worten."""
    parts = []
    if T < 0:
        parts.append("Spiegelung an t = 0")
    if abs(T) > 1 + 1e-9:
        parts.append(f"Streckung (Breite × {fmt(abs(T), 3)})")
    elif abs(T) < 1 - 1e-9:
        parts.append(f"Stauchung (Breite × {fmt(abs(T), 3)})")
    if not _close(t0, 0):
        parts.append(f"Verschiebung um {fmt(abs(t0), 3)} nach {'rechts' if t0 > 0 else 'links'}")
    if _close(A, 0):
        parts.append("A = 0: das Signal verschwindet")
    else:
        if A < 0:
            parts.append("Spiegelung an der t-Achse")
        if abs(A) > 1 + 1e-9:
            parts.append(f"Verstärkung (Höhe × {fmt(abs(A), 3)})")
        elif abs(A) < 1 - 1e-9:
            parts.append(f"Abschwächung (Höhe × {fmt(abs(A), 3)})")
    if not _close(c, 0):
        parts.append(f"{'Anhebung' if c > 0 else 'Absenkung'} um {fmt(abs(c), 3)}")
    return "   ·   ".join(parts).replace("-", "−") if parts else "keine Veränderung:  y(t) = x(t)"


class InfoPanel:
    """Zuklappbare Seitenleiste neben dem Diagramm mit kurzer Erklärung der Operationen.
    Die gerade wirksamen Operationen werden farbig hervorgehoben."""

    def __init__(self, parent, on_toggle):
        self.open, self.on_toggle = False, on_toggle
        f = self.frame = tk.Frame(parent, bg=CARD, highlightthickness=1,
                                  highlightbackground=BORDER, width=px(370))
        head = tk.Frame(f, bg=CARD)
        head.pack(fill="x", padx=px(14), pady=(px(10), px(4)))
        tk.Label(head, text="ℹ  Operationen kurz erklärt", font=(UI_SEMI, 11), fg=TEXT,
                 bg=CARD).pack(side="left")
        close = tk.Label(head, text="✕", font=(UI, 11), fg=MUTED, bg=CARD, cursor="hand2")
        close.pack(side="right")
        close.bind("<Button-1>", lambda e: self.toggle())
        tk.Label(f, text="farbig = in der aktuellen Transformation enthalten", font=(UI, 9), fg=MUTED,
                 bg=CARD, anchor="w").pack(fill="x", padx=px(14), pady=(0, px(4)))
        sf = ScrollFrame(f, bg=CARD, width=px(330))
        sf.pack(fill="both", expand=True, pady=(0, px(6)))
        self.rows = {}
        for key, name, formula, text in OPS:
            cell = tk.Frame(sf.inner, bg=CARD)
            cell.pack(fill="x", padx=px(6), pady=px(1))
            top = tk.Frame(cell, bg=CARD)
            top.pack(fill="x", padx=px(8), pady=(px(2), 0))
            l1 = tk.Label(top, text=name, font=(UI_SEMI, 10), fg=TEXT, bg=CARD, anchor="w")
            l1.pack(side="left")
            l2 = tk.Label(top, text=formula, font=("Cambria", 12, "italic"), fg=X_COL, bg=CARD)
            l2.pack(side="right", padx=(0, px(4)))
            l3 = tk.Label(cell, text=text, font=(UI, 9), fg=MUTED, bg=CARD, anchor="w",
                          justify="left", wraplength=px(330))
            l3.pack(fill="x", padx=px(8), pady=(0, px(2)))
            self.rows[key] = [l1, l2, l3, top, cell]

    def toggle(self):
        self.open = not self.open
        self.on_toggle(self.open)

    def highlight(self, act):
        for key, cells in self.rows.items():
            bg = HI_BG if key in act else CARD
            for c in cells:
                c.config(bg=bg)
            cells[0].config(fg=Y_COL if key in act else TEXT)


# --------------------------------------------------------------------------- #
#  Parameter-Zeile  (Symbol | Regler | Eingabefeld)
# --------------------------------------------------------------------------- #
class ParamRow:
    def __init__(self, app, parent, key, symbol, name, frm, to, value, res=0.05, step=0.1):
        self.app, self.key, self.step = app, key, step
        self.frame = tk.Frame(parent, bg=CARD)
        lab = tk.Frame(self.frame, bg=CARD, width=px(118), height=px(38))
        lab.pack_propagate(False)
        lab.pack(side="left")
        tk.Label(lab, text=symbol, font=("Cambria", 16, "italic"), fg=Y_COL, bg=CARD).pack(
            side="left")
        tk.Label(lab, text=name, font=(UI, 9), fg=MUTED, bg=CARD, justify="left").pack(
            side="left", padx=(px(6), 0))
        self.var = tk.StringVar(value=fmt(value))
        self.entry = tk.Entry(self.frame, textvariable=self.var, width=7, font=(UI, 12),
                              relief="flat", bd=0, bg=FR.INPUT_BG, fg=TEXT, justify="center",
                              insertbackground=Y_COL, highlightthickness=1,
                              highlightbackground=BORDER, highlightcolor=Y_COL)
        self.entry.pack(side="right", ipady=px(3))
        self.slider = Slider(self.frame, frm, to, value, command=self._from_slider, color=Y_COL,
                             resolution=res, origin=0.0 if frm < 0 < to else None)
        self.slider.pack(side="left", fill="x", expand=True, padx=(0, px(8)))
        self.entry.bind("<Return>", lambda e: self._from_entry())
        self.entry.bind("<KP_Enter>", lambda e: self._from_entry())
        self.entry.bind("<FocusOut>", lambda e: self._from_entry(quiet=True))
        for w in (self.slider, self.entry):
            w.bind("<MouseWheel>", self._wheel)

    def _from_slider(self, v):
        self.app.set_param(self.key, v, source="slider")

    def _from_entry(self, quiet=False):
        txt = self.var.get().strip()
        try:
            ast = FR.parse(txt)
            if has_t(ast):
                raise FR.ParseError("t ist hier nicht erlaubt")
            v = float(FR.evaluate(ast, np.zeros(1))[0])
            if not np.isfinite(v):
                raise FR.ParseError("kein endlicher Wert")
        except Exception as ex:
            self.entry.config(highlightbackground=N_COL, highlightcolor=N_COL)
            if not quiet:
                self.app.status(f"{self.key}: {ex}", error=True)
            return "break"
        self.entry.config(highlightbackground=BORDER, highlightcolor=Y_COL)
        self.app.set_param(self.key, v, source="entry")
        return "break"

    def _wheel(self, e):
        if e.delta:
            d = self.step if e.delta > 0 else -self.step
            self.app.set_param(self.key, round(self.app.p[self.key] + d, 6), source="wheel")
        return "break"

    def show(self, v, text=True):
        if v < self.slider.frm or v > self.slider.to:
            self.slider.set_range(min(self.slider.frm, v), max(self.slider.to, v))
        self.slider.set(v)
        if text:
            self.var.set(fmt(v))
            self.entry.config(highlightbackground=BORDER, highlightcolor=Y_COL)


# --------------------------------------------------------------------------- #
#  Anwendung
# --------------------------------------------------------------------------- #
NEUTRAL = dict(A=1.0, t0=0.0, T=1.0, c=0.0)
EXAMPLES = [
    ("Rechteck verschieben", "rect(t)", dict(A=1, t0=1, T=1, c=0)),
    ("Dreieck strecken", "tri(t)", dict(A=1, t0=0, T=2, c=0)),
    ("Exponential spiegeln", "e^(-t)·σ(t)", dict(A=1, t0=0, T=-1, c=0)),
    ("Dirac-Impulse stauchen", "δ(t)+0.5δ(t-2)", dict(A=1, t0=0, T=0.5, c=0)),
    ("Rampe im Fenster", "2(-2-t)rect(t+2)", NEUTRAL),
    ("Gefensterter Kosinus", "rect(t/2)·cos(πt)", NEUTRAL),
    ("Impulsfolge", "δ(t+2)-δ(t+1)+δ(t)-δ(t-1)+δ(t-2)-δ(t-3)", NEUTRAL),
    ("Sinus ab t = 0", "sin(2πt)·σ(t)", dict(A=1.5, t0=-0.5, T=1, c=0)),
]
PARAMS = [  # key, Symbol, Name, von, bis, Auflösung, Mausrad-Schritt
    ("A", "A", "Amplitude", -3, 3, 0.05, 0.1),
    ("t0", "t₀", "Verschie-\nbung", -4, 4, 0.05, 0.1),
    ("T", "T", "Zeit-\nskalierung", -4, 4, 0.05, 0.1),
    ("c", "a₀", "Offset", -3, 3, 0.05, 0.1),
]


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        FR.SCALE = max(1.0, self.winfo_fpixels("1i") / 96.0)
        FR.DPI = 96.0 * FR.SCALE
        self.title("VSS – Verschiebung und Skalierung von Signalen")
        self.configure(bg=BG)
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"{min(px(1560), sw - 40)}x{min(px(980), sh - 80)}+10+10")
        self.minsize(px(1000), px(640))
        try:
            self.state("zoomed")
        except tk.TclError:
            pass

        self.V = 4.0
        self.p = dict(NEUTRAL)
        self.model = None
        self.show_x = tk.BooleanVar(value=True)
        self.ylim = None
        self.dyn = []
        self._job = self._recalc_job = self._zoom_job = None

        self._build()
        self.protocol("WM_DELETE_WINDOW", self._quit)
        self.bind_all("<MouseWheel>", self._wheel)
        self.load_example(EXAMPLES[0])

    # ---------------------------------------------------------------- Aufbau
    def _build(self):
        FR.App._style(self)
        hdr = tk.Frame(self, bg=CARD)
        hdr.pack(fill="x")
        tk.Frame(self, bg=BORDER, height=1).pack(fill="x")
        logo = tk.Canvas(hdr, width=px(46), height=px(46), bg=CARD, highlightthickness=0)
        round_rect(logo, 2, 2, px(44), px(44), px(12), fill=Y_COL, outline=Y_COL)
        logo.create_text(px(23), px(24), text="⇆", fill="white", font=(UI, 20, "bold"))
        logo.pack(side="left", padx=(px(20), px(12)), pady=px(12))
        tt = tk.Frame(hdr, bg=CARD)
        tt.pack(side="left")
        tk.Label(tt, text="Verschiebung und Skalierung von Signalen", font=(UI_SEMI, 18), fg=TEXT, bg=CARD,
                 anchor="w").pack(fill="x")
        tk.Label(tt, text="VSS  ·  verschieben  ·  strecken  ·  stauchen  ·  spiegeln  ·  skalieren",
                 font=(UI, 10), fg=MUTED, bg=CARD, anchor="w").pack(fill="x")
        ffig = Figure(figsize=(px(420) / FR.DPI, px(72) / FR.DPI), dpi=FR.DPI, facecolor=CARD)
        ffig.text(0.02, 0.5, r"$y(t) = A\cdot x\left(\frac{t-t_0}{T}\right) + a_0$",
                  fontsize=16, va="center", color=TEXT)
        fc = FigureCanvasTkAgg(ffig, master=hdr)
        fc.get_tk_widget().configure(width=px(420), height=px(72), bg=CARD, highlightthickness=0)
        fc.get_tk_widget().pack(side="left", padx=px(30))
        fc.draw()

        self.status_lbl = tk.Label(self, text="", font=(UI, 9), fg=MUTED, bg=BG, anchor="w")
        self.status_lbl.pack(side="bottom", fill="x", padx=px(12), pady=px(2))

        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True)
        self.left = ScrollFrame(body, bg=PANEL, width=px(450))
        self.left.pack(side="left", fill="y")
        tk.Frame(body, bg=BORDER, width=1).pack(side="left", fill="y")
        right = tk.Frame(body, bg=BG)
        right.pack(side="left", fill="both", expand=True, padx=px(20), pady=px(14))

        self._build_left(self.left.inner)
        self._build_transform(right)
        self.plot_row = tk.Frame(right, bg=BG)
        self.plot_row.pack(fill="both", expand=True, pady=(px(10), 0))
        self.info = InfoPanel(self.plot_row, self._show_info)
        self._build_plot(self.plot_row)

    def _section(self, parent, text):
        tk.Label(parent, text=text, font=(UI_SEMI, 9), fg=MUTED, bg=PANEL,
                 anchor="w").pack(fill="x", padx=px(20), pady=(px(16), px(6)))

    def _build_left(self, p):
        self._section(p, "FUNKTION")
        self.inp = FR.ExprInput(self, p, "x", X_COL, "Eingangssignal")
        self.inp.frame.pack(fill="x", padx=px(18), pady=px(5))
        self.inp.set_active(True)
        self.active = self.inp

        self._section(p, "TASTENFELD")
        kp = tk.Frame(p, bg=PANEL)
        kp.pack(fill="x", padx=px(16))
        for c in range(9):
            if c == 4:
                kp.grid_columnconfigure(c, minsize=px(10))
            else:
                kp.grid_columnconfigure(c, weight=1, uniform="key")
        for r in range(5):
            for c, (lbl, tpl, kind) in enumerate(FR.KEYS_LEFT[r]):
                self._key(kp, lbl, tpl, kind, r, c)
            for c, (lbl, tpl, kind) in enumerate(FR.KEYS_RIGHT[r]):
                self._key(kp, lbl, tpl, kind, r, c + 5)
        for c, (lbl, cmd, kind) in enumerate((("←", self.cursor_left, "act"),
                                              ("→", self.cursor_right, "act"),
                                              ("⌫", self.backspace, "act"),
                                              ("AC", self.clear, "clr"))):
            KeyButton(kp, lbl, cmd, kind=kind, font=(UI, 13)).grid(
                row=5, column=c, sticky="ew", padx=px(2), pady=px(2))
        KeyButton(kp, "↵   Übernehmen", lambda: self.commit(self.inp), kind="enter",
                  font=(UI_SEMI, 11)).grid(row=5, column=5, columnspan=4, sticky="ew",
                                           padx=px(2), pady=px(2))

        self._section(p, "BEISPIELE")
        ex = tk.Frame(p, bg=PANEL)
        ex.pack(fill="x", padx=px(16))
        ex.grid_columnconfigure(0, weight=1, uniform="ex")
        ex.grid_columnconfigure(1, weight=1, uniform="ex")
        for i, e in enumerate(EXAMPLES):
            KeyButton(ex, e[0], lambda e=e: self.load_example(e), kind="chip", height=36,
                      font=(UI, 10)).grid(row=i // 2, column=i % 2, sticky="ew",
                                          padx=px(2), pady=px(2))

        self._section(p, "SPEZIELLE FUNKTIONEN")
        tk.Label(p, text=FR.HELP, font=(UI, 10), fg=S_COL, bg=PANEL, justify="left", anchor="w",
                 wraplength=px(400)).pack(fill="x", padx=px(20), pady=(0, px(20)))

    def _key(self, parent, lbl, tpl, kind, r, c):
        font = ("Cambria", 15, "italic") if kind == "var" else \
               (UI, 13) if kind in ("num", "op") else (UI, 11)
        KeyButton(parent, lbl, lambda: self.insert(tpl), kind=kind, font=font).grid(
            row=r, column=c, sticky="ew", padx=px(2), pady=px(2))

    def _build_transform(self, parent):
        f = tk.Frame(parent, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        f.pack(fill="x")
        head = tk.Frame(f, bg=CARD)
        head.pack(fill="x", padx=px(18), pady=(px(10), 0))
        tk.Label(head, text="Transformation", font=(UI_SEMI, 14), fg=TEXT, bg=CARD).pack(
            side="left")
        for text, cmd in (("↺  Zurücksetzen", self.reset),
                          ("⇅  Spiegeln  −y(t)", self.mirror_y),
                          ("⇆  Spiegeln  y(−t)", self.mirror_t)):
            KeyButton(head, text, cmd, kind="chip", height=34, width=170, font=(UI, 10),
                      bg=CARD).pack(side="right", padx=(px(6), 0))
        self.info_btn = KeyButton(head, "ℹ  Operationen erklärt", lambda: self.info.toggle(),
                                  kind="chip", height=34, width=190, font=(UI, 10), bg=CARD)
        self.info_btn.pack(side="right", padx=(0, px(18)))

        self.ffig = Figure(figsize=(9, px(80) / FR.DPI), dpi=FR.DPI, facecolor=CARD)
        self.fcan = FigureCanvasTkAgg(self.ffig, master=f)
        fw = self.fcan.get_tk_widget()
        fw.configure(height=px(80), bg=CARD, highlightthickness=0)
        fw.pack(fill="x", padx=px(12), pady=(px(2), 0))
        self.f1 = self.ffig.text(0.01, 0.74, "", va="center", ha="left", color=Y_COL)
        self.f2 = self.ffig.text(0.01, 0.25, "", va="center", ha="left", color=TEXT)
        self.fcan.mpl_connect("resize_event", lambda e: self._render_formula())

        grid = tk.Frame(f, bg=CARD)
        grid.pack(fill="x", padx=px(18), pady=(px(4), px(4)))
        grid.grid_columnconfigure(0, weight=1, uniform="p")
        grid.grid_columnconfigure(1, weight=1, uniform="p")
        self.rows = {}
        for i, (key, sym, name, frm, to, res, step) in enumerate(PARAMS):
            row = ParamRow(self, grid, key, sym, name, frm, to, self.p[key], res, step)
            row.frame.grid(row=i // 2, column=i % 2, sticky="ew",
                           padx=(0, px(24)) if i % 2 == 0 else (px(24), 0), pady=px(2))
            self.rows[key] = row
        self.ops_lbl = tk.Label(f, text="", font=(UI, 10), fg=Y_COL, bg=CARD, anchor="w")
        self.ops_lbl.pack(fill="x", padx=px(18), pady=(0, px(8)))

    def _build_plot(self, parent):
        f = tk.Frame(parent, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
        f.pack(side="left", fill="both", expand=True)
        self.plot_card = f
        foot = tk.Frame(f, bg=CARD)
        foot.pack(side="bottom", fill="x", padx=px(18), pady=(px(2), px(10)))
        tk.Label(foot, text="Zeitbereich  ±", font=(UI_SEMI, 10), fg=TEXT, bg=CARD).pack(
            side="left")
        self.zoom_lbl = tk.Label(foot, text="", font=("Consolas", 11, "bold"), fg=S_COL,
                                 bg=CARD, width=4, anchor="w")
        self.zoom_lbl.pack(side="left")
        self.zoom = Slider(foot, 1, 20, self.V, command=self.set_zoom, color=S_COL,
                           resolution=0.5)
        self.zoom.configure(width=px(200))
        self.zoom.pack(side="left", padx=px(8))
        tk.Checkbutton(foot, text="Original x(t) einblenden", variable=self.show_x,
                       command=self.rebuild, font=(UI, 10), fg=TEXT, bg=CARD,
                       activebackground=CARD, selectcolor=CARD, bd=0,
                       highlightthickness=0).pack(side="left", padx=px(20))
        self.zoom_lbl.config(text=f"{self.V:g}")

        self.fig = Figure(figsize=(9, 5), dpi=FR.DPI, facecolor=CARD)
        self.ax = self.fig.add_subplot()
        self.canvas = FigureCanvasTkAgg(self.fig, master=f)
        w = self.canvas.get_tk_widget()
        w.configure(bg=CARD, highlightthickness=0)
        w.pack(fill="both", expand=True, padx=px(6), pady=(px(6), 0))
        self.canvas.mpl_connect("resize_event", lambda e: self._margins())

    def _show_info(self, on):
        if on:
            self.info.frame.pack(side="right", fill="y", padx=(px(10), 0), before=self.plot_card)
        else:
            self.info.frame.pack_forget()
        self.info_btn.set_text("✕  Erklärung schließen" if on else "ℹ  Operationen erklärt")

    def _margins(self):
        w, h = self.fig.get_size_inches() * self.fig.dpi
        if w < px(120) or h < px(100):
            return
        self.fig.subplots_adjust(left=px(58) / w, right=1 - px(22) / w,
                                 top=1 - px(40) / h, bottom=px(40) / h)

    # ------------------------------------------------------------- Eingabe
    def set_active(self, _inp):
        pass

    def status(self, text, error=False):
        self.status_lbl.config(text=text, fg=N_COL if error else MUTED)

    def _see_insert(self, e):
        try:
            self.tk.call("::tk::EntrySeeInsert", str(e))
        except tk.TclError:
            pass

    insert = FR.App.insert
    cursor_left = FR.App.cursor_left
    cursor_right = FR.App.cursor_right
    backspace = FR.App.backspace

    def clear(self):
        self.inp.var.set("")
        self.inp.entry.focus_set()

    def commit(self, _inp):
        self.recompute()
        return "break"

    def on_input_change(self, inp):
        inp.refresh()
        if self._recalc_job:
            self.after_cancel(self._recalc_job)
        self._recalc_job = self.after(450, self.recompute)

    def load_example(self, ex):
        _, xs, params = ex
        for k, v in params.items():
            self.p[k] = float(v)
            self.rows[k].show(self.p[k])
        self.inp.var.set(xs)
        self.recompute()

    def mirror_t(self):
        """y(t) → y(−t): Spiegelung an der senkrechten Achse t = 0.
        A·x((−t − t0)/T) + c = A·x((t + t0)/(−T)) + c  →  T → −T  und  t0 → −t0."""
        self.set_param("T", -self.p["T"])
        self.set_param("t0", -self.p["t0"])

    def mirror_y(self):
        """y(t) → −y(t): Spiegelung an der waagrechten t-Achse  →  A → −A  und  a₀ → −a₀."""
        self.set_param("A", -self.p["A"])
        self.set_param("c", -self.p["c"])

    def reset(self):
        for k, v in NEUTRAL.items():
            self.p[k] = v
            self.rows[k].show(v)
        self.schedule()

    def set_param(self, key, v, source=None):
        v = float(v)
        if key == "T":
            if abs(v) < 1e-12 and source == "entry":
                self.status("T = 0 ist nicht erlaubt (Division durch null).", error=True)
                self.rows["T"].show(self.p["T"])
                return
            if abs(v) < T_MIN:                              # über die Null „springen“
                sign = math.copysign(1, v) if abs(v) >= T_MIN / 2 else math.copysign(1, self.p["T"])
                v = sign * T_MIN
        self.p[key] = v
        self.rows[key].show(v, text=source != "entry")
        self.status("")
        self.schedule()

    def schedule(self):
        if self._job is None:
            self._job = self.after_idle(self.update_plot)

    # ------------------------------------------------------------ Rechnen
    def recompute(self):
        if self._recalc_job:
            self.after_cancel(self._recalc_job)
            self._recalc_job = None
        if self.inp.ast is None:
            if self.inp.error:
                self.status(self.inp.error, error=True)
            return
        self.status("")
        self.model = Model(self.inp.ast, self.V)
        self.rows["t0"].slider.set_range(min(-self.V, self.p["t0"]), max(self.V, self.p["t0"]))
        self.ylim = None
        self.rebuild()

    def set_zoom(self, v):
        self.V = float(v)
        self.zoom_lbl.config(text=f"{self.V:g}")
        if self._zoom_job:
            self.after_cancel(self._zoom_job)
        self._zoom_job = self.after(90, self._do_zoom)

    def _do_zoom(self):
        self._zoom_job = None
        self.recompute()

    # ------------------------------------------------------------ Zeichnen
    def rebuild(self):
        """Statische Teile neu: Achsen, Original x(t)."""
        m = self.model
        if m is None:
            return
        ax = self.ax
        ax.clear()
        self.dyn = []
        self._margins()
        FR.style_ax(ax, "$t$")
        ax.axvline(0, color="#94A3B8", lw=1.0, zorder=1)
        ax.set_xlim(-m.V, m.V)
        ax.xaxis.set_major_locator(MultipleLocator(tick_step(m.V)))
        handles = []
        if self.show_x.get():
            ax.plot(m.t, m.x, color=X_COL, lw=1.8, ls=(0, (5, 4)), alpha=0.6, zorder=3)
            draw_arrows(ax, m.x_imps, [m.base(1, 0, 1, 0, p) for p, _ in m.x_imps], X_COL,
                        alpha=0.4, label=False, lw=1.8, zorder=3)
            handles.append(Line2D([], [], color=X_COL, lw=1.8, ls=(0, (5, 4)), alpha=0.7,
                                  label=r"$x(t)$"))
        handles.append(Line2D([], [], color=Y_COL, lw=2.6, label=r"$y(t)$"))
        ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2,
                  fontsize=13, frameon=False, borderaxespad=0.1, handlelength=2.4)
        self.update_plot()

    def update_plot(self):
        self._job = None
        m = self.model
        A, t0, T, c = (self.p[k] for k in ("A", "t0", "T", "c"))
        self._render_formula()
        self.ops_lbl.config(text=describe(A, t0, T, c))
        self.info.highlight(active_ops(A, t0, T, c))
        if m is None:
            return
        ax = self.ax
        for a in self.dyn:
            try:
                a.remove()
            except Exception:
                pass
        y, imps = m.y(A, t0, T, c)
        bases = [m.base(A, t0, T, c, p) for p, _ in imps]
        self.dyn = FR.plot_signal(ax, m.t, y, Y_COL, lw=2.6, fill=0.10, zorder=5)
        self.dyn += draw_arrows(ax, imps, bases, Y_COL)

        tops = [b + w for b, (_, w) in zip(bases, imps)] + bases
        arrays = [y] + ([m.x] if self.show_x.get() else [])
        ximps = [(0, b + w) for b, (_, w) in
                 zip([m.base(1, 0, 1, 0, p) for p, _ in m.x_imps], m.x_imps)] if self.show_x.get() else []
        lo, hi = FR.nice_lim(*arrays, np.array(tops), imps=ximps, top=0.22, bottom=0.12)
        if self.ylim is not None:                     # Bereich nur bei Bedarf ändern
            clo, chi = self.ylim
            if lo >= clo and hi <= chi and (hi - lo) >= 0.45 * (chi - clo):
                lo, hi = clo, chi
        self.ylim = (lo, hi)
        ax.set_ylim(lo, hi)
        self.canvas.draw_idle()

    def _render_formula(self):
        A, t0, T, c = (self.p[k] for k in ("A", "t0", "T", "c"))
        s1 = "$y(t) = " + frame_tex(A, t0, T, c, arg_tex(t0, T))
        if not _close(T, 1) and not _close(T, -1):
            s1 += " = " + frame_tex(A, t0, T, c, lin_tex(1 / T, -t0 / T))
        s1 += "$"
        self.f1.set_text(s1)
        if self.inp.ast is not None:
            try:
                s2 = "$y(t) = " + FR.to_tex(transformed_tree(self.inp.ast, A, t0, T, c)) + "$"
            except Exception:
                s2 = ""
        else:
            s2 = ""
        self.f2.set_text(s2)
        self.f1.set_fontsize(17)
        fit_text(self.fcan, self.ffig, self.f2, 17)
        fit_text(self.fcan, self.ffig, self.f1, 17)

    def _wheel(self, e):
        w = self.winfo_containing(e.x_root, e.y_root)
        while w is not None and not isinstance(w, ScrollFrame):
            w = w.master
        if w is not None and e.delta:
            steps = max(1, abs(e.delta) // 120)
            w.scroll(-steps if e.delta > 0 else steps)

    def _quit(self):
        self.quit()
        self.destroy()


# --------------------------------------------------------------------------- #
#  Selbsttest
# --------------------------------------------------------------------------- #
def selftest():
    ok = True

    def check(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(("  ok   " if cond else "  FEHLER ") + name)

    def tex(expr, A=1, t0=0, T=1, c=0):
        return FR.to_tex(transformed_tree(FR.parse(expr), A, t0, T, c))

    check("rect(t), t0=1          → rect(t-1)", tex("rect(t)", t0=1) == r"\mathrm{rect}\left(t-1\right)")
    check("rect(t-1), T=0.5       → rect(2t-1)", tex("rect(t-1)", T=0.5) == r"\mathrm{rect}\left(2t-1\right)")
    check("tri(t), T=-2, t0=1     → tri((-t+1)/2)",
          tex("tri(t)", t0=1, T=-2) == r"\mathrm{tri}\left(\frac{-t+1}{2}\right)")
    check("rect(t), A=2, c=-1     → 2rect(t)-1", tex("rect(t)", A=2, c=-1) == r"2\mathrm{rect}\left(t\right)-1")
    check("x unverändert bei neutral", tex("2(-2-t)rect(t+2)") == FR.to_tex(FR.parse("2(-2-t)rect(t+2)")))

    m = Model(FR.parse("δ(t)+0.5δ(t-2)"), 4.0)
    _, imps = m.y(1, 0, 0.5, 0)                        # δ(2t) = ½δ(t),  0.5δ(2t−2) = ¼δ(t−1)
    imps = sorted(imps)
    check("δ(2t): Gewicht 0.5 bei t=0", len(imps) == 2 and abs(imps[0][0]) < 1e-3
          and abs(imps[0][1] - 0.5) < 1e-3)
    check("0.5δ(2t−2): Gewicht 0.25 bei t=1", len(imps) == 2 and abs(imps[1][0] - 1) < 1e-3
          and abs(imps[1][1] - 0.25) < 1e-3)
    _, imps = m.y(2, 1, -1, 0)                         # 2δ(−(t−1)) usw.: Orte 1 und −1
    check("Spiegeln + Verschieben der Impulse", sorted(round(p, 3) for p, _ in imps) == [-1.0, 1.0])

    m = Model(FR.parse("rect(t)"), 4.0)
    ya, _ = m.y(1.5, 1, 0.5, 0.25)                     # Knöpfe: y(−t) und −y(t)
    yb, _ = m.y(1.5, -1, -0.5, 0.25)                   # T → −T, t0 → −t0
    yc, _ = m.y(-1.5, 1, 0.5, -0.25)                   # A → −A, c → −c
    check("Knopf y(−t) spiegelt an t = 0", np.allclose(yb, ya[::-1]))
    check("Knopf −y(t) spiegelt an der t-Achse", np.allclose(yc, -ya))
    y, _ = m.y(2, 1, 2, 0.5)                           # 2·rect((t−1)/2)+0.5: 2.5 auf (0, 2)
    v = np.interp([0.5, 1.5, 2.5, -0.5], m.t, y)
    check("2rect((t−1)/2)+0.5 an Stichstellen", np.allclose(v, [2.5, 2.5, 0.5, 0.5]))
    print("Alle Tests bestanden." if ok else "Es gab Fehler.")
    return ok


def main():
    if "--test" in sys.argv:
        sys.exit(0 if selftest() else 1)
    if sys.platform == "win32":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    App().mainloop()


if __name__ == "__main__":
    main()
