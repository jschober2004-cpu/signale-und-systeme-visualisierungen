"""
Zeitkontinuierliche Faltung – Faltungsintegral Schritt für Schritt

    y(t) = (x ∗ h)(t) = ∫ x(τ) · h(t − τ) dτ

Links werden x(t) und h(t) frei als Formel eingegeben (Tastatur oder Bildschirm-
Tastenfeld, wie bei GeoGebra). Rechts wird die Faltung in fünf Schritten
untereinander aufgebaut – jeder Schritt mit eigenem Schieberegler:

    1  Ausgangsfunktionen      (Regler: Zeitbereich / Zoom)
    2  Spiegelung h(τ) → h(−τ) (Regler: Spiegelung 0 … 100 %)
    3  Verschiebung um t       (Regler: t)
    4  Multiplikation          (Regler: t)
    5  Integration             (Regler: t)
    6  Ergebnis y(t)           (Regler: t)

Alle t-Regler sind gekoppelt; „Abspielen“ animiert t.

Funktionen:  sin cos tan arcsin arccos arctan sinh cosh tanh exp ln log √ |…|
             rect  tri  sinc  sgn  σ (Sprung)  δ (Dirac)   Konstanten: π, e
Beispiele:   rect(t/2)    e^(-t)σ(t)    2tri(t-1)    δ(t)+0.5δ(t-2)    sin(2πt)σ(t)

Start:  python fal_faltungsintegral.py
"""
from __future__ import annotations

import ctypes
import math
import sys
import tkinter as tk
from tkinter import ttk

import matplotlib
import numpy as np

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

try:
    from scipy.signal import fftconvolve
except ImportError:  # pragma: no cover
    fftconvolve = np.convolve

# --------------------------------------------------------------------------- #
#  Design
# --------------------------------------------------------------------------- #
BG = "#EEF2F7"
PANEL = "#F8FAFC"
CARD = "#FFFFFF"
BORDER = "#E2E8F0"
TEXT = "#0F172A"
MUTED = "#64748B"
GRID = "#F1F5F9"
TRACK = "#E2E8F0"
INPUT_BG = "#F1F5F9"

X_COL = "#2563EB"   # x  – blau
H_COL = "#EA580C"   # h  – orange
P_COL = "#059669"   # Produkt – grün
N_COL = "#DC2626"   # negative Fläche – rot
Y_COL = "#7C3AED"   # Ergebnis – violett
S_COL = "#334155"   # neutral
ACCENT = Y_COL

UI = "Segoe UI"
UI_SEMI = "Segoe UI Semibold"

matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [UI, "DejaVu Sans"],
    "mathtext.fontset": "cm",
    "axes.unicode_minus": True,
    "font.size": 10,
})

SCALE = 1.0
DPI = 96.0


def px(v: float) -> int:
    return int(round(v * SCALE))


def fmt(v: float, digits: int = 4, minus: str = "−") -> str:
    if not np.isfinite(v):
        return "∞" if v > 0 else minus + "∞"
    if abs(v) < 0.5 * 10 ** (-digits):
        v = 0.0
    if abs(v - round(v)) < 1e-9:
        s = str(int(round(v)))
    else:
        s = f"{v:.{digits}g}"
        if "e" in s:
            s = f"{v:.{digits}f}".rstrip("0").rstrip(".")
    return s.replace("-", minus)


# --------------------------------------------------------------------------- #
#  Formel-Parser  (Text → Syntaxbaum → numpy / LaTeX)
# --------------------------------------------------------------------------- #
class ParseError(Exception):
    pass


FUNC_ALIASES = {
    "sin": "sin", "cos": "cos", "tan": "tan",
    "asin": "asin", "arcsin": "asin", "acos": "acos", "arccos": "acos",
    "atan": "atan", "arctan": "atan",
    "sinh": "sinh", "cosh": "cosh", "tanh": "tanh",
    "exp": "exp", "ln": "ln", "log": "log", "lg": "log", "log10": "log",
    "sqrt": "sqrt", "√": "sqrt", "abs": "abs",
    "rect": "rect", "tri": "tri", "sinc": "sinc", "sgn": "sgn", "sign": "sgn",
    "δ": "delta", "delta": "delta", "dirac": "delta",
    "σ": "sigma", "sigma": "sigma", "step": "sigma", "heaviside": "sigma",
}
CONSTS = {"pi": "pi", "π": "pi", "e": "e"}
NAMES = sorted(list(FUNC_ALIASES) + list(CONSTS) + ["t"], key=len, reverse=True)
REPLACE = [
    ("sin⁻¹", "asin"), ("cos⁻¹", "acos"), ("tan⁻¹", "atan"), ("log₁₀", "log"),
    ("²", "^2"), ("³", "^3"), ("·", "*"), ("×", "*"), ("⋅", "*"), ("∗", "*"),
    ("÷", "/"), (":", "/"), ("−", "-"), ("–", "-"), (",", "."), ("ℯ", "e"),
    (" ", " "),
]


def tokenize(text: str):
    s = text.lower()
    for a, b in REPLACE:
        s = s.replace(a, b)
    toks, i, n = [], 0, len(s)
    while i < n:
        c = s[i]
        if c.isspace():
            i += 1
            continue
        if c.isdigit() or c == ".":
            j, dot = i, False
            while j < n and (s[j].isdigit() or (s[j] == "." and not dot)):
                dot = dot or s[j] == "."
                j += 1
            if s[i:j] == ".":
                raise ParseError("Punkt ohne Zahl")
            toks.append(("num", s[i:j]))
            i = j
            continue
        if c in "+-*/^()|":
            toks.append(("op", c))
            i += 1
            continue
        for name in NAMES:
            if s.startswith(name, i):
                toks.append(("name", name))
                i += len(name)
                break
        else:
            raise ParseError(f"Unbekanntes Zeichen „{c}“")
    return toks


class Parser:
    """Rekursiver Abstieg mit impliziter Multiplikation (2t, 3sin(t), (t+1)(t-1))."""

    def __init__(self, toks):
        self.toks, self.i, self.abs_depth = toks, 0, 0

    def peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else None

    def take(self):
        tok = self.peek()
        self.i += 1
        return tok

    @staticmethod
    def is_op(tok, chars):
        return tok is not None and tok[0] == "op" and tok[1] in chars

    def parse(self):
        if not self.toks:
            raise ParseError("Bitte eine Funktion eingeben")
        node = self.expr()
        tok = self.peek()
        if tok is not None:
            if self.is_op(tok, ")"):
                raise ParseError("Zu viele „)“")
            raise ParseError(f"Unerwartet: „{tok[1]}“")
        return node

    def expr(self):
        node = self.term()
        while self.is_op(self.peek(), "+-"):
            op = self.take()[1]
            node = ("add" if op == "+" else "sub", node, self.term())
        return node

    def starts_atom(self, tok):
        if tok is None:
            return False
        if tok[0] in ("num", "name") or self.is_op(tok, "("):
            return True
        return self.is_op(tok, "|") and self.abs_depth == 0

    def term(self):
        node = self.unary()
        while True:
            tok = self.peek()
            if self.is_op(tok, "*/"):
                self.take()
                rhs = self.unary()
                node = ("mul", node, rhs, False) if tok[1] == "*" else ("div", node, rhs)
            elif self.starts_atom(tok):
                node = ("mul", node, self.power(), True)
            else:
                return node

    def unary(self):
        tok = self.peek()
        if self.is_op(tok, "-"):
            self.take()
            return ("neg", self.unary())
        if self.is_op(tok, "+"):
            self.take()
            return self.unary()
        return self.power()

    def power(self):
        base = self.atom()
        if self.is_op(self.peek(), "^"):
            self.take()
            if self.peek() is None:
                raise ParseError("Exponent fehlt nach „^“")
            return ("pow", base, self.unary())
        return base

    def close(self, ch):
        tok = self.peek()
        if tok is None:          # fehlende Klammern am Ende automatisch schließen
            return
        if self.is_op(tok, ch):
            self.take()
            return
        raise ParseError(f"„{ch}“ erwartet")

    def atom(self):
        tok = self.take()
        if tok is None:
            raise ParseError("Ausdruck unvollständig")
        kind, val = tok
        if kind == "num":
            return ("num", float(val), val)
        if kind == "name":
            if val == "t":
                return ("t",)
            if val in CONSTS:
                return ("const", CONSTS[val])
            fname = FUNC_ALIASES[val]
            expo = None
            if self.is_op(self.peek(), "^"):        # sin^2(t)
                self.take()
                expo = self.atom()
            if self.is_op(self.peek(), "("):
                self.take()
                if self.is_op(self.peek(), ")"):
                    raise ParseError(f"Argument fehlt in {val}( )")
                arg = self.expr()
                self.close(")")
            elif self.starts_atom(self.peek()):
                arg = self.power()
            else:
                raise ParseError(f"Argument fehlt für {val}")
            node = ("func", fname, arg)
            return ("pow", node, expo) if expo is not None else node
        if val == "(":
            if self.is_op(self.peek(), ")"):
                raise ParseError("Leere Klammer ( )")
            e = self.expr()
            self.close(")")
            return e
        if val == "|":
            self.abs_depth += 1
            e = self.expr()
            self.abs_depth -= 1
            self.close("|")
            return ("func", "abs", e)
        if val == ")":
            raise ParseError("„)“ ohne passende „(“")
        raise ParseError(f"Unerwartet: „{val}“")


def parse(text: str):
    return Parser(tokenize(text)).parse()


def has_delta(node) -> bool:
    if node[0] == "func":
        return node[1] == "delta" or has_delta(node[2])
    return any(isinstance(c, tuple) and has_delta(c) for c in node[1:])


SQ2PI = math.sqrt(2 * math.pi)


def _rect(u):
    au = np.abs(u)
    return np.where(au < 0.5, 1.0, np.where(au == 0.5, 0.5, 0.0))


FUNC_IMPL = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan,
    "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan,
    "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
    "exp": np.exp, "ln": np.log, "log": np.log10, "sqrt": np.sqrt, "abs": np.abs,
    "rect": _rect,
    "tri": lambda u: np.maximum(1.0 - np.abs(u), 0.0),
    "sinc": np.sinc,
    "sgn": np.sign,
    "sigma": lambda u: np.where(np.asarray(u) >= 0, 1.0, 0.0),
}


def _ev(node, t, eps):
    k = node[0]
    if k == "num":
        return np.float64(node[1])
    if k == "t":
        return t
    if k == "const":
        return np.float64(math.pi if node[1] == "pi" else math.e)
    if k == "neg":
        return -_ev(node[1], t, eps)
    if k == "func":
        u = _ev(node[2], t, eps)
        if node[1] == "delta":
            u = np.asarray(u, float)
            if eps is None:
                return np.zeros_like(u)
            return np.exp(-0.5 * (u / eps) ** 2) / (eps * SQ2PI)
        return FUNC_IMPL[node[1]](u)
    a, b = _ev(node[1], t, eps), _ev(node[2], t, eps)
    if k == "add":
        return a + b
    if k == "sub":
        return a - b
    if k == "mul":
        return a * b
    if k == "div":
        return a / b
    return np.power(a, b)


def evaluate(node, t, eps=None) -> np.ndarray:
    """Wertet den Baum auf dem Array t aus. eps=None: δ ≙ 0, sonst schmale Gauß-Glocke."""
    t = np.asarray(t, float)
    with np.errstate(all="ignore"):
        v = _ev(node, t, eps)
    return np.broadcast_to(np.asarray(v, float), t.shape).astype(float)


PREC = {"add": 1, "sub": 1, "mul": 2, "neg": 2, "div": 3, "pow": 4,
        "num": 5, "t": 5, "const": 5, "func": 5}
FUNC_TEX = {
    "sin": r"\sin", "cos": r"\cos", "tan": r"\tan",
    "asin": r"\sin^{-1}", "acos": r"\cos^{-1}", "atan": r"\tan^{-1}",
    "sinh": r"\sinh", "cosh": r"\cosh", "tanh": r"\tanh",
    "exp": r"\exp", "ln": r"\ln", "log": r"\log_{10}",
    "rect": r"\mathrm{rect}", "tri": r"\mathrm{tri}", "sinc": r"\mathrm{sinc}",
    "sgn": r"\mathrm{sgn}", "delta": r"\delta", "sigma": r"\sigma",
}
POW_PREFIX = {"sin", "cos", "tan", "sinh", "cosh", "tanh", "ln", "log"}


def _par(s):
    return r"\left(" + s + r"\right)"


def to_tex(n) -> str:
    k = n[0]
    if k == "num":
        s = n[2]
        if s.startswith("."):
            s = "0" + s
        return s.rstrip(".") if s.endswith(".") else s
    if k == "t":
        return "t"
    if k == "const":
        return r"\pi" if n[1] == "pi" else "e"
    if k == "neg":
        s = to_tex(n[1])
        return "-" + (_par(s) if PREC[n[1][0]] < 2 else s)
    if k in ("add", "sub"):
        b = n[2]
        bs = to_tex(b)
        if b[0] == "neg" or (k == "sub" and b[0] in ("add", "sub")):
            bs = _par(bs)
        return to_tex(n[1]) + ("+" if k == "add" else "-") + bs
    if k == "mul":
        a, b = n[1], n[2]
        as_, bs = to_tex(a), to_tex(b)
        if PREC[a[0]] < 2:
            as_ = _par(as_)
        if PREC[b[0]] < 2 or b[0] == "neg":
            bs = _par(bs)
        if not n[3] or bs[:1].isdigit():
            sep = r"\cdot "
        elif a[0] == "num":
            sep = ""
        else:
            sep = r"\,"
        return as_ + sep + bs
    if k == "div":
        return r"\frac{" + to_tex(n[1]) + "}{" + to_tex(n[2]) + "}"
    if k == "pow":
        base, ex = n[1], to_tex(n[2])
        if base[0] == "func" and base[1] in POW_PREFIX:
            return FUNC_TEX[base[1]] + "^{" + ex + "}" + _par(to_tex(base[2]))
        bs = to_tex(base)
        if PREC[base[0]] < 5 or (base[0] == "func" and base[1] not in ("abs", "sqrt")):
            bs = _par(bs)
        return bs + "^{" + ex + "}"
    # func
    name, arg = n[1], to_tex(n[2])
    if name == "abs":
        return r"\left|" + arg + r"\right|"
    if name == "sqrt":
        return r"\sqrt{" + arg + "}"
    return FUNC_TEX[name] + _par(arg)


# --------------------------------------------------------------------------- #
#  Numerik
# --------------------------------------------------------------------------- #
class Signal:
    """Ein Signal = regulärer Anteil (numerisch) + Liste von Dirac-Impulsen (Ort, Gewicht)."""

    def __init__(self, ast, L, tau, dt):
        self.ast, self.L = ast, L
        self.impulses = self._extract(tau, dt) if has_delta(ast) else []

    def _extract(self, tau, dt):
        f0 = np.nan_to_num(evaluate(self.ast, tau), nan=0.0, posinf=0.0, neginf=0.0)
        # δ(u) ≈ Gauß-Glocke der Breite 3·dt (in u) – auch δ(a·t) mit |a| ≤ 4 wird exakt erfasst
        fg = np.nan_to_num(evaluate(self.ast, tau, 3.0 * dt), nan=0.0, posinf=0.0, neginf=0.0)
        d = fg - f0
        a = np.abs(d)
        peak = a.max() if a.size else 0.0
        if not np.isfinite(peak) or peak < 1e-12:
            return []
        idx = np.flatnonzero(a > peak * 1e-7)
        groups = []
        for g in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            if g.size < 3:
                groups.append(g)
                continue
            s = a[g]                      # eng benachbarte Impulse an Tälern trennen
            cut = np.flatnonzero((s[1:-1] < s[:-2]) & (s[1:-1] <= s[2:])
                                 & (s[1:-1] < 0.01 * s.max())) + 1
            groups.extend(np.split(g, cut))
        imps = []
        for g in groups:
            if g.size == 0:
                continue
            w = float(d[g].sum() * dt)
            if abs(w) < 1e-6:
                continue
            pos = float((tau[g] * a[g]).sum() / a[g].sum())
            imps.append((round(pos, 4) + 0.0, round(w, 4)))
        return imps

    def plot(self, t):
        v = evaluate(self.ast, t)
        with np.errstate(invalid="ignore"):
            v[~np.isfinite(v) | (np.abs(v) > 1e6)] = np.nan
        return v

    def reg(self, t):
        t = np.asarray(t, float)
        v = evaluate(self.ast, t)
        v[~np.isfinite(v)] = 0.0
        v[np.abs(t) > self.L * (1 + 1e-9)] = 0.0
        return v

    def at(self, t0: float) -> float:
        return float(self.reg(np.array([t0]))[0])


def nice_lim(*arrays, imps=(), top=0.18, bottom=0.10):
    v = np.concatenate([np.ravel(np.asarray(a, float)) for a in arrays] or [np.zeros(0)])
    v = v[np.isfinite(v)]
    lo = hi = 0.0
    if v.size and np.abs(v).max() > 1e-9:            # numerisches Rauschen ignorieren
        lo, hi = min(0.0, float(v.min())), max(0.0, float(v.max()))
        if v.size > 100:                              # Ausreißer (Polstellen) abschneiden
            q1, q2 = np.percentile(v, [1, 99])
            qs = max(q2 - q1, abs(q1), abs(q2), 1e-12)
            if hi - lo > 25 * qs:
                lo, hi = min(0.0, q1 - 0.5 * qs), max(0.0, q2 + 0.5 * qs)
    w = np.array([w for _, w in imps], float)
    w = w[np.isfinite(w)]
    if w.size:                                        # Impulse immer vollständig zeigen
        lo, hi = min(lo, float(w.min())), max(hi, float(w.max()))
    span = hi - lo
    if span < 1e-9:
        return -1.0, 1.0
    return lo - bottom * span, hi + top * span


def union(*lims):
    return min(l[0] for l in lims), max(l[1] for l in lims)


def align_zero(l1, l2):
    """Zwei y-Bereiche so anpassen, dass die Nulllinien auf gleicher Höhe liegen."""
    def frac(lo, hi):
        return -lo / (hi - lo)
    f = min(max(frac(*l1), frac(*l2)), 0.85)

    def fix(lo, hi):
        if hi <= 0:
            return lo, hi
        return min(lo, -f * hi / (1 - f)), hi
    return fix(*l1), fix(*l2)


class ConvModel:
    HALF = 3000          # τ-Gitter: 6000 Mittelpunkte auf [−3V, 3V] (nie genau auf Sprungstellen)

    def __init__(self, ast_x, ast_h, V):
        self.V = V = float(V)
        self.L = L = 3 * V
        self.dt = dt = V / 1000
        k = np.arange(-self.HALF, self.HALF)
        self.tau = tau = np.round((k + 0.5) * dt, 10)
        self.x = Signal(ast_x, L, tau, dt)
        self.h = Signal(ast_h, L, tau, dt)
        self.rx, self.rh = self.x.reg(tau), self.h.reg(tau)
        self.vm = np.abs(tau) <= V * (1 + 1e-9)
        self.tv = tau[self.vm]
        self.wide = tau[np.abs(tau) <= 2 * V * (1 + 1e-9)]

        full = fftconvolve(self.rx, self.rh) * dt
        tf = np.round((np.arange(full.size) - 2 * self.HALF + 1) * dt, 10)
        m = np.abs(tf) <= V * (1 + 1e-9)
        self.ty = tf[m]
        y = np.array(full[m])
        for a, w in self.x.impulses:
            y += w * self.h.reg(self.ty - a)
        for b, v in self.h.impulses:
            y += v * self.x.reg(self.ty - b)
        self.y = y
        acc = {}
        for a, w in self.x.impulses:
            for b, v in self.h.impulses:
                p = round(a + b, 6)
                if abs(p) <= V:
                    acc[p] = acc.get(p, 0.0) + w * v
        self.y_imps = [(p, w) for p, w in acc.items() if abs(w) > 1e-9]
        self._limits()

    def _limits(self):
        V, tau = self.V, self.tau
        ts = np.linspace(-V, V, 61)
        P = self.rx[None, :] * self.h.reg(ts[:, None] - tau[None, :])
        C = np.cumsum(P, axis=1) * self.dt
        wts = []
        for a, w in self.x.impulses:
            wts.extend(w * self.h.reg(ts - a))
        for b, v in self.h.impulses:
            wts.extend(v * self.x.reg(ts - b))
        wimps = [(0.0, float(w)) for w in wts]
        self.p_lim = nice_lim(P[:, self.vm], imps=wimps, top=0.25)
        self.c_lim = nice_lim(C[:, self.vm], self.y, imps=self.y_imps, top=0.25)

    def state(self, t: float) -> dict:
        p = self.rx * self.h.reg(t - self.tau)
        imps = []
        for a, w in self.x.impulses:
            wt = w * self.h.at(t - a)
            if abs(wt) > 1e-12:
                imps.append((a, wt))
        for b, v in self.h.impulses:
            pos = t - b
            if abs(pos) <= self.L:
                wt = v * self.x.at(pos)
                if abs(wt) > 1e-12:
                    imps.append((pos, wt))
        dd = [(a, w * v) for a, w in self.x.impulses for b, v in self.h.impulses
              if abs(t - a - b) < self.dt / 2]
        c = np.cumsum(p) * self.dt
        for pos, wt in imps:
            c[self.tau >= pos - 1e-12] += wt
        pos_area = float(p[p > 0].sum() * self.dt + sum(w for _, w in imps if w > 0))
        neg_area = float(p[p < 0].sum() * self.dt + sum(w for _, w in imps if w < 0))
        y = float(np.interp(t, self.ty, self.y))      # Mittelpunktregel → genauer Wert
        return dict(t=t, p=p, imps=imps, dd=dd, c=c, y=y,
                    pos=pos_area, neg=neg_area)


# --------------------------------------------------------------------------- #
#  Zeichen-Helfer
# --------------------------------------------------------------------------- #
def style_ax(ax, xlabel):
    ax.set_facecolor(CARD)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#CBD5E1")
    ax.tick_params(colors=MUTED, labelsize=9, length=3, width=0.8, color="#CBD5E1")
    ax.grid(True, color=GRID, lw=0.9)
    ax.set_axisbelow(True)
    ax.axhline(0, color="#94A3B8", lw=1.0, zorder=1)
    ax.set_xlabel(xlabel, loc="right", color=MUTED, fontsize=12, labelpad=0)


def plot_signal(ax, x, y, color, lw=2.4, fill=0.10, alpha=1.0, ls="-", zorder=4):
    ln, = ax.plot(x, y, color=color, lw=lw, alpha=alpha, ls=ls, zorder=zorder,
                  solid_capstyle="round", solid_joinstyle="round")
    arts = [ln]
    if fill:
        arts.append(ax.fill_between(x, np.nan_to_num(y), 0, color=color, alpha=fill,
                                    lw=0, zorder=zorder - 1))
    return arts


def draw_impulses(ax, imps, color, xlim, alpha=1.0, label=True, lw=2.3, zorder=6):
    arts = []
    lo, hi = xlim
    for pos, w in imps:
        if abs(w) < 1e-9 or pos < lo - 1e-9 or pos > hi + 1e-9:
            continue
        arts.append(ax.annotate(
            "", xy=(pos, w), xytext=(pos, 0), zorder=zorder,
            arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, alpha=alpha,
                            shrinkA=0, shrinkB=0, mutation_scale=16)))
        if label and abs(w - 1) > 1e-6:
            arts.append(ax.annotate(
                f"({fmt(w, 3)})", xy=(pos, w), xytext=(6, -2 if w > 0 else 2),
                textcoords="offset points", va="top" if w > 0 else "bottom",
                color=color, alpha=alpha, fontsize=9, fontweight="bold", zorder=zorder))
    return arts


def tag(ax, text, color, x=0.012, ha="left"):
    return ax.text(x, 0.95, text, transform=ax.transAxes, ha=ha, va="top", fontsize=13,
                   color=color, zorder=20,
                   bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=color, lw=1, alpha=0.93))


def round_rect(c, x1, y1, x2, y2, r, **kw):
    pts = [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2,
           x2 - r, y2, x1 + r, y2, x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]
    return c.create_polygon(pts, smooth=True, **kw)


# --------------------------------------------------------------------------- #
#  Widgets
# --------------------------------------------------------------------------- #
class Slider(tk.Canvas):
    """Schlanker, runder Schieberegler."""

    def __init__(self, master, frm, to, value, command=None, color=ACCENT,
                 resolution=0.01, origin=None, bg=CARD):
        super().__init__(master, height=px(30), bg=bg, highlightthickness=0, cursor="hand2")
        self.frm, self.to, self.res = float(frm), float(to), resolution
        self.value, self.command, self.color, self.origin = float(value), command, color, origin
        self.hover = self.drag = False
        self.bind("<Configure>", lambda e: self._draw())
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._move)
        self.bind("<ButtonRelease-1>", self._release)
        self.bind("<Enter>", lambda e: self._hover(True))
        self.bind("<Leave>", lambda e: self._hover(False))

    def _geom(self):
        pad = px(12)
        return pad, max(self.winfo_width(), 4 * pad) - pad

    def _xof(self, v):
        x0, x1 = self._geom()
        return x0 + (v - self.frm) / ((self.to - self.frm) or 1) * (x1 - x0)

    def _vof(self, x):
        x0, x1 = self._geom()
        f = min(max((x - x0) / max(x1 - x0, 1), 0.0), 1.0)
        v = self.frm + f * (self.to - self.frm)
        if self.res:
            v = round(round(v / self.res) * self.res, 6)
        return min(max(v, self.frm), self.to)

    def _draw(self):
        self.delete("all")
        h = self.winfo_height() if self.winfo_height() > 1 else int(self["height"])
        cy = h / 2
        x0, x1 = self._geom()
        tw = px(6)
        self.create_line(x0, cy, x1, cy, fill=TRACK, width=tw, capstyle="round")
        o = self.origin if self.origin is not None and self.frm <= self.origin <= self.to else self.frm
        xo, xv = self._xof(o), self._xof(self.value)
        if self.origin is not None:
            self.create_line(xo, cy - px(7), xo, cy + px(7), fill="#CBD5E1", width=px(2))
        self.create_line(xo, cy, xv, cy, fill=self.color, width=tw, capstyle="round")
        r = px(10) if (self.hover or self.drag) else px(9)
        self.create_oval(xv - r, cy - r + px(1.5), xv + r, cy + r + px(1.5), fill="#E5E7EB", outline="")
        self.create_oval(xv - r, cy - r, xv + r, cy + r, fill="white", outline=self.color, width=px(3))

    def _hover(self, on):
        self.hover = on
        self._draw()

    def _press(self, e):
        self.drag = True
        self.set(self._vof(e.x), notify=True)

    def _move(self, e):
        self.set(self._vof(e.x), notify=True)

    def _release(self, _e):
        self.drag = False
        self._draw()

    def set(self, v, notify=False):
        v = min(max(float(v), self.frm), self.to)
        changed = v != self.value
        self.value = v
        self._draw()
        if notify and changed and self.command:
            self.command(v)

    def set_range(self, frm, to):
        self.frm, self.to = float(frm), float(to)
        self.set(self.value)


KEY_STYLES = {
    "num":   dict(bg="#FFFFFF", hover="#F1F5F9", down="#E2E8F0", fg=TEXT, border="#E2E8F0"),
    "op":    dict(bg="#E8EDF5", hover="#DCE3EE", down="#CBD5E1", fg=TEXT),
    "fn":    dict(bg="#EEF2FF", hover="#E0E7FF", down="#C7D2FE", fg="#3730A3"),
    "sig":   dict(bg="#F5F3FF", hover="#EDE9FE", down="#DDD6FE", fg="#6D28D9", border="#DDD6FE"),
    "var":   dict(bg="#ECFEFF", hover="#CFFAFE", down="#A5F3FC", fg="#0E7490", border="#A5F3FC"),
    "act":   dict(bg="#E8EDF5", hover="#DCE3EE", down="#CBD5E1", fg="#334155"),
    "clr":   dict(bg="#FEF2F2", hover="#FEE2E2", down="#FECACA", fg="#B91C1C"),
    "enter": dict(bg=ACCENT, hover="#6D28D9", down="#5B21B6", fg="#FFFFFF"),
    "chip":  dict(bg="#FFFFFF", hover="#F5F3FF", down="#EDE9FE", fg="#334155", border="#E2E8F0"),
}


class KeyButton(tk.Canvas):
    """Abgerundete Taste mit Hover-Effekt."""

    def __init__(self, master, text, command, kind="num", height=42, width=46,
                 font=None, bg=PANEL):
        super().__init__(master, height=px(height), width=px(width), bg=bg,
                         highlightthickness=0, cursor="hand2")
        self.st, self.text, self.command = KEY_STYLES[kind], text, command
        self.font = font or (UI, 12)
        self.mode = "bg"
        self.bind("<Configure>", lambda e: self._draw())
        self.bind("<Enter>", lambda e: self._set("hover"))
        self.bind("<Leave>", lambda e: self._set("bg"))
        self.bind("<ButtonPress-1>", lambda e: self._set("down"))
        self.bind("<ButtonRelease-1>", self._release)

    def _set(self, mode):
        self.mode = mode
        self._draw()

    def _draw(self):
        self.delete("all")
        w, h = max(self.winfo_width(), 10), max(self.winfo_height(), 10)
        fill = self.st[self.mode]
        round_rect(self, 1, 1, w - 2, h - 2, px(9), fill=fill,
                   outline=self.st.get("border", fill) if self.mode == "bg" else fill)
        self.create_text(w / 2, h / 2, text=self.text, fill=self.st["fg"], font=self.font)

    def _release(self, e):
        inside = 0 <= e.x <= self.winfo_width() and 0 <= e.y <= self.winfo_height()
        self._set("hover" if inside else "bg")
        if inside and self.command:
            self.command()

    def set_text(self, text):
        self.text = text
        self._draw()


class ScrollFrame(tk.Frame):
    def __init__(self, master, bg, width=None, on_view=None):
        super().__init__(master, bg=bg)
        self.on_view = on_view
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0,
                                yscrollincrement=px(30))
        if width:
            self.canvas.configure(width=width)
        self.vsb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview,
                                 style="Slim.Vertical.TScrollbar")
        self.inner = tk.Frame(self.canvas, bg=bg)
        self.win = self.canvas.create_window(0, 0, window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=self._ys)
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(
            scrollregion=(0, 0, e.width, e.height)))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self.win, width=e.width))
        self.vsb.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)

    def _ys(self, a, b):
        self.vsb.set(a, b)
        if self.on_view:
            self.on_view()

    def scroll(self, units):
        if self.inner.winfo_height() > self.canvas.winfo_height():
            self.canvas.yview_scroll(units, "units")


class ExprInput:
    """Eingabekarte für eine Funktion mit schöner Formelvorschau."""

    def __init__(self, app, parent, key, color, title):
        self.app, self.key, self.color = app, key, color
        self.ast, self.error = None, None
        self.var = tk.StringVar()
        f = self.frame = tk.Frame(parent, bg=CARD, highlightthickness=2,
                                  highlightbackground=BORDER, highlightcolor=BORDER)
        top = tk.Frame(f, bg=CARD)
        top.pack(fill="x", padx=px(14), pady=(px(10), px(6)))
        dot = tk.Canvas(top, width=px(12), height=px(12), bg=CARD, highlightthickness=0)
        dot.create_oval(1, 1, px(11), px(11), fill=color, outline="")
        dot.pack(side="left")
        tk.Label(top, text=title, font=(UI_SEMI, 11), fg=TEXT, bg=CARD).pack(side="left", padx=px(7))

        row = tk.Frame(f, bg=INPUT_BG)
        row.pack(fill="x", padx=px(14))
        tk.Label(row, text=f"{key}(t) =", font=("Cambria", 15, "italic"), fg=color,
                 bg=INPUT_BG).pack(side="left", padx=(px(10), px(4)))
        self.entry = tk.Entry(row, textvariable=self.var, font=(UI, 14), relief="flat", bd=0,
                              bg=INPUT_BG, fg=TEXT, insertbackground=color, insertwidth=px(2),
                              highlightthickness=0, selectbackground="#C7D2FE",
                              selectforeground=TEXT)
        self.entry.pack(side="left", fill="x", expand=True, ipady=px(8), padx=(0, px(8)))

        self.pfig = Figure(figsize=(4, px(52) / DPI), dpi=DPI, facecolor=CARD)
        self.pcan = FigureCanvasTkAgg(self.pfig, master=f)
        pw = self.pcan.get_tk_widget()
        pw.configure(height=px(52), bg=CARD, highlightthickness=0)
        pw.pack(fill="x", padx=px(10), pady=(px(2), px(8)))
        pw.bind("<Button-1>", lambda e: self.entry.focus_set(), add="+")
        self.ptext = self.pfig.text(0.015, 0.5, "", va="center", ha="left", fontsize=16, color=TEXT)
        self._shown = ("", TEXT)
        self.pcan.mpl_connect("resize_event", lambda e: self._render(*self._shown))

        self.entry.bind("<FocusIn>", lambda e: app.set_active(self))
        self.entry.bind("<Return>", lambda e: app.commit(self))
        self.var.trace_add("write", lambda *a: app.on_input_change(self))

    def refresh(self):
        try:
            ast = parse(self.var.get())
            self.ast, self.error = ast, None
            self._render(f"${self.key}(t) = {to_tex(ast)}$", TEXT)
        except ParseError as ex:
            self.ast, self.error = None, str(ex)
            self._render("Fehler:  " + str(ex), N_COL)
        except Exception as ex:  # z. B. extrem tiefe Verschachtelung
            self.ast, self.error = None, str(ex)
            self._render("Fehler:  Ausdruck kann nicht gelesen werden", N_COL)

    def _render(self, s, color):
        self._shown = (s, color)
        self.ptext.set_text(s)
        self.ptext.set_color(color)
        self.ptext.set_fontsize(16 if color == TEXT else 11)
        try:
            self.pcan.draw()
        except Exception:
            self.ptext.set_text(self.var.get())
            self.pcan.draw()
        try:
            bb = self.ptext.get_window_extent(self.pcan.get_renderer())
            W = self.pfig.bbox.width
            if bb.width > 0.96 * W:
                self.ptext.set_fontsize(max(7.0, self.ptext.get_fontsize() * 0.96 * W / bb.width))
                self.pcan.draw()
        except Exception:
            pass

    def set_active(self, on):
        self.frame.configure(highlightbackground=self.color if on else BORDER,
                             highlightcolor=self.color if on else BORDER)


# --------------------------------------------------------------------------- #
#  Schritt-Karten
# --------------------------------------------------------------------------- #
class Card:
    num, title, desc = 0, "", ""
    accent = Y_COL
    plot_h = 230
    ncols = 1
    margins = (62, 24, 14, 44)      # links, rechts, oben, unten (px)
    legend = ()
    slider_label = "Zeit  t"

    def __init__(self, app, parent):
        self.app, self.dyn, self.dirty = app, [], True
        f = self.frame = tk.Frame(parent, bg=CARD, highlightthickness=1, highlightbackground=BORDER)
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
        tk.Label(tx, text=self.desc, font=(UI, 10), fg=MUTED, bg=CARD, anchor="w",
                 justify="left").pack(fill="x")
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

        self.fig = Figure(figsize=(9, px(self.plot_h) / DPI), dpi=DPI, facecolor=CARD)
        self.canvas = FigureCanvasTkAgg(self.fig, master=f)
        w = self.canvas.get_tk_widget()
        w.configure(height=px(self.plot_h), highlightthickness=0, bg=CARD)
        w.pack(fill="x", padx=px(6))
        self.canvas.mpl_connect("resize_event", lambda e: self._margins())

        row = tk.Frame(f, bg=CARD)
        row.pack(fill="x", padx=px(20), pady=(px(4), px(16)))
        spec = self.slider_spec()
        tk.Label(row, text=self.slider_label, font=(UI_SEMI, 10), fg=TEXT, bg=CARD,
                 width=13, anchor="w").pack(side="left")
        self.value_lbl = tk.Label(row, text="", font=("Consolas", 12, "bold"), fg=self.accent,
                                  bg=CARD, width=9, anchor="e")
        self.value_lbl.pack(side="right")
        self.slider = Slider(row, spec["frm"], spec["to"], spec["value"], command=self.on_slider,
                             color=self.accent, resolution=spec["res"], origin=spec.get("origin"))
        self.slider.pack(side="left", fill="x", expand=True, padx=px(10))
        self.show_value(spec["value"])

    # -- Hooks ---------------------------------------------------------------
    def slider_spec(self):
        V = self.app.V
        return dict(frm=-V, to=V, value=self.app.t, res=0.01, origin=0.0)

    def on_slider(self, v):
        self.app.set_t(v, source=self)

    def show_value(self, v):
        self.value_lbl.config(text=f"{v:.2f}".replace("-", "−"))

    def build(self, m):
        raise NotImplementedError

    def update(self, m):
        pass

    # -- Hilfen --------------------------------------------------------------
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

    def clear_dyn(self):
        for a in self.dyn:
            try:
                a.remove()
            except Exception:
                pass
        self.dyn = []


class InputCard(Card):
    num, title = 1, "Ausgangsfunktionen"
    desc = "Die beiden Signale, wie sie links eingegeben wurden."
    accent = S_COL
    ncols = 2
    plot_h = 220
    slider_label = "Zeitbereich  ±"

    def slider_spec(self):
        return dict(frm=1, to=20, value=self.app.V, res=0.5)

    def on_slider(self, v):
        self.app.set_zoom(v)

    def show_value(self, v):
        self.value_lbl.config(text=f"± {v:g}")

    def build(self, m):
        self.fig.clear()
        axes = self.fig.subplots(1, 2)
        self._margins()
        V = m.V
        for ax, sig, col, name in zip(axes, (m.x, m.h), (X_COL, H_COL), ("x", "h")):
            y = sig.plot(m.tv)
            style_ax(ax, "$t$")
            ax.set_xlim(-V, V)
            ax.set_ylim(*nice_lim(y, imps=sig.impulses, top=0.3))
            plot_signal(ax, m.tv, y, col)
            draw_impulses(ax, sig.impulses, col, (-V, V))
            tag(ax, f"${name}(t)$", col)


class MirrorCard(Card):
    num, title = 2, "Spiegelung"
    desc = "h wird an der senkrechten Achse τ = 0 gespiegelt:  h(τ) → h(−τ)"
    accent = H_COL
    slider_label = "Spiegelung"
    legend = ((H_COL, "h(τ)  Original", True), (H_COL, "h(−τ)  gespiegelt", False))

    def slider_spec(self):
        return dict(frm=0, to=1, value=self.app.mirror, res=0.01)

    def on_slider(self, v):
        self.app.set_mirror(v)

    def show_value(self, v):
        self.value_lbl.config(text=f"{round(v * 100):d} %")

    def build(self, m):
        self.fig.clear()
        self.dyn = []
        ax = self.ax = self.fig.add_subplot()
        self._margins()
        V = m.V
        style_ax(ax, r"$\tau$")
        ax.set_xlim(-V, V)
        self.hv = m.h.plot(m.tv)
        lo, hi = nice_lim(self.hv, imps=m.h.impulses, top=0.35)
        ax.set_ylim(lo, hi)
        ax.plot(m.tv, self.hv, color=H_COL, lw=1.6, ls=(0, (5, 4)), alpha=0.45, zorder=3)
        draw_impulses(ax, m.h.impulses, H_COL, (-V, V), alpha=0.3, label=False)
        ax.axvline(0, color=Y_COL, lw=1.6, ls=(0, (2, 3)), alpha=0.7, zorder=2)
        ax.text(0, lo + 0.01 * (hi - lo), "  Spiegelachse  τ = 0", color=Y_COL, fontsize=9,
                va="bottom", ha="left", alpha=0.9)
        ax.annotate("", xy=(0.46, 0.80), xytext=(0.54, 0.80), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.4, alpha=0.7,
                                    connectionstyle="arc3,rad=0.35", mutation_scale=14))
        ax.text(0.555, 0.80, r"$\tau \;\rightarrow\; -\tau$", transform=ax.transAxes,
                ha="left", va="center", color=MUTED, fontsize=12)
        self.hfull = m.h.plot(m.tau)
        self.line, = ax.plot([], [], color=H_COL, lw=2.6, zorder=5, solid_capstyle="round")
        self.update(m)

    def update(self, m):
        self.clear_dyn()
        c = math.cos(math.pi * self.app.mirror)
        keep = np.abs(m.tau * c) <= m.V * 1.01      # Projektion der „umklappenden“ Kurve
        xs, hv = m.tau[keep] * c, self.hfull[keep]
        self.line.set_data(xs, hv)
        self.dyn.append(self.ax.fill_between(xs, np.nan_to_num(hv), 0, color=H_COL,
                                             alpha=0.12, lw=0, zorder=3))
        self.dyn += draw_impulses(self.ax, [(b * c, v) for b, v in m.h.impulses], H_COL,
                                  (-m.V, m.V))


class ShiftCard(Card):
    num, title = 3, "Verschiebung um t"
    desc = "Das gespiegelte Signal wird um t verschoben:  h(−τ) → h(t − τ).  t > 0 schiebt nach rechts."
    accent = H_COL
    legend = ((X_COL, "x(τ)", False), (H_COL, "h(−τ)", True), (H_COL, "h(t − τ)", False))

    def build(self, m):
        self.fig.clear()
        self.dyn = []
        ax = self.ax = self.fig.add_subplot()
        self._margins()
        V = m.V
        style_ax(ax, r"$\tau$")
        ax.set_xlim(-V, V)
        xv = m.x.plot(m.tv)
        lo, hi = nice_lim(xv, m.h.plot(m.wide), imps=m.x.impulses + m.h.impulses, top=0.38)
        ax.set_ylim(lo, hi)
        self.ya = hi - 0.1 * (hi - lo)
        plot_signal(ax, m.tv, xv, X_COL)
        draw_impulses(ax, m.x.impulses, X_COL, (-V, V))
        ax.plot(m.tv, m.h.plot(-m.tv), color=H_COL, lw=1.4, ls=(0, (5, 4)), alpha=0.4, zorder=3)
        draw_impulses(ax, [(-b, v) for b, v in m.h.impulses], H_COL, (-V, V), alpha=0.3,
                      label=False)
        self.update(m)

    def update(self, m):
        self.clear_dyn()
        ax, t, V = self.ax, self.app.t, m.V
        self.dyn += plot_signal(ax, m.tv, m.h.plot(t - m.tv), H_COL, zorder=5)
        self.dyn += draw_impulses(ax, [(t - b, v) for b, v in m.h.impulses], H_COL, (-V, V))
        self.dyn.append(ax.axvline(t, color=H_COL, lw=1.2, ls=(0, (3, 3)), alpha=0.7, zorder=2))
        if abs(t) > 1e-9:
            self.dyn.append(ax.annotate(
                "", xy=(t, self.ya), xytext=(0, self.ya), zorder=8,
                arrowprops=dict(arrowstyle="-|>", color=H_COL, lw=2, shrinkA=0, shrinkB=0,
                                mutation_scale=15)))
        self.dyn.append(ax.text(t / 2, self.ya, f"t = {fmt(t, 3)}", ha="center", va="bottom",
                                color=H_COL, fontsize=10, fontweight="bold", zorder=8))
        self.info.config(text=f"t = {fmt(t, 3)}")


class ProductCard(Card):
    num, title = 4, "Multiplikation"
    desc = "Für jedes τ werden die beiden Werte multipliziert:  x(τ) · h(t − τ)"
    accent = P_COL
    legend = ((X_COL, "x(τ)", False), (H_COL, "h(t − τ)", False), (P_COL, "x(τ)·h(t − τ)", False))

    def build(self, m):
        self.fig.clear()
        self.dyn = []
        ax = self.ax = self.fig.add_subplot()
        self._margins()
        V = m.V
        style_ax(ax, r"$\tau$")
        ax.set_xlim(-V, V)
        self.xv = m.x.plot(m.tv)
        base = nice_lim(self.xv, m.h.plot(m.wide), imps=m.x.impulses + m.h.impulses, top=0.25)
        ax.set_ylim(*union(base, m.p_lim))
        ax.plot(m.tv, self.xv, color=X_COL, lw=1.4, alpha=0.45, zorder=3)
        draw_impulses(ax, m.x.impulses, X_COL, (-V, V), alpha=0.3, label=False)
        self.update(m)

    def update(self, m):
        self.clear_dyn()
        ax, t, V, cur = self.ax, self.app.t, m.V, self.app.cur
        hs = m.h.plot(t - m.tv)
        ln, = ax.plot(m.tv, hs, color=H_COL, lw=1.4, alpha=0.45, zorder=3)
        self.dyn.append(ln)
        self.dyn += draw_impulses(ax, [(t - b, v) for b, v in m.h.impulses], H_COL, (-V, V),
                                  alpha=0.3, label=False)
        with np.errstate(invalid="ignore"):
            pv = self.xv * hs
        self.dyn += plot_signal(ax, m.tv, pv, P_COL, lw=2.7, fill=0.2, zorder=6)
        self.dyn += draw_impulses(ax, cur["imps"], P_COL, (-V, V), zorder=7)
        top = ax.get_ylim()[1]
        for a, w in cur["dd"]:
            self.dyn += draw_impulses(ax, [(a, 0.9 * top)], P_COL, (-V, V), label=False)
            self.dyn.append(ax.annotate("δ·δ", xy=(a, 0.9 * top), xytext=(6, -2),
                                        textcoords="offset points", va="top", color=P_COL,
                                        fontsize=9, fontweight="bold"))
        self.info.config(text=f"t = {fmt(t, 3)}")


class IntegralCard(Card):
    num, title = 5, "Integration"
    desc = "Die Fläche unter dem Produkt ist der Wert der Faltung an der Stelle t."
    accent = P_COL
    margins = (62, 66, 14, 44)
    legend = ((P_COL, "Fläche +", False), (N_COL, "Fläche −", False),
              (Y_COL, "laufendes Integral", False))

    def build(self, m):
        self.fig.clear()
        self.dyn = []
        ax = self.ax = self.fig.add_subplot()
        ax2 = self.ax2 = ax.twinx()
        self._margins()
        V = m.V
        style_ax(ax, r"$\tau$")
        ax.set_xlim(-V, V)
        l1, l2 = align_zero(m.p_lim, m.c_lim)
        ax.set_ylim(*l1)
        ax2.set_ylim(*l2)
        for s in ("top", "left", "bottom"):
            ax2.spines[s].set_visible(False)
        ax2.spines["right"].set_color(Y_COL)
        ax2.spines["right"].set_alpha(0.5)
        ax2.tick_params(colors=Y_COL, labelsize=9, length=3, width=0.8)
        ax.set_zorder(ax2.get_zorder() + 1)          # Pfeile/Flächen oben, Hintergrund
        ax.patch.set_visible(False)                  # der Haupt-Achse durchsichtig
        self.update(m)

    def update(self, m):
        self.clear_dyn()
        ax, ax2, V, cur = self.ax, self.ax2, m.V, self.app.cur
        t, tv = cur["t"], m.tv
        pv = cur["p"][m.vm]
        self.dyn.append(ax.fill_between(tv, pv, 0, where=pv >= 0, interpolate=True,
                                        color=P_COL, alpha=0.35, lw=0, zorder=3))
        self.dyn.append(ax.fill_between(tv, pv, 0, where=pv < 0, interpolate=True,
                                        color=N_COL, alpha=0.30, lw=0, zorder=3))
        ln, = ax.plot(tv, pv, color=P_COL, lw=1.6, zorder=4)
        self.dyn.append(ln)
        self.dyn += draw_impulses(ax, [(p, w) for p, w in cur["imps"]], P_COL, (-V, V))
        cv = cur["c"][m.vm]
        lo, hi = ax2.get_ylim()
        if cv.min() < lo or cv.max() > hi:            # bei Bedarf Bereich erweitern
            span = max(cv.max(), hi) - min(cv.min(), lo)
            ax2.set_ylim(min(cv.min() - 0.1 * span, lo), max(cv.max() + 0.15 * span, hi))
        l2, = ax2.plot(tv, cv, color=Y_COL, lw=2.0, alpha=0.9, zorder=2)
        d, = ax2.plot([tv[-1]], [cv[-1]], "o", color=Y_COL, ms=7, mec="white", mew=1.5,
                      zorder=3, clip_on=False)
        self.dyn += [l2, d]
        tt, yy = fmt(t, 3, "-"), fmt(cur["y"], 4, "-")
        extra = r"\;+\;\delta" if cur["dd"] else ""
        self.dyn.append(tag(ax, rf"$y({tt}) = \int\, x(\tau)\,h({tt}-\tau)\,d\tau = {yy}{extra}$",
                            Y_COL))
        if abs(cur["neg"]) > 1e-9 and abs(cur["pos"]) > 1e-9:
            self.info.config(text=f"Fläche  {fmt(cur['pos'], 3)}  −  {fmt(abs(cur['neg']), 3)}"
                                  f"  =  {fmt(cur['y'], 4)}")
        else:
            self.info.config(text=f"Fläche  =  {fmt(cur['y'], 4)}")


class ResultCard(Card):
    num, title = 6, "Ergebnis: Faltung  y(t) = (x ∗ h)(t)"
    desc = "Jede Fläche aus Schritt 5 liefert einen Punkt – zusammen ergeben sie die Faltung."
    accent = Y_COL
    plot_h = 270
    legend = ((Y_COL, "y(t)", False),)

    def build(self, m):
        self.fig.clear()
        self.dyn = []
        ax = self.ax = self.fig.add_subplot()
        self._margins()
        V = m.V
        style_ax(ax, "$t$")
        ax.set_xlim(-V, V)
        ax.set_ylim(*nice_lim(m.y, imps=m.y_imps, top=0.3))
        ax.plot(m.ty, m.y, color=Y_COL, lw=2.0, alpha=0.22, zorder=3)
        draw_impulses(ax, m.y_imps, Y_COL, (-V, V), alpha=0.25, label=False)
        self.update(m)

    def update(self, m):
        self.clear_dyn()
        ax, V, cur = self.ax, m.V, self.app.cur
        t, y = cur["t"], cur["y"]
        msk = m.ty <= t + 1e-12
        self.dyn += plot_signal(ax, m.ty[msk], m.y[msk], Y_COL, lw=2.8, fill=0.10, zorder=5)
        self.dyn += draw_impulses(ax, [(p, w) for p, w in m.y_imps if p <= t + 1e-9], Y_COL,
                                  (-V, V))
        self.dyn.append(ax.axvline(t, color=Y_COL, lw=1.2, ls=(0, (3, 3)), alpha=0.6, zorder=2))
        d, = ax.plot([t], [y], "o", ms=10, color=Y_COL, mec="white", mew=2.2, zorder=8)
        self.dyn.append(d)
        self.dyn.append(tag(ax, rf"$y({fmt(t, 3, '-')}) = {fmt(y, 4, '-')}$", Y_COL))
        self.info.config(text=f"y({fmt(t, 3)}) = {fmt(y, 4)}")


# --------------------------------------------------------------------------- #
#  Anwendung
# --------------------------------------------------------------------------- #
KEYS_LEFT = [
    [("sin", "sin(◊)", "fn"), ("cos", "cos(◊)", "fn"), ("tan", "tan(◊)", "fn"), ("π", "π", "fn")],
    [("sin⁻¹", "arcsin(◊)", "fn"), ("cos⁻¹", "arccos(◊)", "fn"), ("tan⁻¹", "arctan(◊)", "fn"),
     ("e", "e", "fn")],
    [("ln", "ln(◊)", "fn"), ("log₁₀", "log(◊)", "fn"), ("eˣ", "e^(◊)", "fn"), ("10ˣ", "10^(◊)", "fn")],
    [("rect", "rect(◊)", "sig"), ("tri", "tri(◊)", "sig"), ("sinc", "sinc(◊)", "sig"),
     ("√", "√(◊)", "fn")],
    [("δ", "δ(◊)", "sig"), ("σ", "σ(◊)", "sig"), ("sgn", "sgn(◊)", "sig"), ("|x|", "|◊|", "fn")],
]
KEYS_RIGHT = [
    [("7", "7", "num"), ("8", "8", "num"), ("9", "9", "num"), ("÷", "/", "op")],
    [("4", "4", "num"), ("5", "5", "num"), ("6", "6", "num"), ("×", "·", "op")],
    [("1", "1", "num"), ("2", "2", "num"), ("3", "3", "num"), ("−", "-", "op")],
    [("0", "0", "num"), (".", ".", "num"), ("t", "t", "var"), ("+", "+", "op")],
    [("(", "(", "op"), (")", ")", "op"), ("x²", "^2", "op"), ("xⁿ", "^", "op")],
]
EXAMPLES = [
    ("Rechteck ∗ Rechteck", "rect(t)", "rect(t)"),
    ("Rechteck ∗ Exponential", "rect(t-1)", "e^(-t)·σ(t)"),
    ("Sprung ∗ Sprung", "σ(t)", "σ(t)"),
    ("Dirac-Impulse ∗ Dreieck", "δ(t+2)+δ(t)+0.5δ(t-2)", "tri(t)"),
    ("Sinus ∗ Rechteck", "sin(2πt)·σ(t)", "rect(t-0.5)"),
    ("Dreieck ∗ Rechteck", "tri(t)", "2rect((t-1)/2)"),
]
HELP = (
    "rect(t)  Rechteck: 1 für |t| < ½\n"
    "tri(t)  Dreieck: 1 − |t| für |t| < 1\n"
    "sinc(t)  = sin(πt) / (πt)\n"
    "σ(t)  Sprungfunktion: 1 für t ≥ 0\n"
    "δ(t)  Dirac-Impuls – als Pfeil, Höhe = Gewicht\n"
    "sgn(t)  Vorzeichenfunktion\n\n"
    "Direkte Eingabe per Tastatur ebenfalls möglich: 2t, e^(-t)σ(t), sin(2πt), |t|, sqrt(t), delta(t), sigma(t) …  "
    "Malpunkte dürfen fehlen, offene Klammern am Ende werden automatisch geschlossen."
)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        global SCALE, DPI
        SCALE = max(1.0, self.winfo_fpixels("1i") / 96.0)
        DPI = 96.0 * SCALE
        self.title("FAL – Zeitkontinuierliche Faltung (Faltungsintegral)")
        self.configure(bg=BG)
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"{min(px(1560), sw - 40)}x{min(px(980), sh - 80)}+10+10")
        self.minsize(px(1000), px(600))
        try:
            self.state("zoomed")
        except tk.TclError:
            pass

        self.V, self.t, self.mirror = 4.0, 0.5, 1.0
        self.model, self.cur = None, None
        self.playing = False
        self._t_job = self._recalc_job = self._zoom_job = None

        self._style()
        self._build()
        self.protocol("WM_DELETE_WINDOW", self._quit)
        self.bind_all("<MouseWheel>", self._wheel)
        self.load_example(EXAMPLES[1])

    # ---------------------------------------------------------------- Aufbau
    def _style(self):
        st = ttk.Style(self)
        st.theme_use("clam")
        st.layout("Slim.Vertical.TScrollbar", [
            ("Vertical.Scrollbar.trough", {"sticky": "ns", "children": [
                ("Vertical.Scrollbar.thumb", {"expand": "1", "sticky": "nswe"})]})])
        st.configure("Slim.Vertical.TScrollbar", gripcount=0, background="#CBD5E1",
                     darkcolor="#CBD5E1", lightcolor="#CBD5E1", troughcolor=BG,
                     bordercolor=BG, relief="flat", width=px(10))
        st.map("Slim.Vertical.TScrollbar", background=[("active", "#94A3B8")])

    def _build(self):
        # Kopfzeile
        hdr = tk.Frame(self, bg=CARD)
        hdr.pack(fill="x")
        tk.Frame(self, bg=BORDER, height=1).pack(fill="x")
        logo = tk.Canvas(hdr, width=px(46), height=px(46), bg=CARD, highlightthickness=0)
        round_rect(logo, 2, 2, px(44), px(44), px(12), fill=ACCENT, outline=ACCENT)
        logo.create_text(px(23), px(25), text="∗", fill="white", font=(UI, 24, "bold"))
        logo.pack(side="left", padx=(px(20), px(12)), pady=px(12))
        tt = tk.Frame(hdr, bg=CARD)
        tt.pack(side="left")
        tk.Label(tt, text="Zeitkontinuierliche Faltung – Faltungsintegral", font=(UI_SEMI, 18), fg=TEXT, bg=CARD,
                 anchor="w").pack(fill="x")
        tk.Label(tt, text="FAL  ·  spiegeln  ·  verschieben  ·  multiplizieren  ·  integrieren  ·  "
                          "alle t-Regler gekoppelt",
                 font=(UI, 10), fg=MUTED, bg=CARD, anchor="w").pack(fill="x")
        ffig = Figure(figsize=(px(480) / DPI, px(72) / DPI), dpi=DPI, facecolor=CARD)
        ffig.text(0.02, 0.5, r"$y(t) = (x \ast h)(t) = \int_{-\infty}^{\infty} x(\tau)\,"
                             r"h(t-\tau)\,d\tau$", fontsize=14, va="center", color=TEXT)
        fc = FigureCanvasTkAgg(ffig, master=hdr)
        fc.get_tk_widget().configure(width=px(480), height=px(72), bg=CARD, highlightthickness=0)
        fc.get_tk_widget().pack(side="left", padx=px(30))
        fc.draw()
        self.play_btn = KeyButton(hdr, "▶   Abspielen", self.toggle_play, kind="enter",
                                  width=150, height=42, font=(UI_SEMI, 11), bg=CARD)
        self.play_btn.pack(side="right", padx=px(24))

        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True)
        self.left = ScrollFrame(body, bg=PANEL, width=px(470))
        self.left.pack(side="left", fill="y")
        tk.Frame(body, bg=BORDER, width=1).pack(side="left", fill="y")
        self.right = ScrollFrame(body, bg=BG, on_view=self._draw_dirty)
        self.right.pack(side="left", fill="both", expand=True)

        self._build_left(self.left.inner)

        self.cards = []
        for cls in (InputCard, MirrorCard, ShiftCard, ProductCard, IntegralCard, ResultCard):
            c = cls(self, self.right.inner)
            c.frame.pack(fill="x", padx=px(24), pady=(px(18) if not self.cards else px(8), px(8)))
            self.cards.append(c)
        tk.Frame(self.right.inner, bg=BG, height=px(16)).pack()
        self.t_cards = [c for c in self.cards if not isinstance(c, (InputCard, MirrorCard))]
        self.mirror_card = self.cards[1]

    def _section(self, parent, text):
        tk.Label(parent, text=text, font=(UI_SEMI, 9), fg=MUTED, bg=PANEL,
                 anchor="w").pack(fill="x", padx=px(20), pady=(px(16), px(6)))

    def _build_left(self, p):
        self._section(p, "FUNKTIONEN")
        self.inputs = {
            "x": ExprInput(self, p, "x", X_COL, "Funktion 1"),
            "h": ExprInput(self, p, "h", H_COL, "Funktion 2"),
        }
        for inp in self.inputs.values():
            inp.frame.pack(fill="x", padx=px(18), pady=px(5))
        self.active = self.inputs["x"]
        self.active.set_active(True)

        self._section(p, "TASTENFELD")
        kp = tk.Frame(p, bg=PANEL)
        kp.pack(fill="x", padx=px(16))
        for c in range(9):
            if c == 4:
                kp.grid_columnconfigure(c, minsize=px(10))
            else:
                kp.grid_columnconfigure(c, weight=1, uniform="key")
        for r in range(5):
            for c, (lbl, tpl, kind) in enumerate(KEYS_LEFT[r]):
                self._key(kp, lbl, tpl, kind, r, c)
            for c, (lbl, tpl, kind) in enumerate(KEYS_RIGHT[r]):
                self._key(kp, lbl, tpl, kind, r, c + 5)
        for c, (lbl, cmd, kind) in enumerate((("←", self.cursor_left, "act"),
                                              ("→", self.cursor_right, "act"),
                                              ("⌫", self.backspace, "act"),
                                              ("AC", self.clear, "clr"))):
            KeyButton(kp, lbl, cmd, kind=kind, font=(UI, 13)).grid(
                row=5, column=c, sticky="ew", padx=px(2), pady=px(2))
        KeyButton(kp, "↵   Übernehmen", lambda: self.commit(self.active), kind="enter",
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
        tk.Label(p, text=HELP, font=(UI, 10), fg=S_COL, bg=PANEL, justify="left", anchor="w",
                 wraplength=px(410)).pack(fill="x", padx=px(20), pady=(0, px(20)))

    def _key(self, parent, lbl, tpl, kind, r, c):
        font = ("Cambria", 15, "italic") if kind == "var" else \
               (UI, 13) if kind in ("num", "op") else (UI, 11)
        KeyButton(parent, lbl, lambda: self.insert(tpl), kind=kind, font=font).grid(
            row=r, column=c, sticky="ew", padx=px(2), pady=px(2))

    # ------------------------------------------------------------- Eingabe
    def set_active(self, inp):
        self.active = inp
        for i in self.inputs.values():
            i.set_active(i is inp)

    def _see_insert(self, e):
        try:
            self.tk.call("::tk::EntrySeeInsert", str(e))
        except tk.TclError:
            pass

    def insert(self, tpl):
        e = self.active.entry
        sel = ""
        if e.selection_present():
            a, b = e.index("sel.first"), e.index("sel.last")
            sel = e.get()[a:b]
            e.delete(a, b)
            e.icursor(a)
        pos = e.index("insert")
        if "◊" in tpl:
            i = tpl.index("◊")
            txt = tpl.replace("◊", sel)
            e.insert(pos, txt)
            e.icursor(pos + (len(txt) if sel else i))
        else:
            e.insert(pos, tpl)
            e.icursor(pos + len(tpl))
        e.focus_set()
        self._see_insert(e)

    def cursor_left(self):
        e = self.active.entry
        e.icursor(max(0, e.index("insert") - 1))
        e.selection_clear()
        e.focus_set()
        self._see_insert(e)

    def cursor_right(self):
        e = self.active.entry
        e.icursor(e.index("insert") + 1)
        e.selection_clear()
        e.focus_set()
        self._see_insert(e)

    def backspace(self):
        e = self.active.entry
        if e.selection_present():
            e.delete("sel.first", "sel.last")
        else:
            pos = e.index("insert")
            if pos > 0:
                e.delete(pos - 1)
        e.focus_set()

    def clear(self):
        self.active.var.set("")
        self.active.entry.focus_set()

    def commit(self, inp):
        self.recompute()
        if inp is self.inputs["x"] and inp.error is None:
            self.inputs["h"].entry.focus_set()
            self.inputs["h"].entry.icursor("end")
        return "break"

    def on_input_change(self, inp):
        inp.refresh()
        if self._recalc_job:
            self.after_cancel(self._recalc_job)
        self._recalc_job = self.after(450, self.recompute)

    def load_example(self, ex):
        _, xs, hs = ex
        self.inputs["x"].var.set(xs)
        self.inputs["h"].var.set(hs)
        self.recompute()

    # ------------------------------------------------------------ Rechnen
    def recompute(self):
        if self._recalc_job:
            self.after_cancel(self._recalc_job)
            self._recalc_job = None
        ax_, ah_ = self.inputs["x"].ast, self.inputs["h"].ast
        if ax_ is None or ah_ is None:
            return
        self.model = m = ConvModel(ax_, ah_, self.V)
        self.t = min(max(self.t, -m.V), m.V)
        for c in self.t_cards:
            c.slider.set_range(-m.V, m.V)
            c.slider.set(self.t)
            c.show_value(self.t)
        self.cur = m.state(self.t)
        for c in self.cards:
            c.build(m)
            self.request_draw(c)

    def set_t(self, v, source=None):
        self.t = float(v)
        for c in self.t_cards:
            if c is not source:
                c.slider.set(self.t)
            c.show_value(self.t)
        if self._t_job is None:
            self._t_job = self.after_idle(self._apply_t)

    def _apply_t(self):
        self._t_job = None
        if self.model is None:
            return
        self.cur = self.model.state(self.t)
        for c in self.t_cards:
            c.update(self.model)
            self.request_draw(c)

    def set_mirror(self, v):
        self.mirror = float(v)
        self.mirror_card.show_value(v)
        self.mirror_card.slider.set(v)
        if self.model is not None:
            self.mirror_card.update(self.model)
            self.request_draw(self.mirror_card)

    def set_zoom(self, v):
        self.V = float(v)
        self.cards[0].show_value(v)
        self.cards[0].slider.set(v)
        if self._zoom_job:
            self.after_cancel(self._zoom_job)
        self._zoom_job = self.after(90, self._do_zoom)

    def _do_zoom(self):
        self._zoom_job = None
        self.recompute()

    # ------------------------------------------------------------ Zeichnen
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
            card.dirty = False
            card.canvas.draw_idle()
        else:
            card.dirty = True

    def _draw_dirty(self):
        for c in getattr(self, "cards", ()):
            if c.dirty and self._card_visible(c):
                c.dirty = False
                c.canvas.draw_idle()

    def _wheel(self, e):
        w = self.winfo_containing(e.x_root, e.y_root)
        while w is not None and not isinstance(w, ScrollFrame):
            w = w.master
        if w is not None and e.delta:
            steps = max(1, abs(e.delta) // 120)
            w.scroll(-steps if e.delta > 0 else steps)

    # ------------------------------------------------------------ Animation
    def toggle_play(self):
        self.playing = not self.playing
        self.play_btn.set_text("❚❚   Pause" if self.playing else "▶   Abspielen")
        if self.playing:
            if self.t >= self.V - 1e-9:
                self.set_t(-self.V)
            self._tick()

    def _tick(self):
        if not self.playing:
            return
        t = self.t + 2 * self.V / 320
        if t > self.V + 1e-9:
            t = -self.V
        self.set_t(round(t, 4))
        self.after(30, self._tick)

    def _quit(self):
        self.playing = False
        self.quit()
        self.destroy()


def main():
    if sys.platform == "win32":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    App().mainloop()


if __name__ == "__main__":
    main()
