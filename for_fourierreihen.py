"""
Fourierreihen – wie sich ein beliebiges periodisches Signal aus Schwingungen zusammensetzt

    x(t) = Σ X_k · e^{jkω₀t}  =  X₀ + Σ_{k≥1} 2|X_k| · cos(kω₀t + φ_k),      X_k = |X_k|·e^{jφ_k}

    X_k = (1/T) ∫_T x(t) · e^{−jkω₀t} dt        (numerisch berechnet)

Links wird eine Periode von x(t) frei als Formel eingegeben (Tastatur oder Bildschirm-Tastenfeld,
wie bei der zeitkontinuierlichen Faltung). Die Funktion wird mit der Periode T periodisch fortgesetzt und
Summand für Summand aufgebaut. Zwei gekoppelte Ansichten:

    ① Rotierende Zeiger   – jeder Summand ist ein Zeiger, der sich k-mal pro Periode dreht.
                            Die komplexe Ebene ist um 90° gedreht (Re zeigt nach oben),
                            damit der Realteil direkt nach rechts in den Zeitverlauf läuft.
    ② Zeitbereich         – Teilsumme S_N(t) gegen das periodische Signal x(t).

Funktionen:  sin cos tan arcsin arccos arctan sinh cosh tanh exp ln log √ |…|
             rect  tri  sinc  sgn  σ (Sprung)  δ (Dirac)   Konstanten: π, e

Start:  python for_fourierreihen.py
"""
from __future__ import annotations

import ctypes
import math
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk

import matplotlib
import numpy as np

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch  # noqa: E402

# --------------------------------------------------------------------------- #
#  Design (gleiche Optik wie fal_faltungsintegral.py)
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

X_COL = "#94A3B8"    # Signal x(t) – grau
S_COL = "#7C3AED"    # Teilsumme – violett
R_COL = "#DC2626"    # Fehler – rot
ACCENT = S_COL

# Farben der einzelnen Harmonischen (k = 1, 2, 3, …) – überall gleich verwendet
K_COLORS = ["#2563EB", "#EA580C", "#059669", "#DB2777", "#0891B2",
            "#CA8A04", "#4F46E5", "#65A30D", "#DC2626", "#9333EA"]
K0_COL = "#475569"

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

N_MAX = 40
U_WIN = (-1.0, 1.0)           # Zeitfenster in Perioden (t/T)
M_SAMPLES = 8192              # Abtastpunkte pro Periode für die Koeffizienten
SUB = str.maketrans("0123456789-", "₀₁₂₃₄₅₆₇₈₉₋")


def px(v: float) -> int:
    return int(round(v * SCALE))


def kcol(k: int) -> str:
    k = abs(int(k))
    return K0_COL if k == 0 else K_COLORS[(k - 1) % len(K_COLORS)]


def sub(k) -> str:
    return str(k).translate(SUB)


def fmt(v: float, nd: int = 3) -> str:
    if abs(v) < 0.5 * 10 ** (-nd):
        v = 0.0
    return f"{v:+.{nd}f}".replace("-", "−")


def fnum(v: float, nd: int = 4) -> str:
    if abs(v) < 0.5 * 10 ** (-nd):
        v = 0.0
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v))).replace("-", "−")
    return f"{v:.{nd}g}".replace("-", "−")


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
#  Fourier-Koeffizienten  (Zeit in Perioden: u = t/T, ω₀t = 2πu)
# --------------------------------------------------------------------------- #
def _clean(v):
    return np.nan_to_num(np.asarray(v, float), nan=0.0, posinf=0.0, neginf=0.0)


class FourierModel:
    """Eine Periode von x(t) auf [a·T, (a+1)·T) mit a = −½ oder 0, periodisch fortgesetzt."""

    def __init__(self, ast, T, base):
        self.ast, self.T = ast, float(T)
        self.a = -0.5 if base == "sym" else 0.0
        M = M_SAMPLES
        u = self.a + (np.arange(M) + 0.5) / M          # Mittelpunktregel
        self.f0 = f0 = _clean(evaluate(ast, u * self.T))
        self.impulses = self._extract() if has_delta(ast) else []
        k = np.arange(0, N_MAX + 2)
        c = np.exp(-2j * np.pi * np.outer(k, u)) @ f0 / M
        for pos, w in self.impulses:
            c = c + w / self.T * np.exp(-2j * np.pi * k * pos / self.T)
        scale = max(float(np.max(np.abs(c))), 1e-12)
        re, im = c.real.copy(), c.imag.copy()
        re[np.abs(re) < 1e-9 * scale] = 0.0
        im[np.abs(im) < 1e-9 * scale] = 0.0
        im[0] = 0.0
        self.c = re + 1j * im
        # Energie nur ohne Dirac-Impulse endlich
        self.Ex = None if self.impulses else float(np.mean(f0 * f0))
        # Symmetrie
        tol = 1e-6 * scale
        self.even = bool(np.all(np.abs(self.c.imag) < tol))
        self.odd = bool(np.all(np.abs(self.c.real) < tol))
        self.halfwave = bool(np.all(np.abs(self.c[0::2]) < tol))
        jumps = np.abs(np.diff(np.append(f0, f0[0])))
        rng = float(np.ptp(f0))
        self.has_jump = rng > 1e-9 and float(jumps.max()) > 0.02 * rng

    def _extract(self):
        """Dirac-Impulse (Ort, Gewicht) in der Grundperiode – wie in fal_faltungsintegral.py."""
        M, T = M_SAMPLES, self.T
        dt = T / M
        ue = self.a - 0.05 + (np.arange(int(1.1 * M)) + 0.5) / M
        tau = ue * T
        f0 = _clean(evaluate(self.ast, tau))
        fg = _clean(evaluate(self.ast, tau, 3.0 * dt))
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
            s = a[g]
            cut = np.flatnonzero((s[1:-1] < s[:-2]) & (s[1:-1] <= s[2:])
                                 & (s[1:-1] < 0.01 * s.max())) + 1
            groups.extend(np.split(g, cut))
        lo, hi, tol = self.a * T, (self.a + 1) * T, 1e-6 * T
        imps = []
        for g in groups:
            if g.size == 0:
                continue
            w = float(d[g].sum() * dt)
            if abs(w) < 1e-6:
                continue
            pos = round(float((tau[g] * a[g]).sum() / a[g].sum()), 4) + 0.0
            if lo - tol <= pos < hi - tol:
                imps.append((pos, round(w, 4)))
        return imps

    # ---- Auswertung (u in Perioden)
    def x_plot(self, u):
        um = (np.asarray(u, float) - self.a) % 1.0 + self.a
        v = evaluate(self.ast, um * self.T)
        with np.errstate(invalid="ignore"):
            v[~np.isfinite(v) | (np.abs(v) > 1e6)] = np.nan
        return v

    def term(self, u, k):
        return 2 * np.real(self.c[k] * np.exp(2j * np.pi * k * np.asarray(u, float)))

    def partial(self, u, N, alpha=0.0):
        u = np.asarray(u, float)
        s = np.full_like(u, self.c[0].real)
        for k in range(1, N + 1):
            s += self.term(u, k)
        if alpha and N + 1 < len(self.c):
            s += alpha * self.term(u, N + 1)
        return s

    def impulses_in(self, u0, u1):
        out = []
        for pos, w in self.impulses:
            for m in range(int(np.floor(u0)) - 1, int(np.ceil(u1)) + 2):
                p = pos + m * self.T
                if u0 * self.T - 1e-9 <= p <= u1 * self.T + 1e-9:
                    out.append((p, w))
        return out

    def residual_energy(self, N, alpha=0.0):
        """(1/T)∫ (x − S)² dt  über Parseval."""
        if self.Ex is None:
            return None
        c = self.c
        e = self.Ex - c[0].real ** 2 - 2 * float(np.sum(np.abs(c[1:N + 1]) ** 2))
        a2 = 2 * abs(c[N + 1]) ** 2 if N + 1 < len(c) else 0.0
        alpha = np.asarray(alpha, float)
        return np.maximum(e - a2 * (2 * alpha - alpha * alpha), 0.0)


# --------------------------------------------------------------------------- #
#  Reelle Fourierreihe – symbolischer Rechenweg mit SymPy
# --------------------------------------------------------------------------- #
try:
    import sympy as sp
except ImportError:  # pragma: no cover
    sp = None


class NoClosedForm(Exception):
    pass


if sp is not None:
    _t = sp.Symbol("t", real=True)
    _k = sp.Symbol("k", integer=True, positive=True)      # Endformeln
    _kp = sp.Symbol("k", positive=True)                   # Zwischenschritte (sin(kπ) bleibt stehen)
    _mp = sp.Symbol("m", integer=True, positive=True)
    _m0 = sp.Symbol("m", integer=True, nonnegative=True)
    _BAD = (sp.Si, sp.Ci, sp.erf, sp.erfi, sp.fresnels, sp.fresnelc, sp.Ei, sp.li,
            sp.expint, sp.hyper, sp.meijerg, sp.besselj, sp.bessely, sp.gamma,
            sp.uppergamma, sp.lowergamma, sp.Shi, sp.Chi, sp.polylog, sp.LambertW)

_SPECIAL_VALUES = {"rect": (-0.5, 0.5), "tri": (-1, 0, 1), "sigma": (0,), "sgn": (0,),
                   "abs": (0,)}
_FUNCS = None


def _sp_funcs():
    global _FUNCS
    if _FUNCS is None:
        _FUNCS = {
            "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "asin": sp.asin, "acos": sp.acos,
            "atan": sp.atan, "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
            "exp": sp.exp, "ln": sp.log, "log": lambda u: sp.log(u, 10), "sqrt": sp.sqrt,
            "sinc": lambda u: sp.sin(sp.pi * u) / (sp.pi * u),
        }
    return _FUNCS


def _rat(s):
    s = s.rstrip(".")
    if s.startswith("."):
        s = "0" + s
    return sp.Rational(s)


def _sym(node, mid):
    """Formelbaum → SymPy. Sprungfunktionen werden für das Teilintervall um `mid` aufgelöst."""
    kd = node[0]
    if kd == "num":
        return _rat(node[2])
    if kd == "t":
        return _t
    if kd == "const":
        return sp.pi if node[1] == "pi" else sp.E
    if kd == "neg":
        return -_sym(node[1], mid)
    if kd == "func":
        name = node[1]
        if name == "delta":
            return sp.Integer(0)
        u = _sym(node[2], mid)
        if name in _SPECIAL_VALUES:
            uv = float(u.subs(_t, mid))
            if name == "rect":
                return sp.Integer(1) if abs(uv) < 0.5 else sp.Integer(0)
            if name == "tri":
                return (1 - (u if uv >= 0 else -u)) if abs(uv) < 1 else sp.Integer(0)
            if name == "sigma":
                return sp.Integer(1) if uv >= 0 else sp.Integer(0)
            if name == "sgn":
                return sp.Integer(1 if uv > 0 else (-1 if uv < 0 else 0))
            return u if uv >= 0 else -u                    # abs
        return _sp_funcs()[name](u)
    a, b = _sym(node[1], mid), _sym(node[2], mid)
    if kd == "add":
        return a + b
    if kd == "sub":
        return a - b
    if kd == "mul":
        return a * b
    if kd == "div":
        return a / b
    return sp.Pow(a, b)


def _sym_full(node):
    """Formelbaum → SymPy mit echten Sprung-/Dirac-Funktionen (nur für Dirac-Anteile)."""
    kd = node[0]
    if kd in ("num", "t", "const"):
        return _sym(node, 0)
    if kd == "neg":
        return -_sym_full(node[1])
    if kd == "func":
        name, u = node[1], _sym_full(node[2])
        if name == "delta":
            return sp.DiracDelta(u)
        if name == "rect":
            return sp.Piecewise((1, sp.Abs(u) < sp.Rational(1, 2)), (0, True))
        if name == "tri":
            return sp.Max(1 - sp.Abs(u), 0)
        if name == "sigma":
            return sp.Heaviside(u, 1)
        if name == "sgn":
            return sp.sign(u)
        if name == "abs":
            return sp.Abs(u)
        return _sp_funcs()[name](u)
    a, b = _sym_full(node[1]), _sym_full(node[2])
    if kd == "add":
        return a + b
    if kd == "sub":
        return a - b
    if kd == "mul":
        return a * b
    if kd == "div":
        return a / b
    return sp.Pow(a, b)


def _specials(node, out):
    if node[0] == "func":
        if node[1] in _SPECIAL_VALUES:
            out.append(node)
        _specials(node[2], out)
    else:
        for c in node[1:]:
            if isinstance(c, tuple):
                _specials(c, out)
    return out


def _breaks(ast, lo, hi):
    """Sprungstellen/Knicke in (lo, hi) → sortierte Teilungspunkte inkl. Grenzen."""
    pts = [lo, hi]
    nodes = _specials(ast, [])
    for _ in range(6):
        new = []
        for p, q in zip(pts, pts[1:]):
            mid = (p + q) / 2
            for nd in nodes:
                u = _sym(nd[2], mid)
                if not u.has(_t):
                    continue
                for v in _SPECIAL_VALUES[nd[1]]:
                    sol = sp.solveset(sp.Eq(u, sp.nsimplify(v)), _t, sp.Interval.open(p, q))
                    if sol is sp.S.EmptySet:
                        continue
                    if not isinstance(sol, sp.FiniteSet):
                        raise NoClosedForm("Sprungstellen nicht bestimmbar")
                    new += [s for s in sol if s.is_real]
        new = [s for s in new if all(abs(float(s - x)) > 1e-12 for x in pts)]
        if not new:
            break
        pts = sorted(set(pts) | set(new), key=float)
    return pts


def _pieces(ast, lo, hi):
    pts = _breaks(ast, lo, hi)
    out = []
    for p, q in zip(pts, pts[1:]):
        f = sp.simplify(_sym(ast, (p + q) / 2))
        if out and sp.simplify(out[-1][2] - f) == 0:
            out[-1] = (out[-1][0], q, out[-1][2])
        else:
            out.append((p, q, f))
    return out


def _impulses(ast, lo, hi):
    """Dirac-Impulse in [lo, hi) als (t₀, Gewicht)."""
    full = sp.expand(_sym_full(ast))
    imps = []
    for term in sp.Add.make_args(full):
        dd = term.atoms(sp.DiracDelta)
        if not dd:
            continue
        if len(dd) != 1:
            raise NoClosedForm("Dirac-Ausdruck zu kompliziert")
        d = dd.pop()
        h = d.args[0]
        g = term.subs(d, 1)
        if g.has(sp.DiracDelta):
            raise NoClosedForm("Dirac-Ausdruck zu kompliziert")
        roots = sp.solveset(sp.Eq(h, 0), _t, sp.Interval.Ropen(lo, hi))
        if not isinstance(roots, sp.FiniteSet):
            raise NoClosedForm("Dirac-Position nicht bestimmbar")
        for t0 in roots:
            dh = sp.diff(h, _t).subs(_t, t0)
            w = sp.simplify(g.subs(_t, t0) / sp.Abs(dh))
            imps.append((t0, w))
    return imps


def _check(expr):
    if expr.has(sp.Integral) or any(expr.has(f) for f in _BAD) or expr.has(sp.zoo) \
            or expr.has(sp.nan):
        raise NoClosedForm("keine geschlossene Stammfunktion")
    return expr


def _generic(expr):
    """Piecewise in k → Zweig, der für allgemeines k gilt."""
    expr = sp.piecewise_fold(expr)
    if isinstance(expr, sp.Piecewise):
        for e, c in expr.args:
            if c is sp.true or bool(c.subs({_k: 10007, _kp: 10007})):
                return _generic(e)
    return expr


def _nice(expr):
    if expr == 0:
        return sp.Integer(0)
    cands = [expr]
    for f in (sp.simplify, lambda e: sp.factor_terms(sp.simplify(e)), sp.factor_terms,
              lambda e: sp.factor_terms(sp.expand(e)), sp.cancel):
        try:
            cands.append(f(expr))
        except Exception:
            pass
    real = not expr.has(sp.I)
    good = [c for c in cands if not c.has(sp.exp(sp.I * sp.pi * _k))
            and not (real and c.has(sp.I))]
    best = min(good or cands, key=lambda e: (sp.count_ops(e), len(str(e))))
    n, d = sp.fraction(best)
    if d != 1 and not best.is_Add:
        best = n / sp.factor_terms(d)            # π·k² − π  →  π·(k² − 1)
    return best


def _tex(expr):
    s = sp.latex(expr, imaginary_unit="j")
    s = s.replace(r"\operatorname", r"\mathrm").replace(r"\displaystyle", "")
    return s


_DELTA, _THIN = r"\delta(", r"\,"     # außerhalb der f-Strings (Python < 3.12)


def _ltex(expr):
    """Kompakt für Integrationsgrenzen: 1/2 statt Bruchstrich."""
    return sp.latex(expr, fold_short_frac=True).replace(" ", "")


def _ptex(expr):
    s = _tex(expr)
    return r"\left(" + s + r"\right)" if isinstance(expr, sp.Add) else s


def _ptex2(expr):
    s = _tex(expr)
    if isinstance(expr, sp.Add) or expr.could_extract_minus_sign():
        return r"\left(" + s + r"\right)"
    return s


def _prod(f, trig_tex):
    """f · trig  hübsch: Faktor 1 weglassen."""
    if f == 1:
        return trig_tex or "1"
    return _ptex(f) + (r"\," + trig_tex if trig_tex else "")


def _dtex(t0):
    return _tex(_t - t0)


def _technique(f, kind):
    if kind == "one":
        return ""
    if f.has(sp.exp) and f.has(_t):
        return "Stammfunktion durch zweimal partielle Integration (Integral kommt wieder vor)"
    if f.has(sp.sin) or f.has(sp.cos):
        return "Produkt von Winkelfunktionen → Additionstheorem (Produkt → Summe)"
    if f.is_polynomial(_t) and sp.degree(f, _t) >= 1:
        n = sp.degree(f, _t)
        return ("Stammfunktion durch partielle Integration" +
                (f" ({n}× angewendet)" if n > 1 else ""))
    return ""


def _parity(expr):
    """(gerade-k-Ausdruck, ungerade-k-Ausdruck) in k, oder None wenn kein Unterschied."""
    if expr == 0 or not expr.has(_k):
        return None
    try:
        evm = _nice(expr.subs(_k, 2 * _mp))
        odm = _nice(expr.subs(_k, 2 * _m0 + 1))
        if sp.simplify(evm.subs(_mp, _k / 2) - odm.subs(_m0, (_k - 1) / 2)) == 0:
            return None
        return _back(evm, _mp, _k / 2), _back(odm, _m0, (_k - 1) / 2)
    except Exception:
        return None


def _back(e, m, km):
    """m → Ausdruck in k; (−1)^(…m…) bleibt als (−1)^{…k…} stehen."""
    ph = sp.Symbol("PHI")
    pows = [q for q in e.atoms(sp.Pow) if q.base == -1 and q.exp.has(m)]
    if len(pows) == 1:
        ex = sp.factor(pows[0].exp.subs(m, km))
        e2 = _nice(e.subs(pows[0], ph).subs(m, km))
        return e2.subs(ph, sp.Pow(-1, sp.UnevaluatedExpr(ex), evaluate=False))
    return _nice(e.subs(m, km))


def real_series(ast, T, base, flags):
    """Rechnet die reelle Fourierreihe symbolisch.

    flags: dict(even, odd, halfwave) aus der Numerik.
    Rückgabe: dict(ok, msg, cards=[(Titel, [(art, text), …])], vals_a, vals_b).
    """
    if sp is None:
        return dict(ok=False, msg="SymPy ist nicht installiert (pip install sympy).",
                    cards=[], vals_a=None, vals_b=None)
    try:
        return _real_series(ast, T, base, flags)
    except NoClosedForm as ex:
        return dict(ok=False, msg=f"Keine allgemeine Formel gefunden ({ex}).", cards=[],
                    vals_a=None, vals_b=None)
    except Exception as ex:  # SymPy kann an vielen Stellen scheitern
        return dict(ok=False, msg=f"Keine allgemeine Formel gefunden ({type(ex).__name__}).",
                    cards=[], vals_a=None, vals_b=None)


def _real_series(ast, T, base, flags):
    T_ = sp.nsimplify(T, rational=True)
    lo = -T_ / 2 if base == "sym" else sp.Integer(0)
    hi = lo + T_
    w0 = 2 * sp.pi / T_
    Tt = _tex(T_)
    arg = _k * w0 * _t
    argt = _tex(arg)
    cosT, sinT = fr"\cos({argt})", fr"\sin({argt})"

    imps = _impulses(ast, lo, hi)
    even, odd, hw = flags.get("even"), flags.get("odd"), flags.get("halfwave")
    if even and odd:
        even = odd = False                      # x ≡ 0 – nichts abkürzen
    short = (even or odd) and not imps
    if short:
        I_lo, I_hi = sp.Integer(0), T_ / 2
        fac = {"one": 4 / T_, "cos": 4 / T_, "sin": 4 / T_}
        ftex = {"one": r"\frac{4}{T}", "cos": r"\frac{4}{T}", "sin": r"\frac{4}{T}"}
        fnum = {"one": fr"\frac{{4}}{{{Tt}}}", "cos": fr"\frac{{4}}{{{Tt}}}",
                "sin": fr"\frac{{4}}{{{Tt}}}"}
    else:
        I_lo, I_hi = lo, hi
        fac = {"one": 2 / T_, "cos": 2 / T_, "sin": 2 / T_}
        ftex = {"one": r"\frac{2}{T}", "cos": r"\frac{2}{T}", "sin": r"\frac{2}{T}"}
        fnum = {"one": fr"\frac{{2}}{{{Tt}}}", "cos": fr"\frac{{2}}{{{Tt}}}",
                "sin": fr"\frac{{2}}{{{Tt}}}"}
    pieces_full = _pieces(ast, lo, hi)
    pieces = _pieces(ast, I_lo, I_hi) if short else pieces_full
    nz = [pc for pc in pieces if pc[2] != 0]

    # ---------------- 1. Ansatz
    c1 = [("m", r"$x(t)=\frac{a_0}{2}+\sum_{k=1}^{\infty}\left[a_k\cos(k\omega_0 t)"
                r"+b_k\sin(k\omega_0 t)\right]$"),
          ("m", fr"$T={Tt},\qquad \omega_0=\frac{{2\pi}}{{T}}={_tex(w0)}$"),
          ("t", "Grundperiode (über sie wird integriert):"),
          ("m", fr"${_tex(lo)}\leq t<{_tex(hi)}$")]
    pz = [pc for pc in pieces_full if pc[2] != 0]
    if len(pieces_full) > 1 or (imps and pz):
        c1.append(("t", "x(t) in der Grundperiode, in Teilintervalle zerlegt:"))
        for p, q, f in pz:
            c1.append(("m", fr"$x(t)={_tex(f)}\quad\mathrm{{für}}\quad "
                            fr"{_tex(p)}<t<{_tex(q)}$"))
        if len(pz) < len(pieces_full):
            c1.append(("t", "sonst x(t) = 0 – diese Teilintervalle tragen nichts bei."))
    if imps:
        c1.append(("t", "Dirac-Impulse in der Grundperiode:" if pz else
                        "x(t) besteht in der Grundperiode nur aus Dirac-Impulsen:"))
        for t0, w in imps:
            c1.append(("m", fr"${_prod(w, _DELTA + _dtex(t0) + ')')}"
                            fr"\quad\mathrm{{bei}}\quad t={_tex(t0)}$"))

    full_f = {"one": fr"\frac{{2}}{{{Tt}}}", "cos": fr"\frac{{2}}{{{Tt}}}",
              "sin": fr"\frac{{2}}{{{Tt}}}"}

    def ansatz_line(kind, name):
        integr = {"one": "", "cos": r"\," + cosT, "sin": r"\," + sinT}[kind]
        gen = {"one": "", "cos": r"\cos(k\omega_0 t)", "sin": r"\sin(k\omega_0 t)"}[kind]
        gfac = {"one": r"\frac{2}{T}", "cos": r"\frac{2}{T}", "sin": r"\frac{2}{T}"}[kind]
        tr = {"one": "", "cos": cosT, "sin": sinT}[kind]
        ints = [fr"\int_{{{_ltex(p)}}}^{{{_ltex(q)}}}{_prod(f, tr)}\,\mathrm{{d}}t"
                for p, q, f in pieces_full if f != 0]
        ints += [fr"\int_{{{_ltex(lo)}}}^{{{_ltex(hi)}}}"
                 fr"{_prod(w, _DELTA + _dtex(t0) + ')' + (_THIN + tr if tr else ''))}\,\mathrm{{d}}t"
                 for t0, w in imps]
        ints = ints or ["0"]
        body = "+".join(ints)
        if len(ints) > 1:
            body = r"\left(" + body + r"\right)"
        return ("m", fr"${name}={gfac}\int_T x(t){gen}\,\mathrm{{d}}t={full_f[kind]}\,{body}$")

    c1 += [ansatz_line("one", "a_0"), ansatz_line("cos", "a_k"), ansatz_line("sin", "b_k")]

    # ---------------- 2. Symmetrie
    c2 = []
    if even and not odd:
        c2 += [("t", "x(t) ist gerade:  x(−t) = x(t).  Dann ist x(t)·sin(kω₀t) ungerade → "
                     "sein Integral über eine Periode ist 0.\n"
                     "→ b_k = 0, dieses Integral spart man sich ganz. "
                     "x(t)·cos(kω₀t) ist gerade → es reicht die halbe Periode (doppelt gezählt):"),
               ("m", r"$b_k=0,\qquad a_0=\frac{4}{T}\int_0^{T/2}x(t)\,\mathrm{d}t,\qquad "
                     r"a_k=\frac{4}{T}\int_0^{T/2}x(t)\cos(k\omega_0 t)\,\mathrm{d}t$")]
    elif odd and not even:
        c2 += [("t", "x(t) ist ungerade:  x(−t) = −x(t).  Dann ist x(t)·cos(kω₀t) ungerade → "
                     "Integral 0.\n→ a_0 = 0 und a_k = 0, diese beiden Integrale spart man "
                     "sich. x(t)·sin(kω₀t) ist gerade → halbe Periode genügt:"),
               ("m", r"$a_0=0,\qquad a_k=0,\qquad "
                     r"b_k=\frac{4}{T}\int_0^{T/2}x(t)\sin(k\omega_0 t)\,\mathrm{d}t$")]
    else:
        c2 += [("t", "x(t) ist weder gerade noch ungerade → alle drei Integrale a₀, a_k, b_k "
                     "über die volle Periode.")]
    if (even or odd) and imps:
        c2.append(("t", "Wegen der Dirac-Impulse wird trotzdem über die volle Periode "
                        "gerechnet (ein Impuls am Rand würde sonst nur halb zählen)."))
    if hw:
        c2.append(("t", "Halbwellensymmetrie (nach Abzug des Gleichanteils):  "
                        "x(t + T/2) − a₀/2 = −(x(t) − a₀/2).\n"
                        "→ Für gerade k heben sich die beiden Halbperioden auf: "
                        "a_k = b_k = 0 für k = 2, 4, 6, …"))

    # ---------------- 3. Lösung
    c3 = []
    results = {}

    def coefficient(kind, name):
        if (kind == "sin" and even and not odd) or (kind in ("one", "cos") and odd and not even):
            c3.append(("m", fr"${name}=0\qquad\mathrm{{(Symmetrie)}}$"))
            return sp.Integer(0)
        c3.append(("h", f"${name}$"))
        trig = {"one": sp.Integer(1), "cos": sp.cos(arg), "sin": sp.sin(arg)}[kind]
        integr = {"one": "", "cos": r"\," + cosT, "sin": r"\," + sinT}[kind]
        brackets_kp, total = [], sp.Integer(0)
        need_rule = False
        for p, q, f in pieces:
            if f == 0:
                continue
            g = f * trig
            F = _check(_generic(sp.integrate(g, _t)))
            Fd = F.subs(_k, _kp)
            tech = _technique(f, kind)
            if tech:
                c3.append(("t", tech + ":"))
            c3.append(("m", fr"$\int {_prod(f, integr.replace(chr(92) + ',', '', 1))}\,\mathrm{{d}}t"
                            fr"=F(t)={_tex(sp.simplify(Fd))}$"))
            Fq, Fp = Fd.subs(_t, q), Fd.subs(_t, p)
            c3.append(("m", fr"$\left[F(t)\right]_{{{_ltex(p)}}}^{{{_ltex(q)}}}"
                            fr"=F({_ltex(q)})-F({_ltex(p)})"
                            fr"={_ptex(Fq)}-{_ptex2(Fp)}$"))
            val = sp.integrate(g, (_t, p, q))
            _check(_generic(val))
            total += val
            brackets_kp.append(Fq - Fp)
            for e in (Fq, Fp):
                for fn in e.atoms(sp.sin, sp.cos):
                    r = sp.simplify(fn.args[0] / (sp.pi * _kp))
                    if r.is_number and r.is_integer:
                        need_rule = True
        for t0, w in imps:
            v = w * trig.subs(_t, t0)
            total += v
            c3.append(("t", "Dirac-Impuls → Ausblendeigenschaft  ∫ w·δ(t − t₀)·f(t) dt = w·f(t₀):"))
            c3.append(("m", fr"$\int {_prod(w, _DELTA + _dtex(t0) + ')')}{integr}\,\mathrm{{d}}t"
                            fr"={_tex(sp.simplify(v.subs(_k, _kp)))}$"))
        coef = fac[kind] * total
        if brackets_kp:
            comb = _nice(fac[kind] * sp.Add(*brackets_kp) +
                         fac[kind] * sum((w * trig.subs(_t, t0) for t0, w in imps),
                                         sp.Integer(0)).subs(_k, _kp))
            Bsum = sp.Add(*brackets_kp) + sum((w * trig.subs(_t, t0) for t0, w in imps),
                                              sp.Integer(0)).subs(_k, _kp)
            bt = _tex(Bsum)
            if len(bt) > 70:
                c3.append(("m", fr"${name}={fnum[kind]}\cdot{_ptex(Bsum)}$"))
                c3.append(("m", fr"$\qquad={_tex(comb)}$"))
            else:
                c3.append(("m", fr"${name}={fnum[kind]}\cdot{_ptex(Bsum)}={_tex(comb)}$"))
        if need_rule and kind != "one":
            c3.append(("t", "k ist ganzzahlig:  sin(kπ) = 0,  cos(kπ) = (−1)ᵏ  (und Vielfache von π analog):"))
        gen = _nice(_generic(coef))
        specials = {}
        if kind != "one":
            pf = sp.piecewise_fold(coef)
            cand = set()
            if isinstance(pf, sp.Piecewise):
                for _, c in pf.args:
                    for rel in c.atoms(sp.Eq, sp.Ne):
                        for s_ in sp.solve(rel.lhs - rel.rhs, _k):
                            if s_.is_integer and s_ >= 1:
                                cand.add(int(s_))
            for n in range(1, 60):
                gv = gen.subs(_k, n)
                if gv.has(sp.zoo) or gv.has(sp.nan):
                    cand.add(n)
            for n in sorted(cand):
                sv = fac[kind] * (sum((sp.integrate(f * trig.subs(_k, n), (_t, p, q))
                                       for p, q, f in pieces if f != 0), sp.Integer(0)) +
                                  sum((w * trig.subs(_k, n).subs(_t, t0) for t0, w in imps),
                                      sp.Integer(0)))
                specials[n] = _nice(sv)
        line = fr"${name}={_tex(gen)}"
        if specials:
            line += r"\quad(k\neq " + ",".join(str(n) for n in specials) + ")"
            for n, v in specials.items():
                line += fr",\qquad {name.replace('k', str(n))}={_tex(v)}"
        c3.append(("r", line + "$"))
        results[kind] = (gen, specials)
        return gen

    a0 = coefficient("one", "a_0")
    ak = coefficient("cos", "a_k")
    bk = coefficient("sin", "b_k")
    a0 = _nice(a0.subs(_k, 0)) if a0.has(_k) else a0
    sa, sb = results.get("cos", (ak, {}))[1], results.get("sin", (bk, {}))[1]

    # ---------------- 4. Fallunterscheidung
    c4 = []
    par = {}
    for nm, e in (("a_k", ak), ("b_k", bk)):
        pp = _parity(e)
        if pp:
            par[nm] = pp
            c4.append(("m", fr"$k\ \mathrm{{gerade}}:\ {nm}={_tex(pp[0])},\qquad "
                            fr"k\ \mathrm{{ungerade}}:\ {nm}={_tex(pp[1])}$"))
    coefs = (("a_k", ak), ("b_k", bk))
    odd_only = bool(par) and all((nm in par and par[nm][0] == 0) or e == 0 for nm, e in coefs)
    even_only = (not odd_only) and bool(par) and all(
        (nm in par and par[nm][1] == 0) or e == 0 for nm, e in coefs)
    if not par:
        c4.append(("t", "Die Formeln hängen nicht von gerade/ungerade ab – keine "
                        "Fallunterscheidung nötig."))
    elif odd_only:
        c4.append(("t", "Für gerade k ist alles 0 → in der Reihe bleiben nur die ungeraden k "
                        r"($k\in\mathbb{N}_u=\{1,3,5,\ldots\}$)."))
    elif even_only:
        c4.append(("t", "Für ungerade k ist alles 0 (bis auf Sonderfälle) → in der Reihe "
                        "bleiben nur die geraden k."))
    pick = 1 if odd_only else (0 if even_only else None)
    A = par["a_k"][pick] if pick is not None and "a_k" in par else ak
    B = par["b_k"][pick] if pick is not None and "b_k" in par else bk

    # ---------------- 5. Fertige Reihe
    parts = []
    if a0 != 0:
        parts.append(_tex(_nice(a0 / 2)))
    for n in sorted(set(sa) | set(sb)):
        av, bv = sa.get(n, ak.subs(_k, n) if ak != 0 else 0), sb.get(n, bk.subs(_k, n) if bk != 0 else 0)
        av, bv = _nice(sp.sympify(av)), _nice(sp.sympify(bv))
        if av != 0:
            parts.append(_ptex(av) + fr"\cos({_tex(n * w0 * _t)})")
        if bv != 0:
            parts.append(_ptex(bv) + fr"\sin({_tex(n * w0 * _t)})")
    terms = []
    if A != 0:
        terms.append(_ptex(A) + r"\," + cosT)
    if B != 0:
        terms.append(_ptex(B) + r"\," + sinT)
    if terms:
        skip = set(sa) | set(sb)
        ks = [n for n in range(1, 200) if n not in skip and
              (pick is None or n % 2 == pick)][:3]
        if pick is None and ks == list(range(ks[0], ks[0] + 3)):
            lim = fr"\sum_{{k={ks[0]}}}^{{\infty}}"
        else:
            lim = r"\sum_{k=" + ",".join(map(str, ks)) + r",\ldots}"
        body = "+".join(terms)
        parts.append(lim + (r"\left(" + body + r"\right)" if len(terms) > 1 else body))
    series = "+".join(parts) if parts else "0"
    c5 = [("r", fr"$x(t)={series}$".replace("+-", "-"))]

    # ---------------- 6. Brücke
    ck = _nice((ak - sp.I * bk) / 2)
    c6 = [("m", fr"$X_k=\frac{{a_k-j\,b_k}}{{2}}={_tex(ck)},\qquad "
                fr"2|X_k|=\sqrt{{a_k^2+b_k^2}},\qquad X_0=\frac{{a_0}}{{2}}={_tex(_nice(a0 / 2))}$")]

    # ---------------- Zahlenwerte der Formeln für die Tabelle
    def vals(gen, specials):
        try:
            fn = sp.lambdify(_k, gen, modules=["math"])
        except Exception:
            fn = None
        out = [None]
        for n in range(1, 60):
            if n in specials:
                out.append(float(specials[n]))
                continue
            try:
                out.append(float(fn(n)))
            except Exception:
                out.append(float(sp.N(gen.subs(_k, n))))
        return out
    va = vals(ak, sa)
    vb = vals(bk, sb)
    va[0] = float(sp.N(a0))
    vb[0] = 0.0

    cards = [("1.  Ansatz", c1), ("2.  Symmetrie zuerst prüfen", c2),
             ("3.  Koeffizienten allgemein ausrechnen", c3),
             ("4.  Fallunterscheidung k gerade / ungerade", c4),
             ("5.  Fertige Fourierreihe", c5), ("6.  Brücke zur komplexen Form", c6)]
    return dict(ok=True, msg="", cards=cards, vals_a=va, vals_b=vb)


# --------------------------------------------------------------------------- #
#  Zeichen-Helfer
# --------------------------------------------------------------------------- #
def style_ax(ax, xlabel=None):
    ax.set_facecolor(CARD)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#CBD5E1")
    ax.tick_params(colors=MUTED, labelsize=8.5, length=3, width=0.8, color="#CBD5E1")
    ax.grid(True, color=GRID, lw=0.9)
    ax.set_axisbelow(True)
    ax.axhline(0, color="#94A3B8", lw=1.0, zorder=1)
    if xlabel:
        ax.set_xlabel(xlabel, loc="right", color=MUTED, fontsize=11, labelpad=0)


def title(ax, num, text):
    ax.set_title(f"{num}.  {text}", loc="left", fontsize=11.5, color=TEXT, pad=6,
                 fontweight="semibold")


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
        self.focus_set()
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


BTN_STYLES = {
    "primary": dict(bg=ACCENT, hover="#6D28D9", down="#5B21B6", fg="#FFFFFF", border=None),
    "ghost":   dict(bg="#FFFFFF", hover="#F5F3FF", down="#EDE9FE", fg="#334155", border="#E2E8F0"),
    "on":      dict(bg="#EDE9FE", hover="#DDD6FE", down="#C4B5FD", fg="#5B21B6", border="#C4B5FD"),
}


class Button(tk.Canvas):
    """Abgerundete Schaltfläche; kind='ghost'/'primary', toggles über set_kind('on')."""

    def __init__(self, master, text, command, kind="ghost", height=34, width=None,
                 font=None, bg=CARD):
        super().__init__(master, height=px(height), bg=bg, highlightthickness=0, cursor="hand2")
        if width:
            self.configure(width=px(width))
        self.kind, self.text, self.command = kind, text, command
        self.font = font or (UI, 10)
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
        st = BTN_STYLES[self.kind]
        w, h = max(self.winfo_width(), 10), max(self.winfo_height(), 10)
        round_rect(self, 1, 1, w - 1, h - 1, px(9), fill=st[self.mode],
                   outline=st["border"] or st[self.mode])
        self.create_text(w / 2, h / 2, text=self.text, fill=st["fg"], font=self.font)

    def _release(self, e):
        self._set("hover" if 0 <= e.x < self.winfo_width() and 0 <= e.y < self.winfo_height() else "bg")
        if self.mode == "hover" and self.command:
            self.command()

    def set_text(self, text):
        self.text = text
        self._draw()

    def set_kind(self, kind):
        self.kind = kind
        self._draw()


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
    """Abgerundete Taste mit Hover-Effekt (wie in fal_faltungsintegral.py)."""

    def __init__(self, master, text, command, kind="num", height=40, width=40,
                 font=None, bg=CARD):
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


class ScrollFrame(tk.Frame):
    def __init__(self, master, bg, width=None):
        super().__init__(master, bg=bg)
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0, yscrollincrement=px(30))
        if width:
            self.canvas.configure(width=width)
        self.vsb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview,
                                 style="Slim.Vertical.TScrollbar")
        self.inner = tk.Frame(self.canvas, bg=bg)
        self.win = self.canvas.create_window(0, 0, window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=self.vsb.set)
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(
            scrollregion=(0, 0, e.width, e.height)))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self.win, width=e.width))
        self.vsb.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)

    def scroll(self, units):
        if self.inner.winfo_height() > self.canvas.winfo_height():
            self.canvas.yview_scroll(units, "units")


class ExprInput:
    """Eingabezeile für x(t) mit Formelvorschau (wie in fal_faltungsintegral.py)."""

    def __init__(self, app, parent, color):
        self.app, self.color = app, color
        self.ast, self.error = None, None
        self.var = tk.StringVar()
        f = self.frame = tk.Frame(parent, bg=CARD)
        row = tk.Frame(f, bg=INPUT_BG)
        row.pack(fill="x")
        tk.Label(row, text="x(t) =", font=("Cambria", 15, "italic"), fg=color,
                 bg=INPUT_BG).pack(side="left", padx=(px(10), px(4)))
        self.entry = tk.Entry(row, textvariable=self.var, font=(UI, 14), relief="flat", bd=0,
                              bg=INPUT_BG, fg=TEXT, insertbackground=color, insertwidth=px(2),
                              highlightthickness=0, selectbackground="#C7D2FE",
                              selectforeground=TEXT)
        self.entry.pack(side="left", fill="x", expand=True, ipady=px(8), padx=(0, px(8)))

        self.pfig = Figure(figsize=(4, px(50) / DPI), dpi=DPI, facecolor=CARD)
        self.pcan = FigureCanvasTkAgg(self.pfig, master=f)
        pw = self.pcan.get_tk_widget()
        pw.configure(height=px(50), bg=CARD, highlightthickness=0)
        pw.pack(fill="x", pady=(px(2), 0))
        pw.bind("<Button-1>", lambda e: self.entry.focus_set(), add="+")
        self.ptext = self.pfig.text(0.01, 0.5, "", va="center", ha="left", fontsize=16, color=TEXT)
        self._shown = ("", TEXT)
        self.pcan.mpl_connect("resize_event", lambda e: self._render(*self._shown))

        self.entry.bind("<Return>", lambda e: app.commit())
        self.var.trace_add("write", lambda *a: app.on_input_change())

    def refresh(self):
        try:
            ast = parse(self.var.get())
            self.ast, self.error = ast, None
            self._render(f"$x(t) = {to_tex(ast)}$", TEXT)
        except ParseError as ex:
            self.ast, self.error = None, str(ex)
            self._render("Fehler:  " + str(ex), R_COL)
        except Exception:
            self.ast, self.error = None, "Ausdruck kann nicht gelesen werden"
            self._render("Fehler:  Ausdruck kann nicht gelesen werden", R_COL)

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


class MathBlock:
    """Zeilen aus Text und Formeln (mathtext) in einer Figure; die Breite folgt dem Container.

    Zeilenarten:  'h' Überschrift,  't' Text (mehrzeilig),  'm' Formel,  'r' Ergebnis (umrahmt).
    """
    SPEC = {"h": (11.5, 1.9), "t": (10.5, 1.55), "m": (13.0, 2.0), "r": (14.0, 2.3)}

    def __init__(self, parent, bg=CARD):
        self.parent, self.bg = parent, bg
        self.items, self.accent = [], ACCENT
        self.fig = Figure(figsize=(4, 0.2), dpi=DPI, facecolor=bg)
        self.can = FigureCanvasTkAgg(self.fig, master=parent)
        self.w = self.can.get_tk_widget()
        self.w.configure(bg=bg, highlightthickness=0, height=px(4))
        self.w.pack(fill="x")
        self._width, self._job = 0, None
        parent.bind("<Configure>", self._on_conf, add="+")

    def set(self, items, accent=ACCENT):
        self.items, self.accent = list(items), accent
        self.render()

    def _on_conf(self, e):
        if abs(e.width - self._width) > 6 and self.items:
            if self._job:
                self.parent.after_cancel(self._job)
            self._job = self.parent.after(120, self.render)

    def _height(self, kind, s):
        fs, f = self.SPEC[kind]
        if kind in ("m", "r") and any(x in s for x in (r"\frac", r"\int", r"\sum", r"\sqrt")):
            f = 3.3 if kind == "r" or r"\sum" in s else 3.0
            if r"\int_" in s or r"\right]_" in s:      # Grenzen oben/unten brauchen Platz
                f = 3.9
        n = s.count("\n") + 1 if kind in ("t", "h") else 1
        d = self.fig.dpi                         # tatsächliche dpi (inkl. Bildschirm-Skalierung)
        return fs * d / 72.0 * f * n + (px(4) if kind == "t" else 0)

    def render(self):
        self._job = None
        W = max(self.parent.winfo_width(), px(300))
        self._width = W
        if not self.items:
            self.fig.clear()
            self.w.configure(height=1)
            return
        hs = [self._height(k, s) for k, s in self.items]
        H = sum(hs) + px(14)
        self.fig.clear()
        self.fig.set_size_inches(W / self.fig.dpi, H / self.fig.dpi)
        self.w.configure(width=W, height=int(H))
        texts, y = [], H - px(2)
        for (kind, s), h in zip(self.items, hs):
            fs = self.SPEC[kind][0]
            kw = dict(fontsize=fs, va="top", ha="left", color=TEXT)
            if kind == "h":
                kw.update(color=self.accent, fontweight="semibold")
            elif kind == "t":
                kw.update(linespacing=1.45, color="#334155")
            elif kind == "r":
                kw.update(bbox=dict(boxstyle="round,pad=0.45", fc="#FAF5FF", ec=self.accent,
                                    lw=1.2))
            x0 = px(14) if kind == "r" else px(4)
            texts.append(self.fig.text(x0 / W, (y - (px(6) if kind == "r" else 0)) / H, s,
                                       **kw))
            y -= h
        rend = self.can.get_renderer()
        for txt in texts:                       # Formeln, die mathtext nicht kann → Klartext
            try:
                txt.get_window_extent(rend)
            except Exception:
                txt.set_text(txt.get_text().replace("$", ""))
                try:
                    txt.get_window_extent(rend)
                except Exception:
                    txt.set_text("(Formel kann nicht dargestellt werden)")
        for txt in texts:                       # zu breite Zeilen verkleinern
            try:
                bb = txt.get_window_extent(rend)
                avail = W - px(24)
                if bb.width > avail:
                    txt.set_fontsize(max(7.0, txt.get_fontsize() * avail / bb.width))
            except Exception:
                pass
        try:
            self.can.draw()
        except Exception:
            pass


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
# (Beschriftung, x(t), Periode T, Grundperiode)
EXAMPLES = [
    ("Rechteck", "rect(t)", 2.0, "sym"),
    ("Sägezahn", "t", 2.0, "sym"),
    ("Dreieck", "|t|", 2.0, "sym"),
    ("Parabel", "t^2", 2.0, "sym"),
    ("Gleichgerichteter Sinus", "|sin(πt)|", 1.0, "sym"),
    ("Einweg-Gleichrichtung", "sin(πt)·σ(t)", 2.0, "sym"),
    ("Exponential", "e^(-2t)", 2.0, "pos"),
    ("Dirac-Kamm", "δ(t)", 1.0, "sym"),
]
HELP = (
    "Eingegeben wird EINE Periode von x(t) – sie wird mit der Periode T periodisch fortgesetzt. "
    "Die Grundperiode ist wahlweise −T/2 ≤ t < T/2 oder 0 ≤ t < T.\n\n"
    "rect(t)  Rechteck: 1 für |t| < ½\n"
    "tri(t)  Dreieck: 1 − |t| für |t| < 1\n"
    "sinc(t)  = sin(πt) / (πt)\n"
    "σ(t)  Sprungfunktion: 1 für t ≥ 0\n"
    "δ(t)  Dirac-Impuls – als Pfeil, Höhe = Gewicht\n"
    "sgn(t)  Vorzeichenfunktion\n\n"
    "Direkt tippen geht auch: 2t, e^(-t), sin(2πt), |t|, sqrt(t), delta(t), sigma(t) …  "
    "Malpunkte dürfen fehlen, offene Klammern am Ende werden automatisch geschlossen."
)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        global SCALE, DPI
        SCALE = max(1.0, self.winfo_fpixels("1i") / 96.0)
        DPI = 96.0 * SCALE
        self.title("FOR – Fourierreihen")
        self.configure(bg=BG)
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"{min(px(1560), sw - 40)}x{min(px(980), sh - 80)}+10+10")
        self.minsize(px(1000), px(620))
        try:
            self.state("zoomed")
        except tk.TclError:
            pass

        # Zustand
        self.N = 1              # höchste bereits enthaltene Harmonische
        self.alpha = 0.0        # Gewicht des nächsten Summanden k = N+1 (beim Einblenden)
        self.T = 2.0            # Periode
        self.base = "sym"       # Grundperiode: 'sym' = [−T/2, T/2),  'pos' = [0, T)
        self.mode = "one"       # 'one' = 2|X_k|·cos (einseitig), 'two' = X_k·e^{±jkω₀t}
        self.show_parts = False
        self.u = 0.0            # Zeitpunkt in Perioden (t/T)
        self.period_s = 10.0    # Sekunden pro Periode T
        self.playing = True
        self.fading = False
        self.model = None
        self.tab = "complex"      # 'complex' | 'real'
        self._dirty = False

        self.bg_cache = None
        self.anim = []
        self._redraw_job = None
        self._recalc_job = None
        self._tick_job = None
        self.alive = True

        self._style()
        self._build()
        self.protocol("WM_DELETE_WINDOW", self._quit)
        self.bind_all("<MouseWheel>", self._wheel)
        self.bind("<Right>", lambda e: self._key_nav(e, +1))
        self.bind("<Left>", lambda e: self._key_nav(e, -1))
        self.bind("<space>", self._key_space)
        self.load_example(EXAMPLES[0])
        self.after(120, self._tick)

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

    def _build(self):
        # Kopfzeile ---------------------------------------------------------
        hdr = tk.Frame(self, bg=CARD)
        hdr.pack(fill="x")
        tk.Frame(self, bg=BORDER, height=1).pack(fill="x")
        logo = tk.Canvas(hdr, width=px(46), height=px(46), bg=CARD, highlightthickness=0)
        round_rect(logo, 2, 2, px(44), px(44), px(12), fill=ACCENT, outline=ACCENT)
        logo.create_text(px(23), px(24), text="Σ", fill="white", font=(UI, 22, "bold"))
        logo.pack(side="left", padx=(px(20), px(12)), pady=px(12))
        tt = tk.Frame(hdr, bg=CARD)
        tt.pack(side="left")
        tk.Label(tt, text="Fourierreihen", font=(UI_SEMI, 18), fg=TEXT, bg=CARD,
                 anchor="w").pack(fill="x")
        tk.Label(tt, text="FOR  ·  periodisches Signal  =  Gleichanteil  +  Kosinus-Schwingungen"
                          "  ·  Zeiger für Zeiger",
                 font=(UI, 10), fg=MUTED, bg=CARD, anchor="w").pack(fill="x")
        ffig = Figure(figsize=(px(820) / DPI, px(72) / DPI), dpi=DPI, facecolor=CARD)
        ffig.text(0.01, 0.5,
                  r"$x(t)=\sum_{k=-\infty}^{\infty} X_k\,e^{jk\omega_0 t}"
                  r"=X_0+\sum_{k=1}^{\infty}2|X_k|\cos(k\omega_0 t+\varphi_k),\qquad "
                  r"X_k=\frac{1}{T}\int_{T}x(t)\,e^{-jk\omega_0 t}\,\mathrm{d}t$",
                  fontsize=13.5, va="center", color=TEXT)
        fc = FigureCanvasTkAgg(ffig, master=hdr)
        fc.get_tk_widget().configure(width=px(820), height=px(72), bg=CARD, highlightthickness=0)
        fc.get_tk_widget().pack(side="left", padx=px(24))
        fc.draw()

        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True)

        # Seitenleiste ------------------------------------------------------
        self.side = ScrollFrame(body, bg=BG, width=px(440))
        self.side.pack(side="left", fill="y", padx=(px(14), 0), pady=px(12))
        inner = self.side.inner

        # Karte: Funktion
        c = self._card(inner, "Funktion  –  eine Periode von x(t)")
        self.inp = ExprInput(self, c, S_COL)
        self.inp.frame.pack(fill="x")
        self.lbl_T = self._value_row(c, "Periode  T", "")
        self.sl_T = Slider(c, 0.2, 10.0, self.T, self.on_T, resolution=0.1, color="#475569")
        self.sl_T.pack(fill="x")
        tk.Label(c, text="Grundperiode (wird periodisch fortgesetzt)", font=(UI, 10), fg=MUTED,
                 bg=CARD, anchor="w").pack(fill="x", pady=(px(4), px(2)))
        row = tk.Frame(c, bg=CARD)
        row.pack(fill="x")
        self.btn_sym = Button(row, "−T/2 ≤ t < T/2", lambda: self.set_base("sym"), kind="on",
                              width=60)
        self.btn_sym.pack(side="left", fill="x", expand=True)
        self.btn_pos = Button(row, "0 ≤ t < T", lambda: self.set_base("pos"), width=60)
        self.btn_pos.pack(side="left", fill="x", expand=True, padx=(px(6), 0))

        # Karte: Tastenfeld
        c = self._card(inner, "Tastenfeld")
        kp = tk.Frame(c, bg=CARD)
        kp.pack(fill="x")
        for col in range(9):
            if col == 4:
                kp.grid_columnconfigure(col, minsize=px(8))
            else:
                kp.grid_columnconfigure(col, weight=1, uniform="key")
        for r in range(5):
            for col, (lbl, tpl, kind) in enumerate(KEYS_LEFT[r]):
                self._key(kp, lbl, tpl, kind, r, col)
            for col, (lbl, tpl, kind) in enumerate(KEYS_RIGHT[r]):
                self._key(kp, lbl, tpl, kind, r, col + 5)
        for col, (lbl, cmd, kind) in enumerate((("←", self.cursor_left, "act"),
                                                ("→", self.cursor_right, "act"),
                                                ("⌫", self.backspace, "act"),
                                                ("AC", self.clear, "clr"))):
            KeyButton(kp, lbl, cmd, kind=kind, font=(UI, 12)).grid(
                row=5, column=col, sticky="ew", padx=px(2), pady=px(2))
        KeyButton(kp, "↵   Übernehmen", self.commit, kind="enter",
                  font=(UI_SEMI, 10)).grid(row=5, column=5, columnspan=4, sticky="ew",
                                           padx=px(2), pady=px(2))

        # Karte: Beispiele
        c = self._card(inner, "Beispiele")
        ex = tk.Frame(c, bg=CARD)
        ex.pack(fill="x")
        ex.grid_columnconfigure(0, weight=1, uniform="ex")
        ex.grid_columnconfigure(1, weight=1, uniform="ex")
        for i, e in enumerate(EXAMPLES):
            KeyButton(ex, e[0], lambda e=e: self.load_example(e), kind="chip", height=34,
                      font=(UI, 9)).grid(row=i // 2, column=i % 2, sticky="ew",
                                         padx=px(2), pady=px(2))

        # Karte: Summanden
        c = self._card(inner, "Anzahl der Summanden")
        self.lbl_N = self._value_row(c, "Anzahl Harmonische  N   (S_N: k = 0 … N)", "")
        self.sl_N = Slider(c, 0, N_MAX, self.N, self.on_N, resolution=1)
        self.sl_N.pack(fill="x")
        row = tk.Frame(c, bg=CARD)
        row.pack(fill="x", pady=(px(4), 0))
        Button(row, "−1", lambda: self.step_N(-1), width=46).pack(side="left")
        Button(row, "+1", lambda: self.step_N(+1), width=46).pack(side="left", padx=px(6))
        self.btn_fade = Button(row, "▶  nächsten Summanden einblenden", self.start_fade,
                               kind="primary")
        self.btn_fade.pack(side="left", fill="x", expand=True)

        # Karte: Zeiger / Animation
        c = self._card(inner, "Zeiger und Animation")
        row = tk.Frame(c, bg=CARD)
        row.pack(fill="x")
        self.btn_one = Button(row, "einseitig  2X_k·e^(jkω₀t)", lambda: self.set_mode("one"),
                              kind="on", width=60)
        self.btn_one.pack(side="left", fill="x", expand=True)
        self.btn_two = Button(row, "zweiseitig  X_k·e^(±jkω₀t)", lambda: self.set_mode("two"), width=60)
        self.btn_two.pack(side="left", fill="x", expand=True, padx=(px(6), 0))
        row = tk.Frame(c, bg=CARD)
        row.pack(fill="x", pady=(px(6), 0))
        self.btn_play = Button(row, "❚❚   Pause", self.toggle_play, width=110)
        self.btn_play.pack(side="left")
        self.btn_parts = Button(row, "Bausteine einzeln zeigen", self.toggle_parts)
        self.btn_parts.pack(side="left", fill="x", expand=True, padx=(px(6), 0))
        self.lbl_speed = self._value_row(c, "Dauer einer Periode T (Animation)", "")
        self.sl_speed = Slider(c, 2, 40, self.period_s, self.on_speed, resolution=0.5,
                               color="#475569")
        self.sl_speed.pack(fill="x")
        self.lbl_t = self._value_row(c, "Zeitpunkt  t / T", "")
        self.sl_t = Slider(c, U_WIN[0], U_WIN[1], self.u, self.on_t, resolution=0.001,
                           origin=0.0, color="#475569")
        self.sl_t.pack(fill="x")

        # Karte: Erklärung (dynamisch)
        c = self._card(inner, "Was passiert gerade?")
        self.info = tk.Label(c, text="", font=(UI, 10), fg=TEXT, bg=CARD, justify="left",
                             anchor="nw", wraplength=px(390))
        self.info.pack(fill="x")

        c = self._card(inner, "Spezielle Funktionen")
        tk.Label(c, text=HELP, font=(UI, 9), fg=MUTED, bg=CARD, justify="left", anchor="w",
                 wraplength=px(390)).pack(fill="x")

        c = self._card(inner, "Tastatur")
        tk.Label(c, text="← / →   N verringern / erhöhen  (wenn nicht im Eingabefeld)\n"
                         "Leertaste   Animation anhalten\nEnter   Funktion übernehmen",
                 font=(UI, 9), fg=MUTED, bg=CARD, justify="left", anchor="w").pack(fill="x")

        # Plotfläche ---------------------------------------------------------
        wrap = tk.Frame(body, bg=BG)
        wrap.pack(side="left", fill="both", expand=True, padx=px(14), pady=px(12))
        tabbar = tk.Frame(wrap, bg=BG)
        tabbar.pack(fill="x", pady=(0, px(8)))
        self.btn_tab_c = Button(tabbar, "Komplex – Zeiger", lambda: self.set_tab("complex"),
                                kind="on", width=190, font=(UI_SEMI, 10), bg=BG)
        self.btn_tab_c.pack(side="left")
        self.btn_tab_r = Button(tabbar, "Reell – Rechenweg", lambda: self.set_tab("real"),
                                width=190, font=(UI_SEMI, 10), bg=BG)
        self.btn_tab_r.pack(side="left", padx=(px(6), 0))
        box = tk.Frame(wrap, bg=BG)
        box.pack(fill="both", expand=True)
        self.plot_frame = right = tk.Frame(box, bg=CARD, highlightthickness=1,
                                           highlightbackground=BORDER)
        right.pack(fill="both", expand=True)
        self.real_frame = tk.Frame(box, bg=BG)
        self._build_real(self.real_frame)
        self.fig = Figure(dpi=DPI, facecolor=CARD)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        cw = self.canvas.get_tk_widget()
        cw.configure(bg=CARD, highlightthickness=0, takefocus=1)
        cw.pack(fill="both", expand=True)
        cw.bind("<Button-1>", lambda e: cw.focus_set(), add="+")
        self.canvas.mpl_connect("draw_event", self._on_draw)
        self.canvas.mpl_connect("resize_event", lambda e: self.request_redraw())

        gs = self.fig.add_gridspec(2, 1, height_ratios=[1.3, 1.0], left=0.04, right=0.99,
                                   top=0.955, bottom=0.055, hspace=0.30)
        g0 = gs[0].subgridspec(1, 2, width_ratios=[1.0, 1.6], wspace=0.06)
        self.ax_ph = self.fig.add_subplot(g0[0])
        self.ax_t = self.fig.add_subplot(g0[1])
        g1 = gs[1].subgridspec(1, 3, width_ratios=[0.6, 1.15, 1.45], wspace=0.14)
        self.ax_w = self.fig.add_subplot(g1[0])
        g1m = g1[1].subgridspec(2, 1, hspace=0.45)
        self.ax_c = self.fig.add_subplot(g1m[0])
        self.ax_s = self.fig.add_subplot(g1m[1])
        self.ax_f = self.fig.add_subplot(g1[2])
        self.connector = Line2D([], [], transform=self.fig.transFigure, color=S_COL, lw=1.1,
                                ls=(0, (4, 3)), alpha=0.8, animated=True)
        self.fig.add_artist(self.connector)

    # =================================================== Reiter: Reell – Rechenweg
    def _build_real(self, parent):
        self.sheet = ScrollFrame(parent, bg=BG)
        self.sheet.pack(fill="both", expand=True)
        inner = self.sheet.inner
        pad = dict(fill="x", padx=(0, px(6)), pady=(0, px(10)))

        # Kopfkarte
        outer = tk.Frame(inner, bg=BORDER)
        outer.pack(**pad)
        c = tk.Frame(outer, bg=CARD, padx=px(16), pady=px(12))
        c.pack(fill="both", padx=1, pady=1)
        row = tk.Frame(c, bg=CARD)
        row.pack(fill="x")
        tk.Label(row, text="Reelle Fourierreihe – Rechenblatt", font=(UI_SEMI, 14), fg=TEXT,
                 bg=CARD).pack(side="left")
        self.real_status = tk.Label(row, text="", font=(UI, 10), fg=MUTED, bg=CARD)
        self.real_status.pack(side="right")
        self.real_head = MathBlock(c)
        tk.Label(c, text="x(t) = a₀/2 + Σ [ a_k·cos(kω₀t) + b_k·sin(kω₀t) ]   –   Funktion, T, "
                         "Grundperiode und N kommen aus der linken Leiste.",
                 font=(UI, 9), fg=MUTED, bg=CARD, anchor="w").pack(fill="x")

        # Rechenkarten 1 … 6
        self.real_cards = []
        for _ in range(6):
            outer = tk.Frame(inner, bg=BORDER)
            c = tk.Frame(outer, bg=CARD, padx=px(16), pady=px(10))
            c.pack(fill="both", padx=1, pady=1)
            lbl = tk.Label(c, text="", font=(UI_SEMI, 11), fg=TEXT, bg=CARD, anchor="w")
            lbl.pack(fill="x", pady=(0, px(2)))
            self.real_cards.append((outer, lbl, MathBlock(c)))

        # Tabelle
        self.tab_outer = outer = tk.Frame(inner, bg=BORDER)
        outer.pack(**pad)
        c = tk.Frame(outer, bg=CARD, padx=px(16), pady=px(10))
        c.pack(fill="both", padx=1, pady=1)
        tk.Label(c, text="Tabelle  k = 0 … N   –   numerisch (aus der Zeiger-Rechnung) "
                         "gegen die allgemeine Formel", font=(UI_SEMI, 11), fg=TEXT, bg=CARD,
                 anchor="w").pack(fill="x")
        tk.Label(c, text="a_k = 2·Re{X_k} (auch k = 0),  b_k = −2·Im{X_k},  √(a_k² + b_k²) = 2|X_k|,  "
                         "φ_k = Winkel von X_k.   Nullen grau,  ✓ = Formel stimmt.",
                 font=(UI, 9), fg=MUTED, bg=CARD, anchor="w").pack(fill="x", pady=(0, px(6)))
        self.tbl = tk.Frame(c, bg=CARD)
        self.tbl.pack(fill="x")
        heads = ["k", "a_k", "b_k", "√(a_k²+b_k²)", "φ_k",
                 "a_k  (Formel)", "b_k  (Formel)", ""]
        for j, h in enumerate(heads):
            self.tbl.grid_columnconfigure(j, weight=1 if j else 0, uniform="c" if j else "")
            tk.Label(self.tbl, text=h, font=(UI_SEMI, 10), fg=MUTED, bg="#F8FAFC",
                     anchor="e" if j else "center", padx=px(8), pady=px(4)).grid(
                row=0, column=j, sticky="ew")
        self.tbl_rows = []
        self._real_cache, self._real_key, self._real_vals = {}, None, None
        self._real_gen = 0
        self._real_q = queue.Queue()
        self._real_polling = False

    def set_tab(self, tab):
        if tab == self.tab:
            return
        self.tab = tab
        self.btn_tab_c.set_kind("on" if tab == "complex" else "ghost")
        self.btn_tab_r.set_kind("on" if tab == "real" else "ghost")
        if tab == "real":
            self.fading = False
            self.plot_frame.pack_forget()
            self.real_frame.pack(fill="both", expand=True)
            self._real_refresh()
        else:
            self.real_frame.pack_forget()
            self.plot_frame.pack(fill="both", expand=True)
            self._last = time.perf_counter()
            if self._dirty:
                self._dirty = False
                self.request_redraw()

    def _flags(self):
        c = self.model.c
        tol = 1e-6 * max(float(np.max(np.abs(c))), 1e-12)
        return dict(even=bool(np.all(np.abs(c.imag) < tol)),
                    odd=bool(np.all(np.abs(c.real) < tol)),
                    halfwave=bool(np.all(np.abs(c[2::2]) < tol)))

    def _real_refresh(self):
        """Nur bei offenem Reiter: Tabelle sofort, SymPy nur bei neuer Funktion/T/Grundperiode."""
        m = self.model
        if m is None or self.tab != "real":
            return
        self.lbl_N.config(text=f"N = {self.N}")
        key = (m.ast, round(m.T, 9), self.base)
        if key != self._real_key:
            self._real_key = key
            try:
                head = fr"$x(t)={to_tex(m.ast)},\qquad T={fnum(m.T)},\qquad " + \
                       (r"-\frac{T}{2}\leq t<\frac{T}{2}$" if self.base == "sym"
                        else r"0\leq t<T$")
            except Exception:
                head = f"x(t) = {self.inp.var.get()}"
            self.real_head.set([("m", head)])
            if key in self._real_cache:
                self._show_real(self._real_cache[key])
            else:
                self._real_vals = None
                for outer, _, _ in self.real_cards:
                    outer.pack_forget()
                self.real_status.config(text="wird berechnet …", fg=ACCENT)
                self._real_gen += 1
                gen, ast, T, base, flags = self._real_gen, m.ast, m.T, self.base, self._flags()
                t0 = time.perf_counter()

                def work():
                    res = real_series(ast, T, base, flags)
                    res["secs"] = time.perf_counter() - t0
                    self._real_q.put((gen, key, res))
                threading.Thread(target=work, daemon=True).start()
                if not self._real_polling:
                    self._real_polling = True
                    self.after(80, self._poll_real)
        self._update_table()

    def _poll_real(self):
        if not self.alive:
            return
        try:
            while True:
                gen, key, res = self._real_q.get_nowait()
                self._real_cache[key] = res
                if key == self._real_key:
                    self._show_real(res)
        except queue.Empty:
            pass
        if self._real_key not in self._real_cache:
            self.after(80, self._poll_real)
        else:
            self._real_polling = False

    def _show_real(self, res):
        if res["ok"]:
            self.real_status.config(text=f"fertig  ({res.get('secs', 0):.1f} s)", fg="#059669")
            for (outer, lbl, mb), (title_, items) in zip(self.real_cards, res["cards"]):
                outer.pack(fill="x", padx=(0, px(6)), pady=(0, px(10)), before=self.tab_outer)
                lbl.config(text=title_)
                mb.set(items)
            self._real_vals = (res["vals_a"], res["vals_b"])
        else:
            self.real_status.config(text=res["msg"] + "  Nur die Tabelle wird gezeigt.",
                                    fg=R_COL)
            for outer, _, _ in self.real_cards:
                outer.pack_forget()
            self._real_vals = None
        self._update_table()

    def _update_table(self):
        m = self.model
        if m is None or not hasattr(self, "tbl"):
            return
        N = self.N
        while len(self.tbl_rows) < N + 1:
            r = len(self.tbl_rows) + 1
            bg = CARD if r % 2 else "#FBFCFE"
            cells = []
            for j in range(8):
                lab = tk.Label(self.tbl, text="", font=("Consolas", 10), bg=bg, fg=TEXT,
                               anchor="e" if j else "center", padx=px(8), pady=px(1))
                lab.grid(row=r, column=j, sticky="ew")
                cells.append(lab)
            self.tbl_rows.append(cells)
        GREY = "#CBD5E1"

        def put(lab, v, dash=False):
            if dash or v is None:
                lab.config(text="–" if dash else "…", fg=MUTED)
            elif abs(v) < 5e-5:
                lab.config(text="0", fg=GREY)
            else:
                lab.config(text=f"{v:+.4f}".replace("-", "−"), fg=TEXT)

        c = m.c
        for k, cells in enumerate(self.tbl_rows):
            if k > N:
                for lab in cells:
                    lab.grid_remove()
                continue
            for lab in cells:
                lab.grid()
            a = 2 * float(c[k].real)                 # a_k = 2·Re X_k, auch a_0 = 2·X_0
            b = 0.0 if k == 0 else -2 * float(c[k].imag)
            cells[0].config(text=str(k), fg=kcol(k), font=(UI_SEMI, 10))
            put(cells[1], a)
            put(cells[2], b, dash=k == 0)
            put(cells[3], abs(a) if k == 0 else float(np.hypot(a, b)))
            if k == 0 or abs(c[k]) < 1e-9:
                cells[4].config(text="–", fg=GREY if k else MUTED)
            else:
                cells[4].config(text=f"{np.degrees(np.angle(c[k])):+.1f}°".replace("-", "−"),
                                fg=TEXT)
            if self._real_vals is None:
                pending = self._real_key not in self._real_cache
                for lab in cells[5:7]:
                    lab.config(text="…" if pending else "–", fg=MUTED)
                cells[7].config(text="")
                continue
            fa, fb = self._real_vals[0][k], self._real_vals[1][k]
            put(cells[5], fa)
            put(cells[6], fb, dash=k == 0)
            ok = abs(a - fa) <= 2e-3 * max(1.0, abs(a)) and \
                (k == 0 or abs(b - fb) <= 2e-3 * max(1.0, abs(b)))
            cells[7].config(text="✓" if ok else "✗", fg="#059669" if ok else R_COL,
                            font=(UI_SEMI, 11))

    def _card(self, parent, heading):
        outer = tk.Frame(parent, bg=BORDER)
        outer.pack(fill="x", pady=(0, px(10)))
        c = tk.Frame(outer, bg=CARD, padx=px(14), pady=px(10))
        c.pack(fill="both", padx=1, pady=1)
        tk.Label(c, text=heading, font=(UI_SEMI, 10), fg=TEXT, bg=CARD,
                 anchor="w").pack(fill="x", pady=(0, px(4)))
        return c

    def _value_row(self, parent, text, value):
        row = tk.Frame(parent, bg=CARD)
        row.pack(fill="x", pady=(px(2), 0))
        tk.Label(row, text=text, font=(UI, 10), fg=MUTED, bg=CARD).pack(side="left")
        lbl = tk.Label(row, text=value, font=(UI_SEMI, 10), fg=TEXT, bg=CARD)
        lbl.pack(side="right")
        return lbl

    def _key(self, parent, lbl, tpl, kind, r, c):
        font = ("Cambria", 14, "italic") if kind == "var" else \
               (UI, 12) if kind in ("num", "op") else (UI, 10)
        KeyButton(parent, lbl, lambda: self.insert(tpl), kind=kind, font=font).grid(
            row=r, column=c, sticky="ew", padx=px(2), pady=px(2))

    # ------------------------------------------------------------- Eingabe
    def _in_entry(self):
        try:
            return isinstance(self.focus_get(), tk.Entry)
        except (KeyError, tk.TclError):
            return False

    def _key_nav(self, _e, dn):
        if not self._in_entry():
            self.step_N(dn)

    def _key_space(self, _e):
        if not self._in_entry():
            self.toggle_play()

    def _see_insert(self, e):
        try:
            self.tk.call("::tk::EntrySeeInsert", str(e))
        except tk.TclError:
            pass

    def insert(self, tpl):
        e = self.inp.entry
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
        e = self.inp.entry
        e.icursor(max(0, e.index("insert") - 1))
        e.selection_clear()
        e.focus_set()
        self._see_insert(e)

    def cursor_right(self):
        e = self.inp.entry
        e.icursor(e.index("insert") + 1)
        e.selection_clear()
        e.focus_set()
        self._see_insert(e)

    def backspace(self):
        e = self.inp.entry
        if e.selection_present():
            e.delete("sel.first", "sel.last")
        else:
            pos = e.index("insert")
            if pos > 0:
                e.delete(pos - 1)
        e.focus_set()

    def clear(self):
        self.inp.var.set("")
        self.inp.entry.focus_set()

    def commit(self):
        self.recompute()
        return "break"

    def on_input_change(self):
        self.inp.refresh()
        if self._recalc_job:
            self.after_cancel(self._recalc_job)
        self._recalc_job = self.after(450, self.recompute)

    def load_example(self, ex):
        _, xs, T, base = ex
        self.T = T
        self.sl_T.set(T)
        self._set_base_buttons(base)
        self.inp.var.set(xs)
        self.recompute()

    def recompute(self):
        if self._recalc_job:
            self.after_cancel(self._recalc_job)
            self._recalc_job = None
        if self.inp.ast is None:
            return
        try:
            self.model = FourierModel(self.inp.ast, self.T, self.base)
        except Exception as ex:  # z. B. numerische Probleme
            self.inp._render("Fehler:  " + str(ex), R_COL)
            return
        self.request_redraw()

    # -------------------------------------------------------------- Callbacks
    def on_N(self, v):
        self.fading = False
        self.N, self.alpha = int(round(v)), 0.0
        self.request_redraw()

    def step_N(self, dn):
        self.sl_N.set(min(max(self.N + dn, 0), N_MAX), notify=True)

    def on_T(self, v):
        self.T = v
        self.lbl_T.config(text=f"T = {fnum(v)}")
        self.recompute()

    def _set_base_buttons(self, base):
        self.base = base
        self.btn_sym.set_kind("on" if base == "sym" else "ghost")
        self.btn_pos.set_kind("on" if base == "pos" else "ghost")

    def set_base(self, base):
        self._set_base_buttons(base)
        self.recompute()

    def set_mode(self, mode):
        self.mode = mode
        self.btn_one.set_kind("on" if mode == "one" else "ghost")
        self.btn_two.set_kind("on" if mode == "two" else "ghost")
        self.request_redraw()

    def toggle_play(self):
        self.playing = not self.playing
        self.btn_play.set_text("❚❚   Pause" if self.playing else "▶   Abspielen")

    def toggle_parts(self):
        self.show_parts = not self.show_parts
        self.btn_parts.set_kind("on" if self.show_parts else "ghost")
        self.request_redraw()

    def on_speed(self, v):
        self.period_s = v
        self.lbl_speed.config(text=f"{v:g} s")

    def on_t(self, v):
        self.u = v
        self.update_t()

    def start_fade(self):
        if self.N >= N_MAX or self.model is None:
            return
        self.fading = True

    def _wheel(self, e):
        w = e.widget
        while w is not None and not isinstance(w, ScrollFrame):
            w = getattr(w, "master", None)
        if w is not None and e.delta:
            steps = max(1, abs(e.delta) // 120)
            w.scroll(-steps if e.delta > 0 else steps)

    # ------------------------------------------------------------- Zeitschritt
    def _tick(self):
        if not self.alive:
            return
        dt_ms = 30
        if self.tab == "real":                  # Animation pausiert im reellen Reiter
            self._tick_job = self.after(120, lambda: self.after_idle(self._tick))
            return
        now = time.perf_counter()
        el = min(now - getattr(self, "_last", now), 0.25)   # echte vergangene Zeit
        self._last = now
        if self.fading and self.model is not None:
            c_next = abs(self.model.c[self.N + 1])
            step = (0.25 if c_next < 1e-9 else 0.035) * el / 0.03
            self.alpha = min(1.0, self.alpha + step)
            if self.alpha >= 1.0 - 1e-9:
                self.fading = False
                self.N += 1
                self.alpha = 0.0
                self.sl_N.set(self.N)
                self.redraw()
            else:
                self._update_info()
        if self.playing:
            u = self.u + el / self.period_s
            if u >= U_WIN[1]:
                u = U_WIN[0] + (u - U_WIN[1])
            self.u = u
            self.sl_t.set(u)
        if (self.playing or self.fading) and self._redraw_job is None:
            self.update_t()
        # erst ausstehende Fenster-Updates zeichnen lassen, dann nächster Schritt
        self._tick_job = self.after(dt_ms, lambda: self.after_idle(self._tick))

    # ---------------------------------------------------------------- Zeiger
    def phasors(self):
        """Liste (komplexe Amplitude, Drehzahl k, ist_neu) in Kettenreihenfolge."""
        c, N = self.model.c, self.N
        out = [(complex(c[0].real), 0, False)]
        for k in range(1, N + 2):
            new = k == N + 1
            if self.mode == "one":
                out.append((2 * c[k], k, new))
            else:
                out += [(c[k], k, new), (np.conj(c[k]), -k, new)]
        return out

    def chain(self, u):
        ph = self.ph
        z = np.zeros(len(ph) + 1, complex)
        for i, (a, k, new) in enumerate(ph):
            z[i + 1] = z[i] + a * (self.alpha if new else 1.0) * np.exp(2j * np.pi * k * u)
        return ph, z

    @staticmethod
    def disp(z):
        """Komplexe Ebene um 90° gedreht: Re → nach oben, Im → nach links."""
        return -np.imag(z), np.real(z)

    # ---------------------------------------------------------------- Zeichnen
    def request_redraw(self):
        if self.tab == "real":
            self._dirty = True
            self._real_refresh()
            return
        if self._redraw_job is None:
            self._redraw_job = self.after(15, self.redraw)

    def _ylim(self):
        m = self.model
        u = np.linspace(*U_WIN, 4001)
        x = m.x_plot(u)
        vals = [np.nan_to_num(x[np.isfinite(x)]) if np.any(np.isfinite(x)) else np.zeros(1),
                m.partial(u, self.N), m.partial(u, min(self.N + 1, N_MAX + 1)), np.zeros(1)]
        vals += [np.array([w]) for _, w in m.impulses]
        lo = min(float(np.min(v)) for v in vals)
        hi = max(float(np.max(v)) for v in vals)
        span = hi - lo
        if span < 1e-9:
            span = max(abs(hi), 1.0)
        return lo - 0.12 * span, hi + 0.18 * span

    def redraw(self):
        self._redraw_job = None
        if not self.alive or self.model is None:
            return
        if self.tab == "real":
            self._dirty = True
            return
        self.lbl_N.config(text=f"N = {self.N}")
        self.lbl_T.config(text=f"T = {fnum(self.T)}")
        self.lbl_speed.config(text=f"{self.period_s:g} s")
        self.ylim = self._ylim()

        for ax in (self.ax_ph, self.ax_t, self.ax_w, self.ax_c, self.ax_s, self.ax_f):
            ax.clear()
        self.anim = []
        self._draw_phasor_static()
        self._draw_time()
        self._draw_calc()
        self._update_info()
        self.bg_cache = None
        self.canvas.draw()

    # ① Zeigerebene ----------------------------------------------------------
    def _draw_phasor_static(self):
        ax = self.ax_ph
        lo, hi = self.ylim
        ax.set_facecolor(CARD)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks([])
        ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
        ax.grid(True, color=GRID, lw=0.9)
        ax.set_ylim(lo, hi)
        # gleicher Maßstab in beiden Richtungen, damit Kreise Kreise bleiben
        bb = ax.get_position()
        fw, fh = self.fig.get_size_inches()
        ratio = (bb.width * fw) / max(bb.height * fh, 1e-6)
        half = (hi - lo) * ratio / 2
        ax.set_xlim(-half, half)
        ax.axvline(0, color="#94A3B8", lw=1.0, zorder=1)
        ax.axhline(0, color="#94A3B8", lw=1.0, zorder=1)
        ax.text(0.03 * half, hi - 0.01 * (hi - lo), "Re ↑", ha="left", va="top", fontsize=10,
                color=MUTED)
        ax.text(-half * 0.98, 0.01 * (hi - lo), "← Im", ha="left", va="bottom", fontsize=10,
                color=MUTED)
        mode = ("einseitig:  Zeiger $2X_k\\,e^{jk\\omega_0 t}$,   $x=\\mathrm{Re}\\{\\cdot\\}$"
                if self.mode == "one" else
                "zweiseitig:  Paare $X_k e^{jk\\omega_0 t}+X_{-k}e^{-jk\\omega_0 t}$ – Summe reell")
        ax.text(0.5, 0.012, mode, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=9, color=MUTED)
        title(ax, "1", "Rotierende Zeiger")

        # Bahn der Zeigerspitze über eine Periode (hängt von α ab → animiert)
        ph = self.ph = self.phasors()
        uu = np.linspace(0, 1, 900)
        zero = np.zeros_like(uu, complex)
        self.tr_base = sum((a * np.exp(2j * np.pi * k * uu) for a, k, new in ph if not new), zero)
        self.tr_new = sum((a * np.exp(2j * np.pi * k * uu) for a, k, new in ph if new), zero)
        self.trace, = ax.plot([], [], color=S_COL, lw=1.2, alpha=0.35, zorder=2, animated=True)
        self.anim.append(self.trace)

        # Pixel pro Dateneinheit (für Pfeilspitzen-Größe)
        self.ppu = ax.bbox.height / (hi - lo) if ax.bbox.height > 1 else 200

        self.circles, self.arrows = [], []
        for a, k, new in ph:
            col = kcol(k)
            if k != 0:
                hl = abs(k) == self.N and not new
                c = Circle((0, 0), abs(a), fill=False, ec=col, lw=1.5 if hl else 0.9,
                           alpha=0.7 if hl else 0.35,
                           ls="--" if new else "-", animated=True, zorder=3)
                ax.add_patch(c)
            else:
                c = None
            arr = FancyArrowPatch((0, 0), (0, 0), arrowstyle="-|>", color=col, lw=2.0,
                                  shrinkA=0, shrinkB=0, mutation_scale=12, animated=True,
                                  zorder=5, alpha=0.75 if new else 1.0)
            ax.add_patch(arr)
            self.circles.append(c)
            self.arrows.append(arr)
        self.re_dot, = ax.plot([], [], "o", ms=6, color=S_COL, mec="white", mew=1.2,
                               animated=True, zorder=7)
        self.tip_dot, = ax.plot([], [], "o", ms=7, color=S_COL, mec="white", mew=1.5,
                                animated=True, zorder=8)
        self.re_line, = ax.plot([], [], color=S_COL, lw=1.0, ls=(0, (4, 3)), alpha=0.8,
                                animated=True, zorder=6)
        self.anim += [c for c in self.circles if c is not None] + self.arrows
        self.anim += [self.re_line, self.re_dot, self.tip_dot]

    def _sum_title(self):
        """(Titel, Zahlen-Zeile) für Diagramm 2."""
        m, N = self.model, self.N
        if N == 0:
            return fr"Teilsumme   $S_0(t)=X_0$", fr"$S_0(t)={m.c[0].real:.4f}$"
        ck = complex(m.c[N])
        tol = 1e-6 * max(float(np.max(np.abs(m.c))), 1e-12)
        gen = (fr"Teilsumme   $S_{{{N}}}(t)=S_{{{N - 1}}}(t)+2|X_{{{N}}}|"
               fr"\cos({N}\omega_0 t+\varphi_{{{N}}})$")
        if abs(ck) <= tol:
            return gen, fr"$S_{{{N}}}(t)=S_{{{N - 1}}}(t)+0$   (c$_{{{N}}}$ = 0)"
        phi = float(np.degrees(np.angle(ck)))
        ph = fr"{phi:+.1f}^\circ" if abs(phi) > 0.05 else ""
        return gen, (fr"$S_{{{N}}}(t)=S_{{{N - 1}}}(t)+{2 * abs(ck):.4f}"
                     fr"\,\cos({N}\omega_0 t{ph})$")

    # ② Zeitbereich ----------------------------------------------------------
    def _draw_time(self):
        ax = self.ax_t
        m, T = self.model, self.T
        style_ax(ax, r"$t$")
        ax.set_xlim(U_WIN[0] * T, U_WIN[1] * T)
        ax.set_ylim(*self.ylim)
        ax.set_yticklabels([])
        # Grundperiode hinterlegen
        ax.axvspan(m.a * T, (m.a + 1) * T, color=S_COL, alpha=0.04, lw=0, zorder=0)
        for b in (m.a * T, (m.a + 1) * T):
            ax.axvline(b, color=MUTED, lw=0.8, ls=":", zorder=1)
        ax.text((m.a + 0.5) * T, self.ylim[0], "Grundperiode", ha="center", va="bottom",
                fontsize=8.5, color=MUTED)
        u = np.linspace(*U_WIN, 4001)
        t = u * T
        x = m.x_plot(u)
        ax.fill_between(t, np.nan_to_num(x), 0, color=X_COL, alpha=0.14, lw=0, zorder=2)
        ax.plot(t, x, color=X_COL, lw=1.6, zorder=3, label=r"$x(t)$")
        for p, w in m.impulses_in(*U_WIN):
            ax.annotate("", xy=(p, w), xytext=(p, 0), zorder=3,
                        arrowprops=dict(arrowstyle="-|>", color=X_COL, lw=2.0,
                                        shrinkA=0, shrinkB=0, mutation_scale=14))
        if self.show_parts:
            ax.axhline(m.c[0].real, color=kcol(0), lw=1.1, ls="--", alpha=0.8, zorder=3)
            for k in range(1, self.N + 1):
                if abs(m.c[k]) > 1e-9:
                    ax.plot(t, m.term(u, k), color=kcol(k), lw=1.0, alpha=0.75, zorder=3)
        s = self.s_base = m.partial(u, self.N)
        self.s_term = m.term(u, self.N + 1)
        self.s_before, = ax.plot(t, s, color=S_COL, lw=1.2, ls="--", alpha=0.45, zorder=4,
                                 animated=True)
        self.s_line, = ax.plot(t, s, color=S_COL, lw=2.4, zorder=5, animated=True,
                               solid_capstyle="round")
        self.anim += [self.s_before, self.s_line]
        ax.plot([], [], color=S_COL, lw=2.4, label=fr"Teilsumme $S_{{{self.N}}}(t)$")
        ax.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.92,
                  edgecolor=BORDER, ncol=2)
        ttl, num = self._sum_title()
        title(ax, "2", ttl)
        ax.text(0.01, 0.97, num, transform=ax.transAxes, ha="left", va="top", fontsize=11,
                color=TEXT, zorder=10,
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=kcol(self.N), lw=1.2,
                          alpha=0.95))
        self.cursor = ax.axvline(self.u * T, color=S_COL, lw=1.0, alpha=0.5, animated=True,
                                 zorder=6)
        self.pen, = ax.plot([], [], "o", ms=7, color=S_COL, mec="white", mew=1.5,
                            animated=True, zorder=8)
        self.anim += [self.cursor, self.pen]

    # ③ Rechenweg für den zuletzt addierten Summanden k = N ------------------
    def _draw_calc(self):
        m, T, k = self.model, self.T, self.N
        col = kcol(k)
        ck = complex(m.c[k])
        tol = 1e-6 * max(float(np.max(np.abs(m.c))), 1e-12)
        re = ck.real if abs(ck.real) > tol else 0.0
        im = ck.imag if abs(ck.imag) > tol else 0.0
        sv = -im                                     # (1/T)∫ x·sin dt = −Im X_k
        u = np.linspace(m.a, m.a + 1, 2001)
        t = u * T
        x = m.x_plot(u)
        x0 = np.nan_to_num(x)
        dt = t[1] - t[0]

        # ---- cos- und sin-Produkt mit Flächen
        rows = ((self.ax_c, np.cos(2 * np.pi * k * u), "cos", re,
                 r"\mathrm{Re}\{X_{%d}\}" % k),
                (self.ax_s, np.sin(2 * np.pi * k * u), "sin", sv,
                 r"-\mathrm{Im}\{X_{%d}\}" % k))
        for i, (ax, base, fn, val, sym) in enumerate(rows):
            style_ax(ax, r"$t$" if i == 1 else None)
            p = x0 * base
            ax.plot(t, x, color=X_COL, lw=1.1, zorder=2)
            if k > 0:
                ax.plot(t, base, color=col, lw=1.0, ls="--", alpha=0.7, zorder=2)
            ax.fill_between(t, p, 0, where=p > 0, interpolate=True, color="#059669",
                            alpha=0.35, lw=0, zorder=3)
            ax.fill_between(t, p, 0, where=p < 0, interpolate=True, color=R_COL,
                            alpha=0.35, lw=0, zorder=3)
            ax.plot(t, p, color=TEXT, lw=1.3, zorder=4)
            for pos, w in m.impulses:
                h = w * (np.cos if fn == "cos" else np.sin)(2 * np.pi * k * pos / T)
                if abs(h) > 1e-9:
                    ax.annotate("", xy=(pos, h), xytext=(pos, 0), zorder=4,
                                arrowprops=dict(arrowstyle="-|>", color=TEXT, lw=1.6,
                                                shrinkA=0, shrinkB=0, mutation_scale=12))
            vals = [x0, p, np.zeros(1)] + ([base] if k > 0 else [])
            vals += [np.array([w]) for _, w in m.impulses]
            lo = min(float(np.min(v)) for v in vals)
            hi = max(float(np.max(v)) for v in vals)
            span = max(hi - lo, 1e-6)
            ax.set_ylim(lo - 0.1 * span, hi + 0.15 * span)
            ax.set_xlim(t[0], t[-1])
            if m.impulses:
                val = 0.0 if abs(val) < 5e-5 else val
                txt = fr"$\frac{{1}}{{T}}\int_T = {val:.4f}$"
            else:
                val = 0.0 if abs(val) < 5e-5 else val
                # Flächen fein mit der Mittelpunktregel (wie die Koeffizienten)
                um = m.a + (np.arange(M_SAMPLES) + 0.5) / M_SAMPLES
                fm = np.cos if fn == "cos" else np.sin
                pm = m.f0 * fm(2 * np.pi * k * um)
                Ap = float(np.sum(np.clip(pm, 0, None))) * T / M_SAMPLES
                Am = float(-np.sum(np.clip(pm, None, 0))) * T / M_SAMPLES
                txt = (fr"$\frac{{1}}{{T}}\,({Ap:.3f}-{Am:.3f})"
                       fr"={val:.4f}={sym}$")
            ax.text(0.99, 0.95, txt.replace("--", "+"), transform=ax.transAxes, ha="right",
                    va="top", fontsize=10.5, color=TEXT, zorder=10,
                    bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=col, lw=1,
                              alpha=0.95))
            if k == 0:
                lab = r"$x(t)\cdot 1$" if fn == "cos" else r"$x(t)\cdot 0$"
            else:
                lab = fr"$x(t)\,\{fn}({k}\,\omega_0 t)$"
            ax.set_title(lab + ("   grün: Fläche > 0,  rot: Fläche < 0" if i == 0 else ""),
                         loc="left", fontsize=10.5, color=TEXT, pad=4)
        self.ax_c.set_xticklabels([])

        # ---- Aufwickeln: x(t)·e^{−jkω₀t}, Schwerpunkt = X_k
        ax = self.ax_w
        ax.set_facecolor(CARD)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
        z = x0 * np.exp(-2j * np.pi * k * u)
        X, Y = self.disp(z)
        two = self.mode == "two"
        pk = ck if two else 2 * ck
        r = max(float(np.max(np.abs(z))), abs(pk), 1e-3) * 1.18
        ax.set_xlim(-r, r)
        ax.set_ylim(-r, r)
        ax.set_aspect("equal", adjustable="box")
        ax.axhline(0, color="#94A3B8", lw=1.0, zorder=1)
        ax.axvline(0, color="#94A3B8", lw=1.0, zorder=1)
        ax.text(0.03 * r, 0.97 * r, "Re ↑", ha="left", va="top", fontsize=9.5, color=MUTED)
        ax.text(-0.97 * r, 0.03 * r, "← Im", ha="left", va="bottom", fontsize=9.5,
                color=MUTED)
        ax.plot(X, Y, color=X_COL, lw=1.4, zorder=2)
        for pos, w in m.impulses:
            zi = w * np.exp(-2j * np.pi * k * pos / T)
            xi, yi = self.disp(zi)
            ax.plot([0, xi], [0, yi], color=X_COL, lw=1.4, zorder=2)
        cx, cy = self.disp(ck)
        if abs(pk) > tol and not two:
            px_, py_ = self.disp(pk)
            ax.add_patch(FancyArrowPatch((0, 0), (px_, py_), arrowstyle="-|>", color=col,
                                         lw=1.6, ls="--", alpha=0.6, shrinkA=0, shrinkB=0,
                                         mutation_scale=12, zorder=4))
        if abs(ck) > tol:
            ax.add_patch(FancyArrowPatch((0, 0), (cx, cy), arrowstyle="-|>", color=col,
                                         lw=2.4, shrinkA=0, shrinkB=0, mutation_scale=14,
                                         zorder=5))
        ax.plot([cx], [cy], "o", ms=8, color=col, mec="white", mew=1.5, zorder=6)
        note = (fr"● Schwerpunkt $= X_{{{k}}}$" + ("" if two else
                "\n" + fr"- - $2X_{{{k}}}$ = Pfeil bei $t=0$"))
        ax.text(0.0, -0.03, note, transform=ax.transAxes, ha="left", va="top",
                fontsize=8.5, color=MUTED, linespacing=1.3)
        ax.set_title(fr"Aufwickeln:  $x(t)\,e^{{-j{k}\,\omega_0 t}}$", loc="left",
                     fontsize=10.5, color=TEXT, pad=4)

        # ---- Rechenweg mit eingesetzten Zahlen
        ax = self.ax_f
        ax.set_axis_off()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        A = 2 * abs(ck)
        phi = float(np.degrees(np.angle(complex(re, im)))) if abs(ck) > tol else 0.0
        z4 = lambda v: f"{(0.0 if abs(v) < 5e-5 else v):.4f}"   # noqa: E731
        lines = []
        if k == 0:
            lines += [("h", "3.  Gleichanteil  k = 0  (grauer Pfeil in 1)"),
                      ("m", r"$X_0=\frac{1}{T}\int_T x(t)\,\mathrm{d}t$"),
                      ("m", fr"$X_0={z4(re)}$"),
                      ("t", "= Mittelwert von x(t) über eine Periode.\n"
                            "Dieser Pfeil dreht sich nicht.")]
        else:
            ph = fr"{phi:+.1f}^\circ" if abs(phi) > 0.05 else ""
            imsign = "-" if im < 0 else "+"
            lines += [("h", f"3.  Warum sieht der neue Pfeil (k = {k}) so aus?"),
                      ("m", fr"$X_{{{k}}}=\frac{{1}}{{T}}\int_T x(t)\,e^{{-j{k}\omega_0 t}}\,\mathrm{{d}}t$"),
                      ("m", fr"$X_{{{k}}}=\mathrm{{Re}}\{{X_{{{k}}}\}}+j\,\mathrm{{Im}}\{{X_{{{k}}}\}}"
                            fr"={z4(re)}{imsign}j\,{z4(abs(im))}$")]
            if abs(ck) > tol:
                lines += [("m", fr"$|X_{{{k}}}|={abs(ck):.4f},\quad"
                                fr"\varphi_{{{k}}}={phi:.1f}^\circ$"),
                          ("m", fr"$2|X_{{{k}}}|\cos({k}\omega_0 t+\varphi_{{{k}}})"
                                fr"={A:.4f}\,\cos({k}\omega_0 t{ph})$")]
            else:
                lines += [("m", fr"$X_{{{k}}}=0\quad\Rightarrow\quad$Summand $=0$")]
            if abs(ck) <= tol:
                why = ("Grüne und rote Flächen heben sich bei cos UND sin auf\n"
                       f"→ X{sub(k)} = 0 → kein Pfeil, der Summand fällt weg.")
            elif re == 0.0:
                why = (f"Die cos-Flächen heben sich auf → X{sub(k)} rein imaginär\n"
                       f"→ Pfeil zeigt bei t = 0 waagrecht "
                       f"({'nach links' if im > 0 else 'nach rechts'}).")
            elif im == 0.0:
                why = (f"Die sin-Flächen heben sich auf → X{sub(k)} reell\n"
                       f"→ Pfeil zeigt bei t = 0 senkrecht "
                       f"({'nach oben' if re > 0 else 'nach unten'}).")
            else:
                why = ("cos- und sin-Fläche ≠ 0 → der Pfeil steht bei t = 0\n"
                       f"schräg, unter dem Winkel φ{sub(k)} = {phi:+.1f}°.".replace("-", "−"))
            pf = (f"Pfeil in 1:  2·X{sub(k)}·e^(j{k}ω₀t),  Länge 2|X{sub(k)}| = {A:.4f}"
                  if not two else
                  f"Pfeilpaar in 1:  X{sub(k)} und X₋{sub(k)} = X{sub(k)}*,  Länge je {abs(ck):.4f}")
            lines += [("t", why), ("t", pf)]

        # Zeilenhöhen in Pixeln → passend in die Achse einpassen
        H = max(ax.bbox.height, 50.0)
        W = max(ax.bbox.width, 50.0)
        pt = DPI / 72.0
        spec = {"h": (11.5, 2.0), "m": (13.0, 2.0), "t": (10.5, 1.55)}

        def need(kind, s):
            fs, f = spec[kind]
            if kind == "m" and ("\\int" in s or "\\frac" in s):
                f = 3.1
            return fs * pt * (f * (s.count("\n") + 1) + (0.6 if kind == "t" else 0))
        total = sum(need(kd, s) for kd, s in lines)
        sc = min(1.0, 0.98 * H / total)
        try:
            rend = self.canvas.get_renderer()
        except Exception:
            rend = None
        y = 1.0
        for kind, s in lines:
            fs = spec[kind][0] * sc
            kw = dict(fontsize=fs, va="top", ha="left", color=col if kind == "h" else TEXT)
            if kind == "h":
                kw["fontweight"] = "semibold"
            if kind == "t":
                kw["linespacing"] = 1.4
            txt = ax.text(0.0, y, s, **kw)
            if rend is not None:
                try:
                    w = txt.get_window_extent(rend).width
                    if w > W:
                        txt.set_fontsize(fs * W / w)
                except Exception:
                    pass
            y -= need(kind, s) * sc / H

    # ------------------------------------------------------------------ Info
    def _update_info(self):
        m, N, al = self.model, self.N, self.alpha
        if m is None:
            return
        kn = N + 1
        ck = m.c[kn]
        A, phi = 2 * abs(ck), float(np.degrees(np.angle(ck))) if abs(ck) > 1e-12 else 0.0
        lines = [
            f"Gleichanteil  X₀ = {fnum(m.c[0].real)}   (Mittelwert über eine Periode)",
            f"Grundfrequenz  ω₀ = 2π/T = {fnum(2 * np.pi / self.T)}",
            "",
            f"Nächster Summand:  k = {kn}  (Zeiger dreht sich {kn}× pro Periode)",
            f"X{sub(kn)} = {fmt(ck.real, 4)} {'+' if ck.imag >= 0 else '−'} "
            f"j·{abs(ck.imag):.4f}",
            f"Amplitude 2|X{sub(kn)}| = {A:.4f},   Phase φ{sub(kn)} = {phi:+.1f}°".replace("-", "−"),
        ]
        if self.fading:
            lines.append(f"wird eingeblendet:  α = {al:.2f}")
        E0 = m.residual_energy(N, 0.0)
        if E0 is not None and m.Ex > 1e-12:
            E1 = float(m.residual_energy(N, 1.0))
            lines += ["",
                      "Restfehler  (1/T)∫(x − S_N)² dt  in % der Signalleistung:",
                      f"   mit N = {N}          {float(E0) / m.Ex * 100:7.3f} %",
                      f"   mit N = {kn}          {E1 / m.Ex * 100:7.3f} %"]
        elif m.impulses:
            lines += ["", "x(t) enthält Dirac-Impulse: Die Leistung ist unendlich, die "
                          "Teilsummen konvergieren nicht gleichmäßig – alle |X_k| bleiben gleich groß."]
        lines.append("")
        if abs(ck) < 1e-9:
            lines.append(f"X{sub(kn)} = 0: x(t) enthält keine Schwingung mit {kn}·ω₀ – "
                         "dieser Summand trägt nichts bei.")
        sym = []
        if m.even and not m.odd:
            sym.append("x(t) ist gerade → alle X_k reell, nur Kosinus-Anteile (φ_k = 0° oder 180°).")
        if m.odd and not m.even:
            sym.append("x(t) ist ungerade → alle X_k imaginär, X₀ = 0, nur Sinus-Anteile "
                       "(φ_k = ±90°).")
        if m.halfwave and not (m.even and m.odd):
            sym.append("Halbwellensymmetrie → alle geraden Harmonischen verschwinden.")
        lines += sym
        if m.has_jump and N >= 7:
            lines += ["", "Gibbs: An den Sprungstellen bleibt ein Überschwinger von ≈ 9 % "
                          "der Sprunghöhe – er wird schmaler, aber nicht kleiner."]
        self.info.config(text="\n".join(lines).rstrip())

    # ------------------------------------------------------------ Animation
    def _on_draw(self, _event):
        if self.model is None or not self.anim:
            return
        self.bg_cache = self.canvas.copy_from_bbox(self.fig.bbox)
        self._set_anim(self.u)
        for a in self.anim + [self.connector]:
            self.fig.draw_artist(a)

    def _set_alpha_parts(self):
        al = self.alpha
        on = abs(al) > 1e-9
        Xs, Ys = self.disp(self.tr_base + al * self.tr_new)
        self.trace.set_data(Xs, Ys)
        self.s_line.set_ydata(self.s_base + al * self.s_term)
        self.s_before.set_visible(on)

    def _set_anim(self, u):
        self._set_alpha_parts()
        ph, z = self.chain(u)
        X, Y = self.disp(z)
        for i, (a, k, new) in enumerate(ph):
            if new:
                a = a * self.alpha
            arr = self.arrows[i]
            arr.set_positions((X[i], Y[i]), (X[i + 1], Y[i + 1]))
            L = abs(a) * self.ppu
            arr.set_mutation_scale(max(3.0, min(13.0 * SCALE, 0.45 * L)))
            arr.set_visible(L > 0.8)
            hl = 1.6 if (abs(k) == self.N and k != 0 and not new) else 1.0
            arr.set_linewidth((2.0 if L > 18 else 1.4) * hl)
            c = self.circles[i]
            if c is not None:
                c.set_center((X[i], Y[i]))
                c.set_radius(abs(a))
                c.set_visible(L > 1.5)
        xt, yt = X[-1], Y[-1]
        t = u * self.T
        self.tip_dot.set_data([xt], [yt])
        self.re_dot.set_data([0], [yt])
        self.re_line.set_data([xt, self.ax_ph.get_xlim()[1]], [yt, yt])
        self.cursor.set_xdata([t, t])
        self.pen.set_data([t], [yt])
        inv = self.fig.transFigure.inverted()
        p1 = inv.transform(self.ax_ph.transData.transform((self.ax_ph.get_xlim()[1], yt)))
        p2 = inv.transform(self.ax_t.transData.transform((t, yt)))
        self.connector.set_data([p1[0], p2[0]], [p1[1], p2[1]])

    def update_t(self):
        if not self.alive:
            return
        self.lbl_t.config(text=f"{self.u:+.3f}".replace("-", "−"))
        if self.model is None or not self.anim:
            return
        if self.bg_cache is None:
            self.canvas.draw_idle()
            return
        self.canvas.restore_region(self.bg_cache)
        self._set_anim(self.u)
        for a in self.anim + [self.connector]:
            self.fig.draw_artist(a)
        self.canvas.blit(self.fig.bbox)

    def _quit(self):
        self.alive = False
        self.playing = False
        try:                                    # alle noch geplanten Timer abbrechen
            for job in self.tk.splitlist(self.tk.call("after", "info")):
                self.after_cancel(job)
        except tk.TclError:
            pass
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
