"""
Linearität und Zeitinvarianz – LZI-Systeme prüfen

Eingegeben wird die Systemgleichung  y(t) = 𝒯{x(t)};  x ist nur der Platzhalter für ein beliebiges
Eingangssignal. Das Programm rechnet das übliche Prüfschema symbolisch (SymPy) durch:

    ZIZO        x(t) = 0  ⇒  y(t) = 0 ?          (verletzt ⇒ sicher nichtlinear)
    LKE = LKA   𝒯{a x₁ + b x₂}  =  a 𝒯{x₁} + b 𝒯{x₂} ?           ⇒ linear
    ZVE = ZVA   𝒯{x(t − t₀)}  =  y(t − t₀) ?                      ⇒ zeitinvariant

Lässt sich die Gleichheit nicht allgemein zeigen, wird mit konkreten Werten
eingesetzt und ein Gegenbeispiel gesucht. Zu jedem Schritt steht daneben die Theorie mit
Blockschaltbild, am Ende eine Begründung, woran es beim eingegebenen System liegt.

Eingabe:  x(t), x'(t), conj(x(t)),  ∫(unten; oben; Integrand) mit τ,  Σ(unten; oben; Summand) mit k,
          zeitdiskret mit n und x[n],  j, ∞,  sin cos exp ln √ |…| σ δ rect tri sinc sgn,
          u(t) bzw. u[n] als fest vorgegebenes Signal (hängt nicht vom Eingang x ab)

Start:  python lzi_linearitaet_zeitinvarianz.py          Selbsttest:  python lzi_linearitaet_zeitinvarianz.py --test
"""
from __future__ import annotations

import ctypes
import math
import queue
import re
import sys
import textwrap
import threading
import time
import tkinter as tk
from tkinter import ttk

import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Polygon  # noqa: E402

# --------------------------------------------------------------------------- #
#  Design (gleiche Optik wie fal_faltungsintegral.py und for_fourierreihen.py)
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

S_COL = "#7C3AED"    # Akzent – violett
R_COL = "#DC2626"    # Fehler – rot
OK_COL = "#059669"   # erfüllt – grün
WARN_COL = "#B45309"  # nur numerisch – bernstein
ACCENT = S_COL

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


# --------------------------------------------------------------------------- #
#  Formel-Parser für Systemgleichungen  (Text → Syntaxbaum)
#
#  Erweiterungen gegenüber dem Fourier-Parser:
#    x(…) / x[…]   Platzhalter für das Eingangssignal,  x'(…) Ableitung
#    ∫(unten; oben; Integrand)   mit Integrationsvariable τ
#    Σ(unten; oben; Summand)     mit Summationsvariable k
#    conj(…) = (…)*,  Re, Im,  j (imaginäre Einheit),  ∞
#    kontinuierlich: t, τ        zeitdiskret: n, k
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
    "conj": "conj", "re": "re", "im": "im",
}
CONSTS = {"pi": "pi", "π": "pi", "e": "e", "j": "j", "∞": "inf", "inf": "inf", "oo": "inf"}
VARS = {"t": "t", "τ": "tau", "tau": "tau", "n": "n", "k": "k"}
SPECIAL = {"x": "x", "u": "u", "∫": "int", "int": "int", "sum": "sum"}
NAMES = sorted(list(FUNC_ALIASES) + list(CONSTS) + list(VARS) + list(SPECIAL),
               key=len, reverse=True)
REPLACE = [
    ("sin⁻¹", "asin"), ("cos⁻¹", "acos"), ("tan⁻¹", "atan"), ("log₁₀", "log"),
    ("²", "^2"), ("³", "^3"), ("·", "*"), ("×", "*"), ("⋅", "*"), ("∗", "*"),
    ("÷", "/"), ("−", "-"), ("–", "-"), ("ℯ", "e"), ("′", "'"), ("’", "'"),
    ("dτ", ""), ("dtau", ""), (" ", " "),
]


def tokenize(text: str):
    s = text.replace("Σ", "sum").replace("∑", "sum")
    s = s.lower()
    for a, b in REPLACE:
        s = s.replace(a, b)
    s = re.sub(r"(?<=\d),(?=\d)", ".", s)         # 0,5 → 0.5
    s = s.replace(",", ";")                         # sonst Trennzeichen in ∫(…; …; …)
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
        if c in "+-*/^()|;[]'":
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
    """Rekursiver Abstieg mit impliziter Multiplikation (2x(t), 3sin(t), (t+1)x(t))."""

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
            raise ParseError("Bitte eine Systemgleichung eingeben, z. B. x(2t)")
        node = self.expr()
        tok = self.peek()
        if tok is not None:
            if self.is_op(tok, ")]"):
                raise ParseError(f"Zu viele „{tok[1]}“")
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

    def bound(self, sym):
        """∫(unten; oben; Integrand)  bzw.  Σ(unten; oben; Summand)."""
        what = "∫(unten; oben; Integrand)" if sym == "int" else "Σ(unten; oben; Summand)"
        if not self.is_op(self.take(), "("):
            raise ParseError(f"Schreibweise: {what}")
        parts = [self.expr()]
        for _ in range(2):
            if not self.is_op(self.peek(), ";"):
                raise ParseError(f"Drei Teile mit „;“ trennen: {what}")
            self.take()
            if self.peek() is None:
                raise ParseError(f"Unvollständig: {what}")
            parts.append(self.expr())
        self.close(")")
        return (sym, parts[0], parts[1], parts[2])

    def atom(self):
        tok = self.take()
        if tok is None:
            raise ParseError("Ausdruck unvollständig")
        kind, val = tok
        if kind == "num":
            return ("num", float(val), val)
        if kind == "name":
            if val in VARS:
                return ("var", VARS[val])
            if val in CONSTS:
                return ("const", CONSTS[val])
            if val in SPECIAL:
                sym = SPECIAL[val]
                if sym == "x":
                    order = 0
                    while self.is_op(self.peek(), "'"):
                        self.take()
                        order += 1
                    tok = self.take()
                    if self.is_op(tok, "(["):
                        if self.is_op(self.peek(), ")]"):
                            raise ParseError("Argument fehlt in x( )")
                        arg = self.expr()
                        self.close(")" if tok[1] == "(" else "]")
                        return ("x", arg, order, tok[1])
                    raise ParseError("Nach x eine Klammer: x(t) bzw. x[n]")
                if sym == "u":                      # fest vorgegebenes Signal u(t) bzw. u[n]
                    tok = self.take()
                    if self.is_op(tok, "(["):
                        if self.is_op(self.peek(), ")]"):
                            raise ParseError("Argument fehlt in u( )")
                        arg = self.expr()
                        self.close(")" if tok[1] == "(" else "]")
                        return ("u", arg, tok[1])
                    raise ParseError("Nach u eine Klammer: u(t) bzw. u[n]")
                return self.bound(sym)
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
        if val in ")]":
            raise ParseError(f"„{val}“ ohne passende Klammer")
        if val == ";":
            raise ParseError("„;“ nur in ∫(…; …; …) und Σ(…; …; …)")
        if val == "'":
            raise ParseError("Ableitung so schreiben: x'(t)")
        if val == "[":
            raise ParseError("Eckige Klammern nur bei x[n] und u[n]")
        raise ParseError(f"Unerwartet: „{val}“")


def _children(node):
    return [c for c in node[1:] if isinstance(c, tuple)]


def analyse(ast):
    """Prüft die Struktur und bestimmt den Modus: 'c' (kontinuierlich) oder 'd' (diskret)."""
    seen = set()

    def walk(n, inside):
        k = n[0]
        if k == "var":
            seen.add(n[1])
            if n[1] in ("tau", "k") and not inside:
                raise ParseError("τ nur in ∫(…; …; …) verwenden" if n[1] == "tau"
                                 else "k nur in Σ(…; …; …) verwenden")
        elif k == "x":
            seen.add("x")
            if n[3] == "[":
                seen.add("x[")
        elif k == "u" and n[2] == "[":
            seen.add("x[")
        elif k in ("int", "sum"):
            seen.add(k)
            if inside:
                raise ParseError("Verschachtelte ∫ / Σ werden nicht unterstützt")
            for c in n[1:3]:
                walk(c, False)
            walk(n[3], True)
            return
        for c in _children(n):
            walk(c, inside)

    walk(ast, False)
    if "x" not in seen:
        raise ParseError("Kein x(t) gefunden – x ist der Platzhalter für das Eingangssignal")
    disc = seen & {"n", "k", "sum", "x["}
    cont = seen & {"t", "tau", "int"}
    if disc and cont:
        raise ParseError("Bitte nicht mischen: t, τ, ∫ (kontinuierlich) oder n, k, Σ (diskret)")
    if "tau" in seen and "sum" in seen or "k" in seen and "int" in seen:
        raise ParseError("∫ gehört zu τ, Σ gehört zu k")
    return "d" if disc else "c"


def parse(text: str):
    ast = Parser(tokenize(text)).parse()
    return ast, analyse(ast)


PREC = {"add": 1, "sub": 1, "int": 1, "sum": 1, "mul": 2, "neg": 2, "div": 3, "pow": 4,
        "num": 5, "var": 5, "const": 5, "func": 5, "x": 5, "u": 5}
FUNC_TEX = {
    "sin": r"\sin", "cos": r"\cos", "tan": r"\tan",
    "asin": r"\sin^{-1}", "acos": r"\cos^{-1}", "atan": r"\tan^{-1}",
    "sinh": r"\sinh", "cosh": r"\cosh", "tanh": r"\tanh",
    "exp": r"\exp", "ln": r"\ln", "log": r"\log_{10}",
    "rect": r"\mathrm{rect}", "tri": r"\mathrm{tri}", "sinc": r"\mathrm{sinc}",
    "sgn": r"\mathrm{sgn}", "delta": r"\delta", "sigma": r"\sigma",
}
POW_PREFIX = {"sin", "cos", "tan", "sinh", "cosh", "tanh", "ln", "log"}
VAR_TEX = {"t": "t", "tau": r"\tau", "n": "n", "k": "k"}
CONST_TEX = {"pi": r"\pi", "e": "e", "j": "j", "inf": r"\infty"}


def _par(s):
    return r"\left(" + s + r"\right)"


def to_tex(n, mode="c") -> str:
    k = n[0]
    L, R = ("[", "]") if mode == "d" else ("(", ")")
    if k == "num":
        s = n[2]
        if s.startswith("."):
            s = "0" + s
        return s.rstrip(".") if s.endswith(".") else s
    if k == "var":
        return VAR_TEX[n[1]]
    if k == "const":
        return CONST_TEX[n[1]]
    if k == "x":
        return "x" + "'" * n[2] + L + to_tex(n[1], mode) + R
    if k == "u":
        return "u" + L + to_tex(n[1], mode) + R
    if k == "int":
        return (r"\int_{" + to_tex(n[1], mode) + "}^{" + to_tex(n[2], mode) + "}"
                + to_tex(n[3], mode) + r"\,d\tau")
    if k == "sum":
        return (r"\sum_{k=" + to_tex(n[1], mode) + "}^{" + to_tex(n[2], mode) + "}"
                + to_tex(n[3], mode))
    if k == "neg":
        s = to_tex(n[1], mode)
        return "-" + (_par(s) if PREC[n[1][0]] < 2 else s)
    if k in ("add", "sub"):
        b = n[2]
        bs = to_tex(b, mode)
        if b[0] == "neg" or (k == "sub" and b[0] in ("add", "sub")):
            bs = _par(bs)
        return to_tex(n[1], mode) + ("+" if k == "add" else "-") + bs
    if k == "mul":
        a, b = n[1], n[2]
        as_, bs = to_tex(a, mode), to_tex(b, mode)
        if PREC[a[0]] < 2:
            as_ = _par(as_)
        if (PREC[b[0]] < 2 and b[0] not in ("int", "sum")) or b[0] == "neg":
            bs = _par(bs)
        if not n[3] or bs[:1].isdigit():
            sep = r"\cdot "
        elif a[0] == "num":
            sep = ""
        else:
            sep = r"\,"
        return as_ + sep + bs
    if k == "div":
        return r"\frac{" + to_tex(n[1], mode) + "}{" + to_tex(n[2], mode) + "}"
    if k == "pow":
        base, ex = n[1], to_tex(n[2], mode)
        if base[0] == "func" and base[1] in POW_PREFIX:
            return FUNC_TEX[base[1]] + "^{" + ex + "}" + _par(to_tex(base[2], mode))
        bs = to_tex(base, mode)
        if PREC[base[0]] < 5 or (base[0] == "func" and base[1] not in ("abs", "sqrt")):
            bs = _par(bs)
        return bs + "^{" + ex + "}"
    # func
    name, argn = n[1], n[2]
    arg = to_tex(argn, mode)
    if name == "abs":
        return r"\left|" + arg + r"\right|"
    if name == "sqrt":
        return r"\sqrt{" + arg + "}"
    if name == "conj":
        if argn[0] == "x":
            return "x" + "'" * argn[2] + "^{*}" + L + to_tex(argn[1], mode) + R
        return _par(arg) + "^{*}"
    if name in ("re", "im"):
        return (r"\mathrm{Re}" if name == "re" else r"\mathrm{Im}") + r"\{" + arg + r"\}"
    if name in ("sigma", "delta") and mode == "d":
        return FUNC_TEX[name] + "[" + arg + "]"
    return FUNC_TEX[name] + _par(arg)


# --------------------------------------------------------------------------- #
#  Symbolische Prüfung mit SymPy:  ZIZO,  LKE = LKA,  ZVE = ZVA
# --------------------------------------------------------------------------- #
try:
    import sympy as sp
    from sympy.printing.latex import LatexPrinter
    HAVE_SYMPY = True
except Exception:                       # pragma: no cover
    sp = None
    LatexPrinter = object
    HAVE_SYMPY = False


if HAVE_SYMPY:
    class rect(sp.Function):
        @classmethod
        def eval(cls, u):
            if u.is_Number:
                au = abs(u)
                half = sp.Rational(1, 2)
                return sp.S.One if au < half else (half if au == half else sp.S.Zero)

    class tri(sp.Function):
        @classmethod
        def eval(cls, u):
            if u.is_Number:
                return sp.Max(1 - abs(u), 0)

    class sincn(sp.Function):
        @classmethod
        def eval(cls, u):
            if u.is_Number:
                return sp.S.One if u == 0 else sp.sin(sp.pi * u) / (sp.pi * u)

    _SFUNC = {
        "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
        "asin": sp.asin, "acos": sp.acos, "atan": sp.atan,
        "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
        "exp": sp.exp, "ln": sp.log, "log": lambda u: sp.log(u, 10), "sqrt": sp.sqrt,
        "abs": sp.Abs, "rect": rect, "tri": tri, "sinc": sincn, "sgn": sp.sign,
        "sigma": lambda u: sp.Heaviside(u, 1), "delta": sp.DiracDelta,
        "conj": sp.conjugate, "re": sp.re, "im": sp.im,
    }


class Ctx:
    """Symbole für den kontinuierlichen bzw. diskreten Fall."""

    def __init__(self, mode, complex_ab=False):
        self.mode, self.disc = mode, mode == "d"
        if self.disc:
            self.t = sp.Symbol("n", integer=True)
            self.tau = sp.Symbol("k", integer=True)
            self.t0 = sp.Symbol("n_0", integer=True)
        else:
            self.t = sp.Symbol("t", real=True)
            self.tau = sp.Symbol("tau", real=True)
            self.t0 = sp.Symbol("u_0", real=True)      # sortiert hinter τ, Anzeige t_0
        kw = {} if complex_ab else dict(real=True)
        self.a, self.b = sp.Symbol("a", **kw), sp.Symbol("b", **kw)
        self.tv = "n" if self.disc else "t"        # Name der Zeitvariablen
        self.t0v = "n_0" if self.disc else "t_0"
        self.t0u = "n₀" if self.disc else "t₀"


_XF = {}          # (Name, Ableitungsordnung) → sympy-Funktion
_XTEX = {}        # sympy-Funktion → LaTeX-Name


def xfun(base, order=0):
    key = (base, order)
    if key not in _XF:
        f = sp.Function(f"{base}{'_d' * order}")
        _XF[key] = f
        _XTEX[f] = {"x": "x", "x1": "x_1", "x2": "x_2", "y": "y"}[base] + "'" * order
    return _XF[key]


UF = sp.Function("u") if HAVE_SYMPY else None     # fest vorgegebenes Signal u(t) bzw. u[n]


def u_concrete(e):
    """Für Zahlenbeispiele ein konkretes u einsetzen:  u(t) = 1 + t."""
    return e.replace(UF, lambda z: 1 + z) if e.has(UF) else e


def is_x(e):
    return getattr(e, "func", None) in _XTEX


def build(node, cx, xop, tsub=None):
    """Syntaxbaum → SymPy.  xop(u, Ordnung) liefert den Ausdruck für x(u) bzw. x'(u).
    tsub ersetzt die Zeitvariable (für die Anzeige von y(t − t₀) ohne Ausmultiplizieren)."""
    k = node[0]
    if k == "num":
        return sp.Rational(node[2] if not node[2].endswith(".") else node[2][:-1])
    if k == "var":
        if node[1] in ("t", "n"):
            return cx.t if tsub is None else tsub
        return cx.tau
    if k == "const":
        return {"pi": sp.pi, "e": sp.E, "j": sp.I, "inf": sp.oo}[node[1]]
    if k == "x":
        return xop(build(node[1], cx, xop, tsub), node[2])
    if k == "u":
        return UF(build(node[1], cx, xop, tsub))
    if k in ("int", "sum"):
        lo, hi = build(node[1], cx, xop, tsub), build(node[2], cx, xop, tsub)
        f = build(node[3], cx, xop, tsub)
        cls = sp.Integral if k == "int" else sp.Sum
        return cls(f, (cx.tau, lo, hi))
    if k == "neg":
        return -build(node[1], cx, xop, tsub)
    if k == "func":
        return _SFUNC[node[1]](build(node[2], cx, xop, tsub))
    a, b = build(node[1], cx, xop, tsub), build(node[2], cx, xop, tsub)
    if k == "add":
        return a + b
    if k == "sub":
        return a - b
    if k == "mul":
        return a * b
    if k == "div":
        return a / b
    return a ** b


def has_node(node, kinds):
    if node[0] in kinds:
        return True
    return any(has_node(c, kinds) for c in _children(node))


def has_conj(node):
    if node[0] == "func" and node[1] in ("conj", "re", "im"):
        return True
    return any(has_conj(c) for c in _children(node))


# ------------------------------------------------------------------ LaTeX
class LPrinter(LatexPrinter):
    def __init__(self, disc):
        super().__init__(dict(imaginary_unit="j"))
        self.disc = disc

    def _br(self, s):
        return f"[{s}]" if self.disc else rf"\left({s}\right)"

    def _print_Function(self, expr, exp=None):
        if expr.func in _XTEX:
            s = _XTEX[expr.func] + self._br(self._print(expr.args[0]))
            return f"{s}^{{{exp}}}" if exp else s
        if expr.func == UF:
            s = "u" + self._br(self._print(expr.args[0]))
            return rf"\left({s}\right)^{{{exp}}}" if exp else s
        return super()._print_Function(expr, exp)

    def _print_Symbol(self, expr, style="plain"):
        if expr.name == "u_0":
            return "t_{0}"
        return super()._print_Symbol(expr, style)

    def _print_conjugate(self, expr, exp=None):
        a = expr.args[0]
        if a.is_Symbol:
            s = self._print(a) + "^{*}"
        elif is_x(a):
            s = _XTEX[a.func] + "^{*}" + self._br(self._print(a.args[0]))
        else:
            s = r"\left(" + self._print(a) + r"\right)^{*}"
        return rf"\left({s}\right)^{{{exp}}}" if exp else s

    def _fn(self, name, expr, exp):
        s = name + self._br(self._print(expr.args[0]))
        return rf"\left({s}\right)^{{{exp}}}" if exp else s

    def _print_Heaviside(self, expr, exp=None):
        return self._fn(r"\sigma", expr, exp)

    def _print_DiracDelta(self, expr, exp=None):
        return self._fn(r"\delta", expr, exp)

    def _print_sign(self, expr, exp=None):
        return self._fn(r"\mathrm{sgn}", expr, exp)

    def _print_rect(self, expr, exp=None):
        return self._fn(r"\mathrm{rect}", expr, exp)

    def _print_tri(self, expr, exp=None):
        return self._fn(r"\mathrm{tri}", expr, exp)

    def _print_sincn(self, expr, exp=None):
        return self._fn(r"\mathrm{sinc}", expr, exp)

    def _print_re(self, expr, exp=None):
        return r"\mathrm{Re}\{" + self._print(expr.args[0]) + r"\}"

    def _print_im(self, expr, exp=None):
        return r"\mathrm{Im}\{" + self._print(expr.args[0]) + r"\}"


def tex(expr, cx):
    s = LPrinter(cx.disc).doprint(expr)
    s = s.replace(r"\limits", "").replace(r"\operatorname{", r"\mathrm{")
    s = re.sub(r"\\mathrm\{(sin|cos|tan|sinh|cosh|tanh|exp|log|ln)\}", r"\\\1", s)
    return s


# ------------------------------------------------------------------ Umformen
def _bounded(e):
    return isinstance(e, (sp.Integral, sp.Sum))


def lin(e):
    """Integrale/Summen linear aufspalten:  ∫(a f + b g) = a ∫f + b ∫g."""
    if _bounded(e):
        f = lin(e.function)
        v = e.limits[0][0]
        out = sp.S.Zero
        for term in sp.Add.make_args(sp.expand(f)):
            c, r = term.as_independent(v, as_Add=False)
            out += c * e.func(r, e.limits[0])
        return out
    if getattr(e, "args", None) and not e.is_Atom:
        return e.func(*[lin(a) for a in e.args])
    return e


def _x_args(e):
    return [a.args[0] for a in e.atoms(sp.Function) if is_x(a)]


def canon(e):
    """Jedes Integral/jede Summe so substituieren, dass im Integranden x(τ) steht."""
    if _bounded(e):
        v, lo, hi = e.limits[0]
        f = e.function
        args = _x_args(f)
        if args:
            u = args[0]
            c = sp.diff(u, v)
            if c != 0 and not c.has(v):
                d = sp.expand(u - c * v)
                if isinstance(e, sp.Integral):
                    f2 = f.subs(v, (v - d) / c) / c
                    return sp.Integral(sp.expand(f2), (v, sp.expand(c * lo + d),
                                                      sp.expand(c * hi + d)))
                if c in (1, -1):
                    f2 = f.subs(v, c * (v - d))
                    lims = (lo + d, hi + d) if c == 1 else (d - hi, d - lo)
                    return sp.Sum(sp.expand(f2), (v, sp.expand(lims[0]), sp.expand(lims[1])))
        return e
    if getattr(e, "args", None) and not e.is_Atom:
        return e.func(*[canon(a) for a in e.args])
    return e


def sym_equal(L, R):
    try:
        d = sp.expand(canon(lin(L)) - canon(lin(R)))
        if d == 0:
            return True
        return sp.simplify(d) == 0
    except Exception:
        return False


# ------------------------------------------------------------------ Zahlen einsetzen
_S = sp.Symbol("s", real=True) if HAVE_SYMPY else None


def test_funcs(cx, decay_only):
    v = cx.tv
    poly = [("1", sp.S.One), (v, _S), (f"{v}^2", _S ** 2)]
    dec = [(f"e^{{-{v}^2}}", sp.exp(-_S ** 2)), (f"{v}\\,e^{{-{v}^2}}", _S * sp.exp(-_S ** 2))]
    return dec if decay_only else poly + dec


def fop(f):
    """x(u) := f(u), x'(u) := f'(u)."""
    def op(u, order):
        g = sp.diff(f, _S, order) if order else f
        return g.subs(_S, u)
    return op


def _trunc(e):
    def tr(z):
        v, lo, hi = z.limits[0]
        lo = -40 if lo == -sp.oo else lo
        hi = 40 if hi == sp.oo else hi
        return z.func(z.function, (v, lo, hi))
    return e.replace(_bounded, tr)


def num(e):
    """Komplexer Zahlenwert oder None, falls nicht endlich / nicht auswertbar."""
    try:
        e = _trunc(u_concrete(e))
        if e.has(sp.Sum):
            e = e.doit()
        v = complex(sp.N(e, 15))
        if not (math.isfinite(v.real) and math.isfinite(v.imag)):
            return None
        return v
    except Exception:
        return None


def show_val(exact, v):
    """Exakter Wert, wenn kurz, sonst gerundet."""
    if exact is not None:
        try:
            s = sp.latex(exact, imaginary_unit="j")
            if len(s) <= 28 and "erf" not in s and "operatorname" not in s:
                return s
        except Exception:
            pass
    re_, im_ = v.real, v.imag
    if abs(im_) < 1e-12:
        return f"{re_:.4g}"
    if abs(re_) < 1e-12:
        return f"{im_:.4g}\\,j"
    return f"{re_:.4g} {'+' if im_ >= 0 else '-'} {abs(im_):.4g}\\,j"


def _exact(e):
    if e.has(sp.Integral, sp.Sum):
        return None
    try:
        return sp.simplify(e)
    except Exception:
        return None


def _differ(u, v):
    return abs(u - v) > 1e-7 * (1 + abs(u) + abs(v))


# ------------------------------------------------------------------ Begründungen
def reasons(ast, cx, complex_ab):
    """Typische Gründe, warum das System (nicht) linear bzw. zeitvariant ist."""
    lin_bad, lin_ok, ti_bad, ti_ok = [], [], [], []
    tv = cx.tv
    L, R = ("[", "]") if cx.disc else ("(", ")")

    def dep(n):
        return has_node(n, ("x",))

    def is_zero(n):
        return n[0] == "num" and n[1] == 0

    def walk(n, in_x, in_lim, in_body):
        k = n[0]
        if k == "var":
            if n[1] in ("t", "n") and not in_x and not in_lim:
                ti_bad.append(f"${tv}$ steht direkt in der Gleichung (außerhalb von x): "
                              "dieser Faktor verschiebt sich beim ZVE nicht mit.")
            if n[1] in ("tau", "k") and in_body and not in_x:
                ti_bad.append("Der Integrand/Summand enthält die Laufvariable außerhalb von x "
                              "(zeitabhängige Gewichtung).")
            return
        if k == "x":
            try:
                u = build(n[1], cx, lambda z, o: z)
                if not in_body:
                    c = sp.diff(u, cx.t)
                    if c.has(cx.t):
                        ti_bad.append(f"Das Argument von x hängt nichtlinear von ${tv}$ ab "
                                      f"(${sp.latex(u)}$).")
                    elif c == 0:
                        ti_bad.append(f"x wird an einer festen Stelle ausgewertet "
                                      f"(${sp.latex(u)}$) – das wandert nicht mit.")
                    elif c == -1:
                        ti_bad.append(f"Spiegelung x(−{tv}): ZVE verschiebt nach der einen, "
                                      "ZVA nach der anderen Seite.")
                    elif c != 1:
                        ti_bad.append(f"Stauchung/Streckung x({sp.latex(c)}{tv}): beim ZVA wird "
                                      f"auch die Verschiebung mit {sp.latex(c)} multipliziert.")
                    if u != cx.t and not c.has(cx.t):
                        lin_ok.append("Verschieben/Strecken im Argument von x ist linear: "
                                      "aus a x₁ + b x₂ wird a x₁(…) + b x₂(…).")
            except Exception:
                pass
            if n[2]:
                lin_ok.append("Ableiten ist linear:  (a x₁ + b x₂)' = a x₁' + b x₂'.")
            walk(n[1], True, in_lim, in_body)
            return
        if k == "u":
            u_t = has_node(n[1], ("var",))
            if u_t and not in_lim:
                ti_bad.append(f"u{L}{tv}{R} ist ein fest vorgegebenes Signal (unabhängig von x): "
                              f"beim ZVE bleibt es u{L}{tv}{R}, beim ZVA wird es zu "
                              f"u{L}{tv} − {cx.t0u}{R}. Für ein nicht konstantes u ist das "
                              "verschieden.")
            if dep(n[1]):
                lin_bad.append("x steckt im Argument von u – u ist eine (beliebige) Funktion, "
                               "u(a x₁ + b x₂) ≠ a u(x₁) + b u(x₂).")
            return
        if k in ("int", "sum"):
            lin_ok.append("Integrieren/Summieren ist linear:  ∫(a x₁ + b x₂) = a ∫x₁ + b ∫x₂.")
            for lim in (n[1], n[2]):
                try:
                    g = build(lim, cx, lambda z, o: z)
                    if g.is_infinite:
                        continue
                    c = sp.diff(g, cx.t)
                    if c == 0:
                        ti_bad.append(f"Feste Grenze ${sp.latex(g)}$: sie wandert beim "
                                      "verschobenen Eingang nicht mit.")
                    elif c != 1:
                        ti_bad.append(f"Grenze ${sp.latex(g)}$: ${tv}$ ist mit "
                                      f"{sp.latex(c)} multipliziert.")
                except Exception:
                    pass
                walk(lim, in_x, True, in_body)
            walk(n[3], in_x, in_lim, True)
            return
        if k == "pow":
            if dep(n[1]) and not (n[2][0] == "num" and n[2][1] == 1):
                lin_bad.append("x wird potenziert – z. B. (a x₁ + b x₂)² ≠ a x₁² + b x₂².")
            if dep(n[2]):
                lin_bad.append("x steht im Exponenten.")
        elif k == "mul":
            if dep(n[1]) and dep(n[2]):
                lin_bad.append("Zwei x-Terme werden multipliziert – das ist quadratisch in x.")
            elif dep(n[1]) or dep(n[2]):
                other = n[2] if dep(n[1]) else n[1]
                if has_node(other, ("u",)):
                    lin_ok.append(f"u{L}{tv}{R} hängt nicht von x ab – als Faktor vor x stört es "
                                  "die Linearität nicht (wie t·x(t)).")
                elif has_node(other, ("var",)):
                    lin_ok.append("Ein zeitabhängiger Faktor vor x stört die Linearität nicht.")
                else:
                    lin_ok.append("Ein konstanter Faktor vor x stört die Linearität nicht.")
        elif k == "div":
            if dep(n[2]):
                lin_bad.append("x steht im Nenner.")
        elif k in ("add", "sub"):
            for a, b in ((n[1], n[2]), (n[2], n[1])):
                if dep(a) and not dep(b) and not is_zero(b):
                    lin_bad.append("Additiver Term ohne x – er ist auch bei x = 0 da "
                                   "(ZIZO verletzt).")
        elif k == "func" and dep(n[2]):
            name = n[1]
            if name == "conj":
                if complex_ab:
                    lin_bad.append("Konjugieren: (a x)* = a* x* ≠ a x* für komplexes a.")
            elif name in ("re", "im"):
                lin_bad.append("Re/Im: Re{j·x} ≠ j·Re{x} für komplexe Faktoren.")
            else:
                nm = {"abs": r"\left|\cdot\right|", "sqrt": r"\sqrt{\cdot}"}.get(
                    name, FUNC_TEX.get(name, name) + r"(\cdot)")
                lin_bad.append(f"x steckt in der nichtlinearen Funktion ${nm}$ – "
                               "f(a x₁ + b x₂) ist nicht a·f(x₁) + b·f(x₂).")
        for c in _children(n):
            walk(c, in_x, in_lim, in_body)

    walk(ast, False, False, False)

    def uniq(xs):
        out = []
        for s in xs:
            if s and s not in out:
                out.append(s)
        return out
    return uniq(lin_bad), uniq(lin_ok), uniq(ti_bad), uniq(ti_ok)


# ------------------------------------------------------------------ Hauptroutine
def check_system(ast, mode, budget=6.0):
    """Liefert dict mit den Rechenwegen und Urteilen für ZIZO, Linearität, Zeitinvarianz."""
    t_start = time.perf_counter()
    complex_ab = has_conj(ast)
    cx = Ctx(mode, complex_ab)
    t, t0, a, b, tau = cx.t, cx.t0, cx.a, cx.b, cx.tau
    tv, t0v = cx.tv, cx.t0v
    L, R = ("[", "]") if cx.disc else ("(", ")")
    T = lambda e: tex(e, cx)                                       # noqa: E731
    X, X1, X2 = (lambda o: xfun("x", o)), (lambda o: xfun("x1", o)), (lambda o: xfun("x2", o))
    res = dict(mode=mode, complex_ab=complex_ab)
    u_note = (rf",\quad u{L}{tv}{R}=1+{tv}" if has_node(ast, ("u",)) else "")

    y = build(ast, cx, lambda u, o: X(o)(u))
    infinite = any(lim.is_infinite for bnd in y.atoms(sp.Integral, sp.Sum)
                   for lim in bnd.limits[0][1:])
    res["y"] = T(y)
    tests = test_funcs(cx, infinite)

    # ---------------------------------------------------------- ZIZO
    y0 = build(ast, cx, lambda u, o: sp.S.Zero)
    try:
        y0 = sp.simplify(y0.doit())
    except Exception:
        pass
    zizo_ok = y0 == 0
    zl = [("m", rf"$x{L}{tv}{R}=0\quad\Rightarrow\quad y{L}{tv}{R}={T(y0)}$")]
    if zizo_ok:
        zl.append(("r", rf"$y{L}{tv}{R}=0\ \Rightarrow\ \mathrm{{ZIZO\ erfüllt}}$"))
        zl.append(("t", "Das schließt Nichtlinearität noch nicht aus – ZIZO ist nur eine "
                        "notwendige Bedingung. Weiter mit LKE = LKA."))
    else:
        zl.append(("r", rf"$y{L}{tv}{R}={T(y0)}\neq 0\ \Rightarrow\ \mathrm{{ZIZO\ verletzt}}"
                        rf"\ \Rightarrow\ \mathrm{{sicher\ nicht\ linear}}$"))
    res["zizo"] = dict(ok=zizo_ok, items=zl)

    # ---------------------------------------------------------- Linearität
    lke = build(ast, cx, lambda u, o: a * X1(o)(u) + b * X2(o)(u))
    y1 = build(ast, cx, lambda u, o: X1(o)(u))
    y2 = build(ast, cx, lambda u, o: X2(o)(u))
    lka = a * y1 + b * y2
    li = [("t", "LKE: erst die Eingänge linear kombinieren, dann das System anwenden.  "
                "LKA: erst beide Eingänge einzeln durch das System, dann kombinieren."),
          ("m", rf"$\mathrm{{LKE}}:\quad \mathcal{{T}}\{{a\,x_1+b\,x_2\}}={T(lke)}$"),
          ("m", rf"$\mathrm{{LKA}}:\quad a\,y_1+b\,y_2={T(lka)}$")]
    if complex_ab:
        li.insert(1, ("t", "Die Gleichung enthält conj/Re/Im – daher a, b komplex "
                           "(Linearität muss für alle komplexen Faktoren gelten)."))
    lin_eq = sym_equal(lke, lka)
    lin_status = None
    if lin_eq:
        ll, lr = sp.expand(lin(lke)), sp.expand(lin(lka))
        if ll != lke or lr != lka:
            why = "Integral/Summe aufteilen und ausmultiplizieren" if lke.has(
                sp.Integral, sp.Sum) else "ausmultiplizieren"
            li.append(("t", f"Umformen ({why}):"))
            li.append(("m", rf"$\mathrm{{LKE}}={T(ll)}$"))
            li.append(("m", rf"$\mathrm{{LKA}}={T(lr)}$"))
        li.append(("r", r"$\mathrm{LKE}=\mathrm{LKA}\quad\Rightarrow\quad\mathrm{linear}$"))
        lin_status = "yes"
    else:
        abs_ = [(1, 1), (2, 0), (-1, 0), (1, -1)] + ([(sp.I, 0)] if complex_ab else [])
        pairs = [(0, 0), (1, 0), (0, 1), (2, 1), (1, 1)]
        tvals = [0, 1, 2]
        built = {}

        def yof(i):
            if i not in built:
                built[i] = build(ast, cx, fop(tests[i][1]))
            return built[i]
        found = None
        for av, bv in abs_:
            for i1, i2 in pairs:
                if i1 >= len(tests) or i2 >= len(tests):
                    continue
                f1, f2 = tests[i1][1], tests[i2][1]
                eL = build(ast, cx, fop(av * f1 + bv * f2))
                eR = av * yof(i1) + bv * yof(i2)
                for tt in tvals:
                    vL, vR = num(eL.subs(t, tt)), num(eR.subs(t, tt))
                    if vL is None or vR is None:
                        continue
                    if _differ(vL, vR):
                        found = (av, bv, i1, i2, tt, eL.subs(t, tt), eR.subs(t, tt), vL, vR)
                        break
                if found or time.perf_counter() - t_start > budget:
                    break
            if found or time.perf_counter() - t_start > budget:
                break
        if found:
            av, bv, i1, i2, tt, eL, eR, vL, vR = found
            eL, eR = u_concrete(eL), u_concrete(eR)
            n1, n2 = tests[i1][0], tests[i2][0]
            sab = (rf"a=b={sp.latex(av, imaginary_unit='j')}" if av == bv else
                   rf"a={sp.latex(av, imaginary_unit='j')},\ b={sp.latex(bv, imaginary_unit='j')}")
            sx = (rf"x_1{L}{tv}{R}=x_2{L}{tv}{R}={n1}" if i1 == i2 else
                  rf"x_1{L}{tv}{R}={n1},\ x_2{L}{tv}{R}={n2}")
            sL, sR = show_val(_exact(eL), vL), show_val(_exact(eR), vR)
            li.append(("t", "Allgemein lässt sich LKE = LKA nicht zeigen. Einsetzen & "
                            "Überprüfen mit konkreten Werten:"))
            li.append(("m", rf"${sab},\quad {sx},\quad {tv}={tt}{u_note}$"))
            li.append(("m", rf"$\mathrm{{LKE}}={sL}\qquad\mathrm{{LKA}}={sR}$"))
            li.append(("r", rf"${sL}\neq {sR}\quad\Rightarrow\quad\mathrm{{nicht\ linear}}$"))
            lin_status = "no"
        else:
            li.append(("t", "Symbolisch konnte LKE = LKA nicht gezeigt werden, aber bei allen "
                            "Testsignalen stimmen beide Seiten überein."))
            li.append(("r", r"$\mathrm{LKE}=\mathrm{LKA}\ \mathrm{(numerisch)}\quad"
                            r"\Rightarrow\quad\mathrm{vermutlich\ linear}$"))
            lin_status = "num"
    if not zizo_ok and lin_status != "no":
        lin_status = "no"
    res["lin"] = dict(status=lin_status, items=li)

    # ---------------------------------------------------------- Zeitinvarianz
    zve = build(ast, cx, lambda u, o: X(o)(u - t0))
    zva_raw = build(ast, cx, lambda u, o: X(o)(u), tsub=sp.UnevaluatedExpr(t - t0))
    zva = y.subs(t, t - t0)
    xs = sorted({e for e in y.atoms(sp.Function) if is_x(e)}, key=sp.default_sort_key)
    zi = [("t", f"ZVE: erst den Eingang um {cx.t0u} verschieben, dann das System. In der "
                f"Gleichung wird jedes x{L}…{R} zu x{L}… − {cx.t0u}{R} – ein {tv} außerhalb "
                "von x bleibt stehen.")]
    if xs:
        maps = r",\qquad ".join(
            rf"{_XTEX[e.func]}{L}{T(e.args[0])}{R}\ \to\ {_XTEX[e.func]}{L}{T(e.args[0])}-{t0v}{R}"
            for e in xs[:3])
        zi.append(("m", "$" + maps + "$"))
    if has_node(ast, ("u",)):
        zi.append(("t", f"u{L}{tv}{R} ist fest vorgegeben und kein Eingang: es wird beim ZVE "
                        "nicht verschoben."))
    zi.append(("m", rf"$\mathrm{{ZVE}}:\quad \mathcal{{T}}\{{x{L}{tv}-{t0v}{R}\}}={T(zve)}$"))
    zi.append(("t", f"ZVA: erst das System, dann den Ausgang verschieben. In y{L}{tv}{R} wird "
                    f"jedes {tv} durch {tv} − {cx.t0u} ersetzt – auch in Faktoren und Grenzen."))
    s_raw, s_zva = T(zva_raw), T(zva)
    pat = rf"\left({tv} - {t0v[0]}_{{0}}\right)"                      # z. B. x(2(t − t₀))
    keep = s_raw.count(pat) > s_zva.count(pat)
    zi.append(("m", rf"$\mathrm{{ZVA}}:\quad y{L}{tv}-{t0v}{R}="
                    + (rf"{s_raw}={s_zva}$" if keep and s_raw != s_zva else rf"{s_zva}$")))
    ti_eq = sym_equal(zve, zva)
    ti_status = None
    if ti_eq:
        bnds = list(y.atoms(sp.Integral, sp.Sum))
        if sp.expand(zve - zva) != 0 and len(bnds) == 1:
            ie = list(zve.atoms(sp.Integral, sp.Sum))
            ia = list(zva.atoms(sp.Integral, sp.Sum))
            if len(ie) == 1 and len(ia) == 1:
                ue, ua = _x_args(ie[0].function), _x_args(ia[0].function)
                if ue and ua:
                    sh = sp.Symbol("s")
                    try:
                        sol = sp.solve(sp.expand(ue[0].subs(tau, tau + sh) - ua[0]), sh)
                    except Exception:
                        sol = []
                    if sol:
                        s_ = sol[0]
                        v, lo, hi = ie[0].limits[0]
                        tp = r"\tau" if not cx.disc else "k"
                        new = ie[0].func(ie[0].function.subs(tau, tau + s_),
                                         (tau, sp.expand(lo - s_), sp.expand(hi - s_)))
                        what = "Substitution" if not cx.disc else "Indexverschiebung"
                        zi.append(("t", f"{what} im ZVE, damit der Integrand wie im ZVA "
                                        "aussieht:" if not cx.disc else
                                        f"{what} im ZVE, damit der Summand wie im ZVA aussieht:"))
                        dline = (rf",\quad d{tp}'=d{tp}" if not cx.disc else "")
                        zi.append(("m", rf"${tp}'={T(sp.expand(tau - s_))}{dline},\qquad "
                                        rf"{tp}'_{{\mathrm{{oben}}}}={T(sp.expand(hi - s_))},"
                                        rf"\quad {tp}'_{{\mathrm{{unten}}}}={T(sp.expand(lo - s_))}$"))
                        zi.append(("t", f"Umbenennen {tp.replace(chr(92) + 'tau', 'τ')}' → "
                                        f"{tp.replace(chr(92) + 'tau', 'τ')}:"))
                        zi.append(("m", rf"$\mathrm{{ZVE}}={T(new)}=\mathrm{{ZVA}}$"))
        zi.append(("r", r"$\mathrm{ZVE}=\mathrm{ZVA}\quad\Rightarrow\quad"
                        r"\mathrm{zeitinvariant}$"))
        ti_status = "yes"
    else:
        tvals = [0, 1]
        t0vals = [1, 2]
        found = None
        for name, f in tests:
            eE = build(ast, cx, fop(f.subs(_S, _S - t0)))
            yf = build(ast, cx, fop(f))
            for tt in tvals:
                for t0_ in t0vals:
                    E = eE.subs({t: tt, t0: t0_})
                    A = yf.subs(t, tt - t0_)
                    vE, vA = num(E), num(A)
                    if vE is None or vA is None:
                        continue
                    if _differ(vE, vA):
                        found = (name, tt, t0_, E, A, vE, vA)
                        break
                if found:
                    break
            if found or time.perf_counter() - t_start > 2 * budget:
                break
        if found:
            name, tt, t0_, E, A, vE, vA = found
            E, A = u_concrete(E), u_concrete(A)
            sE, sA = show_val(_exact(E), vE), show_val(_exact(A), vA)
            zi.append(("t", "Allgemein sind ZVE und ZVA verschieden. Einsetzen & Überprüfen:"))
            zi.append(("m", rf"$x{L}{tv}{R}={name},\quad {tv}={tt},\quad {t0v}={t0_}{u_note}$"))
            zi.append(("m", rf"$\mathrm{{ZVE}}={sE}\qquad\mathrm{{ZVA}}={sA}$"))
            zi.append(("r", rf"${sE}\neq {sA}\quad\Rightarrow\quad\mathrm{{zeitvariant}}$"))
            ti_status = "no"
        else:
            zi.append(("t", "Symbolisch konnte ZVE = ZVA nicht gezeigt werden, aber bei allen "
                            "Testsignalen stimmen beide Seiten überein."))
            zi.append(("r", r"$\mathrm{ZVE}=\mathrm{ZVA}\ \mathrm{(numerisch)}\quad"
                            r"\Rightarrow\quad\mathrm{vermutlich\ zeitinvariant}$"))
            ti_status = "num"
    res["ti"] = dict(status=ti_status, items=zi)

    # ---------------------------------------------------------- Begründung
    lb, lo_, tb, to_ = reasons(ast, cx, complex_ab)
    res["why"] = dict(lin_bad=lb, lin_ok=lo_, ti_bad=tb, ti_ok=to_)
    res["secs"] = time.perf_counter() - t_start
    return res


# --------------------------------------------------------------------------- #
#  Widgets (wie in for_fourierreihen.py)
# --------------------------------------------------------------------------- #
def round_rect(c, x1, y1, x2, y2, r, **kw):
    pts = [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2,
           x2 - r, y2, x1 + r, y2, x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]
    return c.create_polygon(pts, smooth=True, **kw)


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


class MathBlock:
    """Zeilen aus Text und Formeln (mathtext) in einer Figure; die Breite folgt dem Container.

    Zeilenarten:  't' Text (wird umbrochen, darf $…$ enthalten),  'm' Formel,
                  'r' Ergebnis (umrahmt).
    """
    SPEC = {"t": (10.5, 1.55), "m": (13.0, 2.0), "r": (13.5, 2.3)}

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

    def set(self, items, accent=ACCENT, box="#FAF5FF"):
        self.items, self.accent, self.box = list(items), accent, box
        self.render()

    def _on_conf(self, e):
        if abs(e.width - self._width) > 6 and self.items:
            if self._job:
                self.parent.after_cancel(self._job)
            self._job = self.parent.after(120, self.render)

    @staticmethod
    def _wrap(s, chars):
        """Umbrechen, ohne $…$-Formeln zu zerreißen."""
        parts = s.split("$")
        for i in range(1, len(parts), 2):
            parts[i] = parts[i].replace(" ", "\x00")
        flat = "$".join(parts)
        out = textwrap.fill(flat, width=max(20, chars), break_long_words=False,
                            break_on_hyphens=False)
        return out.replace("\x00", " ")

    def _height(self, kind, s):
        fs, f = self.SPEC[kind]
        if kind in ("m", "r") and any(x in s for x in (r"\frac", r"\int", r"\sum", r"\sqrt")):
            f = 3.0
            if r"\int_" in s or r"\sum_" in s:
                f = 3.7
        n = s.count("\n") + 1 if kind == "t" else 1
        extra = px(10) if "$" in s and kind == "t" else 0
        d = self.fig.dpi                         # tatsächliche dpi (inkl. Bildschirm-Skalierung)
        return fs * d / 72.0 * f * n + (px(4) if kind == "t" else 0) + extra

    def render(self):
        self._job = None
        W = max(self.parent.winfo_width(), px(300))
        self._width = W
        if not self.items:
            self.fig.clear()
            self.w.configure(height=1)
            return
        fs_t = self.SPEC["t"][0]
        chars = int((W - px(24)) / (fs_t * self.fig.dpi / 72.0 * 0.47))
        items = [(k, self._wrap(s, chars) if k == "t" else s) for k, s in self.items]
        hs = [self._height(k, s) for k, s in items]
        H = sum(hs) + px(14)
        self.fig.clear()
        self.fig.set_size_inches(W / self.fig.dpi, H / self.fig.dpi)
        self.w.configure(width=W, height=int(H))
        texts, y = [], H - px(2)
        for (kind, s), h in zip(items, hs):
            fs = self.SPEC[kind][0]
            kw = dict(fontsize=fs, va="top", ha="left", color=TEXT)
            if kind == "t":
                kw.update(linespacing=1.45, color="#334155")
            elif kind == "r":
                kw.update(bbox=dict(boxstyle="round,pad=0.45", fc=self.box, ec=self.accent,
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


class SysInput:
    """Eingabezeile für die Systemgleichung mit Formelvorschau (wie in fal_faltungsintegral.py)."""

    def __init__(self, app, parent, color):
        self.app, self.color = app, color
        self.ast, self.mode, self.error = None, "c", None
        self.var = tk.StringVar()
        f = self.frame = tk.Frame(parent, bg=CARD)
        row = tk.Frame(f, bg=INPUT_BG)
        row.pack(fill="x")
        self.lbl = tk.Label(row, text="y(t) =", font=("Cambria", 15, "italic"), fg=color,
                            bg=INPUT_BG, width=6, anchor="e")
        self.lbl.pack(side="left", padx=(px(6), px(4)))
        self.entry = tk.Entry(row, textvariable=self.var, font=(UI, 14), relief="flat", bd=0,
                              bg=INPUT_BG, fg=TEXT, insertbackground=color, insertwidth=px(2),
                              highlightthickness=0, selectbackground="#C7D2FE",
                              selectforeground=TEXT)
        self.entry.pack(side="left", fill="x", expand=True, ipady=px(8), padx=(0, px(8)))

        self.pfig = Figure(figsize=(4, px(56) / DPI), dpi=DPI, facecolor=CARD)
        self.pcan = FigureCanvasTkAgg(self.pfig, master=f)
        pw = self.pcan.get_tk_widget()
        pw.configure(height=px(56), bg=CARD, highlightthickness=0)
        pw.pack(fill="x", pady=(px(2), 0))
        pw.bind("<Button-1>", lambda e: self.entry.focus_set(), add="+")
        self.ptext = self.pfig.text(0.01, 0.5, "", va="center", ha="left", fontsize=16, color=TEXT)
        self._shown = ("", TEXT)
        self.pcan.mpl_connect("resize_event", lambda e: self._render(*self._shown))

        self.entry.bind("<Return>", lambda e: app.commit())
        self.var.trace_add("write", lambda *a: app.on_input_change())

    def refresh(self):
        try:
            ast, mode = parse(self.var.get())
            self.ast, self.mode, self.error = ast, mode, None
            yl = "y[n]" if mode == "d" else "y(t)"
            self.lbl.config(text=yl + " =")
            self._render(f"${yl} = {to_tex(ast, mode)}$", TEXT)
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
        self.ptext.set_fontsize(16 if color == TEXT else 10.5)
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


# --------------------------------------------------------------------------- #
#  Blockschaltbilder
# --------------------------------------------------------------------------- #
class Diagram:
    def __init__(self, ax):
        self.ax = ax

    def arrow(self, x1, y1, x2, y2, head=True):
        self.ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                         arrowprops=dict(arrowstyle="-|>" if head else "-", color="#475569",
                                         lw=1.1, shrinkA=0, shrinkB=0, mutation_scale=9))

    def line(self, xs, ys):
        self.ax.plot(xs, ys, color="#475569", lw=1.1, solid_capstyle="butt")

    def box(self, cx, cy, w, h, label, fc="#FFFFFF", ec="#475569", fs=10):
        self.ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                         boxstyle="round,pad=0,rounding_size=1.2",
                                         fc=fc, ec=ec, lw=1.1))
        self.ax.text(cx, cy, label, ha="center", va="center", fontsize=fs, color=TEXT)

    def gain(self, x, y, label, w=6, h=6):
        self.ax.add_patch(Polygon([(x, y - h / 2), (x, y + h / 2), (x + w, y)], closed=True,
                                  fc="#FFFFFF", ec="#475569", lw=1.1))
        self.ax.text(x + w * 0.36, y, label, ha="center", va="center", fontsize=8.5,
                     color=TEXT)

    def summer(self, x, y, r=2.3):
        self.ax.add_patch(Circle((x, y), r, fc="#FFFFFF", ec="#475569", lw=1.1))
        self.ax.text(x, y - 0.2, "+", ha="center", va="center", fontsize=9, color=TEXT)

    def tag(self, x, y, s, color=ACCENT, fs=9.5):
        self.ax.text(x, y, s, ha="left", va="center", fontsize=fs, color=color,
                     fontweight="semibold")

    def lab(self, x, y, s, ha="center", fs=9.5, color=TEXT):
        self.ax.text(x, y, s, ha=ha, va="center", fontsize=fs, color=color)


def draw_lin(fig):
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")
    d = Diagram(ax)
    # LKE: erst kombinieren, dann System
    d.tag(1, 58, "LKE")
    d.lab(5, 50, "$x_1$")
    d.lab(5, 38, "$x_2$")
    d.arrow(8, 50, 18, 50)
    d.arrow(8, 38, 18, 38)
    d.gain(18, 50, "$a$")
    d.gain(18, 38, "$b$")
    d.line([24, 40, 40], [50, 50, 46.3])
    d.arrow(40, 47, 40, 46.3)
    d.line([24, 40, 40], [38, 38, 41.7])
    d.arrow(40, 41, 40, 41.7)
    d.summer(40, 44)
    d.arrow(42.3, 44, 52, 44)
    d.box(59, 44, 14, 8, r"$\mathcal{T}\{\cdot\}$")
    d.arrow(66, 44, 71, 44)
    d.lab(72, 44, r"$\mathcal{T}\{a x_1+b x_2\}$", ha="left", fs=9)
    # LKA: erst System, dann kombinieren
    d.tag(1, 27, "LKA")
    d.lab(5, 19, "$x_1$")
    d.lab(5, 6, "$x_2$")
    d.arrow(8, 19, 14, 19)
    d.arrow(8, 6, 14, 6)
    d.box(21, 19, 14, 7.5, r"$\mathcal{T}\{\cdot\}$")
    d.box(21, 6, 14, 7.5, r"$\mathcal{T}\{\cdot\}$")
    d.arrow(28, 19, 34, 19)
    d.arrow(28, 6, 34, 6)
    d.gain(34, 19, "$a$")
    d.gain(34, 6, "$b$")
    d.line([40, 52, 52], [19, 19, 14.8])
    d.arrow(52, 15.5, 52, 14.8)
    d.line([40, 52, 52], [6, 6, 10.2])
    d.arrow(52, 9.5, 52, 10.2)
    d.summer(52, 12.5)
    d.arrow(54.3, 12.5, 71, 12.5)
    d.lab(72, 12.5, r"$a y_1+b y_2$", ha="left", fs=9)
    d.lab(31, 22.2, "$y_1$", fs=8.5)
    d.lab(31, 2.6, "$y_2$", fs=8.5)
    ax.plot([92, 93.5, 93.5, 92], [44, 44, 12.5, 12.5], color="#CBD5E1", lw=1)
    d.lab(96.5, 28.2, "$=?$", fs=10, color=ACCENT)


def draw_ti(fig):
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis("off")
    d = Diagram(ax)
    # ZVA: erst System, dann verschieben
    d.tag(1, 46, "ZVA")
    d.lab(5, 36, "$x(t)$")
    d.arrow(11, 36, 18, 36)
    d.box(25, 36, 14, 8, r"$\mathcal{T}\{\cdot\}$")
    d.arrow(32, 36, 46, 36)
    d.lab(39, 39.5, "$y(t)$", fs=8.5)
    d.box(52, 36, 11, 8, "$t_0$", fc="#F5F3FF", ec=ACCENT)
    d.arrow(57.5, 36, 68, 36)
    d.lab(69, 36, r"$y(t-t_0)$", ha="left", fs=9)
    # ZVE: erst verschieben, dann System
    d.tag(1, 20, "ZVE")
    d.lab(5, 10, "$x(t)$")
    d.arrow(11, 10, 18, 10)
    d.box(23.5, 10, 11, 8, "$t_0$", fc="#F5F3FF", ec=ACCENT)
    d.arrow(29, 10, 45, 10)
    d.lab(37, 13.8, r"$x(t-t_0)$", fs=8.5)
    d.box(52, 10, 14, 8, r"$\mathcal{T}\{\cdot\}$")
    d.arrow(59, 10, 68, 10)
    d.lab(69, 10, r"$\mathcal{T}\{x(t-t_0)\}$", ha="left", fs=9)
    ax.plot([92, 93.5, 93.5, 92], [36, 36, 10, 10], color="#CBD5E1", lw=1)
    d.lab(96.5, 23, "$=?$", fs=10, color=ACCENT)


# --------------------------------------------------------------------------- #
#  Anwendung
# --------------------------------------------------------------------------- #
KEYS_LEFT = [
    [("x( )", "x(◊)", "sig"), ("x[ ]", "x[◊]", "sig"), ("x′", "x'(◊)", "sig"),
     ("x*", "conj(◊)", "sig")],
    [("∫", "∫(-∞; t; ◊)", "sig"), ("Σ", "Σ(-∞; n; ◊)", "sig"), (";", "; ", "op"),
     ("∞", "∞", "fn")],
    [("sin", "sin(◊)", "fn"), ("cos", "cos(◊)", "fn"), ("eˣ", "e^(◊)", "fn"), ("|x|", "|◊|", "fn")],
    [("π", "π", "fn"), ("j", "j", "fn"), ("√", "√(◊)", "fn"), ("σ", "σ(◊)", "fn")],
    [("t", "t", "var"), ("τ", "τ", "var"), ("n", "n", "var"), ("k", "k", "var")],
    [("u( )", "u(◊)", "sig"), ("u[ ]", "u[◊]", "sig"), ("δ", "δ(◊)", "fn"), ("e", "e", "fn")],
]
KEYS_RIGHT = [
    [("7", "7", "num"), ("8", "8", "num"), ("9", "9", "num"), ("÷", "/", "op")],
    [("4", "4", "num"), ("5", "5", "num"), ("6", "6", "num"), ("×", "·", "op")],
    [("1", "1", "num"), ("2", "2", "num"), ("3", "3", "num"), ("−", "-", "op")],
    [("0", "0", "num"), (".", ".", "num"), ("xⁿ", "^", "op"), ("+", "+", "op")],
    [("(", "(", "op"), (")", ")", "op"), ("x²", "^2", "op"), ("ln", "ln(◊)", "fn")],
    [("rect", "rect(◊)", "fn"), ("tri", "tri(◊)", "fn"), ("sgn", "sgn(◊)", "fn"),
     ("sinc", "sinc(◊)", "fn")],
]
# (Beschriftung, Systemgleichung)
EXAMPLES = [
    ("c·x(t)", "3x(t)"),
    ("x(2t)", "x(2t)"),
    ("x(t)²", "x(t)^2"),
    ("∫ x(τ−2)", "∫(-∞; t-1; x(τ-2))"),
    ("(x*[n])²eʲⁿ", "conj(x[n])^2·e^(jn)"),
    ("x(t) + 1", "x(t)+1"),
    ("t·x(t)", "t·x(t)"),
    ("x(−t)", "x(-t)"),
    ("Ableitung x′(t)", "x'(t)"),
    ("x(t)·x(t−1)", "x(t)·x(t-1)"),
    ("∫ von 0 bis t", "∫(0; t; x(τ))"),
    ("Akkumulator Σ x[k]", "Σ(-∞; n; x[k])"),
    ("Mittelwert x[n], x[n−1]", "(x[n]+x[n-1])/2"),
    ("|x(t)|", "|x(t)|"),
    ("x(t)·u(t)", "x(t)·u(t)"),
    ("x[n]·u[n] + x[n−1]", "x[n]·u[n]+x[n-1]"),
]
HELP = (
    "x ist nur der Platzhalter für ein beliebiges Eingangssignal – eingegeben wird das System, "
    "also was mit x passiert.\n\n"
    "x(2t), x(t−1), x(−t)   Zeitachse ändern\n"
    "x'(t)   Ableitung,   conj(x(t)) = x*(t)\n"
    "∫(unten; oben; Integrand)   mit τ,  z. B. ∫(−∞; t; x(τ))\n"
    "Σ(unten; oben; Summand)   mit k,  z. B. Σ(n−2; n; x[k])\n"
    "zeitdiskret: n und x[n] verwenden (wird automatisch erkannt)\n"
    "j imaginäre Einheit,  ∞ unendlich,  σ Sprung,  δ Dirac\n"
    "u(t), u[n]   fest vorgegebenes Signal (kein Eingang), z. B. x(t)·u(t)\n\n"
    "Malpunkte dürfen fehlen (2x(t), t x(t)), offene Klammern am Ende werden automatisch "
    "geschlossen."
)
TH_ZIZO = (
    "Zero Input → Zero Output:  Bei einem linearen System gilt 𝒯{0} = 𝒯{0·x} = 0·𝒯{x} = 0. "
    "Ist y ≠ 0 bei x = 0, ist das System sicher nichtlinear.\n\n"
    "Umgekehrt beweist ein erfülltes ZIZO noch keine Linearität – z. B. y = x² erfüllt ZIZO "
    "und ist trotzdem nichtlinear. ZIZO ist ein schneller Vortest."
)
TH_LIN = (
    "Ein System 𝒯{·} ist linear, wenn für alle x₁(t), x₂(t) und alle a, b gilt:\n"
    "      𝒯{a x₁ + b x₂} = a 𝒯{x₁} + b 𝒯{x₂}.\n"
    "Man vergleicht die Linearkombination am Eingang (LKE) mit der Linearkombination am "
    "Ausgang (LKA):  gleich ⇒ linear,  verschieden ⇒ nichtlinear.\n"
    "Für „nichtlinear“ genügt ein einziges Gegenbeispiel."
)
TH_TI = (
    "Ein System ist zeitinvariant, wenn ein verschobener Eingang nur einen gleich "
    "verschobenen Ausgang liefert:\n"
    "      𝒯{x(t − t₀)} = y(t − t₀)   für alle x, t₀.\n"
    "ZVE: erst den Eingang verschieben, dann das System.  ZVA: erst das System, dann den "
    "Ausgang verschieben.\n"
    "Typischer Fehler: beim ZVE auch das t außerhalb von x verschieben oder aus x(2t) "
    "x(2(t − t₀)) machen – richtig ist x(2t − t₀)."
)
TH_LTI = (
    "LZI- bzw. LTI-System = linear und zeitinvariant. Beide Eigenschaften sind unabhängig, "
    "alle vier Kombinationen kommen vor.\n\n"
    "Ein LZI-System ist durch seine Impulsantwort h(t) = 𝒯{δ(t)} vollständig beschrieben: "
    "y(t) = (x ∗ h)(t) – die Faltung (siehe Zeitkontinuierliche Faltung)."
)
SYS_T = "𝒯" if tk.TkVersion >= 9 else "T"      # Tk 8.6: keine Zeichen jenseits U+FFFF
TH_ZIZO, TH_LIN, TH_TI, TH_LTI = (s_.replace("𝒯", SYS_T) for s_ in (TH_ZIZO, TH_LIN, TH_TI, TH_LTI))
PILL = {
    "yes": ("#ECFDF5", OK_COL, "#A7F3D0"),
    "no": ("#FEF2F2", R_COL, "#FECACA"),
    "num": ("#FFFBEB", WARN_COL, "#FDE68A"),
    None: (PANEL, MUTED, BORDER),
}


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        global SCALE, DPI
        SCALE = max(1.0, self.winfo_fpixels("1i") / 96.0)
        DPI = 96.0 * SCALE
        self.title("LZI – Linearität und Zeitinvarianz")
        self.configure(bg=BG)
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(f"{min(px(1560), sw - 40)}x{min(px(980), sh - 80)}+10+10")
        self.minsize(px(1000), px(620))
        try:
            self.state("zoomed")
        except tk.TclError:
            pass

        self.alive = True
        self._recalc_job = None
        self._cache, self._cur = {}, None
        self._q_in, self._q_out = queue.Queue(), queue.Queue()
        self._polling = False

        self._style()
        self._build()
        self.protocol("WM_DELETE_WINDOW", self._quit)
        self.bind_all("<MouseWheel>", self._wheel)
        threading.Thread(target=self._worker, daemon=True).start()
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

    def _build(self):
        # Kopfzeile ---------------------------------------------------------
        hdr = tk.Frame(self, bg=CARD)
        hdr.pack(fill="x")
        tk.Frame(self, bg=BORDER, height=1).pack(fill="x")
        logo = tk.Canvas(hdr, width=px(46), height=px(46), bg=CARD, highlightthickness=0)
        round_rect(logo, 2, 2, px(44), px(44), px(12), fill=ACCENT, outline=ACCENT)
        logo.create_text(px(23), px(24), text="T", fill="white", font=("Cambria", 22, "italic"))
        logo.pack(side="left", padx=(px(20), px(12)), pady=px(12))
        tt = tk.Frame(hdr, bg=CARD)
        tt.pack(side="left")
        tk.Label(tt, text="Linearität und Zeitinvarianz", font=(UI_SEMI, 18), fg=TEXT, bg=CARD,
                 anchor="w").pack(fill="x")
        tk.Label(tt, text="LZI-Systeme prüfen  ·  ZIZO  ·  LKE = LKA  ·  "
                          "ZVE = ZVA",
                 font=(UI, 10), fg=MUTED, bg=CARD, anchor="w").pack(fill="x")
        ffig = Figure(figsize=(px(820) / DPI, px(72) / DPI), dpi=DPI, facecolor=CARD)
        ffig.text(0.01, 0.5,
                  r"$\mathcal{T}\{a\,x_1+b\,x_2\}\overset{?}{=}a\,\mathcal{T}\{x_1\}+b\,\mathcal{T}\{x_2\},\qquad "
                  r"\mathcal{T}\{x(t-t_0)\}\overset{?}{=}y(t-t_0)$",
                  fontsize=14, va="center", color=TEXT)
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

        c = self._card(inner, f"System  –  y = {SYS_T}{{x}}")
        self.inp = SysInput(self, c, S_COL)
        self.inp.frame.pack(fill="x")
        tk.Label(c, text="x ist nur der Platzhalter für ein beliebiges Eingangssignal.",
                 font=(UI, 9), fg=MUTED, bg=CARD, anchor="w").pack(fill="x")

        c = self._card(inner, "Tastenfeld")
        kp = tk.Frame(c, bg=CARD)
        kp.pack(fill="x")
        for col in range(9):
            if col == 4:
                kp.grid_columnconfigure(col, minsize=px(8))
            else:
                kp.grid_columnconfigure(col, weight=1, uniform="key")
        for r in range(len(KEYS_LEFT)):
            for col, (lbl, tpl, kind) in enumerate(KEYS_LEFT[r]):
                self._key(kp, lbl, tpl, kind, r, col)
            for col, (lbl, tpl, kind) in enumerate(KEYS_RIGHT[r]):
                self._key(kp, lbl, tpl, kind, r, col + 5)
        for col, (lbl, cmd, kind) in enumerate((("←", self.cursor_left, "act"),
                                                ("→", self.cursor_right, "act"),
                                                ("⌫", self.backspace, "act"),
                                                ("AC", self.clear, "clr"))):
            KeyButton(kp, lbl, cmd, kind=kind, font=(UI, 12)).grid(
                row=len(KEYS_LEFT), column=col, sticky="ew", padx=px(2), pady=px(2))
        KeyButton(kp, "↵   Prüfen", self.commit, kind="enter",
                  font=(UI_SEMI, 10)).grid(row=len(KEYS_LEFT), column=5, columnspan=4, sticky="ew",
                                           padx=px(2), pady=px(2))

        c = self._card(inner, "Beispiele")
        ex = tk.Frame(c, bg=CARD)
        ex.pack(fill="x")
        ex.grid_columnconfigure(0, weight=1, uniform="ex")
        ex.grid_columnconfigure(1, weight=1, uniform="ex")
        for i, e in enumerate(EXAMPLES):
            KeyButton(ex, e[0], lambda e=e: self.load_example(e), kind="chip", height=34,
                      font=(UI, 9)).grid(row=i // 2, column=i % 2, sticky="ew",
                                         padx=px(2), pady=px(2))

        c = self._card(inner, "Eingabe")
        tk.Label(c, text=HELP, font=(UI, 9), fg=MUTED, bg=CARD, justify="left", anchor="w",
                 wraplength=px(390)).pack(fill="x")

        # Rechenblatt ---------------------------------------------------------
        self.sheet = ScrollFrame(body, bg=BG)
        self.sheet.pack(side="left", fill="both", expand=True, padx=px(14), pady=px(12))
        inner = self.sheet.inner
        pad = dict(fill="x", padx=(0, px(6)), pady=(0, px(10)))

        # Kopfkarte mit Urteil
        outer = tk.Frame(inner, bg=BORDER)
        outer.pack(**pad)
        c = tk.Frame(outer, bg=CARD, padx=px(16), pady=px(12))
        c.pack(fill="both", padx=1, pady=1)
        row = tk.Frame(c, bg=CARD)
        row.pack(fill="x")
        tk.Label(row, text="Prüfung des Systems", font=(UI_SEMI, 14), fg=TEXT,
                 bg=CARD).pack(side="left")
        self.status = tk.Label(row, text="", font=(UI, 10), fg=MUTED, bg=CARD)
        self.status.pack(side="right")
        self.head = MathBlock(c)
        row = tk.Frame(c, bg=CARD)
        row.pack(fill="x", pady=(px(2), 0))
        self.pills = []
        for _ in range(2):
            p = tk.Label(row, text="", font=(UI_SEMI, 12), padx=px(14), pady=px(5), bd=0,
                         highlightthickness=1)
            p.pack(side="left", padx=(0, px(8)))
            self.pills.append(p)
        self.verdict = tk.Label(row, text="", font=(UI_SEMI, 12), fg=TEXT, bg=CARD)
        self.verdict.pack(side="left", padx=(px(6), 0))

        self.cards = {}
        for key, title_, theory, diag in (
                ("zizo", "1.  ZIZO  –  Zero Input → Zero Output", TH_ZIZO, None),
                ("lin", "2.  Linearität:  LKE = LKA ?", TH_LIN, draw_lin),
                ("ti", "3.  Zeitinvarianz:  ZVE = ZVA ?", TH_TI, draw_ti),
                ("why", "4.  Woran liegt es?", TH_LTI, None)):
            self.cards[key] = self._work_card(inner, title_, theory, diag)

    def _work_card(self, parent, title_, theory, diag):
        outer = tk.Frame(parent, bg=BORDER)
        outer.pack(fill="x", padx=(0, px(6)), pady=(0, px(10)))
        c = tk.Frame(outer, bg=CARD, padx=px(16), pady=px(10))
        c.pack(fill="both", padx=1, pady=1)
        c.grid_columnconfigure(0, weight=1)
        c.grid_columnconfigure(1, weight=0, minsize=px(440))
        left = tk.Frame(c, bg=CARD)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, px(14)))
        tk.Label(left, text=title_, font=(UI_SEMI, 11), fg=TEXT, bg=CARD,
                 anchor="w").pack(fill="x", pady=(0, px(2)))
        mb = MathBlock(left)
        # Theoriebox
        info = tk.Frame(c, bg="#DDD6FE")
        info.grid(row=0, column=1, sticky="new")
        ib = tk.Frame(info, bg="#F5F3FF", padx=px(12), pady=px(10))
        ib.pack(fill="both", padx=(px(3), 0))
        tk.Label(ib, text="Theorie", font=(UI_SEMI, 10), fg="#5B21B6", bg="#F5F3FF",
                 anchor="w").pack(fill="x")
        tk.Label(ib, text=theory, font=(UI, 10), fg="#334155", bg="#F5F3FF", justify="left",
                 anchor="w", wraplength=px(400)).pack(fill="x", pady=(px(2), 0))
        if diag is not None:
            # Größe in unskalierten Pixeln: matplotlib rechnet die Bildschirm-Skalierung
            # (z. B. 125 %) selbst noch einmal drauf.
            h = 150 if diag is draw_lin else 118
            fig = Figure(figsize=(404 / 96, h / 96), dpi=96, facecolor="#F5F3FF")
            diag(fig)
            can = FigureCanvasTkAgg(fig, master=ib)
            can.get_tk_widget().configure(bg="#F5F3FF", highlightthickness=0)
            can.get_tk_widget().pack(anchor="w", pady=(px(8), 0))
            can.draw()
        return mb

    def _card(self, parent, heading):
        outer = tk.Frame(parent, bg=BORDER)
        outer.pack(fill="x", pady=(0, px(10)))
        c = tk.Frame(outer, bg=CARD, padx=px(14), pady=px(10))
        c.pack(fill="both", padx=1, pady=1)
        tk.Label(c, text=heading, font=(UI_SEMI, 10), fg=TEXT, bg=CARD,
                 anchor="w").pack(fill="x", pady=(0, px(4)))
        return c

    def _key(self, parent, lbl, tpl, kind, r, c):
        font = ("Cambria", 14, "italic") if kind == "var" else \
               (UI, 12) if kind in ("num", "op") else (UI, 10)
        if lbl in ("x( )", "x[ ]", "x′", "x*"):
            font = ("Cambria", 13, "italic")
        KeyButton(parent, lbl, lambda: self.insert(tpl), kind=kind, font=font).grid(
            row=r, column=c, sticky="ew", padx=px(2), pady=px(2))

    # ------------------------------------------------------------- Eingabe
    def _see_insert(self, e):
        try:
            self.tk.call("::tk::EntrySeeInsert", str(e))
        except tk.TclError:
            pass

    def insert(self, tpl):
        e = self.inp.entry
        if "∫" in tpl or "Σ" in tpl:                # Grenzen passend zum Modus
            if self.inp.mode == "d" or "Σ" in tpl:
                tpl = "Σ(-∞; n; ◊)"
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
        self._recalc_job = self.after(600, self.recompute)

    def load_example(self, ex):
        self.inp.var.set(ex[1])
        self.recompute()

    def _wheel(self, e):
        w = e.widget
        while w is not None and not isinstance(w, ScrollFrame):
            w = getattr(w, "master", None)
        if w is not None and e.delta:
            steps = max(1, abs(e.delta) // 120)
            w.scroll(-steps if e.delta > 0 else steps)

    # ------------------------------------------------------------- Rechnen
    def _worker(self):
        """Ein Hintergrund-Thread rechnet nacheinander – immer nur die neueste Anfrage."""
        while True:
            job = self._q_in.get()
            while not self._q_in.empty():
                job = self._q_in.get_nowait()
            if job is None:
                return
            key, ast, mode = job
            try:
                res = check_system(ast, mode)
                res["ok"] = True
            except Exception as ex:                 # pragma: no cover
                res = dict(ok=False, msg=f"Rechnung fehlgeschlagen: {ex}")
            self._q_out.put((key, res))

    def recompute(self):
        if self._recalc_job:
            self.after_cancel(self._recalc_job)
            self._recalc_job = None
        if not self.alive:
            return
        self.inp.refresh()
        ast, mode = self.inp.ast, self.inp.mode
        if ast is None:
            self.status.config(text="Eingabe unvollständig – " + (self.inp.error or ""),
                               fg=R_COL)
            return
        key = (ast, mode)
        if key == self._cur:
            return
        self._cur = key
        yl = "y[n]" if mode == "d" else "y(t)"
        self.head.set([("m", f"${yl}={to_tex(ast, mode)}$")])
        if key in self._cache:
            self._show(self._cache[key])
            return
        self.status.config(text="wird berechnet …", fg=ACCENT)
        self._q_in.put((key, ast, mode))
        if not self._polling:
            self._polling = True
            self.after(60, self._poll)

    def _poll(self):
        if not self.alive:
            return
        try:
            while True:
                key, res = self._q_out.get_nowait()
                self._cache[key] = res
                if key == self._cur:
                    self._show(res)
        except queue.Empty:
            pass
        if self._cur not in self._cache:
            self.after(60, self._poll)
        else:
            self._polling = False

    def _pill(self, p, status, yes, no):
        bg, fg, br = PILL[status]
        text = {"yes": "✓  " + yes, "no": "✗  " + no, "num": "≈  " + yes + " (numerisch)",
                None: "…"}[status]
        p.config(text=text, bg=bg, fg=fg, highlightbackground=br, highlightcolor=br)

    def _show(self, res):
        if not res.get("ok"):
            self.status.config(text=res.get("msg", "Fehler"), fg=R_COL)
            return
        self.status.config(text=f"fertig  ({res['secs']:.1f} s)", fg=OK_COL)
        ls, ts = res["lin"]["status"], res["ti"]["status"]
        self._pill(self.pills[0], ls, "linear", "nichtlinear")
        self._pill(self.pills[1], ts, "zeitinvariant", "zeitvariant")
        if ls in ("yes", "num") and ts in ("yes", "num"):
            self.verdict.config(text="→  LZI-System (LTI)", fg=OK_COL)
        else:
            self.verdict.config(text="→  kein LZI-System", fg=R_COL)
        z = res["zizo"]
        self.cards["zizo"].set(z["items"], accent=OK_COL if z["ok"] else R_COL,
                               box="#ECFDF5" if z["ok"] else "#FEF2F2")
        for key in ("lin", "ti"):
            st = res[key]["status"]
            acc = {"yes": OK_COL, "no": R_COL, "num": WARN_COL}[st]
            box = {"yes": "#ECFDF5", "no": "#FEF2F2", "num": "#FFFBEB"}[st]
            self.cards[key].set(res[key]["items"], accent=acc, box=box)
        self.cards["why"].set(self._why_items(res))

    @staticmethod
    def _why_items(res):
        w, ls, ts = res["why"], res["lin"]["status"], res["ti"]["status"]
        tv = "n" if res["mode"] == "d" else "t"
        items = []
        if ls == "no":
            items.append(("t", "Nicht linear, weil:"))
            items += [("t", "•  " + s) for s in (w["lin_bad"] or [
                "Das Gegenbeispiel oben zeigt LKE ≠ LKA – ein einziges genügt."])]
        else:
            items.append(("t", "Linear, weil x nur „linear“ vorkommt – mit Faktoren "
                               "multipliziert, im Argument verschoben/gestreckt, integriert, "
                               "summiert oder abgeleitet:"))
            items += [("t", "•  " + s) for s in w["lin_ok"]]
            if ls == "num":
                items.append(("t", "•  Hinweis: nur numerisch geprüft, kein allgemeiner "
                                   "Beweis."))
        if ts == "no":
            items.append(("t", "Zeitvariant, weil:"))
            items += [("t", "•  " + s) for s in (w["ti_bad"] or [
                "Das Gegenbeispiel oben zeigt ZVE ≠ ZVA."])]
        else:
            items.append(("t", f"Zeitinvariant, weil x nur als x({tv} − c) vorkommt, "
                               f"Grenzen nur die Form {tv} − c oder ±∞ haben und kein {tv} "
                               "außerhalb von x steht – dann ist es egal, ob man vor oder "
                               "nach dem System verschiebt."))
            if ts == "num":
                items.append(("t", "•  Hinweis: nur numerisch geprüft, kein allgemeiner "
                                   "Beweis."))
        if ls in ("yes", "num") and ts in ("yes", "num"):
            items.append(("r", r"LZI-System   $\Rightarrow\ y=x*h,\quad h=\mathcal{T}\{\delta\}$"))
        return items

    def _quit(self):
        self.alive = False
        self._q_in.put(None)
        try:                                    # alle noch geplanten Timer abbrechen
            for job in self.tk.splitlist(self.tk.call("after", "info")):
                self.after_cancel(job)
        except tk.TclError:
            pass
        self.quit()
        self.destroy()


# --------------------------------------------------------------------------- #
#  Selbsttest:  python lzi_linearitaet_zeitinvarianz.py --test
# --------------------------------------------------------------------------- #
SELFTEST = [
    ("3x(t)", "yes", "yes"), ("x(2t)", "yes", "no"), ("x(t)^2", "no", "yes"),
    ("∫(-∞; t-1; x(τ-2))", "yes", "yes"), ("conj(x[n])^2·e^(jn)", "no", "no"),
    ("x(t)+1", "no", "yes"), ("t·x(t)", "yes", "no"), ("x(-t)", "yes", "no"),
    ("x'(t)", "yes", "yes"), ("x(t)·x(t-1)", "no", "yes"), ("∫(0; t; x(τ))", "yes", "no"),
    ("Σ(-∞; n; x[k])", "yes", "yes"), ("(x[n]+x[n-1])/2", "yes", "yes"),
    ("|x(t)|", "no", "yes"), ("conj(x(t))", "no", "yes"), ("x(t)σ(t)", "yes", "no"),
    ("cos(x(t))", "no", "yes"), ("x(t^2)", "yes", "no"), ("∫(t-1; t; x(τ))", "yes", "yes"),
    ("∫(-∞; t; x(τ)e^(-(t-τ)))", "yes", "yes"), ("x(0)", "yes", "no"),
    ("Σ(n-2; n; x[k])", "yes", "yes"), ("x[2n]", "yes", "no"), ("x[-n]", "yes", "no"),
    ("x(t)·u(t)", "yes", "no"), ("x[n]u[n]+x[n-1]", "yes", "no"), ("x(t)+u(t)", "no", "no"),
    ("x(t)^2·u(t)", "no", "no"), ("∫(-∞; t; x(τ)u(τ))", "yes", "no"), ("u(x(t))", "no", "yes"),
]


def selftest():
    bad = 0
    for txt, el, et in SELFTEST:
        ast, mode = parse(txt)
        r = check_system(ast, mode)
        ok = r["lin"]["status"] == el and r["ti"]["status"] == et
        bad += not ok
        print(f"{'OK  ' if ok else 'FEHL'}  {txt:28s} linear: {r['lin']['status']:4s} "
              f"zeitinvariant: {r['ti']['status']:4s}  ({r['secs']:.1f} s)")
    print("Alle Tests bestanden." if not bad else f"{bad} Test(s) fehlgeschlagen.")
    return bad


def main():
    if "--test" in sys.argv:
        sys.exit(1 if selftest() else 0)
    if not HAVE_SYMPY:
        print("SymPy fehlt:  pip install sympy")
        sys.exit(1)
    if sys.platform == "win32":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    App().mainloop()


if __name__ == "__main__":
    main()
