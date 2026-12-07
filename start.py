"""
Signale und Systeme – Startseite

Startet die einzelnen Visualisierungen, jede in einem eigenen Fenster. Die Startseite bleibt
offen, sodass mehrere Themen gleichzeitig geöffnet sein können:

    VSS   Verschiebung und Skalierung von Signalen     vss_verschiebung_skalierung.py
    LZI   Linearität und Zeitinvarianz                  lzi_linearitaet_zeitinvarianz.py
    FAL   Diskrete Faltung – Faltungssumme (Einstieg)   fal_faltungssumme.py
    FAL   Zeitkontinuierliche Faltung – Faltungsintegral fal_faltungsintegral.py
    FOR   Fourierreihen                                 for_fourierreihen.py

Start:  python start.py
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import tempfile
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

# --------------------------------------------------------------------------- #
#  Design (gleiche Optik wie die Teilprogramme)
# --------------------------------------------------------------------------- #
BG = "#EEF2F7"
CARD = "#FFFFFF"
BORDER = "#E2E8F0"
TEXT = "#0F172A"
MUTED = "#64748B"
ACCENT = "#7C3AED"
OK_COL = "#059669"
R_COL = "#DC2626"

UI = "Segoe UI"
UI_SEMI = "Segoe UI Semibold"

matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [UI, "DejaVu Sans"],
    "mathtext.fontset": "cm",
})

SCALE = 1.0
HERE = Path(__file__).resolve().parent


def px(v: float) -> int:
    return int(round(v * SCALE))


# --------------------------------------------------------------------------- #
#  Themen
# --------------------------------------------------------------------------- #
TOPICS = [
    dict(code="VSS", color="#2563EB", file="vss_verschiebung_skalierung.py",
         title="Verschiebung und Skalierung von Signalen",
         tag=None,
         formula=r"$y(t) = A\,x\!\left(\dfrac{t-t_0}{T}\right) + a_0$",
         text="Ein Signal x(t) als Formel eingeben und verschieben, strecken, stauchen und "
              "spiegeln. Die Formel erscheint in beiden Schreibweisen, Dirac-Impulse mit "
              "richtigem Gewicht."),
    dict(code="LZI", color=ACCENT, file="lzi_linearitaet_zeitinvarianz.py",
         title="Linearität und Zeitinvarianz",
         tag=None,
         formula=r"$\mathcal{T}\{a\,x_1+b\,x_2\}\overset{?}{=}a\,\mathcal{T}\{x_1\}+b\,\mathcal{T}\{x_2\}$",
         text="Systemgleichung eingeben, das Prüfschema wird symbolisch "
              "durchgerechnet: ZIZO, LKE = LKA und ZVE = ZVA, mit Gegenbeispiel und "
              "Begründung, woran es liegt."),
    dict(code="FAL", color="#D97706", file="fal_faltungssumme.py",
         title="Diskrete Faltung – Faltungssumme",
         tag="Einstieg in die Faltung",
         formula=r"$y[n] = \sum_{k=-\infty}^{\infty} x[k]\,h[n-k]$",
         text="Warum man überhaupt faltet: Die Verteilung der Augensumme mehrerer Würfel ist "
              "die Faltung der Einzelverteilungen. Spiegeln, Verschieben, Multiplizieren und "
              "Summieren an einem greifbaren Beispiel."),
    dict(code="FAL", color="#0D9488", file="fal_faltungsintegral.py",
         title="Zeitkontinuierliche Faltung – Faltungsintegral",
         tag=None,
         formula=r"$y(t) = \int_{-\infty}^{\infty} x(\tau)\,h(t-\tau)\,\mathrm{d}\tau$",
         text="Faltung zweier frei eingegebener Signale in sechs Schritten: Spiegeln, "
              "Verschieben, Multiplizieren, Integrieren – jeder Schritt mit eigenem Regler "
              "und Animation."),
    dict(code="FOR", color="#DB2777", file="for_fourierreihen.py",
         title="Fourierreihen",
         tag=None,
         formula=r"$x(t) = \sum_{k=-\infty}^{\infty} X_k\,e^{\mathrm{j}k\omega_0 t}$",
         text="Ein periodisches Signal Summand für Summand aus rotierenden Zeigern aufbauen; "
              "Koeffizienten komplex und reell mit ausführlichem Rechenweg."),
]


# --------------------------------------------------------------------------- #
#  Widgets
# --------------------------------------------------------------------------- #
def round_rect(c, x1, y1, x2, y2, r, **kw):
    pts = [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2,
           x2 - r, y2, x1 + r, y2, x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]
    return c.create_polygon(pts, smooth=True, **kw)


BTN_STYLES = {
    "primary": dict(bg=ACCENT, hover="#6D28D9", down="#5B21B6", fg="#FFFFFF", border=None),
    "ghost":   dict(bg="#FFFFFF", hover="#F5F3FF", down="#EDE9FE", fg="#334155", border="#E2E8F0"),
}


class Button(tk.Canvas):
    """Abgerundete Schaltfläche wie in den Teilprogrammen."""

    def __init__(self, master, text, command, kind="primary", height=36, width=None,
                 font=None, bg=CARD):
        super().__init__(master, height=px(height), bg=bg, highlightthickness=0, cursor="hand2")
        if width:
            self.configure(width=px(width))
        self.kind, self.text, self.command = kind, text, command
        self.font = font or (UI_SEMI, 10)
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
        inside = 0 <= e.x < self.winfo_width() and 0 <= e.y < self.winfo_height()
        self._set("hover" if inside else "bg")
        if inside and self.command:
            self.command()


class ScrollFrame(tk.Frame):
    def __init__(self, master, bg):
        super().__init__(master, bg=bg)
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0, yscrollincrement=px(30))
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


def formula(master, tex, w, h, size=15, bg=CARD):
    """LaTeX-Formel als kleines Bild. Feste Figuren mit dpi 96 und unskalierten Pixeln –
    TkAgg rechnet die Bildschirmskalierung (z. B. 125 %) selbst dazu."""
    fig = Figure(figsize=(w / 96, h / 96), dpi=96, facecolor=bg)
    fig.text(0.02, 0.5, tex, fontsize=size, va="center", ha="left", color=TEXT)
    fc = FigureCanvasTkAgg(fig, master=master)
    wd = fc.get_tk_widget()
    wd.configure(bg=bg, highlightthickness=0)
    fc.draw()
    return wd


# --------------------------------------------------------------------------- #
#  Anwendung
# --------------------------------------------------------------------------- #
class Tile:
    """Eine Themenkarte: Kürzel, Name, Kernformel, kurze Erklärung, Öffnen-Knopf."""

    def __init__(self, app, master, nr, topic):
        self.app, self.topic = app, topic
        self.path = HERE / topic["file"]
        self.proc = None
        self.log = None

        self.frame = tk.Frame(master, bg=CARD, highlightthickness=1,
                              highlightbackground=BORDER, highlightcolor=BORDER)
        self.frame.columnconfigure(1, weight=1)

        # Kürzel
        badge = tk.Canvas(self.frame, width=px(64), height=px(64), bg=CARD, highlightthickness=0)
        round_rect(badge, 2, 2, px(62), px(62), px(14), fill=topic["color"], outline=topic["color"])
        badge.create_text(px(32), px(26), text=topic["code"], fill="white", font=(UI_SEMI, 12))
        badge.create_text(px(32), px(45), text=nr, fill="white", font=(UI, 9))
        badge.grid(row=0, column=0, rowspan=2, sticky="n", padx=(px(18), px(16)), pady=px(16))

        # Name und Erklärung
        head = tk.Frame(self.frame, bg=CARD)
        head.grid(row=0, column=1, sticky="ew", pady=(px(14), 0))
        tk.Label(head, text=topic["title"], font=(UI_SEMI, 14), fg=TEXT, bg=CARD,
                 anchor="w").pack(side="left")
        if topic["tag"]:
            tk.Label(head, text=f"  {topic['tag']}  ", font=(UI, 9),
                     fg="#92400E", bg="#FEF3C7").pack(side="left", padx=px(10))
        self.desc = tk.Label(self.frame, text=topic["text"], font=(UI, 10), fg=MUTED, bg=CARD,
                             anchor="nw", justify="left", wraplength=px(560))
        self.desc.grid(row=1, column=1, sticky="new", pady=(px(4), px(12)))

        # Kernformel
        formula(self.frame, topic["formula"], 340, 62).grid(
            row=0, column=2, rowspan=2, sticky="w", padx=px(12))

        # Öffnen
        right = tk.Frame(self.frame, bg=CARD)
        right.grid(row=0, column=3, rowspan=2, sticky="e", padx=(px(8), px(20)))
        self.btn = Button(right, "Öffnen", self.open, width=130)
        self.btn.pack()
        self.status = tk.Label(right, text="", font=(UI, 9), fg=MUTED, bg=CARD)
        self.status.pack(pady=(px(4), 0))
        if not self.path.exists():
            self.status.configure(text=f"{topic['file']} fehlt", fg=R_COL)

        # ganze Karte anklickbar, Rahmen beim Überfahren in der Themenfarbe
        for w in (self.frame, badge, head, self.desc, *head.winfo_children()):
            w.bind("<Enter>", lambda e: self.frame.configure(highlightbackground=topic["color"]))
            w.bind("<Leave>", lambda e: self.frame.configure(highlightbackground=BORDER))
            w.bind("<Button-1>", lambda e: self.open())
            w.configure(cursor="hand2")

    def open(self):
        if not self.path.exists():
            messagebox.showerror("Datei fehlt", f"{self.topic['file']} wurde nicht gefunden.",
                                 parent=self.app)
            return
        if self.proc and self.proc.poll() is None:
            self.status.configure(text="ist schon geöffnet", fg=MUTED)
            self.app.after(1500, self.refresh)
            return
        self.log = tempfile.TemporaryFile()
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
        self.proc = subprocess.Popen([sys.executable, str(self.path)], cwd=str(HERE),
                                     stdout=subprocess.DEVNULL, stderr=self.log,
                                     creationflags=flags)
        self.status.configure(text="wird gestartet …", fg=MUTED)
        self.app.after(2500, self.refresh)

    def refresh(self):
        if self.proc is None:
            return
        code = self.proc.poll()
        if code is None:
            self.status.configure(text="● geöffnet", fg=OK_COL)
            return
        self.proc = None
        self.log.seek(0)
        err = self.log.read().decode("utf-8", "replace").strip().splitlines()[-12:]
        if code != 0 and any("Error" in line for line in err):
            self.status.configure(text="mit Fehler beendet", fg=R_COL)
            messagebox.showerror(self.topic["title"],
                                 "Das Programm wurde mit einem Fehler beendet:\n\n"
                                 + "\n".join(err), parent=self.app)
        else:
            self.status.configure(text="")
        self.log.close()
        self.log = None


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        global SCALE
        SCALE = max(1.0, self.winfo_fpixels("1i") / 96.0)
        self.title("Signale und Systeme – Visualisierungen")
        self.configure(bg=BG)
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w, h = min(px(1240), sw - 40), min(px(860), sh - 80)
        self.geometry(f"{w}x{h}+{(sw - w) // 2}+{max(10, (sh - h) // 2 - 30)}")
        self.minsize(px(900), px(500))

        st = ttk.Style(self)
        st.theme_use("clam")
        st.layout("Slim.Vertical.TScrollbar", [
            ("Vertical.Scrollbar.trough", {"sticky": "ns", "children": [
                ("Vertical.Scrollbar.thumb", {"expand": "1", "sticky": "nswe"})]})])
        st.configure("Slim.Vertical.TScrollbar", gripcount=0, background="#CBD5E1",
                     darkcolor="#CBD5E1", lightcolor="#CBD5E1", troughcolor=BG,
                     bordercolor=BG, relief="flat", width=px(10))

        self._build()
        self.bind_all("<MouseWheel>", lambda e: self.sheet.scroll(-1 if e.delta > 0 else 1))
        self.protocol("WM_DELETE_WINDOW", self._quit)
        self.after(1000, self._poll)

    def _build(self):
        # Kopfzeile ---------------------------------------------------------
        hdr = tk.Frame(self, bg=CARD)
        hdr.pack(fill="x")
        tk.Frame(self, bg=BORDER, height=1).pack(fill="x")
        logo = tk.Canvas(hdr, width=px(46), height=px(46), bg=CARD, highlightthickness=0)
        round_rect(logo, 2, 2, px(44), px(44), px(12), fill=ACCENT, outline=ACCENT)
        logo.create_text(px(23), px(24), text="S", fill="white", font=("Cambria", 22, "italic"))
        logo.pack(side="left", padx=(px(20), px(12)), pady=px(12))
        tt = tk.Frame(hdr, bg=CARD)
        tt.pack(side="left")
        tk.Label(tt, text="Signale und Systeme", font=(UI_SEMI, 18), fg=TEXT, bg=CARD,
                 anchor="w").pack(fill="x")
        tk.Label(tt, text="Interaktive Visualisierungen  ·  Signale als Formel eingeben und Schritt für Schritt nachvollziehen",
                 font=(UI, 10), fg=MUTED, bg=CARD, anchor="w").pack(fill="x")

        # Inhalt --------------------------------------------------------------
        self.sheet = ScrollFrame(self, bg=BG)
        self.sheet.pack(fill="both", expand=True, padx=(px(24), px(8)), pady=(px(6), 0))
        inner = self.sheet.inner

        intro = tk.Frame(inner, bg=BG)
        intro.pack(fill="x", padx=(0, px(14)), pady=(px(10), px(4)))
        tk.Label(intro, text="Themen", font=(UI_SEMI, 13), fg=TEXT, bg=BG,
                 anchor="w").pack(fill="x")
        tk.Label(intro, text="Thema wählen – es öffnet sich in einem eigenen Fenster, die "
                             "Startseite bleibt offen. Mehrere Themen können gleichzeitig "
                             "geöffnet sein.",
                 font=(UI, 10), fg=MUTED, bg=BG, anchor="w", justify="left").pack(fill="x")

        nrs = ["1", "2", "3a", "3b", "4"]
        self.tiles = []
        for nr, topic in zip(nrs, TOPICS):
            t = Tile(self, inner, nr, topic)
            t.frame.pack(fill="x", padx=(0, px(14)), pady=px(5))
            self.tiles.append(t)

        tk.Label(inner, text="Weitere Themen folgen.", font=(UI, 10),
                 fg=MUTED, bg=BG, anchor="w").pack(fill="x", pady=(px(10), px(18)))

    def _poll(self):
        for t in self.tiles:
            if t.proc is not None and t.proc.poll() is not None:
                t.refresh()
        self.after(1000, self._poll)

    def _quit(self):
        # geöffnete Themenfenster laufen weiter – sie sind eigene Programme
        self.destroy()


def main():
    if sys.platform == "win32":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    os.chdir(HERE)
    App().mainloop()


if __name__ == "__main__":
    main()
