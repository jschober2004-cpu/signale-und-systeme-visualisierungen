@echo off
rem Startet die Startseite der Visualisierungen per Doppelklick (Windows).
rem Beim ersten Start werden die benoetigten Python-Pakete installiert.
cd /d "%~dp0"

rem Python suchen: zuerst den Python-Launcher "py" (auch ohne PATH-Eintrag vorhanden),
rem dann "python". Der leere Platzhalter aus dem Microsoft Store faellt dabei durch.
set "PY="
set "PYW="
py -3 -c "import sys" >nul 2>nul
if not errorlevel 1 (
    set "PY=py -3"
    set "PYW=pyw -3"
) else (
    python -c "import sys" >nul 2>nul
    if not errorlevel 1 (
        set "PY=python"
        set "PYW=pythonw"
    )
)
if not defined PY (
    echo Python wurde nicht gefunden.
    echo Bitte Python 3 von https://www.python.org/downloads/ installieren
    echo und dabei "Add python.exe to PATH" anhaken. Danach diese Datei erneut starten.
    pause
    exit /b 1
)

%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"
if errorlevel 1 (
    echo Diese Python-Version ist zu alt. Benoetigt wird Python 3.10 oder neuer.
    echo Bitte eine aktuelle Version von https://www.python.org/downloads/ installieren.
    pause
    exit /b 1
)

%PY% -c "import tkinter" >nul 2>nul
if errorlevel 1 (
    echo In dieser Python-Installation fehlt tkinter ^(Tcl/Tk^).
    echo Bitte Python von https://www.python.org/downloads/ neu installieren und dabei
    echo "tcl/tk and IDLE" angehakt lassen.
    pause
    exit /b 1
)

%PY% -c "import numpy, matplotlib, scipy, sympy" >nul 2>nul
if errorlevel 1 (
    echo Erster Start: benoetigte Pakete werden installiert ^(dauert einige Minuten^) ...
    %PY% -m pip install --user -r requirements.txt
    if errorlevel 1 (
        echo.
        echo Die Installation ist fehlgeschlagen. Bitte die Meldungen oben pruefen
        echo ^(z. B. Internetverbindung^) und diese Datei erneut starten.
        pause
        exit /b 1
    )
)

start "" %PYW% start.py
