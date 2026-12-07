@echo off
rem Startet die Startseite der Visualisierungen per Doppelklick (Windows).
rem Beim ersten Start werden die benoetigten Python-Pakete installiert.
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo Python wurde nicht gefunden.
    echo Bitte Python 3 von https://www.python.org/downloads/ installieren
    echo und dabei "Add python.exe to PATH" anhaken. Danach diese Datei erneut starten.
    pause
    exit /b 1
)

python -c "import numpy, matplotlib, scipy, sympy" >nul 2>nul
if errorlevel 1 (
    echo Erster Start: benoetigte Pakete werden installiert ...
    python -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Die Installation ist fehlgeschlagen.
        pause
        exit /b 1
    )
)

start "" pythonw start.py
