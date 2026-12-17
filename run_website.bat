@echo off
title VegNex Dashboard Launcher
echo ========================================================
echo Starting VegNex Supply Chain Optimization Platform...
echo ========================================================

cd /d "%~dp0\website"

IF EXIST "..\.venv\Scripts\streamlit.exe" (
    "..\.venv\Scripts\streamlit.exe" run dashboard.py --server.port 8501 --server.address localhost
) ELSE IF EXIST "..\venv\Scripts\streamlit.exe" (
    "..\venv\Scripts\streamlit.exe" run dashboard.py --server.port 8501 --server.address localhost
) ELSE (
    streamlit run dashboard.py --server.port 8501 --server.address localhost
)

pause
