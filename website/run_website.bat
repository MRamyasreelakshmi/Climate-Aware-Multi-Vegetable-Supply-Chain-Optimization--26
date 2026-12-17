@echo off
title VegNex Dashboard Launcher
echo ========================================================
echo Starting VegNex Perishable Supply Chain Dashboard...
echo ========================================================

cd /d "%~dp0"

IF EXIST "..\venv\Scripts\streamlit.exe" (
    "..\venv\Scripts\streamlit.exe" run dashboard.py
) ELSE IF EXIST "venv\Scripts\streamlit.exe" (
    "venv\Scripts\streamlit.exe" run dashboard.py
) ELSE IF EXIST "..\vegplan_service\vegplan\venv\Scripts\streamlit.exe" (
    "..\vegplan_service\vegplan\venv\Scripts\streamlit.exe" run dashboard.py
) ELSE (
    streamlit run dashboard.py
)

pause
