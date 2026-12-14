@echo off
REM Windows: double-click to start the Ad Targeting app (opens http://localhost:8501)
cd /d "%~dp0"
python -m pip install -q -r app\requirements.txt
python -m streamlit run app\streamlit_app.py
pause
