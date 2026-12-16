#!/usr/bin/env bash
# macOS/Linux: ./run_app.sh  -> starts the Ad Targeting app at http://localhost:8501
cd "$(dirname "$0")"
python3 -m pip install -q -r app/requirements.txt
python3 -m streamlit run app/streamlit_app.py
