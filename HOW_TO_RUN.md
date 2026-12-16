# DataVolt dashboard: how to run (Windows)

1. Install Python 3.10+ (tick "Add Python to PATH").
2. Open Command Prompt inside this folder (type `cmd` in the folder address bar).
3. Install once:      pip install -r requirements.txt
4. Run:               streamlit run app.py
5. The browser opens at http://localhost:8501. Stop with Ctrl+C.

Folder: app.py, requirements.txt, data/cells.csv (precomputed predictions), data/thresholds.json.
No TensorFlow needed: all model outputs are precomputed.
Online option: push this folder to a PRIVATE GitHub repo, then share.streamlit.io -> New app -> pick app.py.
Do NOT add the TIA yaml (military/nuclear rules are internal use only).
