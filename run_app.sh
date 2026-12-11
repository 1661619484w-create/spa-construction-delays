#!/usr/bin/env bash
# macOS / Linux: bash run_app.sh
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  PY=$(command -v python3.12 || command -v python3.13 || true)
  if [ -z "$PY" ]; then echo "Нужен Python 3.12 или 3.13 (см. docs/HOW_TO_RUN.md)"; exit 1; fi
  "$PY" -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt
fi
.venv/bin/python -m streamlit run app.py
