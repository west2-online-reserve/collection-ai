#!/usr/bin/env bash
# Start Vibe Todo 2.0 from a clean Linux/macOS machine.
# Everything (venv, packages, SQLite file) stays inside this project folder.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND="$ROOT/backend"
VENV="$BACKEND/.venv"
PYTHON="$VENV/bin/python"

cd "$BACKEND"
export PIP_CACHE_DIR="$BACKEND/.pip-cache"
export PIP_DISABLE_PIP_VERSION_CHECK=1

if [ ! -x "$PYTHON" ]; then
  echo "[1/3] Creating an isolated virtual environment in backend/.venv ..."
  if command -v python3.12 >/dev/null 2>&1; then
    python3.12 -m venv "$VENV"
  else
    python3 -m venv "$VENV"
  fi
fi

if ! "$PYTHON" -c "import fastapi, uvicorn, sqlalchemy, pydantic" >/dev/null 2>&1; then
  echo "[2/3] Installing backend dependencies into backend/.venv ..."
  "$PYTHON" -m pip install -r "$BACKEND/requirements.txt"
fi

export PYTHONUTF8=1
echo ""
echo "Vibe Todo 2.0 is starting:"
echo "  Web UI   http://127.0.0.1:8000/"
echo "  Swagger  http://127.0.0.1:8000/docs"
echo "  ReDoc    http://127.0.0.1:8000/redoc"
echo "Press Ctrl+C to stop."
echo ""

exec "$PYTHON" run.py
