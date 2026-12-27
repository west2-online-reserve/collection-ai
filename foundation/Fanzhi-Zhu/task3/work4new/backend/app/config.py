"""Application configuration.

All defaults point inside this project so that running the app never writes to
the user's global environment.
"""

from __future__ import annotations

import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = BACKEND_DIR.parent
DATA_DIR = BACKEND_DIR / "data"
DEFAULT_DB_PATH = DATA_DIR / "todo.db"

DATA_DIR.mkdir(parents=True, exist_ok=True)

DATABASE_URL = os.getenv(
    "TODO_DATABASE_URL",
    f"sqlite:///{DEFAULT_DB_PATH.as_posix()}",
)

APP_NAME = "Vibe Todo 2.0 API"
APP_VERSION = "2.0.0"
API_PREFIX = "/api/v1"

# Local development origins. Add more through a comma-separated env var when
# you deploy the frontend separately.
_DEFAULT_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173"
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("TODO_CORS_ORIGINS", _DEFAULT_ORIGINS).split(",")
    if origin.strip()
]

FRONTEND_DIR = PROJECT_DIR / "frontend"
FRONTEND_DIST = FRONTEND_DIR / "dist"
