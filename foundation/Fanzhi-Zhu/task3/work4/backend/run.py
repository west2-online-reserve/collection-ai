"""Convenience launcher: ``python run.py`` from the backend directory."""

from __future__ import annotations

import os

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=os.getenv("TODO_HOST", "127.0.0.1"),
        port=int(os.getenv("TODO_PORT", "8000")),
        reload=os.getenv("TODO_RELOAD", "0") == "1",
    )
