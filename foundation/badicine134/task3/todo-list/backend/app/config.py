"""项目路径与可配置项。"""

from __future__ import annotations

import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = BACKEND_DIR.parent
DEFAULT_DB_PATH = BACKEND_DIR / "data" / "todos.db"
FRONTEND_DIST_DIR = PROJECT_DIR / "frontend" / "dist"

# 允许为空字符串；此时回退到默认路径。
DB_PATH_ENV = "TODO_DB_PATH"


def get_db_path() -> Path:
    """返回本次运行使用的 SQLite 文件路径。"""
    raw_path = os.getenv(DB_PATH_ENV, "").strip()
    if not raw_path:
        return DEFAULT_DB_PATH
    return Path(raw_path).expanduser().resolve()
