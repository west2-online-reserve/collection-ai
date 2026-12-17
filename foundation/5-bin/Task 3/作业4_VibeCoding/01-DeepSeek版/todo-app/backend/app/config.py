"""应用配置：数据库路径、前端构建目录与 CORS 白名单。

所有配置都从环境变量读取（每次调用 ``load_settings`` 时重新读取），
方便测试脚本通过 ``TODO_DB_PATH`` 为单次服务指定独立的 SQLite 文件。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

APP_NAME = "拾光清单 API"
APP_VERSION = "1.0.0"

# backend/app/config.py -> backend/ -> 项目根目录
BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent

#: 默认数据库文件：backend/data/todo.db（不依赖启动时的 cwd）
DEFAULT_DB_PATH = BACKEND_DIR / "data" / "todo.db"
#: 默认前端构建产物目录：frontend/dist
DEFAULT_FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

#: 默认允许的前端本地开发 / 预览来源（Vite dev 5173、vite preview 4173）
DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
)


@dataclass(frozen=True)
class Settings:
    """一次应用实例所使用的配置快照。"""

    db_path: Path
    frontend_dist: Path
    cors_origins: tuple[str, ...]


def _resolve_db_path(raw: str) -> Path:
    """把 ``TODO_DB_PATH`` 解析为绝对的 SQLite 文件路径。"""
    if raw.endswith(("/", os.sep)):
        raise RuntimeError(f"TODO_DB_PATH 必须是 SQLite 文件路径，不能是目录：{raw!r}")
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        # 相对路径按启动进程的当前工作目录解析，方便脚本传 backend/data/xxx.db
        candidate = Path.cwd() / candidate
    candidate = candidate.resolve()
    if candidate.exists() and candidate.is_dir():
        raise RuntimeError(f"TODO_DB_PATH 必须是 SQLite 文件路径，不能是目录：{candidate}")
    return candidate


def _load_cors_origins() -> tuple[str, ...]:
    raw = os.getenv("TODO_CORS_ORIGINS", "").strip()
    if not raw:
        return DEFAULT_CORS_ORIGINS
    # 逗号分隔，去掉空白与末尾斜杠；支持传入 "*" 放开全部来源
    origins = tuple(origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip())
    return origins or DEFAULT_CORS_ORIGINS


def load_settings() -> Settings:
    """读取环境变量并生成配置；默认值始终锚定在项目目录内。"""
    raw_db = os.getenv("TODO_DB_PATH", "").strip()
    db_path = _resolve_db_path(raw_db) if raw_db else DEFAULT_DB_PATH

    # TODO_FRONTEND_DIST 仅用于本地自测 / 特殊部署，覆盖前端构建目录；默认 frontend/dist
    raw_dist = os.getenv("TODO_FRONTEND_DIST", "").strip()
    frontend_dist = Path(raw_dist).expanduser().resolve() if raw_dist else DEFAULT_FRONTEND_DIST

    return Settings(db_path=db_path, frontend_dist=frontend_dist, cors_origins=_load_cors_origins())
