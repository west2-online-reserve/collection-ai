"""SQLite 连接、建表与事务管理。"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from .config import get_db_path

SCHEMA = """
CREATE TABLE IF NOT EXISTS todos (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    title       TEXT    NOT NULL CHECK(length(title) > 0),
    description TEXT    NOT NULL DEFAULT '',
    completed   INTEGER NOT NULL DEFAULT 0 CHECK(completed IN (0, 1)),
    tag         TEXT,
    is_deleted  INTEGER NOT NULL DEFAULT 0 CHECK(is_deleted IN (0, 1)),
    created_at  TEXT    NOT NULL,
    updated_at  TEXT    NOT NULL,
    deleted_at  TEXT
);

CREATE INDEX IF NOT EXISTS idx_todos_active_created
    ON todos(created_at DESC, id DESC)
    WHERE is_deleted = 0;

CREATE INDEX IF NOT EXISTS idx_todos_active_status
    ON todos(completed, created_at DESC, id DESC)
    WHERE is_deleted = 0;

CREATE INDEX IF NOT EXISTS idx_todos_active_tag
    ON todos(tag, created_at DESC, id DESC)
    WHERE is_deleted = 0;
"""


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA busy_timeout = 5000")
    return connection


@contextmanager
def transaction(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """打开一个连接；正常结束提交，出错回滚，最后总是关闭。"""
    connection = _connect(db_path or get_db_path())
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def init_db(db_path: Path | None = None) -> None:
    """创建数据表和索引；重复执行是安全的。"""
    with transaction(db_path) as connection:
        connection.executescript(SCHEMA)
