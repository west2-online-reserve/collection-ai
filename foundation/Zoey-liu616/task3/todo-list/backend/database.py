import sqlite3
from contextlib import contextmanager
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parents[1] / "data" / "todos.sqlite3"
PRIORITY_COLUMN = "priority INTEGER NOT NULL DEFAULT 3 CHECK (priority IN (1, 2, 3, 4, 5))"
SCHEDULE_COLUMNS = (
    "due_at TEXT",
    "reminder_at TEXT",
    "reminder_enabled INTEGER NOT NULL DEFAULT 0 CHECK (reminder_enabled IN (0, 1))",
    "reminded_at TEXT",
)
ADDED_TODO_COLUMNS = (PRIORITY_COLUMN, *SCHEDULE_COLUMNS)

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS todos (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    completed INTEGER NOT NULL DEFAULT 0 CHECK (completed IN (0, 1)),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    deleted_at TEXT,
    {", ".join(ADDED_TODO_COLUMNS)}
);

CREATE TABLE IF NOT EXISTS tags (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS todo_tags (
    todo_id INTEGER NOT NULL REFERENCES todos(id),
    tag_id INTEGER NOT NULL REFERENCES tags(id),
    PRIMARY KEY (todo_id, tag_id)
);

CREATE INDEX IF NOT EXISTS active_todos_by_status
ON todos (completed, id) WHERE deleted_at IS NULL;

CREATE INDEX IF NOT EXISTS todo_tags_by_tag ON todo_tags (tag_id, todo_id);
"""


@contextmanager
def connect(path: Path, *, write: bool = False):
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        # 列表、计数和标签读取共享同一个快照。写操作先获取写锁。
        connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        with connection:
            yield connection
    finally:
        connection.close()


def initialize(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with connect(path, write=True) as connection:
        for statement in SCHEMA.strip().split(";"):
            if statement.strip():
                connection.execute(statement)
        columns = {row["name"] for row in connection.execute("PRAGMA table_info(todos)")}
        for column in ADDED_TODO_COLUMNS:
            if column.split(maxsplit=1)[0] not in columns:
                connection.execute(f"ALTER TABLE todos ADD COLUMN {column}")

