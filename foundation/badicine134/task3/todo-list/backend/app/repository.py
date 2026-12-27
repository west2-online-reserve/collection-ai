"""待办事项的数据访问层。

这里刻意不提供物理删除语句：删除只会把 is_deleted 置为 1。
所有读取和修改都从 ``is_deleted = 0`` 开始拼接条件。
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from typing import Any

from .database import transaction
from .schemas import TodoStatusFilter

PUBLIC_COLUMNS = "id, title, description, completed, tag, created_at, updated_at"


def _utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def _row_to_todo(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "title": row["title"],
        "description": row["description"],
        "completed": bool(row["completed"]),
        "tag": row["tag"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def _escape_like(value: str) -> str:
    """让 %、_ 和反斜杠在 LIKE 中按普通字符匹配。"""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _build_filters(
    status: TodoStatusFilter,
    keyword: str | None,
    tag: str | None,
) -> tuple[str, list[Any]]:
    clauses = ["is_deleted = 0"]
    params: list[Any] = []

    if status is TodoStatusFilter.pending:
        clauses.append("completed = 0")
    elif status is TodoStatusFilter.completed:
        clauses.append("completed = 1")

    cleaned_keyword = (keyword or "").strip()
    if cleaned_keyword:
        pattern = f"%{_escape_like(cleaned_keyword)}%"
        clauses.append("(title LIKE ? ESCAPE '\\' OR description LIKE ? ESCAPE '\\')")
        params.extend([pattern, pattern])

    cleaned_tag = (tag or "").strip()
    if cleaned_tag:
        clauses.append("tag = ?")
        params.append(cleaned_tag)

    return "WHERE " + " AND ".join(clauses), params


def create_todo(title: str, description: str, tag: str | None) -> dict[str, Any]:
    now = _utc_now()
    with transaction() as connection:
        cursor = connection.execute(
            """
            INSERT INTO todos (title, description, completed, tag, created_at, updated_at)
            VALUES (?, ?, 0, ?, ?, ?)
            """,
            (title, description, tag, now, now),
        )
        row = connection.execute(
            f"SELECT {PUBLIC_COLUMNS} FROM todos WHERE id = ? AND is_deleted = 0",
            (cursor.lastrowid,),
        ).fetchone()
    assert row is not None
    return _row_to_todo(row)


def get_todo(todo_id: int) -> dict[str, Any] | None:
    with transaction() as connection:
        row = connection.execute(
            f"SELECT {PUBLIC_COLUMNS} FROM todos WHERE id = ? AND is_deleted = 0",
            (todo_id,),
        ).fetchone()
    return _row_to_todo(row) if row is not None else None


def list_todos(
    status: TodoStatusFilter,
    keyword: str | None,
    tag: str | None,
    page: int,
    page_size: int,
) -> dict[str, Any]:
    where_sql, params = _build_filters(status, keyword, tag)
    offset = (page - 1) * page_size

    with transaction() as connection:
        total = connection.execute(
            f"SELECT COUNT(*) FROM todos {where_sql}", params
        ).fetchone()[0]

        rows: list[sqlite3.Row] = []
        # 页码可能非常大；超出范围时直接返回空列表，避免把过大的 OFFSET 交给 SQLite。
        if offset < total:
            rows = connection.execute(
                f"""
                SELECT {PUBLIC_COLUMNS}
                FROM todos
                {where_sql}
                ORDER BY created_at DESC, id DESC
                LIMIT ? OFFSET ?
                """,
                [*params, page_size, offset],
            ).fetchall()

    return {
        "items": [_row_to_todo(row) for row in rows],
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": (total + page_size - 1) // page_size,
    }


def set_status(todo_id: int, completed: bool) -> dict[str, Any] | None:
    target = 1 if completed else 0
    now = _utc_now()
    with transaction() as connection:
        connection.execute(
            """
            UPDATE todos
            SET completed = ?, updated_at = ?
            WHERE id = ? AND is_deleted = 0 AND completed <> ?
            """,
            (target, now, todo_id, target),
        )
        row = connection.execute(
            f"SELECT {PUBLIC_COLUMNS} FROM todos WHERE id = ? AND is_deleted = 0",
            (todo_id,),
        ).fetchone()
    return _row_to_todo(row) if row is not None else None


def set_all_status(completed: bool) -> int:
    target = 1 if completed else 0
    now = _utc_now()
    with transaction() as connection:
        cursor = connection.execute(
            """
            UPDATE todos
            SET completed = ?, updated_at = ?
            WHERE is_deleted = 0 AND completed <> ?
            """,
            (target, now, target),
        )
        return cursor.rowcount


def set_tag(todo_id: int, tag: str | None) -> dict[str, Any] | None:
    now = _utc_now()
    with transaction() as connection:
        connection.execute(
            """
            UPDATE todos
            SET tag = ?, updated_at = ?
            WHERE id = ? AND is_deleted = 0
            """,
            (tag, now, todo_id),
        )
        row = connection.execute(
            f"SELECT {PUBLIC_COLUMNS} FROM todos WHERE id = ? AND is_deleted = 0",
            (todo_id,),
        ).fetchone()
    return _row_to_todo(row) if row is not None else None


def list_tags() -> list[dict[str, Any]]:
    with transaction() as connection:
        rows = connection.execute(
            """
            SELECT tag AS name, COUNT(*) AS count
            FROM todos
            WHERE is_deleted = 0 AND tag IS NOT NULL
            GROUP BY tag
            ORDER BY count DESC, name ASC
            """
        ).fetchall()
    return [{"name": row["name"], "count": row["count"]} for row in rows]


def delete_todo(todo_id: int) -> bool:
    now = _utc_now()
    with transaction() as connection:
        cursor = connection.execute(
            """
            UPDATE todos
            SET is_deleted = 1, deleted_at = ?, updated_at = ?
            WHERE id = ? AND is_deleted = 0
            """,
            (now, now, todo_id),
        )
        return cursor.rowcount > 0


def delete_todos(status: TodoStatusFilter) -> int:
    clauses = ["is_deleted = 0"]
    if status is TodoStatusFilter.pending:
        clauses.append("completed = 0")
    elif status is TodoStatusFilter.completed:
        clauses.append("completed = 1")

    now = _utc_now()
    where_sql = " AND ".join(clauses)
    with transaction() as connection:
        cursor = connection.execute(
            f"""
            UPDATE todos
            SET is_deleted = 1, deleted_at = ?, updated_at = ?
            WHERE {where_sql}
            """,
            (now, now),
        )
        return cursor.rowcount
