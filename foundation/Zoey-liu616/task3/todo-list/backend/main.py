import os
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Path as PathParam, Query
from fastapi.staticfiles import StaticFiles

from .database import DEFAULT_DB, connect, initialize
from .models import (
    Changed, DueReminder, ScheduleTime, Status, StatusUpdate, TagInput, Todo, TodoCreate,
    TodoPage, TodoSettings, TodoSort, TodoView,
)

SQL_NOW = "strftime('%Y-%m-%dT%H:%M:%fZ', 'now')"
TODO_COLUMNS = f"""
    t.id, t.title, t.description, t.completed, t.priority, t.created_at,
    t.due_at, t.reminder_at, t.reminder_enabled,
    CASE WHEN t.completed = 0 AND t.due_at < {SQL_NOW} THEN 1 ELSE 0 END AS overdue
"""
TODO_ORDER = {
    "newest": "t.created_at DESC, t.id DESC",
    "oldest": "t.created_at ASC, t.id ASC",
    "priority_desc": "t.priority DESC, t.id DESC",
    "priority_asc": "t.priority ASC, t.id DESC",
    "due_asc": "t.due_at IS NULL, t.due_at ASC, t.id DESC",
    "due_desc": "t.due_at IS NULL, t.due_at DESC, t.id DESC",
}
TodoId = Annotated[int, PathParam(ge=1, le=2**63 - 1)]


def utc_stamp(value: datetime | None) -> str | None:
    return value.isoformat(timespec="milliseconds").replace("+00:00", "Z") if value else None


def active_filter(status: Status) -> tuple[str, list[int]]:
    if status == "all":
        return "t.deleted_at IS NULL", []
    return "t.deleted_at IS NULL AND t.completed = ?", [int(status == "completed")]


def attach_tags(db, rows) -> list[dict]:
    if not rows:
        return []
    placeholders = ", ".join("?" for _ in rows)
    tags = defaultdict(list)
    for item in db.execute(
        f"""SELECT tt.todo_id, g.name FROM todo_tags AS tt
            JOIN tags AS g ON g.id = tt.tag_id
            WHERE tt.todo_id IN ({placeholders}) ORDER BY g.name""",
        [row["id"] for row in rows],
    ):
        tags[item["todo_id"]].append(item["name"])
    return [dict(row, tags=tags[row["id"]]) for row in rows]


def find_todo(db, todo_id: int) -> dict:
    row = db.execute(
        f"SELECT {TODO_COLUMNS} FROM todos AS t WHERE t.id = ? AND t.deleted_at IS NULL",
        (todo_id,),
    ).fetchone()
    if row is None:
        raise HTTPException(404, "事项不存在或已删除")
    return attach_tags(db, [row])[0]


def replace_tags(db, todo_id: int, tags: list[str]) -> None:
    db.execute("DELETE FROM todo_tags WHERE todo_id = ?", (todo_id,))
    for name in tags:
        db.execute("INSERT INTO tags (name) VALUES (?) ON CONFLICT (name) DO NOTHING", (name,))
        db.execute(
            "INSERT INTO todo_tags (todo_id, tag_id) SELECT ?, id FROM tags WHERE name = ?",
            (todo_id, name),
        )


def create_app(db_path: Path = DEFAULT_DB, *, serve_frontend: bool = False) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app):
        initialize(db_path)
        yield

    app = FastAPI(title="待办清单 API", version="1.0.0", lifespan=lifespan)

    @app.post("/api/todos", response_model=Todo, status_code=201)
    def create_todo(payload: TodoCreate):
        with connect(db_path, write=True) as db:
            result = db.execute(
                """INSERT INTO todos (title, description, priority, due_at, reminder_at, reminder_enabled)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (payload.title, payload.description.strip(), payload.priority, utc_stamp(payload.due_at),
                 utc_stamp(payload.reminder_at), int(payload.reminder_enabled)),
            )
            todo_id = result.lastrowid
            replace_tags(db, todo_id, payload.tags)
            return find_todo(db, todo_id)

    @app.get("/api/todos", response_model=TodoPage)
    def list_todos(
        status: Status = "all",
        view: TodoView = "all",
        sort: TodoSort = "newest",
        day_start: ScheduleTime | None = None,
        day_end: ScheduleTime | None = None,
        q: Annotated[str, Query(max_length=120)] = "",
        tag: Annotated[str, Query(max_length=30)] = "",
        page: Annotated[int, Query(ge=1, le=2**31 - 1)] = 1,
        page_size: Annotated[int, Query(ge=1, le=100)] = 10,
    ):
        where, status_params = active_filter(status)
        params: list[str | int] = list(status_params)
        if (day_start is None) != (day_end is None) or (
            day_start is not None and day_end <= day_start
        ):
            raise HTTPException(422, "今日筛选需要有效且有序的起止时间")
        if view == "important":
            where += " AND t.completed = 0 AND t.priority >= 4"
        elif view in ("today", "upcoming"):
            now = datetime.now(timezone.utc)
            if view == "today":
                start = day_start or now.replace(hour=0, minute=0, second=0, microsecond=0)
                end = day_end or start + timedelta(days=1)
            else:
                start, end = now, now + timedelta(days=7)
            where += " AND t.completed = 0 AND t.due_at >= ? AND t.due_at < ?"
            params.extend([utc_stamp(start), utc_stamp(end)])
        if keyword := q.strip():
            where += " AND (instr(lower(t.title), lower(?)) > 0 OR instr(lower(t.description), lower(?)) > 0)"
            params.extend([keyword, keyword])
        if tag_name := tag.strip():
            where += """ AND EXISTS (
                SELECT 1 FROM todo_tags AS tt JOIN tags AS g ON g.id = tt.tag_id
                WHERE tt.todo_id = t.id AND g.name = ?
            )"""
            params.append(tag_name)
        with connect(db_path) as db:
            total = db.execute(f"SELECT count(*) FROM todos AS t WHERE {where}", params).fetchone()[0]
            rows = db.execute(
                f"""SELECT {TODO_COLUMNS} FROM todos AS t WHERE {where}
                    ORDER BY {TODO_ORDER[sort]} LIMIT ? OFFSET ?""",
                [*params, page_size, (page - 1) * page_size],
            ).fetchall()
            return TodoPage(
                items=attach_tags(db, rows),
                page=page,
                page_size=page_size,
                total=total,
                total_pages=(total + page_size - 1) // page_size,
            )

    @app.post("/api/reminders/due", response_model=list[DueReminder])
    def claim_due_reminders():
        # 读取和登记在同一写事务内，两个标签页不会同时领取同一条提醒。
        with connect(db_path, write=True) as db:
            rows = db.execute(
                f"""SELECT id, title, reminder_at FROM todos
                    WHERE deleted_at IS NULL AND completed = 0 AND reminder_enabled = 1
                      AND reminded_at IS NULL AND reminder_at <= {SQL_NOW}
                    ORDER BY reminder_at, id LIMIT 50"""
            ).fetchall()
            db.executemany(
                f"UPDATE todos SET reminded_at = {SQL_NOW} WHERE id = ?",
                [(row["id"],) for row in rows],
            )
            return [dict(row) for row in rows]

    @app.get("/api/tags", response_model=list[str])
    def list_tags():
        with connect(db_path) as db:
            return [
                row["name"]
                for row in db.execute(
                    """SELECT DISTINCT g.name FROM tags AS g
                       JOIN todo_tags AS tt ON tt.tag_id = g.id
                       JOIN todos AS t ON t.id = tt.todo_id
                       WHERE t.deleted_at IS NULL ORDER BY g.name"""
                )
            ]

    @app.patch("/api/todos/status", response_model=Changed)
    def change_all_statuses(payload: StatusUpdate):
        with connect(db_path, write=True) as db:
            result = db.execute(
                "UPDATE todos SET completed = ? WHERE deleted_at IS NULL AND completed = ?",
                (int(payload.completed), int(not payload.completed)),
            )
            return Changed(affected=result.rowcount)

    @app.delete("/api/todos", response_model=Changed)
    def delete_todos(status: Annotated[Status, Query()]):
        where, params = active_filter(status)
        with connect(db_path, write=True) as db:
            result = db.execute(f"UPDATE todos AS t SET deleted_at = {SQL_NOW} WHERE {where}", params)
            return Changed(affected=result.rowcount)

    @app.get("/api/todos/{todo_id}", response_model=Todo)
    def get_todo(todo_id: TodoId):
        with connect(db_path) as db:
            return find_todo(db, todo_id)

    @app.put("/api/todos/{todo_id}", response_model=Todo)
    def replace_todo(todo_id: TodoId, payload: TodoCreate):
        reminder_at = utc_stamp(payload.reminder_at)
        reminder_enabled = int(payload.reminder_enabled)
        with connect(db_path, write=True) as db:
            result = db.execute(
                """UPDATE todos SET title = ?, description = ?, priority = ?, due_at = ?,
                       reminded_at = CASE WHEN reminder_enabled != ? OR reminder_at IS NOT ?
                                          THEN NULL ELSE reminded_at END,
                       reminder_enabled = ?, reminder_at = ?
                   WHERE id = ? AND deleted_at IS NULL""",
                (payload.title, payload.description.strip(), payload.priority, utc_stamp(payload.due_at),
                 reminder_enabled, reminder_at, reminder_enabled, reminder_at, todo_id),
            )
            if result.rowcount == 0:
                raise HTTPException(404, "事项不存在或已删除")
            replace_tags(db, todo_id, payload.tags)
            return find_todo(db, todo_id)

    @app.patch("/api/todos/{todo_id}/status", response_model=Todo)
    def change_status(todo_id: TodoId, payload: StatusUpdate):
        with connect(db_path, write=True) as db:
            db.execute(
                "UPDATE todos SET completed = ? WHERE id = ? AND deleted_at IS NULL",
                (int(payload.completed), todo_id),
            )
            return find_todo(db, todo_id)

    @app.put("/api/todos/{todo_id}/tags", response_model=Todo)
    def update_tags(todo_id: TodoId, payload: TagInput):
        with connect(db_path, write=True) as db:
            if not db.execute(
                "SELECT 1 FROM todos WHERE id = ? AND deleted_at IS NULL", (todo_id,)
            ).fetchone():
                raise HTTPException(404, "事项不存在或已删除")
            replace_tags(db, todo_id, payload.tags)
            return find_todo(db, todo_id)

    @app.put("/api/todos/{todo_id}/settings", response_model=Todo)
    def update_settings(todo_id: TodoId, payload: TodoSettings):
        with connect(db_path, write=True) as db:
            result = db.execute(
                "UPDATE todos SET priority = ? WHERE id = ? AND deleted_at IS NULL",
                (payload.priority, todo_id),
            )
            if result.rowcount == 0:
                raise HTTPException(404, "事项不存在或已删除")
            replace_tags(db, todo_id, payload.tags)
            return find_todo(db, todo_id)

    @app.delete("/api/todos/{todo_id}", response_model=Changed)
    def delete_todo(todo_id: TodoId):
        with connect(db_path, write=True) as db:
            result = db.execute(
                f"UPDATE todos SET deleted_at = {SQL_NOW} WHERE id = ? AND deleted_at IS NULL",
                (todo_id,),
            )
            if result.rowcount == 0:
                raise HTTPException(404, "事项不存在或已删除")
            return Changed(affected=result.rowcount)

    if serve_frontend:
        dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"
        if (dist / "index.html").is_file():
            app.mount("/", StaticFiles(directory=dist, html=True), name="frontend")
    return app


app = create_app(Path(os.environ.get("TODO_DB_PATH", DEFAULT_DB)), serve_frontend=True)

