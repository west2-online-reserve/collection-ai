import json
import os
import sqlite3
from contextlib import asynccontextmanager, contextmanager
from enum import Enum
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Path as IdPath, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints, field_validator

ROOT = Path(__file__).resolve().parents[1]
DATABASE = Path(os.environ.get("TODO_DB_PATH", ROOT / "data" / "todos.sqlite3"))
DIST = ROOT / "frontend" / "dist"


class Status(str, Enum):
    PENDING = "pending"
    COMPLETED = "completed"


Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
Tag = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=32)]
TodoId = Annotated[int, IdPath(ge=1, le=2**63 - 1)]


class TagInput(BaseModel):
    tags: list[Tag] = Field(max_length=20)

    @field_validator("tags")
    @classmethod
    def unique_tags(cls, tags: list[str]) -> list[str]:
        return list(dict.fromkeys(tags))


class TodoInput(TagInput):
    title: Title
    tags: list[Tag] = Field(default_factory=list, max_length=20)


class StatusInput(BaseModel):
    status: Status


class Todo(BaseModel):
    id: int
    title: str
    status: Status
    tags: list[str]


class TodoPage(BaseModel):
    items: list[Todo]
    total: int
    page: int
    page_size: int
    total_pages: int


class ChangeCount(BaseModel):
    affected: int


@contextmanager
def database():
    connection = sqlite3.connect(DATABASE, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    DATABASE.parent.mkdir(parents=True, exist_ok=True)
    with database() as connection:
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS todos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'completed')),
                tags TEXT NOT NULL DEFAULT '[]',
                is_deleted INTEGER NOT NULL DEFAULT 0 CHECK (is_deleted IN (0, 1))
            );
            CREATE INDEX IF NOT EXISTS todos_visible_status
                ON todos (status, id) WHERE is_deleted = 0;
        """)
    yield


app = FastAPI(title="待办事项 API", version="1.0.0", lifespan=lifespan)
COLUMNS = "id, title, status, tags"
VISIBLE = "is_deleted = 0"
NOT_FOUND = {404: {"description": "事项不存在或已删除"}}


def as_todo(row: sqlite3.Row | None) -> Todo:
    if row is None:
        raise HTTPException(status_code=404, detail="事项不存在")
    return Todo(id=row["id"], title=row["title"], status=row["status"], tags=json.loads(row["tags"]))


@app.post("/api/todos", status_code=201, summary="新增待办事项")
def create_todo(todo: TodoInput) -> Todo:
    with database() as connection:
        row = connection.execute(
            f"INSERT INTO todos (title, tags) VALUES (?, ?) RETURNING {COLUMNS}",
            (todo.title, json.dumps(todo.tags, ensure_ascii=False)),
        ).fetchone()
    return as_todo(row)


@app.get("/api/todos", summary="分页查询待办事项")
def list_todos(
    status: Status | None = None,
    keyword: Annotated[str | None, Query(max_length=200)] = None,
    tag: Annotated[str | None, Query(max_length=32)] = None,
    page: Annotated[int, Query(ge=1, le=1_000_000)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 10,
) -> TodoPage:
    conditions = [VISIBLE]
    parameters = []
    if status is not None:
        conditions.append("status = ?")
        parameters.append(status.value)
    if keyword and keyword.strip():
        conditions.append("instr(lower(title), lower(?)) > 0")
        parameters.append(keyword.strip())
    if tag and tag.strip():
        conditions.append("EXISTS (SELECT 1 FROM json_each(todos.tags) WHERE value = ?)")
        parameters.append(tag.strip())
    where = " AND ".join(conditions)
    with database() as connection:
        connection.execute("BEGIN")
        total = connection.execute(f"SELECT COUNT(*) FROM todos WHERE {where}", parameters).fetchone()[0]
        rows = connection.execute(
            f"SELECT {COLUMNS} FROM todos WHERE {where} ORDER BY id DESC LIMIT ? OFFSET ?",
            (*parameters, page_size, (page - 1) * page_size),
        ).fetchall()
    return TodoPage(
        items=[as_todo(row) for row in rows],
        total=total,
        page=page,
        page_size=page_size,
        total_pages=(total + page_size - 1) // page_size,
    )


@app.patch("/api/todos", summary="批量设置事项状态")
def set_all_statuses(update: StatusInput) -> ChangeCount:
    with database() as connection:
        changed = connection.execute(
            f"UPDATE todos SET status = ? WHERE {VISIBLE} AND status <> ?",
            (update.status.value, update.status.value),
        ).rowcount
    return ChangeCount(affected=changed)


@app.delete("/api/todos", summary="批量逻辑删除事项")
def delete_todos(status: Status | None = None) -> ChangeCount:
    where = VISIBLE
    parameters = ()
    if status is not None:
        where += " AND status = ?"
        parameters = (status.value,)
    with database() as connection:
        changed = connection.execute(
            f"UPDATE todos SET is_deleted = 1 WHERE {where}", parameters
        ).rowcount
    return ChangeCount(affected=changed)


@app.get("/api/todos/{todo_id}", summary="根据 ID 查看事项", responses=NOT_FOUND)
def read_todo(todo_id: TodoId) -> Todo:
    with database() as connection:
        row = connection.execute(
            f"SELECT {COLUMNS} FROM todos WHERE id = ? AND {VISIBLE}", (todo_id,)
        ).fetchone()
    return as_todo(row)


@app.patch("/api/todos/{todo_id}", summary="根据 ID 设置事项状态", responses=NOT_FOUND)
def set_status(todo_id: TodoId, update: StatusInput) -> Todo:
    with database() as connection:
        row = connection.execute(
            f"UPDATE todos SET status = ? WHERE id = ? AND {VISIBLE} RETURNING {COLUMNS}",
            (update.status.value, todo_id),
        ).fetchone()
    return as_todo(row)


@app.put("/api/todos/{todo_id}/tags", summary="根据 ID 替换事项标签", responses=NOT_FOUND)
def set_tags(todo_id: TodoId, update: TagInput) -> Todo:
    with database() as connection:
        row = connection.execute(
            f"UPDATE todos SET tags = ? WHERE id = ? AND {VISIBLE} RETURNING {COLUMNS}",
            (json.dumps(update.tags, ensure_ascii=False), todo_id),
        ).fetchone()
    return as_todo(row)


@app.delete("/api/todos/{todo_id}", summary="根据 ID 逻辑删除事项", responses=NOT_FOUND)
def delete_todo(todo_id: TodoId) -> ChangeCount:
    with database() as connection:
        changed = connection.execute(
            f"UPDATE todos SET is_deleted = 1 WHERE id = ? AND {VISIBLE}", (todo_id,)
        ).rowcount
    if not changed:
        raise HTTPException(status_code=404, detail="事项不存在")
    return ChangeCount(affected=changed)


@app.get("/", include_in_schema=False)
def home():
    if not (DIST / "index.html").is_file():
        raise HTTPException(status_code=503, detail="前端尚未构建，请先执行 npm --prefix frontend run build")
    return FileResponse(DIST / "index.html")


app.mount("/assets", StaticFiles(directory=DIST / "assets", check_dir=False), name="assets")
