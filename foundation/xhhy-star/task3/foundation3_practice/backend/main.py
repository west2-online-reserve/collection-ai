from contextlib import asynccontextmanager, closing, contextmanager
import json
import os
from pathlib import Path
import sqlite3
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

DB = os.getenv("TODO_DB", Path(__file__).with_name("todos.sqlite3"))


@contextmanager
def database():
    with closing(sqlite3.connect(DB)) as db, db:
        db.row_factory = sqlite3.Row
        yield db


@asynccontextmanager
async def lifespan(app):
    with database() as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS todos (
                id INTEGER PRIMARY KEY,
                title TEXT NOT NULL,
                completed INTEGER NOT NULL DEFAULT 0,
                tags TEXT NOT NULL DEFAULT '[]',
                deleted_at TEXT
            );
            CREATE VIEW IF NOT EXISTS active_todos AS
                SELECT id, title, completed, tags FROM todos WHERE deleted_at IS NULL;
        """)
    yield


app = FastAPI(title="TodoList Practice", lifespan=lifespan)
Tag = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=30, pattern=r"^[^,，]+$")]
TodoId = Annotated[int, Field(gt=0, le=2**63 - 1)]


class Tags(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tags: list[Tag] = Field(default_factory=list, max_length=20)

    @field_validator("tags")
    @classmethod
    def unique(cls, tags):
        return list(dict.fromkeys(tags))


class CreateTodo(Tags):
    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]


class Status(BaseModel):
    model_config = ConfigDict(extra="forbid")
    completed: bool


class UpdateTodo(Tags):
    completed: bool | None = None


def serialize(row):
    if row is None:
        raise HTTPException(404, "事项不存在")
    return dict(row) | {"completed": bool(row["completed"]), "tags": json.loads(row["tags"])}


def find(db, todo_id):
    return serialize(db.execute("SELECT * FROM active_todos WHERE id=?", (todo_id,)).fetchone())


@app.get("/api/health")
def health():
    return {"status": "ok", "project": "foundation3_practice"}


@app.post("/api/todos", status_code=201)
def create(todo: CreateTodo):
    with database() as db:
        cursor = db.execute("INSERT INTO todos(title,tags) VALUES (?,?)",
                            (todo.title, json.dumps(todo.tags)))
        return find(db, cursor.lastrowid)


@app.get("/api/todos")
def listing(page: int = Query(1, ge=1, le=1000000000),
            page_size: int = Query(10, ge=1, le=100),
            completed: bool | None = None, keyword: str = "", tag: str = "",
            id: TodoId | None = None):
    conditions, args = [], []
    if completed is not None:
        conditions.append("completed=?")
        args.append(completed)
    if keyword.strip():
        conditions.append("instr(lower(title), lower(?)) > 0")
        args.append(keyword.strip())
    if tag.strip():
        conditions.append("EXISTS (SELECT 1 FROM json_each(tags) WHERE value=?)")
        args.append(tag.strip())
    if id is not None:
        conditions.append("id=?")
        args.append(id)
    source = " FROM active_todos"
    if conditions:
        source += " WHERE " + " AND ".join(conditions)
    with database() as db:
        db.execute("BEGIN")
        counts = db.execute("SELECT count(*), count(*) FILTER (WHERE completed) FROM active_todos").fetchone()
        total = db.execute("SELECT count(*)" + source, args).fetchone()[0]
        rows = db.execute("SELECT *" + source + " ORDER BY id DESC LIMIT ? OFFSET ?",
                          [*args, page_size, (page - 1) * page_size])
        return {"items": [serialize(row) for row in rows], "total": total, "page": page,
                "page_size": page_size, "all": counts[0], "done": counts[1]}


@app.get("/api/todos/{todo_id}")
def detail(todo_id: TodoId):
    with database() as db:
        return find(db, todo_id)


@app.patch("/api/todos")
def set_all(status: Status):
    with database() as db:
        result = db.execute("UPDATE todos SET completed=? WHERE deleted_at IS NULL AND completed<>?",
                            (status.completed, status.completed))
        return {"affected": result.rowcount}


@app.patch("/api/todos/{todo_id}")
def update(todo_id: TodoId, changes: UpdateTodo):
    fields, args = [], []
    if "tags" in changes.model_fields_set:
        fields.append("tags=?")
        args.append(json.dumps(changes.tags))
    if changes.completed is not None:
        fields.append("completed=?")
        args.append(changes.completed)
    if not fields:
        raise HTTPException(422, "请指定状态或标签")
    with database() as db:
        db.execute("UPDATE todos SET " + ", ".join(fields) + " WHERE deleted_at IS NULL AND id=?",
                   [*args, todo_id])
        return find(db, todo_id)


DELETE_SQL = "UPDATE todos SET deleted_at=CURRENT_TIMESTAMP WHERE deleted_at IS NULL"


@app.delete("/api/todos")
def delete_group(scope: Literal["all", "completed", "pending"]):
    with database() as db:
        if scope == "all":
            result = db.execute(DELETE_SQL)
        else:
            result = db.execute(DELETE_SQL + " AND completed=?", (scope == "completed",))
        return {"affected": result.rowcount}


@app.delete("/api/todos/{todo_id}")
def delete(todo_id: TodoId):
    with database() as db:
        if not db.execute(DELETE_SQL + " AND id=?", (todo_id,)).rowcount:
            raise HTTPException(404, "事项不存在")
        return {"affected": 1}
