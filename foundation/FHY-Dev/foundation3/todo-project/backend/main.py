from datetime import datetime
from typing import List, Literal, Optional

from fastapi import FastAPI, Depends, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from fastapi.encoders import jsonable_encoder
from starlette.exceptions import HTTPException as StarletteHTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import create_engine, Column, Integer, String, Boolean, DateTime, Text, or_
from sqlalchemy.orm import declarative_base, sessionmaker, Session

DATABASE_URL = "sqlite:///./todo.db"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False}
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()


class Todo(Base):
    __tablename__ = "todos"

    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(200), nullable=False)
    description = Column(Text, default="")
    completed = Column(Boolean, default=False, index=True)

    # 标签使用逗号包裹存储，例如：",学习,紧急,"
    tags = Column(String(500), default="")

    # 逻辑删除标记
    is_deleted = Column(Boolean, default=False, index=True)

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def normalize_tags(tags: List[str]) -> str:
    result = []
    for tag in tags:
        tag = (tag or "").strip()
        if tag and tag not in result:
            result.append(tag)
    return f",{','.join(result)}," if result else ""


def ok(data=None, message="success"):
    return {"code": 0, "message": message, "data": data}


def page_result(items, total, page, page_size):
    pages = (total + page_size - 1) // page_size if total else 0
    return {
        "items": items,
        "total": total,
        "page": page,
        "page_size": page_size,
        "pages": pages,
    }


class TodoCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    description: Optional[str] = ""
    tags: List[str] = Field(default_factory=list)


class TodoTagsUpdate(BaseModel):
    tags: List[str] = Field(default_factory=list)


class TodoOut(BaseModel):
    id: int
    title: str
    description: Optional[str] = ""
    completed: bool
    tags: List[str] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)

    @field_validator("tags", mode="before")
    @classmethod
    def parse_tags(cls, v):
        if isinstance(v, str):
            return [x.strip() for x in v.split(",") if x.strip()]
        return v or []


def to_out(todo: Todo) -> dict:
    return TodoOut.model_validate(todo).model_dump(mode="json")


def get_active_todo(db: Session, todo_id: int) -> Todo:
    todo = db.query(Todo).filter(
        Todo.id == todo_id,
        Todo.is_deleted == False
    ).first()
    if not todo:
        raise HTTPException(status_code=404, detail="待办事项不存在或已删除")
    return todo


app = FastAPI(
    title="TODO LIST API",
    version="1.0.0",
    description="支持逻辑删除、分页、关键字搜索、标签筛选的待办事项 API"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "code": exc.status_code,
            "message": str(exc.detail),
            "data": None,
        },
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "code": 422,
            "message": "参数校验失败",
            "data": jsonable_encoder(exc.errors()),
        },
    )


# ==================== 增 ====================

@app.post("/api/todos", summary="添加一条新的待办事项")
def create_todo(payload: TodoCreate, db: Session = Depends(get_db)):
    title = payload.title.strip()
    if not title:
        raise HTTPException(status_code=400, detail="标题不能为空")

    todo = Todo(
        title=title,
        description=payload.description or "",
        tags=normalize_tags(payload.tags),
    )
    db.add(todo)
    db.commit()
    db.refresh(todo)
    return ok(to_out(todo), "创建成功")


# ==================== 查 ====================

@app.get("/api/todos", summary="查看所有已完成/待办/所有事项（分页）")
def list_todos(
    status: Literal["all", "completed", "pending"] = Query("all"),
    page: int = Query(1, ge=1),
    page_size: int = Query(10, ge=1, le=100),
    db: Session = Depends(get_db),
):
    query = db.query(Todo).filter(Todo.is_deleted == False)

    if status == "completed":
        query = query.filter(Todo.completed == True)
    elif status == "pending":
        query = query.filter(Todo.completed == False)

    total = query.count()
    items = (
        query.order_by(Todo.created_at.desc(), Todo.id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )

    return ok(page_result([to_out(i) for i in items], total, page, page_size))


@app.get("/api/todos/search", summary="输入关键字查询事项（分页）")
def search_todos(
    keyword: str = Query(..., min_length=1),
    page: int = Query(1, ge=1),
    page_size: int = Query(10, ge=1, le=100),
    db: Session = Depends(get_db),
):
    like = f"%{keyword}%"
    query = db.query(Todo).filter(
        Todo.is_deleted == False,
        or_(
            Todo.title.like(like),
            Todo.description.like(like),
        ),
    )

    total = query.count()
    items = (
        query.order_by(Todo.created_at.desc(), Todo.id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )

    return ok(page_result([to_out(i) for i in items], total, page, page_size))


@app.get("/api/todos/tag/{tag}", summary="根据标签筛选相关事项（分页）")
def list_todos_by_tag(
    tag: str,
    page: int = Query(1, ge=1),
    page_size: int = Query(10, ge=1, le=100),
    db: Session = Depends(get_db),
):
    query = db.query(Todo).filter(
        Todo.is_deleted == False,
        Todo.tags.like(f"%,{tag},%"),
    )

    total = query.count()
    items = (
        query.order_by(Todo.created_at.desc(), Todo.id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )

    return ok(page_result([to_out(i) for i in items], total, page, page_size))


@app.get("/api/todos/{todo_id}", summary="通过 id 查询事项")
def get_todo(todo_id: int, db: Session = Depends(get_db)):
    todo = get_active_todo(db, todo_id)
    return ok(to_out(todo))


# ==================== 改 ====================

@app.patch("/api/todos/complete-all", summary="将所有待办事项设置为已完成")
def complete_all_todos(db: Session = Depends(get_db)):
    count = (
        db.query(Todo)
        .filter(Todo.is_deleted == False, Todo.completed == False)
        .update(
            {Todo.completed: True, Todo.updated_at: datetime.utcnow()},
            synchronize_session=False,
        )
    )
    db.commit()
    return ok({"updated": count}, "已将所有待办事项设为完成")


@app.patch("/api/todos/pending-all", summary="将所有已完成事项设置为待办")
def pending_all_todos(db: Session = Depends(get_db)):
    count = (
        db.query(Todo)
        .filter(Todo.is_deleted == False, Todo.completed == True)
        .update(
            {Todo.completed: False, Todo.updated_at: datetime.utcnow()},
            synchronize_session=False,
        )
    )
    db.commit()
    return ok({"updated": count}, "已将所有已完成事项设为待办")


@app.patch("/api/todos/{todo_id}/complete", summary="将一条待办事项设置为已完成")
def complete_todo(todo_id: int, db: Session = Depends(get_db)):
    todo = get_active_todo(db, todo_id)
    todo.completed = True
    todo.updated_at = datetime.utcnow()
    db.commit()
    db.refresh(todo)
    return ok(to_out(todo), "已设为完成")


@app.patch("/api/todos/{todo_id}/pending", summary="将一条已完成事项设置为待办")
def pending_todo(todo_id: int, db: Session = Depends(get_db)):
    todo = get_active_todo(db, todo_id)
    todo.completed = False
    todo.updated_at = datetime.utcnow()
    db.commit()
    db.refresh(todo)
    return ok(to_out(todo), "已设为待办")


@app.put("/api/todos/{todo_id}/tags", summary="为待办事项打上/修改标签")
def update_todo_tags(
    todo_id: int,
    payload: TodoTagsUpdate,
    db: Session = Depends(get_db),
):
    todo = get_active_todo(db, todo_id)
    todo.tags = normalize_tags(payload.tags)
    todo.updated_at = datetime.utcnow()
    db.commit()
    db.refresh(todo)
    return ok(to_out(todo), "标签已更新")


# ==================== 删：逻辑删除 ====================

@app.delete("/api/todos/completed", summary="逻辑删除所有已完成事项")
def delete_completed_todos(db: Session = Depends(get_db)):
    count = (
        db.query(Todo)
        .filter(Todo.is_deleted == False, Todo.completed == True)
        .update(
            {Todo.is_deleted: True, Todo.updated_at: datetime.utcnow()},
            synchronize_session=False,
        )
    )
    db.commit()
    return ok({"deleted": count}, "已逻辑删除所有已完成事项")


@app.delete("/api/todos/pending", summary="逻辑删除所有待办事项")
def delete_pending_todos(db: Session = Depends(get_db)):
    count = (
        db.query(Todo)
        .filter(Todo.is_deleted == False, Todo.completed == False)
        .update(
            {Todo.is_deleted: True, Todo.updated_at: datetime.utcnow()},
            synchronize_session=False,
        )
    )
    db.commit()
    return ok({"deleted": count}, "已逻辑删除所有待办事项")


@app.delete("/api/todos", summary="逻辑删除所有事项")
def delete_all_todos(db: Session = Depends(get_db)):
    count = (
        db.query(Todo)
        .filter(Todo.is_deleted == False)
        .update(
            {Todo.is_deleted: True, Todo.updated_at: datetime.utcnow()},
            synchronize_session=False,
        )
    )
    db.commit()
    return ok({"deleted": count}, "已逻辑删除所有事项")


@app.delete("/api/todos/{todo_id}", summary="逻辑删除一条事项")
def delete_todo(todo_id: int, db: Session = Depends(get_db)):
    todo = get_active_todo(db, todo_id)
    todo.is_deleted = True
    todo.updated_at = datetime.utcnow()
    db.commit()
    return ok({"deleted_id": todo_id}, "已逻辑删除")