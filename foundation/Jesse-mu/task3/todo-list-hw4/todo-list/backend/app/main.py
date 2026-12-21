"""TODO LIST API —— FastAPI 路由。

统一返回格式：{"code": 0, "message": "success", "data": ...}
"""
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Query, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlmodel import Session
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import services
from .database import BASE_DIR, get_session, init_db
from .models import TodoState
from .schemas import (
    Affected,
    ApiResponse,
    Page,
    TodoCreate,
    TodoRead,
    TodoTagsUpdate,
    TodoUpdate,
)

FRONTEND_DIR = BASE_DIR / "frontend"


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="TODO LIST API",
    description="Foundation 3 作业 4：FastAPI + SQLite + Vue3 的 TODO LIST，支持分页、关键字、标签筛选和逻辑删除。",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def ok(data=None, message: str = "success") -> ApiResponse:
    return ApiResponse(code=0, message=message, data=data)


def fail(http_status: int, message: str, data=None) -> JSONResponse:
    return JSONResponse(
        status_code=http_status,
        content=jsonable_encoder({"code": http_status, "message": message, "data": data}),
    )


@app.exception_handler(services.TodoNotFound)
async def todo_not_found_handler(request: Request, exc: services.TodoNotFound):
    return fail(status.HTTP_404_NOT_FOUND, f"事项 {exc.args[0]} 不存在或已被删除")


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    return fail(exc.status_code, str(exc.detail))


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    return fail(422, "请求参数不合法", jsonable_encoder(exc.errors()))


# ---------------- 前端静态页面 ----------------
@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


# ---------------- 系统 ----------------
@app.get("/api/health", response_model=ApiResponse[dict[str, str]], tags=["系统"])
def health():
    return ok({"status": "ok"})


# ---------------- 增 ----------------
@app.post(
    "/api/todos",
    response_model=ApiResponse[TodoRead],
    status_code=status.HTTP_201_CREATED,
    tags=["增"],
    summary="添加一条新的待办事项",
)
def create_todo(payload: TodoCreate, session: Session = Depends(get_session)):
    return ok(services.create(session, payload), "created")


# ---------------- 改（批量路径放在 /{todo_id} 之前注册，避免被当成 id） ----------------
@app.patch("/api/todos/complete", response_model=ApiResponse[Affected], tags=["改"], summary="将所有待办事项设置为已完成")
def complete_all(session: Session = Depends(get_session)):
    n = services.set_state_many(session, TodoState.TODO, TodoState.DONE)
    return ok(Affected(affected=n), "all todo items marked as done")


@app.patch("/api/todos/reopen", response_model=ApiResponse[Affected], tags=["改"], summary="将所有已完成事项设置为待办")
def reopen_all(session: Session = Depends(get_session)):
    n = services.set_state_many(session, TodoState.DONE, TodoState.TODO)
    return ok(Affected(affected=n), "all done items marked as todo")


@app.patch("/api/todos/{todo_id}/complete", response_model=ApiResponse[TodoRead], tags=["改"], summary="将一条待办事项设置为已完成（按 id）")
def complete_one(todo_id: int, session: Session = Depends(get_session)):
    return ok(services.set_state_one(session, todo_id, TodoState.DONE), "marked as done")


@app.patch("/api/todos/{todo_id}/reopen", response_model=ApiResponse[TodoRead], tags=["改"], summary="将一条已完成事项设置为待办（按 id）")
def reopen_one(todo_id: int, session: Session = Depends(get_session)):
    return ok(services.set_state_one(session, todo_id, TodoState.TODO), "marked as todo")


@app.put("/api/todos/{todo_id}/tags", response_model=ApiResponse[TodoRead], tags=["改"], summary="为一条事项打上 / 修改标签（按 id，整体覆盖）")
def update_tags(todo_id: int, payload: TodoTagsUpdate, session: Session = Depends(get_session)):
    return ok(services.set_tags(session, todo_id, payload.tags), "tags updated")


@app.patch("/api/todos/{todo_id}", response_model=ApiResponse[TodoRead], tags=["改"], summary="修改一条事项的标题 / 描述（按 id）")
def update_todo(todo_id: int, payload: TodoUpdate, session: Session = Depends(get_session)):
    return ok(services.update_content(session, todo_id, payload), "updated")


# ---------------- 查 ----------------
@app.get("/api/todos", response_model=ApiResponse[Page[TodoRead]], tags=["查"], summary="分页查看所有 / 待办 / 已完成事项，可按关键字、标签筛选")
def list_todos(
    state: TodoState | None = Query(default=None, description="todo=待办，done=已完成，不传=全部"),
    keyword: str | None = Query(default=None, description="按标题或描述关键字模糊查询"),
    tag: str | None = Query(default=None, description="按标签精确筛选"),
    page: int = Query(default=1, ge=1, description="页码，从 1 开始"),
    page_size: int = Query(default=10, ge=1, le=100, description="每页数量"),
    session: Session = Depends(get_session),
):
    return ok(services.list_page(session, state, keyword, tag, page, page_size))


@app.get("/api/todos/{todo_id}", response_model=ApiResponse[TodoRead], tags=["查"], summary="通过 id 查询事项")
def get_todo(todo_id: int, session: Session = Depends(get_session)):
    return ok(services.get_one(session, todo_id))


# ---------------- 删（逻辑删除） ----------------
@app.delete("/api/todos/{todo_id}", response_model=ApiResponse[TodoRead], tags=["删"], summary="逻辑删除一条事项（按 id）")
def delete_one(todo_id: int, session: Session = Depends(get_session)):
    return ok(services.delete_one(session, todo_id), "deleted logically")


@app.delete("/api/todos", response_model=ApiResponse[Affected], tags=["删"], summary="逻辑删除所有已完成 / 所有待办 / 所有事项")
def delete_many(
    state: TodoState | None = Query(default=None, description="done=删除所有已完成，todo=删除所有待办，不传=删除所有"),
    session: Session = Depends(get_session),
):
    return ok(Affected(affected=services.delete_many(session, state)), "deleted logically")
