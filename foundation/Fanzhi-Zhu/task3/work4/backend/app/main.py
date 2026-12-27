"""FastAPI application entry point."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import Response

from . import __version__
from .config import API_PREFIX, APP_NAME, CORS_ORIGINS, FRONTEND_DIR, FRONTEND_DIST
from .database import init_db
from .routers import health, tags, todos

logger = logging.getLogger("vibe_todo")

DESCRIPTION = """
一份**可用、可测、可审阅**的待办清单 API。

### 核心规则

* **逻辑删除**：删除只写入 `is_deleted` / `deleted_at`，记录永远保留在表里。
* **删除后不可见**：查询、更新、完成状态切换都会先过滤已逻辑删除的数据。
* **统一响应格式**：`{"code": 0, "message": "ok", "data": ...}`；异常时 `code` 等于 HTTP 状态码。
* **分页**：`page` 从 1 开始，`page_size` 为 1–100，返回 `total` / `total_pages` / `has_next`。
* **标签**：最多 8 个，每个最多 20 字符；创建或修改事项时自动创建标签。
* **时间**：所有时间均为 UTC，JSON 中以 ISO 8601（带 `Z`）返回。

### 快速开始

1. `POST /api/v1/todos` 新建事项
2. `GET /api/v1/todos?status=active&page=1&page_size=10` 查看待办
3. `PATCH /api/v1/todos/1/completion` 完成一条
4. `DELETE /api/v1/todos/1` 逻辑删除一条

在线文档中的 **Try it out** 可以直接操作本地数据库。
"""

OPENAPI_TAGS = [
    {
        "name": "待办事项",
        "description": "待办事项的增、删、改、查，以及批量完成 / 批量删除。",
    },
    {
        "name": "标签",
        "description": "读取标签及其在未删除事项中的使用次数。",
    },
    {"name": "系统", "description": "健康检查与服务信息。"},
]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    logger.info("Vibe Todo API started (version %s)", __version__)
    yield


app = FastAPI(
    title=APP_NAME,
    version=__version__,
    description=DESCRIPTION,
    openapi_tags=OPENAPI_TAGS,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    contact={"name": "Vibe Todo", "url": "https://github.com/"},
    license_info={"name": "MIT"},
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


def _error_response(status_code: int, message: str, *, errors: list | None = None) -> JSONResponse:
    content: dict = {"code": status_code, "message": message, "data": None}
    if errors is not None:
        content["errors"] = errors
    return JSONResponse(status_code=status_code, content=content)


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
    detail = exc.detail
    message = detail if isinstance(detail, str) else "请求失败"
    return _error_response(exc.status_code, message)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    errors = []
    for error in exc.errors():
        item = {
            "field": ".".join(str(part) for part in error.get("loc", [])),
            "message": error.get("msg", "参数不合法"),
            "type": error.get("type", "value_error"),
        }
        errors.append(item)
    return _error_response(422, "请求参数校验失败", errors=errors)


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error", exc_info=exc)
    return _error_response(500, "服务器内部错误")


@app.middleware("http")
async def add_security_headers(request: Request, call_next) -> Response:
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "same-origin"
    return response


app.include_router(health.router, prefix=API_PREFIX)
app.include_router(todos.router, prefix=API_PREFIX)
app.include_router(tags.router, prefix=API_PREFIX)


@app.api_route(
    "/api/{path:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    include_in_schema=False,
)
def unknown_api(path: str):
    """Keep unknown API paths inside the same JSON error envelope."""
    raise HTTPException(status_code=404, detail=f"接口不存在：/api/{path}")


STATIC_ROOT = None
if (FRONTEND_DIST / "index.html").exists():
    STATIC_ROOT = FRONTEND_DIST
elif (FRONTEND_DIR / "index.html").exists():
    STATIC_ROOT = FRONTEND_DIR

if STATIC_ROOT is not None:
    # The UI is a single page; mounting after the API keeps /api and /docs safe.
    app.mount("/", StaticFiles(directory=str(STATIC_ROOT), html=True), name="frontend")
else:

    @app.get("/", include_in_schema=False)
    def root():
        return {
            "code": 0,
            "message": "Vibe Todo API 已启动。前端文件缺失，请访问 /docs 查看接口文档。",
            "data": {"docs": "/docs", "health": f"{API_PREFIX}/health"},
        }
