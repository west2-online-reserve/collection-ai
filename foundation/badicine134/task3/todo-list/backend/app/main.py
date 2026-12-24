"""FastAPI 应用装配。"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from .config import FRONTEND_DIST_DIR
from .database import init_db
from .responses import TodoNotFoundError, success
from .routes.todos import router as todos_router
from .routes.todos import tags_router

logger = logging.getLogger("todo_list")

API_DESCRIPTION = """
一个支持逻辑删除的待办清单 API。

- 每条事项只有一个标签，可自定义；按标签筛选时精确匹配。
- 删除只写入删除标记，数据行保留。所有查询、修改、批量操作都会忽略已删除数据。
- 列表支持 `status`、`keyword`、`tag` 组合筛选和分页。
- 成功与失败都返回 `{code, message, data}`；`code` 与 HTTP 状态码一致。
""".strip()


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


def _validation_error_response(exc: RequestValidationError) -> JSONResponse:
    errors: list[dict[str, str]] = []
    for error in exc.errors():
        location = [str(part) for part in error.get("loc", ())]
        if location and location[0] in {"body", "query", "path", "header", "cookie"}:
            location = location[1:]
        field = ".".join(location) or "request"
        message = str(error.get("msg", "参数不合法"))
        if message.startswith("Value error, "):
            message = message[len("Value error, ") :]
        errors.append({"field": field, "message": message})
    return JSONResponse(
        status_code=422,
        content={
            "code": 422,
            "message": "请求参数校验失败",
            "data": {"errors": errors},
        },
    )


def _http_error_response(exc: StarletteHTTPException) -> JSONResponse:
    default_messages = {404: "接口不存在", 405: "该接口不支持此请求方法"}
    detail = exc.detail
    if isinstance(detail, str):
        message = default_messages.get(exc.status_code, detail)
    else:
        message = str(detail)
    return JSONResponse(
        status_code=exc.status_code,
        content={"code": exc.status_code, "message": message, "data": None},
        headers=exc.headers,
    )


def create_app() -> FastAPI:
    app = FastAPI(
        title="TODO List API",
        version="1.0.0",
        description=API_DESCRIPTION,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    @app.exception_handler(TodoNotFoundError)
    async def handle_todo_not_found(
        _: Request, __: TodoNotFoundError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=404,
            content={"code": 404, "message": "待办事项不存在", "data": None},
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        _: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return _validation_error_response(exc)

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_error(
        _: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        return _http_error_response(exc)

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error", exc_info=exc)
        return JSONResponse(
            status_code=500,
            content={"code": 500, "message": "服务器内部错误", "data": None},
        )

    app.include_router(todos_router, prefix="/api/v1", tags=["待办事项"])
    app.include_router(tags_router, prefix="/api/v1", tags=["标签"])

    # 构建过前端时，由后端同时提供首页和静态资源；API、文档路由已经在前面注册。
    index_file = FRONTEND_DIST_DIR / "index.html"
    assets_dir = FRONTEND_DIST_DIR / "assets"
    if index_file.is_file():
        if assets_dir.is_dir():
            app.mount(
                "/assets",
                StaticFiles(directory=assets_dir),
                name="frontend-assets",
            )

        @app.get("/", include_in_schema=False)
        def frontend_index() -> FileResponse:
            return FileResponse(index_file)

    else:

        @app.get("/", include_in_schema=False)
        def service_info() -> dict:
            return success(
                {
                    "name": "TODO List API",
                    "docs": "/docs",
                    "api_prefix": "/api/v1",
                    "frontend": "尚未构建；开发时请运行 frontend 的 npm run dev",
                },
                message="服务正在运行",
            )

    return app


app = create_app()
