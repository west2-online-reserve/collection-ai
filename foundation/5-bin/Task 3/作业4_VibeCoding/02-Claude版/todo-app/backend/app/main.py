"""FastAPI 应用入口。

启动：在 backend/ 目录下执行
    uvicorn app.main:app --reload
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from .config import CORS_ORIGINS, FRONTEND_DIST
from .database import init_db
from .routers import tags, todos


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="TODO List API",
    version="1.0.0",
    description="待办事项增删改查接口。所有删除均为逻辑删除，已删除数据不会被查询或修改。",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- 统一错误响应：{code, message, data} ----------


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(_: Request, exc: StarletteHTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"code": exc.status_code, "message": str(exc.detail), "data": None},
        headers=getattr(exc, "headers", None),
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_: Request, exc: RequestValidationError):
    errors = jsonable_encoder(exc.errors(), exclude={"ctx", "url"})
    first = errors[0] if errors else {}
    location = ".".join(str(part) for part in first.get("loc", []))
    return JSONResponse(
        status_code=422,
        content={"code": 422, "message": f"参数校验失败：{location} {first.get('msg', '')}".strip(), "data": errors},
    )


# ---------- 路由 ----------

app.include_router(todos.router)
app.include_router(tags.router)


@app.get("/api/health", tags=["系统"], summary="健康检查")
def health():
    return {"code": 0, "message": "success", "data": {"status": "ok"}}


# 未匹配的 /api/* 路径直接返回 JSON 404，避免落到前端静态页
@app.api_route("/api/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"], include_in_schema=False)
def api_not_found(path: str):
    raise HTTPException(404, f"接口 /api/{path} 不存在")


# 前端已构建时，由后端托管静态页面（生产部署只需启动一个进程）
if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
