"""拾光清单后端入口。

启动方式（项目根目录）::

    .venv/bin/python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000

``create_app`` 支持注入自定义 ``Settings``，方便自动化测试使用独立的数据库与前端目录；
模块级 ``app`` 默认读取环境变量（``TODO_DB_PATH`` / ``TODO_CORS_ORIGINS``）并托管 ``frontend/dist``。
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from .config import APP_NAME, APP_VERSION, Settings, load_settings
from .cors import UnifiedCORSMiddleware
from .database import build_engine, build_session_factory, ensure_schema
from .errors import UnhandledErrorMiddleware, configure_logging, register_exception_handlers
from .frontend import FrontendStaticMiddleware
from .openapi import API_DESCRIPTION, OPENAPI_TAGS, install_openapi_examples
from .routers import system, todos

logger = logging.getLogger("todo_app")


def create_app(settings: Settings | None = None) -> FastAPI:
    """构建 FastAPI 应用：初始化数据库、异常处理、路由、静态托管与 CORS。"""
    settings = settings or load_settings()
    configure_logging()

    # 引擎与会话工厂挂在 app.state 上；每个请求通过 get_db 独立获取并关闭 Session
    engine = build_engine(settings.db_path)
    # 立即建表（幂等），即使 ASGI lifespan 未被执行（例如某些测试客户端）也能正常读写
    ensure_schema(engine)
    session_factory = build_session_factory(engine)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # 启动时再次幂等建表，避免数据库文件在运行前被替换 / 删除后缺表
        ensure_schema(engine)
        logger.info("拾光清单后端已启动；数据库：%s；前端构建目录：%s", settings.db_path, settings.frontend_dist)
        try:
            yield
        finally:
            engine.dispose()
            logger.info("拾光清单后端已停止")

    app = FastAPI(
        title=APP_NAME,
        version=APP_VERSION,
        description=API_DESCRIPTION,
        openapi_tags=OPENAPI_TAGS,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
        contact={"name": "拾光清单 · 后端"},
    )
    app.state.settings = settings
    app.state.engine = engine
    app.state.session_factory = session_factory

    # 统一错误信封：覆盖业务异常、参数校验、HTTP 404/405 与兜底 500
    register_exception_handlers(app)

    # 路由顺序：先系统（/health、/），再待办（静态 /todos/stats、/todos/status 先于 /todos/{id}）
    app.include_router(system.router)
    app.include_router(todos.router)

    # 生成 OpenAPI 后回填被 FastAPI ``exclude_none=True`` 剥掉的示例 null（如 {"tag": null}、data: null）
    install_openapi_examples(app)

    # 中间件（由外到内）：CORS → UnhandledErrorMiddleware（兜底 500 信封，避免重新抛异常重置连接）
    # → FrontendStaticMiddleware（静态托管）。静态资源与错误响应也能带上 CORS 头。
    app.add_middleware(FrontendStaticMiddleware, dist_dir=settings.frontend_dist)
    app.add_middleware(UnhandledErrorMiddleware)
    app.add_middleware(
        UnifiedCORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    return app


#: uvicorn 入口：``app.main:app``（导入时读取环境变量并初始化数据库表）
app = create_app()
