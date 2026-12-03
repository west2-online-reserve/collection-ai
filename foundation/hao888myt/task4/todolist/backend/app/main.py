from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.routers import tag_router, task_router
from app.core.config import get_settings
from app.core.database import database
from app.core.exceptions import AppError
from app.core.response import ApiResponse
from app.models import load_all_models


def _register_exception_handlers(application: FastAPI) -> None:
    # 所有异常统一走响应信封，前端只解析一种结构
    @application.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        payload = ApiResponse.failure(exc.code, exc.message)
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @application.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        parts: list[str] = []
        for error in exc.errors():
            location = ".".join(str(item) for item in error["loc"])
            parts.append(f"{location}: {error['msg']}")
        message = "; ".join(parts)
        if not message:
            message = "请求参数有误"
        payload = ApiResponse.failure(422, message)
        return JSONResponse(status_code=422, content=payload.model_dump())

    @application.exception_handler(StarletteHTTPException)
    async def handle_http_error(
        request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        payload = ApiResponse.failure(exc.status_code, str(exc.detail))
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @application.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        payload = ApiResponse.failure(500, "服务器内部错误")
        return JSONResponse(status_code=500, content=payload.model_dump())


def create_app() -> FastAPI:
    # 装配路由、跨域、异常处理并完成建表
    settings = get_settings()
    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="待办事项管理系统 RESTful 接口，支持逻辑删除与标签筛选。",
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    _register_exception_handlers(application)
    load_all_models()
    database.create_tables()
    application.include_router(task_router.router, prefix=settings.api_prefix)
    application.include_router(tag_router.router, prefix=settings.api_prefix)

    @application.get("/health", response_model=ApiResponse[dict], tags=["系统"])
    def health_check() -> ApiResponse[dict]:
        return ApiResponse[dict].success({"status": "up"})

    return application


app = create_app()
