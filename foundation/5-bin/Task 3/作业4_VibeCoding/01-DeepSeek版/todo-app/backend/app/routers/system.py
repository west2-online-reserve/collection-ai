"""系统辅助路由：健康检查与 API 根路径简介。"""

from __future__ import annotations

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.orm import Session

from ..config import APP_NAME, APP_VERSION
from ..database import get_db
from ..openapi import HEALTH_VALUE, error_responses, operation_examples
from ..schemas import HealthData, HealthResponse

router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    response_description="服务与数据库均可用，data.status 为 ok",
    tags=["系统"],
    summary="健康检查（辅助接口）",
    description=(
        "用于部署探活与测试脚本等待服务就绪。\n\n"
        "- 会实际执行 `SELECT 1` 检查数据库可访问性；数据库不可用时返回统一 `500` 错误信封。\n"
        "- 成功返回 `{\"code\": 200, \"msg\": \"success\", \"data\": {\"status\": \"ok\"}}`。"
    ),
    operation_id="health_check",
    responses=error_responses(405, 500),
    openapi_extra=operation_examples("health_check", HEALTH_VALUE, success_summary="服务与数据库均正常"),
)
def health_check(db: Session = Depends(get_db)) -> HealthResponse:
    """执行一次最简单的数据库查询，确认 SQLite 文件可读可用。"""
    db.execute(text("SELECT 1"))
    return HealthResponse(data=HealthData(status="ok"))


@router.get(
    "/",
    include_in_schema=False,
    summary="API 简介（仅当前端未构建时）",
    description=(
        "当 `frontend/dist/index.html` 存在时，`GET /` 由前端静态站点返回页面；"
        "否则返回本 API 简介的 JSON 信封，便于确认后端已启动并找到文档入口。"
    ),
)
def api_root() -> JSONResponse:
    """前端尚未构建时的根路径：返回统一 JSON 信封的 API 简介。"""
    return JSONResponse(
        status_code=200,
        content={
            "code": 200,
            "msg": "success",
            "data": {
                "name": APP_NAME,
                "version": APP_VERSION,
                "description": "拾光清单待办事项后端 API。前端构建产物 frontend/dist 尚未生成，当前仅提供 API。",
                "docs": "/docs",
                "redoc": "/redoc",
                "openapi": "/openapi.json",
                "health": "/health",
                "todos": "/todos",
                "hint": "请先构建前端（frontend/dist），构建完成后刷新本页即可访问前端页面。",
            },
        },
    )
