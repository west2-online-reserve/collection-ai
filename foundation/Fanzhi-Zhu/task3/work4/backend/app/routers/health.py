"""Liveness endpoint."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter

from ..config import APP_VERSION
from ..schemas import HealthResponse

router = APIRouter(tags=["系统"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="健康检查",
)
def health():
    return {
        "code": 0,
        "message": "ok",
        "data": {
            "status": "healthy",
            "version": APP_VERSION,
            "time": datetime.now(timezone.utc),
        },
    }
