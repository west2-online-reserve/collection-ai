"""Tag summary endpoint used by the frontend filter bar."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from .. import service
from ..database import get_db
from ..schemas import TagListResponse

router = APIRouter(prefix="/tags", tags=["标签"])


@router.get(
    "",
    response_model=TagListResponse,
    summary="获取标签及使用数量",
    description="只统计未逻辑删除的事项；按使用次数从多到少排序。",
)
def list_tags(db: Session = Depends(get_db)):
    items = service.list_tags(db)
    return {
        "code": 0,
        "message": "ok",
        "data": {"items": items, "total": len(items)},
    }
