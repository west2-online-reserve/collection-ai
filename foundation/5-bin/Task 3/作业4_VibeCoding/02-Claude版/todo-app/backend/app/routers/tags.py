"""标签接口：/api/v1/tags"""

from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query
from sqlalchemy.orm import Session

from .. import crud
from ..database import get_db
from ..schemas import ApiResponse, Page, StatusFilter, TagOut, TodoOut
from .common import Pagination, ok

router = APIRouter(prefix="/api/v1/tags", tags=["标签"])

DB = Annotated[Session, Depends(get_db)]


@router.get("", response_model=ApiResponse[list[TagOut]], summary="查看所有在用标签及数量")
def list_tags(db: DB):
    return ok(crud.list_tags(db))


@router.get("/{tag_name}/todos", response_model=ApiResponse[Page[TodoOut]], summary="根据标签分页筛选事项")
def list_todos_by_tag(
    db: DB,
    p: Pagination,
    tag_name: Annotated[str, Path(min_length=1, max_length=30, description="标签名，如：学习")],
    status_: Annotated[StatusFilter, Query(alias="status", description="状态过滤")] = StatusFilter.all,
):
    return ok(crud.list_todos_by_tag(db, tag_name.strip(), status_, p.page, p.size))
