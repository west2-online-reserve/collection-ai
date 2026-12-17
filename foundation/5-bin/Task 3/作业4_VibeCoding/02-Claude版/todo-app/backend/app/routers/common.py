"""路由公用的依赖与工具。"""

from dataclasses import dataclass
from typing import Annotated, Any

from fastapi import Depends, Query

from ..config import DEFAULT_PAGE_SIZE, MAX_PAGE_SIZE


@dataclass
class PageParams:
    page: int
    size: int


def page_params(
    page: Annotated[int, Query(ge=1, description="页码，从 1 开始")] = 1,
    size: Annotated[int, Query(ge=1, le=MAX_PAGE_SIZE, description="每页条数")] = DEFAULT_PAGE_SIZE,
) -> PageParams:
    return PageParams(page, size)


Pagination = Annotated[PageParams, Depends(page_params)]


def ok(data: Any = None, message: str = "success") -> dict:
    """成功响应统一格式。"""
    return {"code": 0, "message": message, "data": data}
