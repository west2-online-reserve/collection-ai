from typing import Generic, TypeVar

from pydantic import BaseModel

T = TypeVar("T")


class PageData(BaseModel, Generic[T]):
    # 分页数据结构
    items: list[T]
    total: int
    page: int
    page_size: int
    total_pages: int


class ApiResponse(BaseModel, Generic[T]):
    # 统一响应信封
    code: int = 0
    message: str = "ok"
    data: T | None = None

    @classmethod
    def success(cls, data: T | None = None, message: str = "ok") -> "ApiResponse[T]":
        return cls(code=0, message=message, data=data)

    @classmethod
    def failure(cls, code: int, message: str) -> "ApiResponse[None]":
        return cls(code=code, message=message, data=None)


def build_page(items: list, total: int, page: int, page_size: int) -> PageData:
    # 由总数与页码算出总分页并组装分页体
    if total <= 0:
        total_pages = 0
    else:
        total_pages = (total + page_size - 1) // page_size
    return PageData(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )
