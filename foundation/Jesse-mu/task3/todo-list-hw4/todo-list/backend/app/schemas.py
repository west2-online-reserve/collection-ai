"""请求 / 响应模型。"""
from datetime import datetime
from typing import Generic, TypeVar

from pydantic import BaseModel, Field, field_validator

from .models import TodoState

T = TypeVar("T")


def normalize_tags(tags: list[str]) -> list[str]:
    seen: list[str] = []
    for t in tags:
        t = t.strip()
        if not t:
            continue
        if len(t) > 30:
            raise ValueError("单个标签长度不能超过 30")
        if t not in seen:
            seen.append(t)
    if len(seen) > 10:
        raise ValueError("一条事项最多 10 个标签")
    return seen


class TodoCreate(BaseModel):
    title: str = Field(min_length=1, max_length=120, description="标题")
    description: str = Field(default="", max_length=1000, description="描述")
    tags: list[str] = Field(default_factory=list, description="标签列表，如 ['学习', '紧急']")

    @field_validator("title")
    @classmethod
    def title_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("标题不能为空")
        return v.strip()

    @field_validator("tags")
    @classmethod
    def clean_tags(cls, v: list[str]) -> list[str]:
        return normalize_tags(v)


class TodoUpdate(BaseModel):
    """修改标题 / 描述（可选）。"""
    title: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=1000)

    @field_validator("title")
    @classmethod
    def title_not_blank(cls, v: str | None) -> str | None:
        if v is not None and not v.strip():
            raise ValueError("标题不能为空")
        return v.strip() if v is not None else v


class TodoTagsUpdate(BaseModel):
    tags: list[str] = Field(description="新的标签列表，整体覆盖原有标签")

    @field_validator("tags")
    @classmethod
    def clean_tags(cls, v: list[str]) -> list[str]:
        return normalize_tags(v)


class TodoRead(BaseModel):
    id: int
    title: str
    description: str
    tags: list[str]
    state: TodoState
    created_at: datetime
    updated_at: datetime


class Page(BaseModel, Generic[T]):
    items: list[T]
    total: int
    page: int
    page_size: int
    total_pages: int


class Affected(BaseModel):
    affected: int


class ApiResponse(BaseModel, Generic[T]):
    code: int = 0
    message: str = "success"
    data: T | None = None
