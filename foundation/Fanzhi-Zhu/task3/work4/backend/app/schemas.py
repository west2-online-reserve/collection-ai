"""Pydantic request/response contracts.

Every successful endpoint returns the same envelope::

    {"code": 0, "message": "ok", "data": ...}

Errors keep the envelope shape and use the HTTP status as ``code``.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Annotated, Generic, TypeVar

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    field_validator,
)

T = TypeVar("T")

MAX_TAGS = 8
MAX_TAG_LENGTH = 20


def _iso_utc(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    value = value.astimezone(timezone.utc)
    return value.isoformat(timespec="seconds").replace("+00:00", "Z")


UTCDateTime = Annotated[
    datetime,
    PlainSerializer(_iso_utc, return_type=str, when_used="json"),
]


def _normalize_tags(value: list[str] | None) -> list[str] | None:
    if value is None:
        return None
    if len(value) > MAX_TAGS:
        raise ValueError(f"最多只能添加 {MAX_TAGS} 个标签")

    result: list[str] = []
    seen: set[str] = set()
    for raw in value:
        if not isinstance(raw, str):
            raise ValueError("标签必须是字符串")
        tag = raw.strip()
        if tag.startswith("#"):
            tag = tag[1:].strip()
        if not tag:
            raise ValueError("标签不能为空")
        if len(tag) > MAX_TAG_LENGTH:
            raise ValueError(f"单个标签不能超过 {MAX_TAG_LENGTH} 个字符")
        if any(char in tag for char in "\r\n\t"):
            raise ValueError("标签不能包含换行或制表符")
        key = tag.casefold()
        if key not in seen:
            seen.add(key)
            result.append(tag)
    return result


class APIModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ApiResponse(APIModel, Generic[T]):
    code: int = Field(default=0, description="0 表示成功；错误时等于 HTTP 状态码")
    message: str = Field(default="ok", description="给人看的提示信息")
    data: T


class ErrorResponse(APIModel):
    code: int = Field(description="HTTP 状态码")
    message: str
    data: None = None
    errors: list[dict] | None = Field(default=None, description="字段校验错误（仅 422）")


class TodoStatus(str, Enum):
    all = "all"
    active = "active"
    completed = "completed"


class DeleteScope(str, Enum):
    all = "all"
    active = "active"
    completed = "completed"


class SortField(str, Enum):
    created_at = "created_at"
    updated_at = "updated_at"
    title = "title"


class SortOrder(str, Enum):
    asc = "asc"
    desc = "desc"


class TodoCreate(APIModel):
    title: str = Field(min_length=1, max_length=200, examples=["读完《人类简史》第三章"])
    description: str | None = Field(
        default=None,
        max_length=2000,
        examples=["重点看认知革命那一节，做三页笔记。"],
    )
    tags: list[str] = Field(
        default_factory=list,
        max_length=MAX_TAGS,
        examples=[["学习", "阅读"]],
    )

    @field_validator("title")
    @classmethod
    def _clean_title(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("标题不能为空")
        return value

    @field_validator("description")
    @classmethod
    def _clean_description(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None

    @field_validator("tags")
    @classmethod
    def _clean_tags(cls, value: list[str]) -> list[str]:
        return _normalize_tags(value) or []


class TodoUpdate(APIModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=2000)
    tags: list[str] | None = Field(default=None, max_length=MAX_TAGS)

    @field_validator("title")
    @classmethod
    def _clean_title(cls, value: str | None) -> str | None:
        if value is None:
            raise ValueError("标题不能设置为空")
        value = value.strip()
        if not value:
            raise ValueError("标题不能为空")
        return value

    @field_validator("description")
    @classmethod
    def _clean_description(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None

    @field_validator("tags")
    @classmethod
    def _clean_tags(cls, value: list[str] | None) -> list[str] | None:
        return _normalize_tags(value)


class TodoTagsUpdate(APIModel):
    tags: list[str] = Field(
        min_length=0,
        max_length=MAX_TAGS,
        examples=[["学习", "紧急"]],
    )

    @field_validator("tags")
    @classmethod
    def _clean_tags(cls, value: list[str]) -> list[str]:
        return _normalize_tags(value) or []


class TodoStatusUpdate(APIModel):
    completed: bool = Field(description="true=设为已完成；false=恢复为待办")


class TodoRead(APIModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, from_attributes=True)

    id: int
    title: str
    description: str | None
    completed: bool
    tags: list[str] = Field(default_factory=list)
    completed_at: UTCDateTime | None = None
    created_at: UTCDateTime
    updated_at: UTCDateTime

    @field_validator("tags", mode="before")
    @classmethod
    def _tag_objects_to_names(cls, value):
        if value is None:
            return []
        return [item.name if hasattr(item, "name") else item for item in value]


class Pagination(APIModel):
    page: int = Field(ge=1)
    page_size: int = Field(ge=1, le=100)
    total: int = Field(ge=0)
    total_pages: int = Field(ge=0)
    has_prev: bool
    has_next: bool


class TodoListData(APIModel):
    items: list[TodoRead]
    pagination: Pagination


class TodoListResponse(ApiResponse[TodoListData]):
    pass


class TodoResponse(ApiResponse[TodoRead]):
    pass


class TodoStatsData(APIModel):
    total: int = Field(ge=0, description="全部未删除事项")
    active: int = Field(ge=0, description="待办事项")
    completed: int = Field(ge=0, description="已完成事项")
    completion_rate: float = Field(ge=0, le=100, description="完成率百分比，保留一位小数")


class TodoStatsResponse(ApiResponse[TodoStatsData]):
    pass


class BulkCompletionData(APIModel):
    affected: int = Field(description="实际发生状态变化的条数")
    completed: bool
    updated_at: UTCDateTime


class BulkCompletionResponse(ApiResponse[BulkCompletionData]):
    pass


class DeleteData(APIModel):
    deleted: int = Field(description="被逻辑删除的条数")
    scope: str = Field(description="id / active / completed / all")


class DeleteResponse(ApiResponse[DeleteData]):
    pass


class TagRead(APIModel):
    name: str
    count: int = Field(description="未删除事项中使用该标签的数量")


class TagListData(APIModel):
    items: list[TagRead]
    total: int


class TagListResponse(ApiResponse[TagListData]):
    pass


class HealthData(APIModel):
    status: str
    version: str
    time: UTCDateTime


class HealthResponse(ApiResponse[HealthData]):
    pass


class MessageData(APIModel):
    message: str


class MessageResponse(ApiResponse[MessageData]):
    pass
