"""请求校验模型与响应模型。"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator

TITLE_MAX_LENGTH = 100
DESCRIPTION_MAX_LENGTH = 1000
TAG_MAX_LENGTH = 20


class TodoStatusFilter(str, Enum):
    """列表和批量删除使用的状态范围。"""

    all = "all"
    pending = "pending"
    completed = "completed"


class RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TodoCreate(RequestModel):
    title: str = Field(description="标题，去除首尾空白后 1–100 个字符")
    description: str = Field(
        default="", description="描述，可为空，最多 1000 个字符"
    )
    tag: str | None = Field(
        default=None,
        description="单个标签，最多 20 个字符；留空或 null 表示没有标签",
    )

    @field_validator("title")
    @classmethod
    def clean_title(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("标题不能为空")
        if len(cleaned) > TITLE_MAX_LENGTH:
            raise ValueError(f"标题不能超过 {TITLE_MAX_LENGTH} 个字符")
        return cleaned

    @field_validator("description")
    @classmethod
    def clean_description(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) > DESCRIPTION_MAX_LENGTH:
            raise ValueError(f"描述不能超过 {DESCRIPTION_MAX_LENGTH} 个字符")
        return cleaned

    @field_validator("tag")
    @classmethod
    def clean_tag(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if len(cleaned) > TAG_MAX_LENGTH:
            raise ValueError(f"标签不能超过 {TAG_MAX_LENGTH} 个字符")
        return cleaned

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "title": "复习英语",
                    "description": "第三单元单词和课文",
                    "tag": "学习",
                }
            ]
        },
    )


class TodoStatusUpdate(RequestModel):
    completed: StrictBool = Field(
        description="true 表示设为已完成，false 表示设为待办"
    )

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"completed": True}]},
    )


class TodoTagUpdate(RequestModel):
    tag: str | None = Field(
        description="新的标签；传 null 清除标签。传入字符串时不能为空白，最多 20 个字符"
    )

    @field_validator("tag")
    @classmethod
    def clean_tag(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("标签不能为空白；清除标签请传 null")
        if len(cleaned) > TAG_MAX_LENGTH:
            raise ValueError(f"标签不能超过 {TAG_MAX_LENGTH} 个字符")
        return cleaned

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"tag": "紧急"}, {"tag": None}]},
    )


class TodoOut(BaseModel):
    id: int
    title: str
    description: str
    completed: bool
    tag: str | None
    created_at: datetime
    updated_at: datetime


class PaginatedTodos(BaseModel):
    items: list[TodoOut]
    total: int
    page: int
    page_size: int
    total_pages: int


class TagCount(BaseModel):
    name: str
    count: int


class UpdatedCount(BaseModel):
    updated_count: int


class DeletedCount(BaseModel):
    deleted_count: int


T = TypeVar("T")


class ApiResponse(BaseModel, Generic[T]):
    """所有成功响应的统一结构；失败响应结构相同，data 为 null 或错误详情。"""

    code: int
    message: str
    data: T
