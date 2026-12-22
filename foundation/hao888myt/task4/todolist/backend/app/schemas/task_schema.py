from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.tag_schema import TagBrief

TaskStatus = Literal["pending", "completed"]


class TaskCreate(BaseModel):
    # 新增事项的请求体
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=2000)
    tags: list[str] = Field(default_factory=list)


class TaskUpdate(BaseModel):
    # 修改标题或描述的请求体
    title: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=2000)


class TaskStatusUpdate(BaseModel):
    # 单条事项的状态变更
    status: TaskStatus


class TaskBulkStatusUpdate(BaseModel):
    # 全部事项的状态变更
    status: TaskStatus


class TaskTagUpdate(BaseModel):
    # 整体替换事项标签
    tags: list[str] = Field(default_factory=list)


class TaskOut(BaseModel):
    # 事项详情响应体，不含逻辑删除字段
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    description: str
    status: TaskStatus
    created_at: datetime
    updated_at: datetime
    completed_at: datetime | None = None
    tags: list[TagBrief] = Field(default_factory=list)


class BulkResult(BaseModel):
    # 批量操作的影响行数
    affected: int
