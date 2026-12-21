"""数据表模型。"""
from datetime import datetime, timezone
from enum import Enum

from sqlalchemy import Column, JSON
from sqlmodel import Field, SQLModel


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class TodoState(str, Enum):
    TODO = "todo"   # 待办
    DONE = "done"   # 已完成


class Todo(SQLModel, table=True):
    __tablename__ = "todos"

    id: int | None = Field(default=None, primary_key=True)
    title: str = Field(index=True, max_length=120)
    description: str = Field(default="", max_length=1000)
    tags: list[str] = Field(default_factory=list, sa_column=Column(JSON, nullable=False))
    state: TodoState = Field(default=TodoState.TODO, index=True)
    is_deleted: bool = Field(default=False, index=True)  # 逻辑删除标记
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
