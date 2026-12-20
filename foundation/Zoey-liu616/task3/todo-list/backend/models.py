from datetime import datetime, timezone
from typing import Annotated, Literal

from pydantic import (
    AfterValidator, AwareDatetime, BaseModel, BeforeValidator, ConfigDict, Field,
    StrictBool, StringConstraints, field_validator, model_validator,
)

Status = Literal["all", "pending", "completed"]
TodoView = Literal["all", "today", "upcoming", "important"]
TodoSort = Literal["newest", "oldest", "priority_desc", "priority_asc", "due_asc", "due_desc"]
Priority = Annotated[int, Field(strict=True, ge=1, le=5)]
Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
TagName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=30)]


def require_datetime_string(value):
    if not isinstance(value, str) or "T" not in value:
        raise ValueError("请输入带时区的 ISO 8601 日期时间")
    return value


def normalize_utc(value: datetime) -> datetime:
    try:
        return value.astimezone(timezone.utc)
    except OverflowError as exc:
        raise ValueError("日期时间超出支持范围") from exc


ScheduleTime = Annotated[
    AwareDatetime, BeforeValidator(require_datetime_string), AfterValidator(normalize_utc)
]


class TagInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tags: list[TagName] = Field(max_length=10)

    @field_validator("tags")
    @classmethod
    def unique_tags(cls, tags: list[str]) -> list[str]:
        return list(dict.fromkeys(tags))


class TodoCreate(TagInput):
    title: Title
    description: str = Field(default="", max_length=1000)
    tags: list[TagName] = Field(default_factory=list, max_length=10)
    priority: Priority = 3
    due_at: ScheduleTime | None = None
    reminder_at: ScheduleTime | None = None
    reminder_enabled: StrictBool = False

    @model_validator(mode="after")
    def require_enabled_reminder_time(self):
        if self.reminder_enabled and self.reminder_at is None:
            raise ValueError("开启提醒时需要设置提醒日期和时间")
        return self


class TodoSettings(TagInput):
    priority: Priority


class StatusUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    completed: StrictBool


class Todo(BaseModel):
    id: int
    title: str
    description: str
    completed: bool
    priority: Priority
    tags: list[str]
    created_at: str
    due_at: str | None
    reminder_at: str | None
    reminder_enabled: bool
    overdue: bool


class TodoPage(BaseModel):
    items: list[Todo]
    page: int
    page_size: int
    total: int
    total_pages: int


class Changed(BaseModel):
    affected: int


class DueReminder(BaseModel):
    id: int
    title: str
    reminder_at: str

