"""请求体与响应体模型（Pydantic）。"""

from datetime import datetime
from enum import Enum
from typing import Annotated, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

T = TypeVar("T")

TagName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=30)]
MAX_TAGS_PER_TODO = 10


def _dedupe_tags(tags: list[str]) -> list[str]:
    """去重并保持原顺序。"""
    return list(dict.fromkeys(tags))


class StatusFilter(str, Enum):
    """查询时的完成状态过滤条件。"""

    all = "all"
    completed = "completed"
    pending = "pending"


# ---------- 统一响应 ----------


class ApiResponse(BaseModel, Generic[T]):
    code: int = Field(0, description="业务码，0 表示成功，其他值与 HTTP 状态码一致")
    message: str = Field("success", description="提示信息")
    data: T | None = Field(None, description="响应数据")


class Page(BaseModel, Generic[T]):
    items: list[T]
    total: int = Field(description="符合条件的总条数")
    page: int = Field(description="当前页码，从 1 开始")
    size: int = Field(description="每页条数")
    pages: int = Field(description="总页数")


# ---------- 请求体 ----------


class TodoCreate(BaseModel):
    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)] = Field(
        description="标题", examples=["复习 FastAPI 路由"]
    )
    description: Annotated[str, StringConstraints(strip_whitespace=True, max_length=2000)] = Field(
        "", description="详细描述"
    )
    tags: list[TagName] = Field(
        default_factory=list, max_length=MAX_TAGS_PER_TODO, description="标签列表", examples=[["学习", "紧急"]]
    )

    _dedupe = field_validator("tags")(_dedupe_tags)


class TodoUpdate(BaseModel):
    """修改标题/描述，只传需要修改的字段。"""

    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)] | None = None
    description: Annotated[str, StringConstraints(strip_whitespace=True, max_length=2000)] | None = None

    @model_validator(mode="after")
    def at_least_one_field(self) -> "TodoUpdate":
        if self.title is None and self.description is None:
            raise ValueError("title 和 description 至少提供一个")
        return self


class TagsUpdate(BaseModel):
    """整体替换某条待办的标签；传空列表表示清空标签。"""

    tags: list[TagName] = Field(max_length=MAX_TAGS_PER_TODO, examples=[["生活", "紧急"]])

    _dedupe = field_validator("tags")(_dedupe_tags)


# ---------- 响应体 ----------


class TodoOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    description: str
    is_completed: bool
    tags: list[str]
    created_at: datetime
    updated_at: datetime
    completed_at: datetime | None

    @field_validator("tags", mode="before")
    @classmethod
    def tag_objects_to_names(cls, value):
        # ORM 中 tags 是 Tag 对象列表，输出时只保留名称
        return [getattr(tag, "name", tag) for tag in value]


class BatchResult(BaseModel):
    affected: int = Field(description="本次操作影响的记录数")


class TagOut(BaseModel):
    name: str
    count: int = Field(description="该标签下未删除的待办数量")
