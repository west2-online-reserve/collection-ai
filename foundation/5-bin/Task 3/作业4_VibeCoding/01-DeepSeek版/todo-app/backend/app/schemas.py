"""Pydantic 数据模型：请求校验、响应结构与 OpenAPI 示例。

校验失败时由 ``app.errors`` 统一转换为中文错误信封，因此这里的
``ValueError`` 文案直接使用面向用户的中文提示。
"""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator

from .utils import SQLITE_INT_MAX, has_lone_surrogate

TITLE_MAX_LENGTH = 200
TAG_MAX_LENGTH = 30
KEYWORD_MAX_LENGTH = 100
PAGE_DEFAULT = 1
SIZE_DEFAULT = 10
SIZE_MIN = 1
SIZE_MAX = 100

_INT_TEXT_RE = re.compile(r"[+-]?[0-9]+")
_POSITIVE_INT_TEXT_RE = re.compile(r"[+]?[0-9]+")

# ---------------------------------------------------------------------------
# 文本 / 数字清洗（供请求模型复用）
# ---------------------------------------------------------------------------


def _clean_title(value: Any) -> str:
    """标题：必须是字符串，去首尾空白后 1–200 个字符，且不得含孤立代理项。"""
    if value is None:
        raise ValueError("待办内容不能为空")
    if not isinstance(value, str):
        raise ValueError("待办内容必须是字符串")
    text = value.strip()
    if not text:
        raise ValueError("待办内容不能为空")
    if has_lone_surrogate(text):
        raise ValueError("待办内容不能包含无效的 Unicode 字符")
    if len(text) > TITLE_MAX_LENGTH:
        raise ValueError(f"待办内容长度不能超过 {TITLE_MAX_LENGTH} 个字符")
    return text


def _clean_tag(value: Any) -> str | None:
    """标签：字符串或 null；去首尾空白，空串/纯空白归一为 null，最长 30 个字符，不得含孤立代理项。"""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("标签必须是字符串或 null")
    text = value.strip()
    if not text:
        return None
    if has_lone_surrogate(text):
        raise ValueError("标签不能包含无效的 Unicode 字符")
    if len(text) > TAG_MAX_LENGTH:
        raise ValueError(f"标签长度不能超过 {TAG_MAX_LENGTH} 个字符")
    return text


def _clean_keyword(value: Any) -> str | None:
    """关键字：去首尾空白，空串视为未传，最长 100 个字符，不得含孤立代理项。"""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("keyword 必须是字符串")
    text = value.strip()
    if not text:
        return None
    if has_lone_surrogate(text):
        raise ValueError("keyword 不能包含无效的 Unicode 字符")
    if len(text) > KEYWORD_MAX_LENGTH:
        raise ValueError(f"keyword 长度不能超过 {KEYWORD_MAX_LENGTH} 个字符")
    return text


def _clean_query_tag(value: Any) -> str | None:
    """标签筛选参数：去首尾空白，空串视为未传，最长 30 个字符，不得含孤立代理项。"""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("tag 必须是字符串")
    text = value.strip()
    if not text:
        return None
    if has_lone_surrogate(text):
        raise ValueError("tag 不能包含无效的 Unicode 字符")
    if len(text) > TAG_MAX_LENGTH:
        raise ValueError(f"tag 长度不能超过 {TAG_MAX_LENGTH} 个字符")
    return text


def _parse_int_text(value: Any, label: str) -> int:
    """只接受整数字面量（如 ``12``、``-1``），拒绝 ``1.0`` / ``1e2`` / ``abc``。"""
    if isinstance(value, bool):
        raise ValueError(f"{label} 必须是整数")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and _INT_TEXT_RE.fullmatch(value.strip()):
        try:
            return int(value.strip())
        except ValueError:
            # 极端超长数字（超过 Python 的 int 字符串位数限制）按非整数处理，返回 422 而非 500
            raise ValueError(f"{label} 必须是整数") from None
    raise ValueError(f"{label} 必须是整数")


def parse_path_id(value: Any) -> int:
    """路径参数 id：必须是正整数字面量，交由后续 ``ge=1`` 约束继续校验范围。

    超出 SQLite ``int64`` 范围的正整数（> 9223372036854775807）返回哨兵值
    ``SQLITE_INT_MAX + 1``，由路由直接按「不存在」返回 404，不查询数据库、不触发绑定溢出；
    位数极多的数字也不会真正做 int 转换（避免 Python 的 int 位数上限报错）。
    """
    if isinstance(value, bool):
        raise ValueError("事项 id 必须是正整数")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and _POSITIVE_INT_TEXT_RE.fullmatch(value.strip()):
        text = value.strip()
        significant_digits = text.lstrip("+").lstrip("0")
        if len(significant_digits) > 19:  # int64 最多 19 位十进制数字
            return SQLITE_INT_MAX + 1
        return int(text)
    raise ValueError("事项 id 必须是正整数")


# ---------------------------------------------------------------------------
# 请求模型
# ---------------------------------------------------------------------------


class TodoCreate(BaseModel):
    """创建待办请求体：只允许 ``title`` 与可选 ``tag``，多余字段一律拒绝。"""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {"title": "整理本周读书笔记", "tag": "学习"},
                {"title": "给绿植浇水", "tag": None},
                {"title": "预约牙医"}, 
            ]
        },
    )

    title: str = Field(
        ...,
        description="待办内容，必填；去首尾空白后长度 1–200 个字符，不可全为空白",
        examples=["整理本周读书笔记"],
    )
    tag: str | None = Field(
        default=None,
        description="单个标签，可选；去首尾空白后最长 30 个字符；省略、null、空串或纯空白都表示无标签（归一为 null）",
        examples=["学习"],
    )

    @field_validator("title", mode="before")
    @classmethod
    def _validate_title(cls, value: Any) -> str:
        return _clean_title(value)

    @field_validator("tag", mode="before")
    @classmethod
    def _validate_tag(cls, value: Any) -> str | None:
        return _clean_tag(value)


class StatusUpdate(BaseModel):
    """批量 / 单条设置状态的请求体：只允许 ``status``，且只能是 done / pending。"""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"status": "done"}, {"status": "pending"}]},
    )

    status: Literal["done", "pending"] = Field(
        ...,
        description="目标状态：done 已完成 / pending 待办",
        examples=["done"],
    )


class TagUpdate(BaseModel):
    """修改标签的请求体：``tag`` 必填但可为 null / 空串，用于清除标签。"""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"tag": "紧急"}, {"tag": None}, {"tag": ""}]},
    )

    tag: str | None = Field(
        ...,
        description="新标签，必填但可为 null；去首尾空白后最长 30 个字符；null、空串或纯空白表示清除标签",
        examples=["紧急"],
    )

    @field_validator("tag", mode="before")
    @classmethod
    def _validate_tag(cls, value: Any) -> str | None:
        return _clean_tag(value)


class TodoListQuery(BaseModel):
    """``GET /todos`` 查询参数；多余参数会被拒绝（extra=forbid）。"""

    model_config = ConfigDict(extra="forbid")

    status: Literal["all", "pending", "done"] = Field(
        default="all",
        description="状态筛选：all 全部有效事项、pending 待办、done 已完成；其他值返回 422",
        examples=["all"],
    )
    keyword: str | None = Field(
        default=None,
        description="标题关键字：子串匹配、ASCII 不区分大小写，只匹配 title；首尾空白忽略、空串视为未传；最长 100 个字符；`%`、`_` 按普通字符匹配",
        examples=["读书"],
    )
    tag: str | None = Field(
        default=None,
        description="标签精确筛选：去首尾空白后完全相等；空串视为未传；最长 30 个字符",
        examples=["学习"],
    )
    page: int = Field(
        default=PAGE_DEFAULT,
        ge=1,
        description="页码，从 1 开始；必须为整数且 ≥ 1；超过最后一页返回空 items",
        examples=[1],
    )
    size: int = Field(
        default=SIZE_DEFAULT,
        ge=SIZE_MIN,
        le=SIZE_MAX,
        description="每页条数，1–100 的整数，默认 10",
        examples=[10],
    )

    @field_validator("keyword", mode="before")
    @classmethod
    def _validate_keyword(cls, value: Any) -> str | None:
        return _clean_keyword(value)

    @field_validator("tag", mode="before")
    @classmethod
    def _validate_tag(cls, value: Any) -> str | None:
        return _clean_query_tag(value)

    @field_validator("page", mode="before")
    @classmethod
    def _validate_page(cls, value: Any) -> int:
        return _parse_int_text(value, "page")

    @field_validator("size", mode="before")
    @classmethod
    def _validate_size(cls, value: Any) -> int:
        return _parse_int_text(value, "size")


class BulkDeleteQuery(BaseModel):
    """``DELETE /todos`` 查询参数：``status`` 必填，多余参数会被拒绝。"""

    model_config = ConfigDict(extra="forbid")

    status: Literal["all", "pending", "done"] = Field(
        ...,
        description="删除范围，必须显式传入：done 删除全部已完成、pending 删除全部待办、all 删除全部有效事项",
        examples=["done"],
    )


# ---------------------------------------------------------------------------
# 响应模型：Todo 与各接口 data
# ---------------------------------------------------------------------------

TODO_EXAMPLE = {
    "id": 12,
    "title": "整理本周读书笔记",
    "status": "pending",
    "tag": "学习",
    "is_deleted": 0,
    "created_at": "2026-12-16T15:40:00.123Z",
    "updated_at": "2026-12-16T15:40:00.123Z",
}


class TodoOut(BaseModel):
    """单个待办事项（API 只返回未删除记录，因此 ``is_deleted`` 恒为 0）。"""

    model_config = ConfigDict(
        from_attributes=True,
        json_schema_extra={"examples": [TODO_EXAMPLE]},
    )

    id: int = Field(..., description="主键，自增，从 1 开始", examples=[12])
    title: str = Field(..., description="待办内容，去首尾空白后 1–200 个字符", examples=["整理本周读书笔记"])
    status: Literal["pending", "done"] = Field(..., description="状态：pending 待办 / done 已完成", examples=["pending"])
    tag: str | None = Field(..., description="标签；无标签为 null", examples=["学习"])
    is_deleted: int = Field(..., description="逻辑删除标记：0 正常、1 已删除；API 只返回未删除记录，因此恒为 0", examples=[0])
    created_at: str = Field(..., description="创建时间（UTC ISO8601，毫秒精度，以 Z 结尾）", examples=["2026-12-16T15:40:00.123Z"])
    updated_at: str = Field(..., description="最近更新时间（UTC ISO8601，毫秒精度，以 Z 结尾）", examples=["2026-12-16T15:40:00.123Z"])


class TodoResponse(BaseModel):
    """单个待办事项的统一响应信封。"""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [{"code": 200, "msg": "success", "data": TODO_EXAMPLE}]
        }
    )

    code: int = Field(default=200, description="业务状态码，与 HTTP 状态码一致", examples=[200])
    msg: str = Field(default="success", description="成功时固定为 success", examples=["success"])
    data: TodoOut = Field(..., description="待办事项")


class TodoListData(BaseModel):
    """分页列表数据。"""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "items": [TODO_EXAMPLE],
                    "total": 1,
                    "page": 1,
                    "size": 10,
                }
            ]
        }
    )

    items: list[TodoOut] = Field(..., description="当前页数据；无数据时为 []")
    total: int = Field(..., description="满足筛选条件的有效事项总数（不含已删除）", examples=[1])
    page: int = Field(..., description="当前页码（回显请求值）", examples=[1])
    size: int = Field(..., description="每页条数（回显请求值）", examples=[10])


class TodoListResponse(BaseModel):
    """事项列表的统一响应信封。"""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "code": 200,
                    "msg": "success",
                    "data": {"items": [TODO_EXAMPLE], "total": 1, "page": 1, "size": 10},
                }
            ]
        }
    )

    code: int = Field(default=200, description="业务状态码，与 HTTP 状态码一致", examples=[200])
    msg: str = Field(default="success", description="成功时固定为 success", examples=["success"])
    data: TodoListData = Field(..., description="分页结果")


class TagCount(BaseModel):
    """标签及其对应的有效事项数量。"""

    tag: str = Field(..., description="标签名", examples=["学习"])
    count: int = Field(..., description="带有该标签的有效事项数量", examples=[4])


class StatsData(BaseModel):
    """概览统计数据。"""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "total": 8,
                    "pending": 5,
                    "done": 3,
                    "tags": [
                        {"tag": "学习", "count": 4},
                        {"tag": "生活", "count": 2},
                        {"tag": "紧急", "count": 2},
                    ],
                }
            ]
        }
    )

    total: int = Field(..., description="全部有效事项数量（不含已删除）", examples=[8])
    pending: int = Field(..., description="待办（pending）数量", examples=[5])
    done: int = Field(..., description="已完成（done）数量", examples=[3])
    tags: list[TagCount] = Field(
        ...,
        description="标签分布：只统计标签非空的有效事项；按 count 降序、tag 升序；没有带标签事项时为 []",
    )


class StatsResponse(BaseModel):
    """概览统计的统一响应信封。"""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "code": 200,
                    "msg": "success",
                    "data": {
                        "total": 8,
                        "pending": 5,
                        "done": 3,
                        "tags": [{"tag": "学习", "count": 4}, {"tag": "生活", "count": 2}],
                    },
                }
            ]
        }
    )

    code: int = Field(default=200, description="业务状态码，与 HTTP 状态码一致", examples=[200])
    msg: str = Field(default="success", description="成功时固定为 success", examples=["success"])
    data: StatsData = Field(..., description="概览统计")


class BatchStatusData(BaseModel):
    """批量设置状态结果。"""

    model_config = ConfigDict(
        json_schema_extra={"examples": [{"status": "done", "updated": 5}]}
    )

    status: Literal["done", "pending"] = Field(..., description="本次设置的目标状态", examples=["done"])
    updated: int = Field(
        ...,
        description="本次被更新的有效事项数量；所有有效事项都会被写入目标状态和新的 updated_at（包括原本已是目标状态的），因此等于当前有效事项总数；已删除事项不计入",
        examples=[5],
    )


class BatchStatusResponse(BaseModel):
    """批量设置状态的统一响应信封。"""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [{"code": 200, "msg": "success", "data": {"status": "done", "updated": 5}}]
        }
    )

    code: int = Field(default=200, description="业务状态码，与 HTTP 状态码一致", examples=[200])
    msg: str = Field(default="success", description="成功时固定为 success", examples=["success"])
    data: BatchStatusData = Field(..., description="批量设置状态结果")


class DeleteOneData(BaseModel):
    """删除单条事项的结果。"""

    model_config = ConfigDict(json_schema_extra={"examples": [{"id": 12, "deleted": 1}]})

    id: int = Field(..., description="被逻辑删除的事项 id", examples=[12])
    deleted: int = Field(..., description="本次被置为已删除的记录数，固定为 1", examples=[1])


class DeleteResponse(BaseModel):
    """删除单条事项的统一响应信封。"""

    model_config = ConfigDict(
        json_schema_extra={"examples": [{"code": 200, "msg": "success", "data": {"id": 12, "deleted": 1}}]}
    )

    code: int = Field(default=200, description="业务状态码，与 HTTP 状态码一致", examples=[200])
    msg: str = Field(default="success", description="成功时固定为 success", examples=["success"])
    data: DeleteOneData = Field(..., description="逻辑删除结果")


class BatchDeleteData(BaseModel):
    """批量逻辑删除的结果。"""

    model_config = ConfigDict(
        json_schema_extra={"examples": [{"status": "done", "deleted": 3}]}
    )

    status: Literal["all", "pending", "done"] = Field(..., description="本次删除的范围（回显请求值）", examples=["done"])
    deleted: int = Field(
        ...,
        description="本次被置为已删除的有效事项数量；只统计本次从未删除变为已删除的记录，已删除记录不计入",
        examples=[3],
    )


class BatchDeleteResponse(BaseModel):
    """批量逻辑删除的统一响应信封。"""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [{"code": 200, "msg": "success", "data": {"status": "done", "deleted": 3}}]
        }
    )

    code: int = Field(default=200, description="业务状态码，与 HTTP 状态码一致", examples=[200])
    msg: str = Field(default="success", description="成功时固定为 success", examples=["success"])
    data: BatchDeleteData = Field(..., description="批量逻辑删除结果")


class HealthData(BaseModel):
    """健康检查数据。"""

    model_config = ConfigDict(json_schema_extra={"examples": [{"status": "ok"}]})

    status: Literal["ok"] = Field(..., description="服务与数据库均可用时为 ok", examples=["ok"])


class HealthResponse(BaseModel):
    """健康检查的统一响应信封。"""

    model_config = ConfigDict(
        json_schema_extra={"examples": [{"code": 200, "msg": "success", "data": {"status": "ok"}}]}
    )

    code: int = Field(default=200, description="业务状态码，与 HTTP 状态码一致", examples=[200])
    msg: str = Field(default="success", description="成功时固定为 success", examples=["success"])
    data: HealthData = Field(..., description="健康状态")


# ---------------------------------------------------------------------------
# 错误响应模型
# ---------------------------------------------------------------------------


class ErrorItem(BaseModel):
    """单条参数校验错误。"""

    field: str = Field(..., description="出错字段名或查询参数名，不带 body / query / path 前缀", examples=["title"])
    message: str = Field(..., description="可直接展示的中文错误说明", examples=["待办内容不能为空"])
    type: str = Field(..., description="错误类型，当前统一为 value_error", examples=["value_error"])


class ErrorData(BaseModel):
    """参数校验失败时的 data。"""

    errors: list[ErrorItem] = Field(..., description="参数校验错误明细，至少一项")


class ErrorResponse(BaseModel):
    """统一错误响应信封：``code`` 与 HTTP 状态码一致，``msg`` 为中文提示，``data`` 通常为 null。"""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "code": 422,
                    "msg": "参数校验失败：待办内容不能为空",
                    "data": {
                        "errors": [
                            {"field": "title", "message": "待办内容不能为空", "type": "value_error"}
                        ]
                    },
                },
                {"code": 404, "msg": "待办事项不存在", "data": None},
            ]
        }
    )

    code: int = Field(..., description="业务状态码，与 HTTP 状态码保持一致（404 / 422 / 405 / 500）", examples=[422])
    msg: str = Field(..., description="可直接展示的中文错误提示", examples=["参数校验失败：待办内容不能为空"])
    data: ErrorData | None = Field(default=None, description="参数校验失败时为 errors 明细，其余错误为 null")
