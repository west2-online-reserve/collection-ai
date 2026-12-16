"""OpenAPI 文档元数据、示例与生成后处理。

FastAPI 在最终编码 OpenAPI 时会调用 ``jsonable_encoder(..., exclude_none=True)``，
这会把示例中的 ``null``（例如 ``{"tag": null}``、错误信封的 ``"data": null``）一并剥掉，
导致 Swagger UI 里「用 null 清除标签」的示例变成 ``{}``、错误示例缺少 ``"data": null``。

为保证文档示例与实际响应一致、且可直接在 Swagger UI 中执行，本模块在生成 OpenAPI 后做一次后处理：

- 操作级请求 / 响应示例来自 ``operation_examples`` 登记的原样（含 null）数据；
- 模型级示例来自 Pydantic 模型的 ``json_schema_extra["examples"]`` 与字段 ``examples`` 原值；
- ``install_openapi_examples`` 包装 ``app.openapi``，首次生成后回填并缓存。
"""

from __future__ import annotations

import copy
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel

from . import schemas as schemas_module
from .schemas import TODO_EXAMPLE, ErrorResponse

API_DESCRIPTION = """
「拾光清单」待办事项（TODO List）后端 API：基于 **FastAPI + SQLite**，提供待办的增删改查、状态切换、标签管理、组合筛选、分页与概览统计。

## 统一响应格式

所有接口（包括错误）都返回统一 JSON 信封：

```json
{"code": 200, "msg": "success", "data": {}}
```

- **成功**：HTTP `200`，`code` 为 `200`，`msg` 固定为 `success`。创建、删除同样返回 HTTP `200`，结果在 `data` 中。
- **失败**：HTTP 状态码与 `code` 一致，`msg` 为可直接展示的中文提示，`data` 通常为 `null`；参数校验失败（`422`）时 `data` 为 `{"errors": [{"field", "message", "type"}]}`。

| HTTP / code | 场景 | msg |
| --- | --- | --- |
| `400` | 请求体不是 UTF-8 编码的合法 JSON，或跨域预检请求被拒绝 | `请求体必须是 UTF-8 编码的 JSON` / `跨域预检请求被拒绝：…` |
| `404` | 事项不存在、已被逻辑删除、或接口路径不存在 | `待办事项不存在` / `接口不存在` |
| `405` | 请求方法不被允许 | `请求方法不被允许` |
| `422` | 查询参数、路径参数或请求体校验失败 | `参数校验失败：…` |
| `500` | 未预期的服务端错误 | `服务器内部错误，请稍后重试` |

## 数据与时间约定

- 时间字段均为 **UTC ISO 8601** 字符串，精确到毫秒并以 `Z` 结尾，例如 `2026-12-16T15:40:00.123Z`。
- 请求体只接受 UTF-8 编码的 JSON；未声明的多余字段返回 `422`，避免拼写错误被静默忽略。
- 同名查询参数只能出现一次（如 `?status=done&status=all` 返回 `422`），避免批量操作因取值歧义误删。
- 标题、标签、`keyword` 等文本不得包含无效的 Unicode（孤立代理项 `U+D800–U+DFFF`），否则返回 `422`。
- 列表默认按 `created_at` 倒序、`id` 倒序（最新创建在前），排序稳定。
- 关键字只匹配 `title`：子串匹配、ASCII 不区分大小写，`%` 与 `_` 按普通字符处理；`tag` 为精确匹配；多个筛选条件之间为 AND。
- `page` 为任意 ≥ 1 的整数：超过最后一页（包括超出 SQLite 整数范围的极端页码）仍返回 `200`、`items: []` 与真实 `total`；超出 SQLite `int64` 的正整数 `id` 与不存在的正整数 `id` 一样返回 `404 待办事项不存在`。

## 逻辑删除约定

- 删除接口只把 `is_deleted` 置为 `1` 并刷新 `updated_at`，数据库行与 `title`、`status`、`tag`、`created_at` 等原始数据保留。
- 列表、关键字搜索、标签筛选、分页统计、概览统计只包含 `is_deleted = 0` 的记录；按 id 查询/修改/删除已删除记录一律返回 `404 待办事项不存在`。
- 批量修改状态、批量删除只作用于 `is_deleted = 0` 的记录，不会改动已删除记录的任何字段，也不将其计入 `updated` / `deleted`。

## 在线调试

- Swagger UI：[/docs](/docs)
- ReDoc：[/redoc](/redoc)
- OpenAPI JSON：[/openapi.json](/openapi.json)
""".strip()

OPENAPI_TAGS: list[dict[str, Any]] = [
    {
        "name": "待办事项",
        "description": "待办事项的创建、查询、筛选分页、状态切换、标签管理、批量操作与逻辑删除。",
    },
    {
        "name": "系统",
        "description": "部署探活等系统辅助接口。",
    },
]

ERROR_DESCRIPTIONS: dict[int, str] = {
    400: "请求体不是 UTF-8 编码的合法 JSON（如 `charset=gbk` 或包含非法字节）。`msg` 为 `请求体必须是 UTF-8 编码的 JSON`，`data` 为 null；跨域预检被拒绝时 `msg` 形如 `跨域预检请求被拒绝：…`。",
    404: "事项不存在或已被逻辑删除。`msg` 为 `待办事项不存在`；若为未知路由则为 `接口不存在`。",
    405: "请求方法不被允许。`msg` 为 `请求方法不被允许`。",
    422: "参数校验失败。`msg` 形如 `参数校验失败：…`，`data.errors` 为 `{field, message, type}` 数组（`field` 不带 body / query / path 前缀，`type` 为 `value_error`）。",
    500: "未预期的服务端错误。`msg` 为 `服务器内部错误，请稍后重试`，详细堆栈仅记录在服务端日志。",
}


def error_responses(*codes: int) -> dict[int | str, dict[str, Any]]:
    """生成接口装饰器 ``responses`` 参数：为各错误状态码挂上 ErrorResponse 模型与说明。"""
    return {
        code: {"model": ErrorResponse, "description": ERROR_DESCRIPTIONS[code]}
        for code in codes
    }


# ---------------------------------------------------------------------------
# 响应示例（媒体类型级 examples；生成后由 restore_openapi_examples 原样回填，保留 null）
# ---------------------------------------------------------------------------

_NOT_FOUND_VALUE: dict[str, Any] = {"code": 404, "msg": "待办事项不存在", "data": None}
_METHOD_NOT_ALLOWED_VALUE: dict[str, Any] = {"code": 405, "msg": "请求方法不被允许", "data": None}
_BAD_REQUEST_VALUE: dict[str, Any] = {"code": 400, "msg": "请求体必须是 UTF-8 编码的 JSON", "data": None}
_SERVER_ERROR_VALUE: dict[str, Any] = {"code": 500, "msg": "服务器内部错误，请稍后重试", "data": None}

#: operationId → {"responses": {状态码: examples}, "request": 请求示例或 None}
_OPERATION_EXAMPLES: dict[str, dict[str, Any]] = {}


def validation_value(field: str, message: str) -> dict[str, Any]:
    """构造一条 422 校验失败响应示例。"""
    return {
        "code": 422,
        "msg": f"参数校验失败：{message}",
        "data": {"errors": [{"field": field, "message": message, "type": "value_error"}]},
    }


def success_value(data: Any) -> dict[str, Any]:
    """构造成功响应信封示例。"""
    return {"code": 200, "msg": "success", "data": data}


def _raw_response_examples(
    success: dict[str, Any],
    *,
    success_summary: str = "成功响应",
    not_found: bool = False,
    bad_request: bool = False,
    validation_examples: list[tuple[str, str, dict[str, Any]]] | None = None,
) -> dict[str, dict[str, Any]]:
    """构造「状态码 → 命名示例」的原始数据（保留 Python ``None``，不经过 FastAPI 编码）。"""
    raw: dict[str, dict[str, Any]] = {
        "200": {"success": {"summary": success_summary, "value": success}}
    }
    if not_found:
        raw["404"] = {
            "todo_not_found": {
                "summary": "事项不存在或已被逻辑删除",
                "value": _NOT_FOUND_VALUE,
            }
        }
    if bad_request:
        raw["400"] = {
            "invalid_utf8_body": {
                "summary": "请求体不是 UTF-8 编码的 JSON",
                "value": _BAD_REQUEST_VALUE,
            }
        }
    if validation_examples is not None:
        raw["422"] = {
            name: {"summary": summary, "value": value}
            for name, summary, value in validation_examples
        }
    raw["405"] = {
        "method_not_allowed": {
            "summary": "请求方法不被允许",
            "value": _METHOD_NOT_ALLOWED_VALUE,
        }
    }
    raw["500"] = {
        "server_error": {
            "summary": "未预期的服务端错误",
            "value": _SERVER_ERROR_VALUE,
        }
    }
    return raw


def operation_examples(
    operation_id: str,
    success: dict[str, Any],
    *,
    success_summary: str = "成功响应",
    not_found: bool = False,
    bad_request: bool = False,
    validation_examples: list[tuple[str, str, dict[str, Any]]] | None = None,
    request_examples: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """登记某个 operation 的请求 / 响应示例，并返回可传给 ``openapi_extra`` 的初始结构。

    ``openapi_extra`` 只负责让 FastAPI 生成带 examples 的骨架（示例里的 null 会被其最终编码剥掉）；
    ``restore_openapi_examples`` 会用这里登记的原始数据整段覆盖回来。
    """
    raw_responses = _raw_response_examples(
        success,
        success_summary=success_summary,
        not_found=not_found,
        bad_request=bad_request,
        validation_examples=validation_examples,
    )
    _OPERATION_EXAMPLES[operation_id] = {
        "responses": raw_responses,
        "request": copy.deepcopy(request_examples) if request_examples is not None else None,
    }
    extra: dict[str, Any] = {
        "responses": {
            code: {"content": {"application/json": {"examples": copy.deepcopy(examples)}}}
            for code, examples in raw_responses.items()
        }
    }
    if request_examples is not None:
        extra["requestBody"] = {
            "content": {"application/json": {"examples": copy.deepcopy(request_examples)}}
        }
    return extra


# 常用成功示例（与 docs/API.md 的示例保持一致）
TODO_SUCCESS_VALUE = success_value(TODO_EXAMPLE)
TODO_DONE_VALUE = success_value(
    {**TODO_EXAMPLE, "status": "done", "updated_at": "2026-12-16T15:45:00.456Z"}
)
TODO_TAGGED_VALUE = success_value(
    {**TODO_EXAMPLE, "tag": "紧急", "updated_at": "2026-12-16T15:45:00.456Z"}
)
TODO_LIST_VALUE = success_value({"items": [TODO_EXAMPLE], "total": 1, "page": 1, "size": 10})
STATS_VALUE = success_value(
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
)
BATCH_STATUS_VALUE = success_value({"status": "done", "updated": 5})
BATCH_DELETE_VALUE = success_value({"status": "done", "deleted": 3})
DELETE_ONE_VALUE = success_value({"id": 12, "deleted": 1})
HEALTH_VALUE = success_value({"status": "ok"})

# 常用 422 示例
VALIDATION_EXAMPLES: dict[str, tuple[str, str, dict[str, Any]]] = {
    "empty_title": ("标题为空或全为空白", "title", "待办内容不能为空"),
    "title_too_long": ("标题超过 200 个字符", "title", "待办内容长度不能超过 200 个字符"),
    "invalid_tag": ("标签超过 30 个字符", "tag", "标签长度不能超过 30 个字符"),
    "invalid_unicode_title": ("标题包含孤立代理项等无效 Unicode 字符", "title", "待办内容不能包含无效的 Unicode 字符"),
    "invalid_unicode_tag": ("标签包含孤立代理项等无效 Unicode 字符", "tag", "标签不能包含无效的 Unicode 字符"),
    "extra_status_field": ("创建时传入不允许的 status 字段", "status", "不支持的字段：status"),
    "extra_field": ("请求体含未声明字段", "priority", "不支持的字段：priority"),
    "invalid_status_body": ("请求体 status 非法", "status", "status 只能是 done 或 pending"),
    "missing_status_body": ("请求体缺少 status", "status", "status 不能为空，只能是 done 或 pending"),
    "missing_tag_body": ("请求体缺少 tag", "tag", "缺少必填字段 tag（清除标签请传 null）"),
    "invalid_id": ("路径参数 id 不是正整数", "id", "事项 id 必须是正整数"),
    "invalid_status_query": ("查询参数 status 非法", "status", "status 只能是 all、pending 或 done"),
    "missing_status_query": (
        "批量删除缺少必填查询参数 status",
        "status",
        "缺少必填查询参数 status，可选值为 all、pending 或 done",
    ),
    "invalid_page": ("page 小于 1", "page", "page 必须大于等于 1"),
    "invalid_size": ("size 超出 1–100", "size", "size 必须在 1–100 之间"),
    "page_not_integer": ("page 不是整数", "page", "page 必须是整数"),
    "extra_query": ("含未声明的查询参数", "foo", "不支持的查询参数：foo"),
    "duplicate_status_query": ("同名查询参数重复", "status", "查询参数 status 不能重复"),
}


def validation_examples(*names: str) -> list[tuple[str, str, dict[str, Any]]]:
    """按名称取常用 422 示例，生成 ``operation_examples`` 所需的列表。"""
    result: list[tuple[str, str, dict[str, Any]]] = []
    for name in names:
        summary, field, message = VALIDATION_EXAMPLES[name]
        result.append((name, summary, validation_value(field, message)))
    return result


# ---------------------------------------------------------------------------
# OpenAPI 生成后处理：把被 FastAPI 剥掉的 null 示例原样回填
# ---------------------------------------------------------------------------


def _schema_models() -> list[type[BaseModel]]:
    """收集 ``app.schemas`` 中定义的全部 Pydantic 模型（用于恢复组件级示例）。"""
    return [
        obj
        for obj in vars(schemas_module).values()
        if isinstance(obj, type)
        and issubclass(obj, BaseModel)
        and obj is not BaseModel
        and obj.__module__ == schemas_module.__name__
    ]


def restore_openapi_examples(schema: dict[str, Any]) -> None:
    """在 FastAPI 生成 OpenAPI 之后，把示例恢复为原始数据（完整保留 ``null``）。

    需要恢复两类示例：
    1. 操作级：``operation_examples`` 登记的请求体示例与各状态码响应示例；
    2. 模型级：``components.schemas[*].examples`` 与字段级 ``examples``（来自 Pydantic 原始定义）。
    """
    paths = schema.get("paths") or {}
    for path_item in paths.values():
        if not isinstance(path_item, dict):
            continue
        for operation in path_item.values():
            if not isinstance(operation, dict):
                continue
            entry = _OPERATION_EXAMPLES.get(str(operation.get("operationId", "")))
            if not entry:
                continue
            responses = operation.setdefault("responses", {})
            for code, examples in entry["responses"].items():
                response = responses.setdefault(code, {})
                content = response.setdefault("content", {}).setdefault("application/json", {})
                content["examples"] = copy.deepcopy(examples)
            request_examples = entry.get("request")
            if request_examples:
                request_body = operation.setdefault("requestBody", {})
                content = request_body.setdefault("content", {}).setdefault("application/json", {})
                content["examples"] = copy.deepcopy(request_examples)

    components = (schema.get("components") or {}).get("schemas") or {}
    for model in _schema_models():
        component = components.get(model.__name__)
        if not isinstance(component, dict):
            continue
        extra = model.model_config.get("json_schema_extra")
        if isinstance(extra, dict) and "examples" in extra:
            component["examples"] = copy.deepcopy(extra["examples"])
        properties = component.get("properties")
        if not isinstance(properties, dict):
            continue
        for field_name, field_info in model.model_fields.items():
            prop = properties.get(field_name)
            if not isinstance(prop, dict):
                continue
            examples = getattr(field_info, "examples", None)
            if examples:
                prop["examples"] = copy.deepcopy(list(examples))


def install_openapi_examples(app: FastAPI) -> None:
    """包装 ``app.openapi``：首次生成后回填示例并缓存；``/docs``、``/redoc``、``/openapi.json`` 均读取它。"""
    original_openapi = app.openapi

    def custom_openapi() -> dict[str, Any]:
        if app.openapi_schema:
            return app.openapi_schema
        schema = original_openapi()
        restore_openapi_examples(schema)
        app.openapi_schema = schema
        return schema

    app.openapi = custom_openapi  # type: ignore[method-assign]
