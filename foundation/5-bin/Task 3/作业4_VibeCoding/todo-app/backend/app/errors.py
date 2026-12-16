"""统一异常与错误响应：所有失败都返回 ``{code, msg, data}`` JSON 信封。

覆盖范围：
- 业务异常 ``ApiException``（如 404 待办事项不存在）；
- FastAPI / Pydantic 的 ``RequestValidationError`` → 中文 422 提示 + ``data.errors``；
- 路由层的 404（接口不存在）/ 405（方法不允许）等 ``StarletteHTTPException``；
- 未预期异常 → 记录堆栈并返回统一 500。
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .utils import sanitize_text

logger = logging.getLogger("todo_app")


class ApiException(Exception):
    """业务异常：携带 HTTP 状态码、中文提示与可选 data。"""

    def __init__(
        self,
        status_code: int,
        msg: str,
        data: Any = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(msg)
        self.status_code = status_code
        self.msg = msg
        self.data = data
        self.headers = headers


def todo_not_found() -> ApiException:
    """事项不存在或已被逻辑删除时的 404。"""
    return ApiException(404, "待办事项不存在")


def error_response(
    status_code: int,
    msg: str,
    data: Any = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    """构造统一错误信封响应。"""
    return JSONResponse(
        status_code=status_code,
        content={"code": status_code, "msg": msg, "data": data},
        headers=dict(headers) if headers else None,
    )


def _loc_source(loc: Sequence[Any]) -> tuple[str | None, list[str]]:
    """拆分错误位置中的来源（body/query/path）与字段路径。"""
    parts = [str(item) for item in loc]
    source = parts[0] if parts and parts[0] in ("body", "query", "path", "header", "cookie") else None
    field_parts = [item for item in parts if item not in ("body", "query", "path", "header", "cookie")]
    return source, field_parts


def _friendly_message(error: Mapping[str, Any], field: str, source: str | None) -> str:
    """把 Pydantic 错误翻译为可直接展示的中文提示。"""
    err_type = str(error.get("type", ""))
    ctx = error.get("ctx") or {}

    # 自定义 field_validator / BeforeValidator 抛出的 ValueError：直接使用其中文文案
    if err_type == "value_error":
        raw = ctx.get("error") if isinstance(ctx, Mapping) else None
        if raw is not None:
            return str(raw)
        raw_message = str(error.get("msg", ""))
        prefix = "Value error, "
        return raw_message[len(prefix):] if raw_message.startswith(prefix) else raw_message

    # 请求体的结构性错误
    if field == "body":
        if err_type == "missing":
            return "请求体不能为空"
        if err_type == "json_invalid":
            return "请求体不是合法的 JSON"
        if err_type in ("model_type", "model_attributes_type", "dict_type"):
            return "请求体必须是 JSON 对象"
        return "请求体格式不正确"

    # 多余字段 / 多余查询参数
    if err_type == "extra_forbidden":
        if source == "query":
            return f"不支持的查询参数：{field}"
        return f"不支持的字段：{field}"

    if field == "title":
        if err_type == "missing":
            return "待办内容不能为空"
        if err_type == "string_type":
            return "待办内容必须是字符串"
        return "待办内容格式不正确"

    if field == "status":
        if source == "query":
            if err_type == "missing":
                return "缺少必填查询参数 status，可选值为 all、pending 或 done"
            return "status 只能是 all、pending 或 done"
        if err_type == "missing":
            return "status 不能为空，只能是 done 或 pending"
        return "status 只能是 done 或 pending"

    if field == "tag":
        if source == "query":
            if err_type == "string_type":
                return "tag 必须是字符串"
            return "tag 必须是字符串"
        if err_type == "missing":
            return "缺少必填字段 tag（清除标签请传 null）"
        if err_type == "string_type":
            return "标签必须是字符串或 null"
        return "标签格式不正确"

    if field == "page":
        if err_type in ("int_parsing", "int_type", "int_from_float"):
            return "page 必须是整数"
        if err_type in ("greater_than_equal", "greater_than"):
            return "page 必须大于等于 1"
        if err_type == "missing":
            return "缺少查询参数 page"
        return "page 必须是大于等于 1 的整数"

    if field == "size":
        if err_type in ("int_parsing", "int_type", "int_from_float"):
            return "size 必须是整数"
        if err_type in ("greater_than_equal", "less_than_equal", "greater_than", "less_than"):
            return "size 必须在 1–100 之间"
        if err_type == "missing":
            return "缺少查询参数 size"
        return "size 必须是 1–100 之间的整数"

    if field == "keyword":
        if err_type == "string_type":
            return "keyword 必须是字符串"
        return "keyword 格式不正确"

    if field in ("id", "todo_id"):
        return "事项 id 必须是正整数"

    return "请求参数格式不正确"


def build_validation_errors(raw_errors: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """把 Pydantic 原始错误列表转换为 ``[{field, message, type}]``。

    - ``field`` 去掉 body / query / path 前缀，只保留字段名或查询参数名；
    - ``type`` 对外统一为 ``value_error``，与 docs/API.md 的示例保持一致。
    """
    result: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    for raw_error in raw_errors:
        loc = list(raw_error.get("loc") or ())
        source, field_parts = _loc_source(loc)
        err_type = str(raw_error.get("type", ""))
        field = field_parts[-1] if field_parts else (source or "request")

        # JSON 解析失败、请求体不是对象等结构性问题统一归到 body
        if err_type in ("json_invalid", "model_type", "model_attributes_type", "dict_type"):
            field = "body"
        # 查询参数模型如带模型名（旧版本行为），仍取最后一个字段名
        if source == "query" and field in ("TodoListQuery", "BulkDeleteQuery"):
            field = "query"
        # 字段名可能来自 JSON 的额外键（可能含孤立代理项）：替换为 U+FFFD，避免响应编码失败
        field = sanitize_text(field)

        message = _friendly_message(raw_error, field, source)
        dedupe_key = (field, message)
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        result.append({"field": field, "message": message, "type": "value_error"})

    if not result:
        result.append({"field": "request", "message": "请求参数不合法", "type": "value_error"})
    return result


def validation_error_response(raw_errors: Sequence[Mapping[str, Any]]) -> JSONResponse:
    """构造 422 参数校验失败响应：中文 msg + data.errors。"""
    errors = build_validation_errors(raw_errors)
    messages: list[str] = []
    for item in errors:
        if item["message"] not in messages:
            messages.append(item["message"])
    return error_response(422, "参数校验失败：" + "；".join(messages), {"errors": errors})


def configure_logging() -> None:
    """确保应用日志（尤其是 500 堆栈）输出到 stderr，由 uvicorn / 容器日志收集。"""
    logger.setLevel(logging.INFO)
    if not any(getattr(handler, "_todo_app_handler", False) for handler in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        handler._todo_app_handler = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
    logger.propagate = False


class UnhandledErrorMiddleware:
    """最外层兜底中间件：捕获未被处理的异常，记录完整堆栈并返回统一 500 JSON 信封。

    为什么不只依赖 ``@app.exception_handler(Exception)``：Starlette 会把 ``Exception``
    处理器放进最外层的 ``ServerErrorMiddleware``，它在发送响应后仍会重新抛出异常，
    由 uvicorn 记录（并关闭连接），同一个 keep-alive 连接上的后续请求可能被重置。
    这里在异常到达 ``ServerErrorMiddleware`` 之前捕获并直接发送信封，使 500 响应干净、
    连接可继续复用；同时 ``logger.exception`` 仍把完整堆栈写入服务端日志。
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        response_started = False

        async def send_wrapper(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            logger.exception(
                "未处理的服务端异常：%s %s", scope.get("method", "?"), scope.get("path", "?")
            )
            if response_started:
                # 响应已开始发送，无法再改写为 JSON 信封，交给服务器按连接中断处理
                raise
            await error_response(500, "服务器内部错误，请稍后重试")(scope, receive, send)


def register_exception_handlers(app: FastAPI) -> None:
    """注册全部异常处理器，替代 FastAPI 默认的 ``{"detail": ...}`` 格式。"""

    @app.exception_handler(ApiException)
    async def _handle_api_exception(_request: Request, exc: ApiException) -> JSONResponse:
        return error_response(exc.status_code, exc.msg, exc.data, exc.headers)

    @app.exception_handler(RequestValidationError)
    async def _handle_request_validation(_request: Request, exc: RequestValidationError) -> JSONResponse:
        return validation_error_response(exc.errors())

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        if exc.status_code == 404:
            msg = "接口不存在"
        elif exc.status_code == 405:
            msg = "请求方法不被允许"
        elif exc.status_code == 500:
            msg = "服务器内部错误，请稍后重试"
        elif exc.status_code == 422:
            # 理论上 FastAPI 的参数校验会走 RequestValidationError；兜底保持统一格式
            return validation_error_response([{"loc": ("request",), "type": "value_error", "msg": "请求参数不合法"}])
        elif exc.status_code == 400:
            # FastAPI 解析请求体失败（非 UTF-8 字节 / 非法 JSON）时抛 400 "There was an error parsing the body"；
            # 非法 JSON 语法通常已由 Pydantic 归入 422，这里只把编码 / 解析类 400 统一为中文信封。
            detail_text = exc.detail if isinstance(exc.detail, str) else ""
            if "error parsing the body" in detail_text.lower():
                msg = "请求体必须是 UTF-8 编码的 JSON"
            else:
                msg = "请求不合法"
        else:
            detail = exc.detail if isinstance(exc.detail, str) and exc.detail else None
            msg = detail or "请求处理失败"
        if exc.status_code >= 500:
            logger.error("HTTP %s: %s %s", exc.status_code, request.method, request.url.path)
        return error_response(exc.status_code, msg, None, getattr(exc, "headers", None))

    @app.exception_handler(Exception)
    async def _handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        # 记录完整堆栈，便于排查；响应中不泄露任何内部细节
        logger.exception("未处理的服务端异常：%s %s", request.method, request.url.path)
        return error_response(500, "服务器内部错误，请稍后重试", None)
