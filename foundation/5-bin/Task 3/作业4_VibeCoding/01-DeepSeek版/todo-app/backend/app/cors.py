"""CORS 中间件：在 Starlette ``CORSMiddleware`` 基础上统一错误信封。

Starlette 对「被拒绝的预检请求」默认返回 400 纯文本（如 ``Disallowed CORS origin``）。
本项目要求所有错误都是 ``{code, msg, data}`` JSON 信封，因此这里仅重写
``preflight_response``：允许的预检保持原样（200 + CORS 头）；被拒绝的预检转为
400 JSON 信封（保留 Vary / Allow-Methods / Max-Age 等非内容头）。
"""

from __future__ import annotations

from fastapi.responses import JSONResponse
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import Response
from starlette.datastructures import Headers

_FAILURE_LABELS: dict[str, str] = {
    "origin": "来源",
    "method": "请求方法",
    "headers": "请求头",
    "private-network": "私有网络请求",
}


class UnifiedCORSMiddleware(CORSMiddleware):
    """保留 Starlette CORS 全部行为，只把预检失败的 400 纯文本替换为统一 JSON 信封。"""

    def preflight_response(self, request_headers: Headers) -> Response:
        response = super().preflight_response(request_headers)
        if response.status_code != 400:
            # 允许的预检：原样返回 200 + CORS 头
            return response

        failure_text = ""
        body = getattr(response, "body", b"")
        if isinstance(body, (bytes, bytearray)):
            failure_text = bytes(body).decode("utf-8", errors="replace")
        # 形如 "Disallowed CORS origin, method"
        raw_parts = failure_text.replace("Disallowed CORS ", "").split(", ")
        labels = [_FAILURE_LABELS.get(part.strip(), part.strip()) for part in raw_parts if part.strip()]
        msg = "跨域预检请求被拒绝" + ("：不允许的" + "、".join(labels) if labels else "")

        # 保留 Vary / Allow-Methods / Max-Age 等头，丢弃纯文本响应的 content-type / content-length
        headers = {
            key: value
            for key, value in response.headers.items()
            if key.lower() not in ("content-type", "content-length")
        }
        return JSONResponse(
            status_code=400,
            content={"code": 400, "msg": msg, "data": None},
            headers=headers,
        )
