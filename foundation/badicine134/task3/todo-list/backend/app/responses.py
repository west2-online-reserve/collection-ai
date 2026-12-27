"""统一响应结构与错误类型。"""

from __future__ import annotations

from typing import Any


def success(
    data: Any, *, status_code: int = 200, message: str = "success"
) -> dict[str, Any]:
    return {"code": status_code, "message": message, "data": data}


class TodoNotFoundError(Exception):
    """目标事项不存在或已经被逻辑删除。"""
