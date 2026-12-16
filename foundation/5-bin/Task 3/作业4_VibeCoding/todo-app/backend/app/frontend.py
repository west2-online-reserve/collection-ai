"""前端构建产物的静态托管中间件。

行为约定（不遮蔽 API，且 404 / 405 语义与无前端时保持一致）：
- 仅当 ``frontend/dist/index.html`` 存在时启用静态托管，使用 ``StaticFiles(html=True)``；
- ``/todos...``、``/health``、``/docs``、``/redoc``、``/openapi.json`` 永远交给后端路由优先处理；
- 仅拦截 GET / HEAD：``/`` 返回 ``index.html``，``/assets/...`` 等返回真实静态文件；
- 文件不存在（或尚未构建前端）时回落到后端路由：``/`` 返回 API 简介 JSON，其余路径得到统一 404 JSON；
- 非 GET / HEAD 请求原样交给后端路由，从而保留原生 405（请求方法不被允许）。

之所以采用中间件而不是 ``app.mount("/", StaticFiles(...))``：根挂载会截获所有路径与方法，
导致未知路径的 POST 被静态应用处理成 405、且在服务运行期间前端构建完成后必须重启才生效。
"""

from __future__ import annotations

from pathlib import Path

from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Receive, Scope, Send

#: 始终由后端优先处理的路径前缀（按路径段边界匹配）
_RESERVED_PREFIXES: tuple[str, ...] = ("/todos", "/health", "/docs", "/redoc")
_RESERVED_EXACT: frozenset[str] = frozenset({"/openapi.json"})


def is_backend_path(path: str) -> bool:
    """判断路径是否属于后端 API / 文档命名空间。"""
    if path in _RESERVED_EXACT:
        return True
    for prefix in _RESERVED_PREFIXES:
        if path == prefix or path.startswith(prefix + "/"):
            return True
    return False


class FrontendStaticMiddleware:
    """在 API 路由之外托管前端 ``dist`` 目录的纯 ASGI 中间件。"""

    def __init__(self, app: ASGIApp, dist_dir: Path | str) -> None:
        self.app = app
        self.dist_dir = Path(dist_dir)
        self._static: StaticFiles | None = None

    def _static_app(self) -> StaticFiles | None:
        """``dist/index.html`` 存在时返回（惰性创建的）StaticFiles，否则返回 None。"""
        try:
            if not (self.dist_dir / "index.html").is_file():
                return None
        except OSError:
            return None
        if self._static is None:
            self._static = StaticFiles(directory=str(self.dist_dir), html=True)
        return self._static

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        method = scope.get("method", "GET")
        path = scope.get("path", "/") or "/"

        # API / 文档命名空间与写方法始终走后端路由（保留原生 404 / 405 行为）
        if method not in ("GET", "HEAD") or is_backend_path(path):
            await self.app(scope, receive, send)
            return

        static = self._static_app()
        if static is None:
            await self.app(scope, receive, send)
            return

        try:
            await static(scope, receive, send)
        except StarletteHTTPException as exc:
            if exc.status_code != 404:
                raise
            # 静态文件不存在：交回后端路由，由统一异常处理器返回 JSON 404 信封
            await self.app(scope, receive, send)
