"""SQLite 引擎、会话工厂与每请求会话依赖。

设计要点：
- 引擎与会话工厂挂在 ``app.state`` 上，由 ``create_app`` 按配置创建，不使用全局共享 session；
- 每个请求通过 ``get_db`` 获取独立 Session，请求结束后必定关闭，避免连接/事务泄漏；
- SQLite 使用 ``check_same_thread=False``（同步端点在线程池中执行），并设置 busy_timeout。
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine, URL
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from starlette.requests import Request


class Base(DeclarativeBase):
    """所有 ORM 模型的声明式基类。"""


def build_engine(db_path: Path) -> Engine:
    """创建 SQLite 引擎；父目录不存在时自动创建。"""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # 使用 URL.create 直接传入文件路径，避免路径中的空格 / 中文 / # 等字符被当成 URL 语法
    url = URL.create("sqlite", database=str(db_path))
    engine = create_engine(
        url,
        connect_args={"check_same_thread": False, "timeout": 30},
        pool_pre_ping=True,
    )

    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:  # noqa: ANN001
        cursor = dbapi_connection.cursor()
        try:
            # 并发写入时最多等待 30 秒，而不是立刻抛 "database is locked"
            cursor.execute("PRAGMA busy_timeout = 30000")
        finally:
            cursor.close()

    return engine


def build_session_factory(engine: Engine) -> sessionmaker[Session]:
    """创建会话工厂：关闭自动 flush，commit 后保留已加载属性。"""
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False, class_=Session)


def ensure_schema(engine: Engine) -> None:
    """幂等建表；导入 models 以确保 ORM 模型已注册到 metadata。"""
    from . import models  # noqa: F401  （导入即注册 todos 表）

    Base.metadata.create_all(bind=engine)


def get_db(request: Request) -> Iterator[Session]:
    """FastAPI 依赖：每个请求一个 Session，响应结束后关闭。"""
    session_factory: sessionmaker[Session] = request.app.state.session_factory
    session = session_factory()
    try:
        yield session
    finally:
        session.close()
