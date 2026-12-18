"""ORM 模型：todos 表（列名与 docs/API.md 1.3 完全一致）。"""

from __future__ import annotations

from sqlalchemy import CheckConstraint, Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from .database import Base


class Todo(Base):
    """待办事项。

    - ``is_deleted`` 在 SQLite 中以整数 0/1 存储：0 正常、1 已逻辑删除；
    - 时间统一存 UTC ISO8601 毫秒字符串（如 ``2026-12-16T15:40:00.123Z``），
      固定宽度格式保证按字符串排序与按时间排序一致。
    - 数据库层约束：``status`` 仅允许 pending / done，``is_deleted`` 仅允许 0 / 1
      （与 README「表结构」一致）；并为常用筛选 / 排序列建立索引。
    """

    __tablename__ = "todos"
    __table_args__ = (
        CheckConstraint("status IN ('pending', 'done')", name="ck_todos_status"),
        CheckConstraint("is_deleted IN (0, 1)", name="ck_todos_is_deleted"),
        Index("ix_todos_status", "status"),
        Index("ix_todos_is_deleted", "is_deleted"),
        Index("ix_todos_tag", "tag"),
        Index("ix_todos_created_at", "created_at"),
        # 列表查询固定按 is_deleted = 0 + created_at 倒序筛选/排序，复合索引更贴合
        Index("ix_todos_is_deleted_created_at", "is_deleted", "created_at"),
        # 启用 SQLite AUTOINCREMENT（DDL 为 INTEGER PRIMARY KEY AUTOINCREMENT），
        # 与 README「表结构」一致；即使极端情况下物理删行，id 也不会被复用
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    status: Mapped[str] = mapped_column(String(10), nullable=False, default="pending", server_default="pending")
    tag: Mapped[str | None] = mapped_column(String(30), nullable=True, default=None)
    is_deleted: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    created_at: Mapped[str] = mapped_column(String(32), nullable=False)
    updated_at: Mapped[str] = mapped_column(String(32), nullable=False)

    def __repr__(self) -> str:  # pragma: no cover - 调试辅助
        return f"<Todo id={self.id} title={self.title!r} status={self.status} deleted={self.is_deleted}>"
