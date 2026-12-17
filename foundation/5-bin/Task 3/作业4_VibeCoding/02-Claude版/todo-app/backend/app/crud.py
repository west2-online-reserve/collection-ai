"""数据访问层。

约定：所有查询、修改都从 `_alive()` 出发，即自动带上 `is_deleted = False`，
保证逻辑删除的数据既查不到，也改不到。
"""

import math
from datetime import datetime

from sqlalchemy import Select, func, select, update
from sqlalchemy.orm import Session

from .models import Tag, Todo, todo_tags
from .schemas import StatusFilter, TodoCreate, TodoUpdate


# ---------- 内部工具 ----------


def _alive() -> Select:
    """未被逻辑删除的待办。"""
    return select(Todo).where(Todo.is_deleted.is_(False))


def _apply_status(stmt: Select, status: StatusFilter) -> Select:
    if status == StatusFilter.completed:
        return stmt.where(Todo.is_completed.is_(True))
    if status == StatusFilter.pending:
        return stmt.where(Todo.is_completed.is_(False))
    return stmt


def _paginate(db: Session, stmt: Select, page: int, size: int) -> dict:
    total = db.scalar(select(func.count()).select_from(stmt.order_by(None).subquery()))
    items = db.scalars(
        stmt.order_by(Todo.is_completed.asc(), Todo.id.desc()).offset((page - 1) * size).limit(size)
    ).all()
    return {
        "items": items,
        "total": total,
        "page": page,
        "size": size,
        "pages": math.ceil(total / size) if total else 0,
    }


def _get_or_create_tags(db: Session, names: list[str]) -> list[Tag]:
    if not names:
        return []
    existing = {tag.name: tag for tag in db.scalars(select(Tag).where(Tag.name.in_(names)))}
    tags = []
    for name in names:
        tag = existing.get(name)
        if tag is None:
            tag = Tag(name=name)
            db.add(tag)
            existing[name] = tag
        tags.append(tag)
    return tags


# ---------- 增 ----------


def create_todo(db: Session, data: TodoCreate) -> Todo:
    todo = Todo(title=data.title, description=data.description)
    todo.tags = _get_or_create_tags(db, data.tags)
    db.add(todo)
    db.commit()
    db.refresh(todo)
    return todo


# ---------- 查 ----------


def get_todo(db: Session, todo_id: int) -> Todo | None:
    return db.scalar(_alive().where(Todo.id == todo_id))


def list_todos(db: Session, status: StatusFilter, page: int, size: int) -> dict:
    return _paginate(db, _apply_status(_alive(), status), page, size)


def search_todos(db: Session, keyword: str, status: StatusFilter, page: int, size: int) -> dict:
    # autoescape=True 会转义关键字中的 % 和 _，避免被当成 LIKE 通配符
    stmt = _alive().where(
        Todo.title.contains(keyword, autoescape=True) | Todo.description.contains(keyword, autoescape=True)
    )
    return _paginate(db, _apply_status(stmt, status), page, size)


def list_todos_by_tag(db: Session, tag_name: str, status: StatusFilter, page: int, size: int) -> dict:
    # 用 EXISTS 子查询（any）而不是 JOIN，避免一条待办因多个标签被重复计数
    stmt = _alive().where(Todo.tags.any(Tag.name == tag_name))
    return _paginate(db, _apply_status(stmt, status), page, size)


def list_tags(db: Session) -> list[dict]:
    """列出至少关联一条未删除待办的标签及数量。"""
    count = func.count(Todo.id)
    rows = db.execute(
        select(Tag.name, count)
        .join(todo_tags, todo_tags.c.tag_id == Tag.id)
        .join(Todo, Todo.id == todo_tags.c.todo_id)
        .where(Todo.is_deleted.is_(False))
        .group_by(Tag.id, Tag.name)
        .order_by(count.desc(), Tag.name)
    ).all()
    return [{"name": name, "count": n} for name, n in rows]


# ---------- 改 ----------


def update_todo(db: Session, todo: Todo, data: TodoUpdate) -> Todo:
    for field, value in data.model_dump(exclude_none=True).items():
        setattr(todo, field, value)
    db.commit()
    db.refresh(todo)
    return todo


def set_completed(db: Session, todo: Todo, completed: bool) -> Todo:
    if todo.is_completed != completed:
        todo.is_completed = completed
        todo.completed_at = datetime.now() if completed else None
        db.commit()
        db.refresh(todo)
    return todo


def set_all_completed(db: Session, completed: bool) -> int:
    """把所有未删除的待办（或已完成事项）批量切换状态，返回影响条数。"""
    now = datetime.now()
    result = db.execute(
        update(Todo)
        .where(Todo.is_deleted.is_(False), Todo.is_completed.is_(not completed))
        .values(is_completed=completed, completed_at=now if completed else None, updated_at=now)
    )
    db.commit()
    return result.rowcount


def set_tags(db: Session, todo: Todo, names: list[str]) -> Todo:
    todo.tags = _get_or_create_tags(db, names)
    todo.updated_at = datetime.now()
    db.commit()
    db.refresh(todo)
    return todo


# ---------- 删（逻辑删除） ----------


def soft_delete(db: Session, todo: Todo) -> None:
    now = datetime.now()
    todo.is_deleted = True
    todo.deleted_at = now
    todo.updated_at = now
    db.commit()


def soft_delete_many(db: Session, status: StatusFilter) -> int:
    """按状态批量逻辑删除：all / completed / pending，返回影响条数。"""
    now = datetime.now()
    stmt = update(Todo).where(Todo.is_deleted.is_(False))
    if status == StatusFilter.completed:
        stmt = stmt.where(Todo.is_completed.is_(True))
    elif status == StatusFilter.pending:
        stmt = stmt.where(Todo.is_completed.is_(False))
    result = db.execute(stmt.values(is_deleted=True, deleted_at=now, updated_at=now))
    db.commit()
    return result.rowcount
