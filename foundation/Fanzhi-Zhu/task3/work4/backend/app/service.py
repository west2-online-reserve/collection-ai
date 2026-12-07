"""Todo business logic.

The single rule that must never leak: every read and every mutation first
filters ``Todo.is_deleted == False``.  Deletes only flip that flag.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

from fastapi import HTTPException, status
from sqlalchemy import case, func, or_, select, update
from sqlalchemy.orm import Session, selectinload

from .models import Tag, Todo, todo_tags
from .schemas import (
    DeleteScope,
    SortField,
    SortOrder,
    TodoCreate,
    TodoStatus,
    TodoUpdate,
)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _not_found() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail="待办事项不存在或已被删除",
    )


def _visible_todo(db: Session, todo_id: int) -> Todo:
    todo = db.scalar(
        select(Todo)
        .options(selectinload(Todo.tags))
        .where(Todo.id == todo_id, Todo.is_deleted.is_(False))
    )
    if todo is None:
        raise _not_found()
    return todo


def _tags_for_names(db: Session, names: list[str]) -> list[Tag]:
    """Resolve tag names to rows, creating any that do not exist yet."""
    if not names:
        return []

    existing = db.scalars(select(Tag).where(Tag.name.in_(names))).all()
    by_name = {tag.name: tag for tag in existing}
    resolved: list[Tag] = []
    for name in names:
        tag = by_name.get(name)
        if tag is None:
            tag = Tag(name=name)
            db.add(tag)
            db.flush()
            by_name[name] = tag
        resolved.append(tag)
    return resolved


def _like_pattern(keyword: str) -> str:
    escaped = (
        keyword.strip()
        .replace("\\", "\\\\")
        .replace("%", "\\%")
        .replace("_", "\\_")
    )
    return f"%{escaped}%"


def create_todo(db: Session, payload: TodoCreate) -> Todo:
    todo = Todo(
        title=payload.title,
        description=payload.description,
        tags=_tags_for_names(db, payload.tags),
    )
    db.add(todo)
    db.commit()
    db.refresh(todo)
    return todo


def list_todos(
    db: Session,
    *,
    status_filter: TodoStatus,
    keyword: str | None,
    tag: str | None,
    page: int,
    page_size: int,
    sort: SortField,
    order: SortOrder,
) -> tuple[list[Todo], dict[str, int | bool]]:
    conditions = [Todo.is_deleted.is_(False)]

    if status_filter == TodoStatus.active:
        conditions.append(Todo.completed.is_(False))
    elif status_filter == TodoStatus.completed:
        conditions.append(Todo.completed.is_(True))

    if keyword and keyword.strip():
        pattern = _like_pattern(keyword)
        conditions.append(
            or_(
                Todo.title.ilike(pattern, escape="\\"),
                func.coalesce(Todo.description, "").ilike(pattern, escape="\\"),
            )
        )

    tag = tag.strip() if tag else None

    stmt = (
        select(Todo)
        .options(selectinload(Todo.tags))
        .where(*conditions)
    )
    count_stmt = (
        select(func.count(func.distinct(Todo.id)))
        .select_from(Todo)
        .where(*conditions)
    )

    if tag:
        stmt = stmt.join(Todo.tags).where(Tag.name == tag)
        count_stmt = count_stmt.join(Todo.tags).where(Tag.name == tag)

    sort_column = {
        SortField.created_at: Todo.created_at,
        SortField.updated_at: Todo.updated_at,
        SortField.title: func.lower(Todo.title),
    }[sort]
    if order == SortOrder.asc:
        stmt = stmt.order_by(sort_column.asc(), Todo.id.asc())
    else:
        stmt = stmt.order_by(sort_column.desc(), Todo.id.desc())

    total = int(db.scalar(count_stmt) or 0)
    total_pages = math.ceil(total / page_size) if total else 0
    items = list(
        db.scalars(stmt.offset((page - 1) * page_size).limit(page_size)).all()
    )

    pagination = {
        "page": page,
        "page_size": page_size,
        "total": total,
        "total_pages": total_pages,
        "has_prev": page > 1 and total > 0,
        "has_next": page < total_pages,
    }
    return items, pagination


def get_todo(db: Session, todo_id: int) -> Todo:
    return _visible_todo(db, todo_id)


def update_todo(db: Session, todo_id: int, payload: TodoUpdate) -> Todo:
    todo = _visible_todo(db, todo_id)
    data = payload.model_dump(exclude_unset=True)

    tags_supplied = "tags" in data
    tags = data.pop("tags", None)
    changed = False

    for field in ("title", "description"):
        if field in data:
            setattr(todo, field, data[field])
            changed = True

    if tags_supplied:
        todo.tags = _tags_for_names(db, tags or [])
        changed = True

    if changed:
        todo.updated_at = utcnow()
    db.commit()
    db.refresh(todo)
    return todo


def set_todo_completion(db: Session, todo_id: int, completed: bool) -> Todo:
    todo = _visible_todo(db, todo_id)
    if todo.completed != completed:
        todo.completed = completed
        todo.completed_at = utcnow() if completed else None
        todo.updated_at = utcnow()
        db.commit()
        db.refresh(todo)
    return todo


def set_all_completion(db: Session, completed: bool) -> dict:
    now = utcnow()
    result = db.execute(
        update(Todo)
        .where(Todo.is_deleted.is_(False), Todo.completed.is_(not completed))
        .values(
            completed=completed,
            completed_at=now if completed else None,
            updated_at=now,
        )
        .execution_options(synchronize_session=False)
    )
    db.commit()
    return {
        "affected": int(result.rowcount or 0),
        "completed": completed,
        "updated_at": now,
    }


def replace_todo_tags(db: Session, todo_id: int, tags: list[str]) -> Todo:
    todo = _visible_todo(db, todo_id)
    todo.tags = _tags_for_names(db, tags)
    todo.updated_at = utcnow()
    db.commit()
    db.refresh(todo)
    return todo


def delete_todo(db: Session, todo_id: int) -> dict:
    todo = _visible_todo(db, todo_id)
    now = utcnow()
    todo.is_deleted = True
    todo.deleted_at = now
    todo.updated_at = now
    db.commit()
    return {"deleted": 1, "scope": "id"}


def delete_todos(db: Session, scope: DeleteScope) -> dict:
    conditions = [Todo.is_deleted.is_(False)]
    if scope == DeleteScope.active:
        conditions.append(Todo.completed.is_(False))
    elif scope == DeleteScope.completed:
        conditions.append(Todo.completed.is_(True))

    now = utcnow()
    result = db.execute(
        update(Todo)
        .where(*conditions)
        .values(is_deleted=True, deleted_at=now, updated_at=now)
        .execution_options(synchronize_session=False)
    )
    db.commit()
    return {"deleted": int(result.rowcount or 0), "scope": scope.value}


def get_stats(db: Session) -> dict:
    row = db.execute(
        select(
            func.count(Todo.id).label("total"),
            func.coalesce(
                func.sum(case((Todo.completed.is_(False), 1), else_=0)), 0
            ).label("active"),
            func.coalesce(
                func.sum(case((Todo.completed.is_(True), 1), else_=0)), 0
            ).label("completed"),
        ).where(Todo.is_deleted.is_(False))
    ).one()
    total = int(row.total or 0)
    active = int(row.active or 0)
    completed = int(row.completed or 0)
    rate = round((completed / total) * 100, 1) if total else 0.0
    return {
        "total": total,
        "active": active,
        "completed": completed,
        "completion_rate": rate,
    }


def list_tags(db: Session) -> list[dict]:
    rows = db.execute(
        select(Tag.name, func.count(Todo.id).label("count"))
        .select_from(Tag)
        .join(todo_tags, todo_tags.c.tag_id == Tag.id)
        .join(Todo, Todo.id == todo_tags.c.todo_id)
        .where(Todo.is_deleted.is_(False))
        .group_by(Tag.id, Tag.name)
        .order_by(func.count(Todo.id).desc(), Tag.name.asc())
    ).all()
    return [{"name": name, "count": int(count)} for name, count in rows]
