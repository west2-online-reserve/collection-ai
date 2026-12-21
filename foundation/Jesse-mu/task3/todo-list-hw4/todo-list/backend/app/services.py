"""业务逻辑：所有读写都只针对 is_deleted = False 的数据。"""
from sqlalchemy import func, or_
from sqlalchemy import exists, literal_column, text
from sqlmodel import Session, select

from .models import Todo, TodoState, utcnow
from .schemas import Page, TodoCreate, TodoRead, TodoUpdate


class TodoNotFound(Exception):
    pass


def to_read(todo: Todo) -> TodoRead:
    return TodoRead(
        id=todo.id or 0,
        title=todo.title,
        description=todo.description,
        tags=list(todo.tags or []),
        state=todo.state,
        created_at=todo.created_at,
        updated_at=todo.updated_at,
    )


def _active():
    return select(Todo).where(Todo.is_deleted == False)  # noqa: E712


def get_active(session: Session, todo_id: int) -> Todo:
    todo = session.get(Todo, todo_id)
    if todo is None or todo.is_deleted:
        raise TodoNotFound(todo_id)
    return todo


def create(session: Session, payload: TodoCreate) -> TodoRead:
    todo = Todo(title=payload.title, description=payload.description.strip(), tags=payload.tags)
    session.add(todo)
    session.commit()
    session.refresh(todo)
    return to_read(todo)


def get_one(session: Session, todo_id: int) -> TodoRead:
    return to_read(get_active(session, todo_id))


def list_page(
    session: Session,
    state: TodoState | None,
    keyword: str | None,
    tag: str | None,
    page: int,
    page_size: int,
) -> Page[TodoRead]:
    stmt = _active()
    if state is not None:
        stmt = stmt.where(Todo.state == state)
    if keyword and keyword.strip():
        # 转义 LIKE 通配符，避免用户输入的 % / _ 被当作通配符
        kw = keyword.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        pattern = f"%{kw}%"
        stmt = stmt.where(or_(Todo.title.like(pattern, escape="\\"), Todo.description.like(pattern, escape="\\")))
    if tag and tag.strip():
        # tags 以 JSON 数组存储，json_each 展开后精确匹配
        stmt = stmt.where(
            exists(
                select(literal_column("1"))
                .select_from(text("json_each(todos.tags)"))
                .where(literal_column("json_each.value") == tag.strip())
            )
        )
    total = session.exec(select(func.count()).select_from(stmt.subquery())).one()
    stmt = stmt.order_by(Todo.created_at.desc(), Todo.id.desc()).offset((page - 1) * page_size).limit(page_size)
    items = [to_read(t) for t in session.exec(stmt).all()]
    total_pages = (total + page_size - 1) // page_size
    return Page(items=items, total=total, page=page, page_size=page_size, total_pages=total_pages)


def update_content(session: Session, todo_id: int, payload: TodoUpdate) -> TodoRead:
    todo = get_active(session, todo_id)
    if payload.title is not None:
        todo.title = payload.title
    if payload.description is not None:
        todo.description = payload.description.strip()
    todo.updated_at = utcnow()
    session.add(todo)
    session.commit()
    session.refresh(todo)
    return to_read(todo)


def set_state_one(session: Session, todo_id: int, state: TodoState) -> TodoRead:
    todo = get_active(session, todo_id)
    todo.state = state
    todo.updated_at = utcnow()
    session.add(todo)
    session.commit()
    session.refresh(todo)
    return to_read(todo)


def set_state_many(session: Session, from_state: TodoState, to_state: TodoState) -> int:
    todos = session.exec(_active().where(Todo.state == from_state)).all()
    for t in todos:
        t.state = to_state
        t.updated_at = utcnow()
        session.add(t)
    session.commit()
    return len(todos)


def set_tags(session: Session, todo_id: int, tags: list[str]) -> TodoRead:
    todo = get_active(session, todo_id)
    todo.tags = tags
    todo.updated_at = utcnow()
    session.add(todo)
    session.commit()
    session.refresh(todo)
    return to_read(todo)


def delete_one(session: Session, todo_id: int) -> TodoRead:
    todo = get_active(session, todo_id)
    todo.is_deleted = True
    todo.updated_at = utcnow()
    session.add(todo)
    session.commit()
    session.refresh(todo)
    return to_read(todo)


def delete_many(session: Session, state: TodoState | None) -> int:
    stmt = _active()
    if state is not None:
        stmt = stmt.where(Todo.state == state)
    todos = session.exec(stmt).all()
    for t in todos:
        t.is_deleted = True
        t.updated_at = utcnow()
        session.add(t)
    session.commit()
    return len(todos)
