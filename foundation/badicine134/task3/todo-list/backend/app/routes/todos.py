"""待办事项 REST 接口。"""

from __future__ import annotations

from fastapi import APIRouter, Path, Query, status

from .. import repository
from ..responses import TodoNotFoundError, success
from ..schemas import (
    ApiResponse,
    DeletedCount,
    PaginatedTodos,
    TagCount,
    TodoCreate,
    TodoOut,
    TodoStatusFilter,
    TodoStatusUpdate,
    TodoTagUpdate,
    UpdatedCount,
)

router = APIRouter()
tags_router = APIRouter()

TODO_NOT_FOUND = "待办事项不存在"


@router.post(
    "/todos",
    response_model=ApiResponse[TodoOut],
    status_code=status.HTTP_201_CREATED,
    summary="新增一条待办事项",
)
def create_todo(payload: TodoCreate) -> dict:
    todo = repository.create_todo(payload.title, payload.description, payload.tag)
    return success(todo, status_code=status.HTTP_201_CREATED, message="待办事项已创建")


@router.get(
    "/todos",
    response_model=ApiResponse[PaginatedTodos],
    summary="查询事项列表（支持状态、关键字、标签筛选和分页）",
)
def list_todos(
    status_filter: TodoStatusFilter = Query(
        default=TodoStatusFilter.all,
        alias="status",
        description="all：全部；pending：待办；completed：已完成",
    ),
    keyword: str | None = Query(
        default=None, max_length=100, description="在标题和描述中搜索关键字"
    ),
    tag: str | None = Query(
        default=None, max_length=20, description="按标签精确筛选"
    ),
    page: int = Query(default=1, ge=1, description="页码，从 1 开始"),
    page_size: int = Query(default=10, ge=1, le=100, description="每页条数，1–100"),
) -> dict:
    data = repository.list_todos(
        status=status_filter,
        keyword=keyword,
        tag=tag,
        page=page,
        page_size=page_size,
    )
    return success(data)


# 固定路径放在带参数路径之前，避免 /todos/status 被当成一条事项的 id。
@router.patch(
    "/todos/status",
    response_model=ApiResponse[UpdatedCount],
    summary="批量设置所有未删除事项的完成状态",
)
def set_all_todos_status(payload: TodoStatusUpdate) -> dict:
    updated = repository.set_all_status(payload.completed)
    return success({"updated_count": updated})


@router.get(
    "/todos/{todo_id}",
    response_model=ApiResponse[TodoOut],
    summary="按 id 查询一条事项",
)
def get_todo(
    todo_id: int = Path(description="事项 id", ge=1),
) -> dict:
    todo = repository.get_todo(todo_id)
    if todo is None:
        raise TodoNotFoundError(todo_id)
    return success(todo)


@router.patch(
    "/todos/{todo_id}/status",
    response_model=ApiResponse[TodoOut],
    summary="将一条事项设为已完成或待办",
)
def set_todo_status(
    payload: TodoStatusUpdate,
    todo_id: int = Path(description="事项 id", ge=1),
) -> dict:
    todo = repository.set_status(todo_id, payload.completed)
    if todo is None:
        raise TodoNotFoundError(todo_id)
    message = "已设为已完成" if payload.completed else "已设为待办"
    return success(todo, message=message)


@router.patch(
    "/todos/{todo_id}/tag",
    response_model=ApiResponse[TodoOut],
    summary="设置、修改或清除一条事项的标签",
)
def set_todo_tag(
    payload: TodoTagUpdate,
    todo_id: int = Path(description="事项 id", ge=1),
) -> dict:
    todo = repository.set_tag(todo_id, payload.tag)
    if todo is None:
        raise TodoNotFoundError(todo_id)
    message = "标签已更新" if payload.tag is not None else "标签已清除"
    return success(todo, message=message)


@router.delete(
    "/todos/{todo_id}",
    response_model=ApiResponse[DeletedCount],
    summary="逻辑删除一条事项",
)
def delete_todo(
    todo_id: int = Path(description="事项 id", ge=1),
) -> dict:
    deleted = repository.delete_todo(todo_id)
    if not deleted:
        raise TodoNotFoundError(todo_id)
    return success({"deleted_count": 1}, message="待办事项已删除")


@router.delete(
    "/todos",
    response_model=ApiResponse[DeletedCount],
    summary="按状态批量逻辑删除事项",
)
def delete_todos(
    status_filter: TodoStatusFilter = Query(
        alias="status",
        description="必填。all：所有未删除事项；pending：所有待办；completed：所有已完成",
    ),
) -> dict:
    deleted = repository.delete_todos(status_filter)
    return success({"deleted_count": deleted}, message="待办事项已删除")


@tags_router.get(
    "/tags",
    response_model=ApiResponse[list[TagCount]],
    summary="查看当前未删除事项使用中的标签及数量",
)
def list_tags() -> dict:
    return success(repository.list_tags())
