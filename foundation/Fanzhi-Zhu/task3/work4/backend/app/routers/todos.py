"""RESTful endpoints for todo items."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Path, Query, status
from sqlalchemy.orm import Session

from .. import service
from ..database import get_db
from ..schemas import (
    BulkCompletionResponse,
    DeleteResponse,
    DeleteScope,
    ErrorResponse,
    SortField,
    SortOrder,
    TodoCreate,
    TodoListResponse,
    TodoResponse,
    TodoStatsResponse,
    TodoStatus,
    TodoStatusUpdate,
    TodoTagsUpdate,
    TodoUpdate,
)

router = APIRouter(prefix="/todos", tags=["待办事项"])

_NOT_FOUND = {
    404: {"model": ErrorResponse, "description": "事项不存在或已经被逻辑删除"},
}
_VALIDATION = {
    422: {"model": ErrorResponse, "description": "请求参数或请求体校验失败"},
}


@router.post(
    "",
    response_model=TodoResponse,
    status_code=status.HTTP_201_CREATED,
    summary="新增待办事项",
    description="创建一条待办事项，可同时附带最多 8 个标签；标签会自动创建。",
    responses={**_VALIDATION},
)
def create_todo(payload: TodoCreate, db: Session = Depends(get_db)):
    todo = service.create_todo(db, payload)
    return {"code": 0, "message": "创建成功", "data": todo}


@router.get(
    "",
    response_model=TodoListResponse,
    summary="分页查询事项",
    description=(
        "支持按状态（all / active / completed）、关键字、标签筛选，"
        "并返回分页元信息。已逻辑删除的数据永远不会出现。"
    ),
    responses={**_VALIDATION},
)
def list_todos(
    status_filter: TodoStatus = Query(
        TodoStatus.all,
        alias="status",
        description="all=全部，active=待办，completed=已完成",
    ),
    q: str | None = Query(None, max_length=100, description="标题或描述关键字"),
    tag: str | None = Query(None, max_length=20, description="标签名，精确匹配"),
    page: int = Query(1, ge=1, description="页码，从 1 开始"),
    page_size: int = Query(10, ge=1, le=100, description="每页条数，最大 100"),
    sort: SortField = Query(SortField.created_at, description="排序字段"),
    order: SortOrder = Query(SortOrder.desc, description="排序方向"),
    db: Session = Depends(get_db),
):
    items, pagination = service.list_todos(
        db,
        status_filter=status_filter,
        keyword=q,
        tag=tag,
        page=page,
        page_size=page_size,
        sort=sort,
        order=order,
    )
    return {
        "code": 0,
        "message": "ok",
        "data": {"items": items, "pagination": pagination},
    }


@router.get(
    "/stats",
    response_model=TodoStatsResponse,
    summary="获取事项统计",
    description="返回未删除事项的总数、待办数、已完成数与完成率，供前端仪表盘使用。",
)
def get_stats(db: Session = Depends(get_db)):
    return {"code": 0, "message": "ok", "data": service.get_stats(db)}


@router.patch(
    "/completion",
    response_model=BulkCompletionResponse,
    summary="批量设置完成状态",
    description=(
        "把全部未删除的待办设为已完成（completed=true），"
        "或把全部已完成事项恢复为待办（completed=false）。"
        "返回实际发生变化的条数。"
    ),
    responses={**_VALIDATION},
)
def complete_all(payload: TodoStatusUpdate, db: Session = Depends(get_db)):
    data = service.set_all_completion(db, payload.completed)
    message = "全部待办已设为完成" if payload.completed else "全部已完成事项已恢复为待办"
    return {"code": 0, "message": message, "data": data}


@router.delete(
    "",
    response_model=DeleteResponse,
    summary="按范围批量逻辑删除",
    description=(
        "scope=active 删除全部待办，scope=completed 删除全部已完成，"
        "scope=all 删除全部事项。只写入删除标记，不从数据库物理删除。"
    ),
    responses={**_VALIDATION},
)
def delete_todos(
    scope: DeleteScope = Query(..., description="active / completed / all"),
    db: Session = Depends(get_db),
):
    data = service.delete_todos(db, scope)
    return {"code": 0, "message": f"已逻辑删除 {data['deleted']} 条事项", "data": data}


@router.get(
    "/{todo_id}",
    response_model=TodoResponse,
    summary="按 ID 查询单条事项",
    responses={**_NOT_FOUND, **_VALIDATION},
)
def get_todo(
    todo_id: int = Path(ge=1, description="事项 ID"),
    db: Session = Depends(get_db),
):
    return {"code": 0, "message": "ok", "data": service.get_todo(db, todo_id)}


@router.patch(
    "/{todo_id}",
    response_model=TodoResponse,
    summary="修改事项内容或标签",
    description="只更新请求体中出现的字段；传 tags 会整体替换原标签。",
    responses={**_NOT_FOUND, **_VALIDATION},
)
def update_todo(
    payload: TodoUpdate,
    todo_id: int = Path(ge=1, description="事项 ID"),
    db: Session = Depends(get_db),
):
    todo = service.update_todo(db, todo_id, payload)
    return {"code": 0, "message": "更新成功", "data": todo}


@router.patch(
    "/{todo_id}/completion",
    response_model=TodoResponse,
    summary="设置单条事项完成状态",
    description="completed=true 设为已完成，completed=false 恢复为待办。",
    responses={**_NOT_FOUND, **_VALIDATION},
)
def set_completion(
    payload: TodoStatusUpdate,
    todo_id: int = Path(ge=1, description="事项 ID"),
    db: Session = Depends(get_db),
):
    todo = service.set_todo_completion(db, todo_id, payload.completed)
    message = "已标记为完成" if payload.completed else "已恢复为待办"
    return {"code": 0, "message": message, "data": todo}


@router.put(
    "/{todo_id}/tags",
    response_model=TodoResponse,
    summary="替换事项标签",
    description="用请求中的标签集合整体替换原标签；传空数组表示清空标签。",
    responses={**_NOT_FOUND, **_VALIDATION},
)
def replace_tags(
    payload: TodoTagsUpdate,
    todo_id: int = Path(ge=1, description="事项 ID"),
    db: Session = Depends(get_db),
):
    todo = service.replace_todo_tags(db, todo_id, payload.tags)
    return {"code": 0, "message": "标签已更新", "data": todo}


@router.delete(
    "/{todo_id}",
    response_model=DeleteResponse,
    summary="逻辑删除单条事项",
    description="仅写入 is_deleted / deleted_at，不会物理删除记录。",
    responses={**_NOT_FOUND, **_VALIDATION},
)
def delete_todo(
    todo_id: int = Path(ge=1, description="事项 ID"),
    db: Session = Depends(get_db),
):
    data = service.delete_todo(db, todo_id)
    return {"code": 0, "message": "已删除", "data": data}
