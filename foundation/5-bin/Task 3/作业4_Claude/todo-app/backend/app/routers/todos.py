"""待办事项接口：/api/v1/todos

注意：静态路径（/completed、/search、/mark-all-completed 等）必须声明在
/{todo_id} 之前，否则会先被动态路径匹配。
"""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query, status
from sqlalchemy.orm import Session

from .. import crud
from ..database import get_db
from ..models import Todo
from ..schemas import (
    ApiResponse,
    BatchResult,
    Page,
    StatusFilter,
    TagsUpdate,
    TodoCreate,
    TodoOut,
    TodoUpdate,
)
from .common import Pagination, ok

router = APIRouter(prefix="/api/v1/todos", tags=["待办事项"])

DB = Annotated[Session, Depends(get_db)]
TodoId = Annotated[int, Path(ge=1, description="待办事项 id")]


def get_alive_todo(todo_id: TodoId, db: DB) -> Todo:
    """依赖：按 id 取未删除的待办，不存在或已删除都返回 404。"""
    todo = crud.get_todo(db, todo_id)
    if todo is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"待办事项 {todo_id} 不存在")
    return todo


AliveTodo = Annotated[Todo, Depends(get_alive_todo)]


# ==================== 增 ====================


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    response_model=ApiResponse[TodoOut],
    summary="添加一条待办事项",
)
def create_todo(body: TodoCreate, db: DB):
    return ok(crud.create_todo(db, body), "创建成功")


# ==================== 查（集合） ====================


@router.get("", response_model=ApiResponse[Page[TodoOut]], summary="分页查看所有事项")
def list_all(db: DB, p: Pagination):
    return ok(crud.list_todos(db, StatusFilter.all, p.page, p.size))


@router.get("/completed", response_model=ApiResponse[Page[TodoOut]], summary="分页查看所有已完成事项")
def list_completed(db: DB, p: Pagination):
    return ok(crud.list_todos(db, StatusFilter.completed, p.page, p.size))


@router.get("/pending", response_model=ApiResponse[Page[TodoOut]], summary="分页查看所有待办事项")
def list_pending(db: DB, p: Pagination):
    return ok(crud.list_todos(db, StatusFilter.pending, p.page, p.size))


@router.get("/search", response_model=ApiResponse[Page[TodoOut]], summary="按关键字分页查询事项")
def search(
    db: DB,
    p: Pagination,
    keyword: Annotated[str, Query(min_length=1, max_length=100, description="匹配标题或描述")],
    status_: Annotated[StatusFilter, Query(alias="status", description="状态过滤")] = StatusFilter.all,
):
    keyword = keyword.strip()
    if not keyword:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "keyword 不能为空白")
    return ok(crud.search_todos(db, keyword, status_, p.page, p.size))


# ==================== 改（批量） ====================


@router.patch(
    "/mark-all-completed", response_model=ApiResponse[BatchResult], summary="将所有待办事项设置为已完成"
)
def mark_all_completed(db: DB):
    return ok({"affected": crud.set_all_completed(db, True)}, "已全部设为已完成")


@router.patch(
    "/mark-all-pending", response_model=ApiResponse[BatchResult], summary="将所有已完成事项设置为待办"
)
def mark_all_pending(db: DB):
    return ok({"affected": crud.set_all_completed(db, False)}, "已全部设为待办")


# ==================== 删（批量，逻辑删除） ====================


@router.delete("/completed", response_model=ApiResponse[BatchResult], summary="删除所有已完成事项")
def delete_completed(db: DB):
    return ok({"affected": crud.soft_delete_many(db, StatusFilter.completed)}, "已删除所有已完成事项")


@router.delete("/pending", response_model=ApiResponse[BatchResult], summary="删除所有待办事项")
def delete_pending(db: DB):
    return ok({"affected": crud.soft_delete_many(db, StatusFilter.pending)}, "已删除所有待办事项")


@router.delete("", response_model=ApiResponse[BatchResult], summary="删除所有事项")
def delete_all(db: DB):
    return ok({"affected": crud.soft_delete_many(db, StatusFilter.all)}, "已删除所有事项")


# ==================== 单条（通过 id） ====================


@router.get("/{todo_id}", response_model=ApiResponse[TodoOut], summary="通过 id 查询事项")
def get_one(todo: AliveTodo):
    return ok(todo)


@router.patch("/{todo_id}", response_model=ApiResponse[TodoOut], summary="通过 id 修改标题或描述")
def update_one(body: TodoUpdate, todo: AliveTodo, db: DB):
    return ok(crud.update_todo(db, todo, body), "修改成功")


@router.patch(
    "/{todo_id}/mark-completed", response_model=ApiResponse[TodoOut], summary="将一条事项设置为已完成"
)
def mark_completed(todo: AliveTodo, db: DB):
    return ok(crud.set_completed(db, todo, True), "已设为已完成")


@router.patch("/{todo_id}/mark-pending", response_model=ApiResponse[TodoOut], summary="将一条事项设置为待办")
def mark_pending(todo: AliveTodo, db: DB):
    return ok(crud.set_completed(db, todo, False), "已设为待办")


@router.put("/{todo_id}/tags", response_model=ApiResponse[TodoOut], summary="为事项打上/修改标签（整体替换）")
def replace_tags(body: TagsUpdate, todo: AliveTodo, db: DB):
    return ok(crud.set_tags(db, todo, body.tags), "标签已更新")


@router.delete("/{todo_id}", response_model=ApiResponse[None], summary="通过 id 删除一条事项")
def delete_one(todo: AliveTodo, db: DB):
    crud.soft_delete(db, todo)
    return ok(None, "删除成功")
