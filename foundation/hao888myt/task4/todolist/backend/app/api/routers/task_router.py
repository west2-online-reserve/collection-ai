from fastapi import APIRouter, Depends, Query

from app.api.deps import get_task_service
from app.core.config import get_settings
from app.core.exceptions import AppError
from app.core.response import ApiResponse, PageData, build_page
from app.schemas.task_schema import (
    BulkResult,
    TaskBulkStatusUpdate,
    TaskCreate,
    TaskOut,
    TaskStatusUpdate,
    TaskTagUpdate,
    TaskUpdate,
)
from app.services.task_service import TaskService

router = APIRouter(prefix="/tasks", tags=["事项管理"])
settings = get_settings()


@router.post(
    "", response_model=ApiResponse[TaskOut], status_code=201, summary="新增待办事项"
)
def create_task(
    payload: TaskCreate,
    service: TaskService = Depends(get_task_service),
) -> ApiResponse[TaskOut]:
    task = service.create_task(payload)
    return ApiResponse[TaskOut].success(TaskOut.model_validate(task), "创建成功")


@router.get("", response_model=ApiResponse[PageData[TaskOut]], summary="分页查询事项")
def list_tasks(
    status: str = Query(
        "all", pattern="^(all|pending|completed)$", description="all/pending/completed"
    ),
    keyword: str | None = Query(None, description="标题或描述关键字"),
    page: int = Query(1, ge=1),
    page_size: int = Query(settings.page_size_default, ge=1, le=settings.page_size_max),
    service: TaskService = Depends(get_task_service),
) -> ApiResponse[PageData[TaskOut]]:
    items, total = service.list_tasks(status, keyword, page, page_size)
    page_data = build_page(
        [TaskOut.model_validate(item) for item in items],
        total,
        page,
        page_size,
    )
    return ApiResponse[PageData[TaskOut]].success(page_data)


@router.get(
    "/search", response_model=ApiResponse[PageData[TaskOut]], summary="关键字检索事项"
)
def search_tasks(
    keyword: str = Query(..., min_length=1, description="标题或描述关键字"),
    page: int = Query(1, ge=1),
    page_size: int = Query(settings.page_size_default, ge=1, le=settings.page_size_max),
    service: TaskService = Depends(get_task_service),
) -> ApiResponse[PageData[TaskOut]]:
    items, total = service.search_tasks(keyword, page, page_size)
    page_data = build_page(
        [TaskOut.model_validate(item) for item in items],
        total,
        page,
        page_size,
    )
    return ApiResponse[PageData[TaskOut]].success(page_data)


@router.patch(
    "/status", response_model=ApiResponse[BulkResult], summary="批量修改全部事项状态"
)
def change_all_status(
    payload: TaskBulkStatusUpdate,
    service: TaskService = Depends(get_task_service),
) -> ApiResponse[BulkResult]:
    affected = service.change_all_status(payload.status)
    return ApiResponse[BulkResult].success(BulkResult(affected=affected), "更新成功")


@router.get("/{task_id}", response_model=ApiResponse[TaskOut], summary="按 id 查询事项")
def get_task(
    task_id: int,
    service: TaskService = Depends(get_task_service),
) -> ApiResponse[TaskOut]:
    task = service.get_task(task_id)
    return ApiResponse[TaskOut].success(TaskOut.model_validate(task))


@router.patch(
    "/{task_id}", response_model=ApiResponse[TaskOut], summary="修改事项标题或描述"
)
def update_task(
    task_id: int,
    payload: TaskUpdate,
    service: TaskService = Depends(get_task_service),
) -> ApiResponse[TaskOut]:
    task = service.update_task(task_id, payload)
    return ApiResponse[TaskOut].success(TaskOut.model_validate(task), "修改成功")


@router.patch(
    "/{task_id}/status", response_model=ApiResponse[TaskOut], summary="修改单条事项状态"
)
def change_status(
    task_id: int,
    payload: TaskStatusUpdate,
    service: TaskService = Depends(get_task_service),
) -> ApiResponse[TaskOut]:
    task = service.change_status(task_id, payload.status)
    return ApiResponse[TaskOut].success(TaskOut.model_validate(task), "更新成功")


@router.put(
    "/{task_id}/tags", response_model=ApiResponse[TaskOut], summary="整体替换事项标签"
)
def replace_tags(
    task_id: int,
    payload: TaskTagUpdate,
    service: TaskService = Depends(get_task_service),
) -> ApiResponse[TaskOut]:
    task = service.replace_tags(task_id, payload.tags)
    return ApiResponse[TaskOut].success(TaskOut.model_validate(task), "标签已更新")


@router.delete(
    "/{task_id}", response_model=ApiResponse[BulkResult], summary="逻辑删除单条事项"
)
def delete_task(
    task_id: int,
    service: TaskService = Depends(get_task_service),
) -> ApiResponse[BulkResult]:
    affected = service.delete_task(task_id)
    return ApiResponse[BulkResult].success(BulkResult(affected=affected), "删除成功")


@router.delete("", response_model=ApiResponse[BulkResult], summary="批量逻辑删除事项")
def delete_tasks(
    status: str = Query(
        "completed", pattern="^(completed|pending|all)$", description="删除范围"
    ),
    confirm: bool = Query(False, description="删除全部时必须为 true"),
    service: TaskService = Depends(get_task_service),
) -> ApiResponse[BulkResult]:
    if status == "all" and not confirm:
        raise AppError("删除全部事项需要 confirm=true 确认", status_code=400)
    affected = service.delete_tasks(status)
    return ApiResponse[BulkResult].success(BulkResult(affected=affected), "删除成功")
