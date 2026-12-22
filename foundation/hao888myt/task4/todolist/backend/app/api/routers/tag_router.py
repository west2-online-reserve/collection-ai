from fastapi import APIRouter, Depends, Query

from app.api.deps import get_tag_service, get_task_service
from app.core.config import get_settings
from app.core.response import ApiResponse, PageData, build_page
from app.schemas.tag_schema import TagCreate, TagOut
from app.schemas.task_schema import TaskOut
from app.services.tag_service import TagService
from app.services.task_service import TaskService

router = APIRouter(prefix="/tags", tags=["标签管理"])
settings = get_settings()


@router.get("", response_model=ApiResponse[list[TagOut]], summary="查询全部标签")
def list_tags(
    service: TagService = Depends(get_tag_service),
) -> ApiResponse[list[TagOut]]:
    tags = service.list_tags()
    return ApiResponse[list[TagOut]].success(tags)


@router.post(
    "", response_model=ApiResponse[TagOut], status_code=201, summary="新建标签"
)
def create_tag(
    payload: TagCreate,
    service: TagService = Depends(get_tag_service),
) -> ApiResponse[TagOut]:
    tag = service.create_tag(payload.name.strip())
    return ApiResponse[TagOut].success(TagOut.model_validate(tag), "创建成功")


@router.get(
    "/{tag_id}/tasks",
    response_model=ApiResponse[PageData[TaskOut]],
    summary="按标签筛选事项",
)
def list_tasks_by_tag(
    tag_id: int,
    page: int = Query(1, ge=1),
    page_size: int = Query(settings.page_size_default, ge=1, le=settings.page_size_max),
    service: TaskService = Depends(get_task_service),
) -> ApiResponse[PageData[TaskOut]]:
    items, total = service.list_tasks_by_tag(tag_id, page, page_size)
    page_data = build_page(
        [TaskOut.model_validate(item) for item in items],
        total,
        page,
        page_size,
    )
    return ApiResponse[PageData[TaskOut]].success(page_data)
