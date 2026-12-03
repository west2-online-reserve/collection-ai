from datetime import datetime

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.exceptions import TagLimitError, TaskNotFoundError
from app.models.task_model import TaskModel
from app.repositories.task_repository import TaskRepository
from app.schemas.task_schema import TaskCreate, TaskUpdate
from app.services.tag_service import TagService

TAG_NAME_MAX_LENGTH = 50


class TaskService:
    # 事项业务：增删改查、状态流转、标签绑定与逻辑删除
    def __init__(self, session: Session) -> None:
        self._session = session
        self._settings = get_settings()
        self._task_repository = TaskRepository(session)
        self._tag_service = TagService(session)

    def create_task(self, payload: TaskCreate) -> TaskModel:
        task = self._task_repository.create(
            payload.title.strip(),
            payload.description.strip(),
        )
        self._assign_tags(task, payload.tags)
        self._session.commit()
        return self.get_task(task.id)

    def get_task(self, task_id: int) -> TaskModel:
        # 取未删除事项，不存在即抛 404
        task = self._task_repository.get_active(task_id)
        if task is None:
            raise TaskNotFoundError(task_id)
        return task

    def list_tasks(
        self,
        status: str,
        keyword: str | None,
        page: int,
        page_size: int,
    ) -> tuple[list[TaskModel], int]:
        offset = (page - 1) * page_size
        total = self._task_repository.count(status, keyword)
        items = self._task_repository.list_page(status, keyword, offset, page_size)
        return items, total

    def search_tasks(
        self,
        keyword: str,
        page: int,
        page_size: int,
    ) -> tuple[list[TaskModel], int]:
        return self.list_tasks("all", keyword, page, page_size)

    def update_task(self, task_id: int, payload: TaskUpdate) -> TaskModel:
        task = self.get_task(task_id)
        if payload.title is not None:
            task.title = payload.title.strip()
        if payload.description is not None:
            task.description = payload.description.strip()
        task.updated_at = datetime.now()
        self._session.commit()
        return self.get_task(task_id)

    def change_status(self, task_id: int, status: str) -> TaskModel:
        affected = self._task_repository.change_status(task_id, status)
        if affected == 0:
            raise TaskNotFoundError(task_id)
        self._session.commit()
        self._session.expire_all()
        return self.get_task(task_id)

    def change_all_status(self, status: str) -> int:
        affected = self._task_repository.change_status_bulk(status)
        self._session.commit()
        return affected

    def replace_tags(self, task_id: int, raw_names: list[str]) -> TaskModel:
        task = self.get_task(task_id)
        self._assign_tags(task, raw_names)
        task.updated_at = datetime.now()
        self._session.commit()
        return self.get_task(task_id)

    def list_tasks_by_tag(
        self,
        tag_id: int,
        page: int,
        page_size: int,
    ) -> tuple[list[TaskModel], int]:
        self._tag_service.require_tag(tag_id)
        offset = (page - 1) * page_size
        total = self._task_repository.count_by_tag(tag_id)
        items = self._task_repository.list_by_tag_page(tag_id, offset, page_size)
        return items, total

    def delete_task(self, task_id: int) -> int:
        affected = self._task_repository.soft_delete(task_id)
        if affected == 0:
            raise TaskNotFoundError(task_id)
        self._session.commit()
        return affected

    def delete_tasks(self, status: str) -> int:
        affected = self._task_repository.soft_delete_bulk(status)
        self._session.commit()
        return affected

    def _assign_tags(self, task: TaskModel, raw_names: list[str]) -> None:
        # 归一化标签名后整体替换绑定关系
        names = self._normalize_names(raw_names)
        if len(names) > self._settings.max_tags_per_task:
            limit = self._settings.max_tags_per_task
            raise TagLimitError(f"单个事项最多绑定 {limit} 个标签")
        task.tags = self._tag_service.get_or_create_many(names)

    def _normalize_names(self, raw_names: list[str]) -> list[str]:
        names: list[str] = []
        for raw in raw_names:
            name = raw.strip()
            if not name:
                continue
            if len(name) > TAG_NAME_MAX_LENGTH:
                raise TagLimitError(f"标签名最多 {TAG_NAME_MAX_LENGTH} 个字符")
            if name in names:
                continue
            names.append(name)
        return names
