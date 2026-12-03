from datetime import datetime

from sqlalchemy import Select, func, or_, select, update
from sqlalchemy.orm import Session

from app.models.tag_model import TagModel
from app.models.task_model import TaskModel

ACTIVE_CONDITION = TaskModel.is_deleted.is_(False)
STATUS_VALUES = ("pending", "completed")


class TaskRepository:
    # 事项表的数据访问，所有语句默认排除逻辑删除记录
    def __init__(self, session: Session) -> None:
        self._session = session

    def get_active(self, task_id: int) -> TaskModel | None:
        # 按主键取未删除事项
        stmt = select(TaskModel).where(TaskModel.id == task_id, ACTIVE_CONDITION)
        return self._session.scalars(stmt).first()

    def _apply_filters(self, stmt: Select, status: str, keyword: str | None) -> Select:
        if status in STATUS_VALUES:
            stmt = stmt.where(TaskModel.status == status)
        if keyword:
            pattern = f"%{keyword}%"
            stmt = stmt.where(
                or_(
                    TaskModel.title.ilike(pattern),
                    TaskModel.description.ilike(pattern),
                )
            )
        return stmt

    def count(self, status: str = "all", keyword: str | None = None) -> int:
        stmt = select(func.count(TaskModel.id)).where(ACTIVE_CONDITION)
        stmt = self._apply_filters(stmt, status, keyword)
        total = self._session.scalar(stmt)
        return int(total or 0)

    def list_page(
        self,
        status: str,
        keyword: str | None,
        offset: int,
        limit: int,
    ) -> list[TaskModel]:
        stmt = select(TaskModel).where(ACTIVE_CONDITION)
        stmt = self._apply_filters(stmt, status, keyword)
        stmt = (
            stmt.order_by(TaskModel.created_at.desc(), TaskModel.id.desc())
            .offset(offset)
            .limit(limit)
        )
        return list(self._session.scalars(stmt).all())

    def count_by_tag(self, tag_id: int) -> int:
        stmt = select(func.count(TaskModel.id)).where(
            ACTIVE_CONDITION,
            TaskModel.tags.any(TagModel.id == tag_id),
        )
        total = self._session.scalar(stmt)
        return int(total or 0)

    def list_by_tag_page(
        self,
        tag_id: int,
        offset: int,
        limit: int,
    ) -> list[TaskModel]:
        stmt = (
            select(TaskModel)
            .where(
                ACTIVE_CONDITION,
                TaskModel.tags.any(TagModel.id == tag_id),
            )
            .order_by(TaskModel.created_at.desc(), TaskModel.id.desc())
            .offset(offset)
            .limit(limit)
        )
        return list(self._session.scalars(stmt).all())

    def create(self, title: str, description: str) -> TaskModel:
        task = TaskModel(title=title, description=description)
        self._session.add(task)
        self._session.flush()
        return task

    def change_status(self, task_id: int, status: str) -> int:
        values = self._status_values(status)
        stmt = (
            update(TaskModel)
            .where(TaskModel.id == task_id, ACTIVE_CONDITION)
            .values(**values)
        )
        result = self._session.execute(stmt)
        return int(result.rowcount or 0)

    def change_status_bulk(self, status: str) -> int:
        values = self._status_values(status)
        stmt = (
            update(TaskModel)
            .where(ACTIVE_CONDITION, TaskModel.status != status)
            .values(**values)
        )
        result = self._session.execute(stmt)
        return int(result.rowcount or 0)

    def soft_delete(self, task_id: int) -> int:
        stmt = (
            update(TaskModel)
            .where(TaskModel.id == task_id, ACTIVE_CONDITION)
            .values(is_deleted=True)
        )
        result = self._session.execute(stmt)
        return int(result.rowcount or 0)

    def soft_delete_bulk(self, status: str) -> int:
        stmt = update(TaskModel).where(ACTIVE_CONDITION)
        if status in STATUS_VALUES:
            stmt = stmt.where(TaskModel.status == status)
        stmt = stmt.values(is_deleted=True)
        result = self._session.execute(stmt)
        return int(result.rowcount or 0)

    def _status_values(self, status: str) -> dict:
        # 完成时补完成时间，回退待办时清空
        if status == "completed":
            return {"status": status, "completed_at": datetime.now()}
        return {"status": status, "completed_at": None}
