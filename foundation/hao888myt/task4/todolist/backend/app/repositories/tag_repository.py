from sqlalchemy import and_, func, select
from sqlalchemy.orm import Session

from app.models.tag_model import TagModel
from app.models.task_model import TaskModel
from app.models.task_tag_model import TaskTagModel


class TagRepository:
    # 标签表的数据访问，不含业务判断
    def __init__(self, session: Session) -> None:
        self._session = session

    def get_by_id(self, tag_id: int) -> TagModel | None:
        return self._session.get(TagModel, tag_id)

    def get_by_name(self, name: str) -> TagModel | None:
        stmt = select(TagModel).where(TagModel.name == name)
        return self._session.scalars(stmt).first()

    def create(self, name: str) -> TagModel:
        tag = TagModel(name=name)
        self._session.add(tag)
        self._session.flush()
        return tag

    def list_with_counts(self) -> list[tuple[TagModel, int]]:
        # 统计每个标签下未删除事项的数量
        stmt = (
            select(TagModel, func.count(TaskModel.id))
            .outerjoin(TaskTagModel, TaskTagModel.tag_id == TagModel.id)
            .outerjoin(
                TaskModel,
                and_(
                    TaskModel.id == TaskTagModel.task_id,
                    TaskModel.is_deleted.is_(False),
                ),
            )
            .group_by(TagModel.id)
            .order_by(TagModel.id)
        )
        rows = self._session.execute(stmt).all()
        return [(row[0], int(row[1])) for row in rows]
