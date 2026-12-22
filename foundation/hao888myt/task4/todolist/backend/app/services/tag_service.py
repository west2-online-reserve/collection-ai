from sqlalchemy.orm import Session

from app.core.exceptions import TagNotFoundError
from app.models.tag_model import TagModel
from app.repositories.tag_repository import TagRepository
from app.schemas.tag_schema import TagOut


class TagService:
    # 标签业务：按名称取用或新建，统计引用数量
    def __init__(self, session: Session) -> None:
        self._session = session
        self._tag_repository = TagRepository(session)

    def list_tags(self) -> list[TagOut]:
        # 列出标签并附上未删除事项计数
        rows = self._tag_repository.list_with_counts()
        result: list[TagOut] = []
        for tag, count in rows:
            result.append(TagOut(id=tag.id, name=tag.name, task_count=count))
        return result

    def require_tag(self, tag_id: int) -> TagModel:
        tag = self._tag_repository.get_by_id(tag_id)
        if tag is None:
            raise TagNotFoundError(tag_id)
        return tag

    def get_or_create(self, name: str) -> TagModel:
        tag = self._tag_repository.get_by_name(name)
        if tag is not None:
            return tag
        return self._tag_repository.create(name)

    def get_or_create_many(self, names: list[str]) -> list[TagModel]:
        tags: list[TagModel] = []
        for name in names:
            tags.append(self.get_or_create(name))
        return tags

    def create_tag(self, name: str) -> TagModel:
        tag = self.get_or_create(name)
        self._session.commit()
        return tag
