from collections.abc import Generator

from fastapi import Depends
from sqlalchemy.orm import Session

from app.core.database import database
from app.services.tag_service import TagService
from app.services.task_service import TaskService


def get_db_session() -> Generator[Session, None, None]:
    # 每个请求独享一个数据库会话
    yield from database.session()


def get_task_service(session: Session = Depends(get_db_session)) -> TaskService:
    return TaskService(session)


def get_tag_service(session: Session = Depends(get_db_session)) -> TagService:
    return TagService(session)
