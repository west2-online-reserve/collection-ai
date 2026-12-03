from collections.abc import Generator

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import get_settings


class Base(DeclarativeBase):
    pass


class Database:
    # 持有引擎与会话工厂，负责建表与按请求发会话
    def __init__(self) -> None:
        settings = get_settings()
        self._engine = create_engine(
            settings.database_url,
            connect_args={"check_same_thread": False},
        )
        self._session_factory = sessionmaker(
            bind=self._engine,
            autoflush=False,
            expire_on_commit=False,
        )

    @property
    def engine(self) -> Engine:
        return self._engine

    def create_tables(self) -> None:
        # 建表前先确保数据目录存在
        settings = get_settings()
        settings.database_path.parent.mkdir(parents=True, exist_ok=True)
        Base.metadata.create_all(self._engine)

    def create_session(self) -> Session:
        # 供测试与脚本直接取一个独立会话
        return self._session_factory()

    def session(self) -> Generator[Session, None, None]:
        session = self._session_factory()
        try:
            yield session
        finally:
            session.close()


database = Database()
