"""SQLite 连接与建表。数据库文件默认位于项目内的 data/todo.db。"""
import os
from pathlib import Path

from sqlmodel import Session, SQLModel, create_engine

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
DEFAULT_DB_PATH = DATA_DIR / "todo.db"


def get_database_url() -> str:
    # 可通过环境变量 TODO_DB_PATH 指定其他位置（测试时会用临时文件）
    db_path = Path(os.environ.get("TODO_DB_PATH", DEFAULT_DB_PATH))
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{db_path}"


engine = create_engine(get_database_url(), connect_args={"check_same_thread": False})


def init_db() -> None:
    SQLModel.metadata.create_all(engine)


def get_session():
    with Session(engine) as session:
        yield session
