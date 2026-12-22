import os
import tempfile
from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

TEST_DIR = Path(tempfile.mkdtemp(prefix="todolist_test_"))
os.environ["TODOLIST_DATABASE_PATH"] = str(TEST_DIR / "test.db")

from app.core.database import database
from app.main import app
from app.models.tag_model import TagModel
from app.models.task_model import TaskModel
from app.models.task_tag_model import TaskTagModel


@pytest.fixture(scope="session")
def client() -> Generator[TestClient, None, None]:
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def clean_database(client: TestClient) -> Generator[None, None, None]:
    # 每个用例前清空事项与标签，避免相互影响
    session = database.create_session()
    try:
        session.query(TaskTagModel).delete()
        session.query(TaskModel).delete()
        session.query(TagModel).delete()
        session.commit()
    finally:
        session.close()
    yield
