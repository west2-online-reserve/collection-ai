from app.models.tag_model import TagModel
from app.models.task_model import TaskModel
from app.models.task_tag_model import TaskTagModel

__all__ = ["TagModel", "TaskModel", "TaskTagModel", "load_all_models"]


def load_all_models() -> None:
    # 显式触发模型导入，供建表前调用
    return None
