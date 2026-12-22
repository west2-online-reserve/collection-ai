class AppError(Exception):
    # 业务异常基类，携带 HTTP 状态码与业务码
    def __init__(self, message: str, status_code: int = 400, code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        if code is None:
            self.code = status_code
        else:
            self.code = code


class TaskNotFoundError(AppError):
    # 事项不存在或已被逻辑删除
    def __init__(self, task_id: int) -> None:
        super().__init__(f"事项 {task_id} 不存在", status_code=404)


class TagNotFoundError(AppError):
    # 标签不存在
    def __init__(self, tag_id: int) -> None:
        super().__init__(f"标签 {tag_id} 不存在", status_code=404)


class TagLimitError(AppError):
    # 单条事项的标签数量或长度越界
    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=400)
