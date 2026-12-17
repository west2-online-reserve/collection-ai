"""应用配置：全部支持通过环境变量覆盖，便于开发、测试与部署使用不同配置。"""

import os
from pathlib import Path

# backend/ 目录
BASE_DIR = Path(__file__).resolve().parent.parent

# 数据库连接串，默认使用 backend/todo.db（SQLite）
DATABASE_URL = os.getenv("TODO_DATABASE_URL", f"sqlite:///{BASE_DIR / 'todo.db'}")

# 允许跨域访问的前端地址，多个用英文逗号分隔
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "TODO_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",")
    if origin.strip()
]

# 前端构建产物目录；存在时由后端一并托管，实现单进程部署
FRONTEND_DIST = Path(
    os.getenv("TODO_FRONTEND_DIST", str(BASE_DIR.parent / "frontend" / "dist"))
)

# 分页参数
DEFAULT_PAGE_SIZE = 10
MAX_PAGE_SIZE = 100
