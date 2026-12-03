from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    # 全站配置，支持 TODOLIST_ 前缀环境变量覆盖
    model_config = SettingsConfigDict(
        env_prefix="TODOLIST_",
        env_file=".env",
        extra="ignore",
    )

    app_name: str = "TodoList API"
    app_version: str = "1.0.0"
    api_prefix: str = "/api/v1"
    database_path: Path = BACKEND_ROOT / "data" / "todolist.db"
    page_size_default: int = 10
    page_size_max: int = 100
    max_tags_per_task: int = 10
    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

    @property
    def database_url(self) -> str:
        # 由数据库文件路径拼出 SQLite 连接串
        return f"sqlite:///{self.database_path.as_posix()}"


def get_settings() -> Settings:
    return Settings()
