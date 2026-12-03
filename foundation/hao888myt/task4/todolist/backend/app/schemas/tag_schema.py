from pydantic import BaseModel, ConfigDict, Field


class TagCreate(BaseModel):
    # 新建标签的请求体
    name: str = Field(min_length=1, max_length=50)


class TagBrief(BaseModel):
    # 标签精简信息，嵌入事项响应
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str


class TagOut(TagBrief):
    # 标签列表项，附带未删除事项计数
    task_count: int = 0
