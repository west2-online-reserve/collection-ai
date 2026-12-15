from pydantic import BaseModel
from typing import Optional, List

class TodoCreate(BaseModel):
    title: str
    tags: Optional[str] = ""

class TodoOut(BaseModel):
    id: int
    title: str
    done: bool
    tags: str
    created_at: str
    class Config:
        from_attributes = True

class Resp(BaseModel):
    code: int = 0
    message: str = "ok"
    data: Optional[object] = None