"""保存并显示单条书目信息。"""


class Book:
    """记录书目信息、总册数和可借册数。"""

    def __init__(self, id: str, name: str, author: str, total: int=0) -> None:
        if total < 0:
            raise ValueError("总册数不能为负数")
        self.name = name
        self.id = id
        self.author = author
        self.total = total
        self.quantity = total

    def __str__(self) -> str:
        return f"[{self.id}]《{self.name}》|作者：{self.author}|可借 {self.quantity}/{self.total}"
