"""管理图书库存和借阅记录。"""
from book import Book
from typing import TypedDict


class LoanRecord(TypedDict):
    book_id: str
    returned: bool


class Library:
    """管理书目和借阅记录。"""

    def __init__(self) -> None:
        """初始化空字典和计数器。"""
        self.books: dict[str, Book] = {}
        self.borrowed: dict[str, LoanRecord] = {}
        self.next_loan_id = 1

    def add_book(self, book: Book) -> bool:
        """添加一本书。若编号重复，原有库存不变。"""
        if book.id not in self.books:
            self.books[book.id] = book
            return True
        else:
            print(f"书目编号 {book.id} 已存在，无法添加。")
            return False

    def __len__ (self) -> int:
        """返回不同书目的数量。"""
        return len(self.books)

    def borrow_book(self, book_id: str) -> bool:
        """借阅一本书。若库存为零或编号不存在，返回 False。"""
        if book_id not in self.books:
            print(f"书目编号 {book_id} 不存在，无法借阅。")
            return False
        if self.books[book_id].quantity <= 0:
            print(f"书目编号 {book_id} 库存为零，无法借阅。")
            return False
        self.books[book_id].quantity -= 1
        loan_id = f"L{self.next_loan_id:03d}"
        self.borrowed[loan_id] = {"book_id": book_id, "returned": False}
        self.next_loan_id += 1
        return True

    def return_book(self, loan_id: str) -> bool:
        if loan_id not in self.borrowed:
            print(f"借阅编号 {loan_id} 不存在，无法归还。")
            return False
        if self.borrowed[loan_id]["returned"]:
            print(f"借阅编号 {loan_id} 已归还，无法重复归还。")
            return False
        book_id = self.borrowed[loan_id]["book_id"]
        self.books[book_id].quantity += 1
        self.borrowed[loan_id]["returned"] = True
        return True

    def find_book(self, book_id: str) -> Book | None:
        """按书目编号查找书目。若找不到，返回 None。"""
        return self.books.get(book_id, None)

    def remove_book(self, book_id: str) -> bool:
        if book_id not in self.books:
            print(f"书目编号 {book_id} 不存在，无法删除。")
            return False
        if self.books[book_id].quantity < self.books[book_id].total:
            print(f"书目编号 {book_id} 尚有未归还的书，无法删除。")
            return False
        del self.books[book_id]
        return True

    def show_books(self) -> None:
        """显示所有书目的信息。"""
        if not self.books:
            print("图书馆暂无书目。")
            return
        for book in self.books.values():
            print(book)
