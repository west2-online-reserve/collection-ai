"""图书馆命令行菜单。"""
from book import Book
from library import Library


def show_menu() -> None:
    print("========== 白龙图书馆 ==========")
    print("今天想做什么？")
    print("1. 添加图书")
    print("2. 查询图书")
    print("3. 借阅图书")
    print("4. 归还图书")
    print("5. 显示所有图书")
    print("6. 删除图书")
    print("7. 查看借阅记录")
    print("0. 退出")


def add_book(library: Library) -> None:
    """添加图书。"""
    book_id = input("请输入书目编号（保留前导零）：")
    name = input("请输入书名：")
    author = input("请输入作者：")
    total_str = input("请输入总册数：")
    try:
        total = int(total_str)
        if total <= 0:
            print("总册数必须是正整数。")
            return
    except ValueError:
        print("总册数必须是整数。")
        return
    new_book = Book(book_id, name, author, total)
    success = library.add_book(new_book)
    if success:
        print(f"已添加图书：{new_book}")


def find_book(library: Library) -> None:
    book_id = input("请输入书目编号：")
    book = library.find_book(book_id)
    if book is None:
        print(f"书目编号 {book_id} 不存在。")
    else:
        print(book)


def borrow_book(library: Library) -> None:
    book_id = input("请输入书目编号：")
    success = library.borrow_book(book_id)
    if success:
        print(f"成功借阅书目编号 {book_id}。")


def return_book(library: Library) -> None:
    loan_id = input("请输入借阅编号：")
    success = library.return_book(loan_id)
    if success:
        print(f"成功归还借阅编号 {loan_id}。")


def remove_book(library: Library) -> None:
    book_id = input("请输入书目编号：")
    success = library.remove_book(book_id)
    if success:
        print(f"已删除书目编号 {book_id}。")


def show_books(library: Library) -> None:
    library.show_books()


def show_borrowed(library: Library) -> None:
    if not library.borrowed:
        print("暂无借阅记录。")
        return
    for loan_id, record in library.borrowed.items():
        book_id = record["book_id"]
        returned = record["returned"]
        status = "已归还" if returned else "未归还"
        print(f"借阅编号 {loan_id} | 书目编号 {book_id} | 状态：{status}")


def main() -> None:
    library = Library()
    while True:
        show_menu()
        choice = input("请输入选项：")
        if choice == "1":
            add_book(library)
        elif choice == "2":
            find_book(library)
        elif choice == "3":
            borrow_book(library)
        elif choice == "4":
            return_book(library)
        elif choice == "5":
            show_books(library)
        elif choice == "6":
            remove_book(library)
        elif choice == "7":
            show_borrowed(library)
        elif choice == "0":
            print("退出程序。")
            break
        else:
            print("无效输入，请重新选择。")


if __name__ == "__main__":
    main()
