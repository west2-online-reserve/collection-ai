# Python 学习笔记

## 1. 列表、字典和列表推导式

图书馆里，同一本书可以借两次。我用借阅编号作为字典的键，书目编号和归还状态放在内层字典里。如果把书目编号当成外层的键，第二次给 `"008"` 赋值就会覆盖第一次的记录。

```python
loans = {
    "L001": {"book_id": "008", "returned": True},
    "L002": {"book_id": "008", "returned": False},
}
books = [record["book_id"] for loan_id, record in loans.items()]
pending = [loan_id for loan_id, record in loans.items() if not record["returned"]]
print(books)
print(pending)
print(loans["L002"]["returned"])
```

```text
['008', '008']
['L002']
False
```

我记列表推导式的方法是，**前面是我要什么，中间是从哪里拿，后面是筛选条件**。如果全部都要，就省略后面的条件。

第二轮循环中，`.items()` 提供的一对键和值分别是 `"L002"` 和 `{"book_id": "008", "returned": False}`。第一个列表取书目编号，所以有两个相同的值。第二个列表只保留未归还的借阅编号。

## 2. 函数与 lambda

按库存排序时，我要的是排好序的整条书目记录。库存数字只用来比较大小。

```python
books = [{"name": "云图", "stock": 3}, {"name": "星图", "stock": 0}]


def sort_by_stock(book: dict) -> int:
    return book["stock"]


ordered = sorted(books, key=sort_by_stock)
by_lambda = sorted(books, key=lambda book: book["stock"])
print(ordered)
print(ordered == by_lambda)
```

```text
[{'name': '星图', 'stock': 0}, {'name': '云图', 'stock': 3}]
True
```

写 `key=sort_by_stock` 时，我把函数本身交给了 `sorted`。第一次调用时，函数拿到《云图》的完整字典，返回整数 `3`。如果写成 `key=sort_by_stock()`，函数会立刻被调用，这时还没传入书目，缺少参数。

`lambda book: book["stock"]` 把同样的取值操作写成了一个匿名函数。冒号前是参数，后面的表达式给出返回值。

## 3. 类、魔法方法和面向对象

图书馆只有一种书，共 3 册，借出 1 册后，`len(library)` 等于 1，这本书的 `quantity` 等于 2。前者统计书目种类，后者记录这本书还剩几册可借。

| 写法 | 在图书馆项目中的作用 |
| --- | --- |
| `Book(...)` | 创建一本书的实例，由 `__init__` 初始化它的属性 |
| `self` | 指向当前实例，例如 `self.quantity` 是当前书目的可借册数 |
| `print(book)` | 用 `__str__` 返回的字符串显示书目信息 |
| `len(library)` | 调用 `Library.__len__`，通过 `len(self.books)` 统计字典中有多少个键 |

在 `Library.__len__` 里面写 `len(self)` 会再次调用当前对象的 `__len__`，如此反复，最终触发 `RecursionError`。

如果想把作者显示在书名前面，我只需要改 `Book.__str__`。如果想修改借阅条件，就去看 `Library.borrow_book`。这样调整显示格式时不用碰借阅逻辑。

## 4. 类型注解

如果只关心是否归还，可以把第一节的记录简化成下面的形式。

```python
def pending_ids(loans: dict[str, bool]) -> list[str]:
    return [key for key, returned in loans.items() if not returned]


print(pending_ids({"L001": True, "L002": False}))
```

```text
['L002']
```

`dict[str, bool]` 表示键是字符串，值是布尔值。`list[str]` 表示返回的列表里每个元素都是字符串。第一节的外层字典把编号映射到另一个字典，可以用 `dict[str, dict[str, str | bool]]` 描述它。

如果把函数体换成 `return 123`，类型检查工具可以提示返回类型不匹配。直接运行时，Python 不会因为这条注解就把整数转换成列表。

## 5. 生成器与 yield

```python
def positives(numbers):
    for n in numbers:
        if n > 0:
            yield n


reader = positives([-3, 0, 5, 8])
print(next(reader))
print(next(reader))
print(next(reader, "结束"))
```

```text
5
8
结束
```

第一次取值时，循环检查了 3 个数。前两个不满足条件，到了 `5` 才执行 `yield` 并暂停。第二次从暂停的位置继续，取到 `8`。第三次生成器已经没有值可给，所以得到指定的默认值。

如果把唯一的 `yield n` 换成 `return n`，直接调用这个函数就会得到整数 `5`。此时 `reader` 是整数，调用 `next(reader)` 会触发 `TypeError`。

## 6. 装饰器

我刚开始容易把两个 `return` 的执行顺序弄反。把装饰过程拆成两行就比较好理解了。

```python
def announce(func):
    def wrapper():
        return f"[广播] {func()}"
    return wrapper


def bell():
    return "叮咚"


new_func = announce(bell)
message = new_func()
print(message)
```

```text
[广播] 叮咚
```

第一行先执行外层的 `return wrapper`，把函数交给 `new_func`。这时还没有调用 `bell`。第二行调用 `new_func()`，内层才执行 `func()`，把加上前缀的字符串返回给 `message`。

沿用上面的 `announce`，也可以在定义时直接装饰 `bell`。

```python
@announce
def bell():
    return "叮咚"


print(bell())
```

这样定义相当于在原函数定义后执行 `bell = announce(bell)`。

## 7. 正则表达式 re

借阅编号的格式是大写 `L` 后跟 3 位半角数字。`[0-9]` 匹配一位数字，`{3}` 表示前面的规则重复三次。

```python
import re

pattern = r"L[0-9]{3}"
text = "L0012"
print(re.fullmatch(pattern, text))
print(re.findall(pattern, text))
print(re.sub(pattern, "[编号]", text))
```

```text
None
['L001']
[编号]2
```

`fullmatch` 要求整串符合规则，`L0012` 多了一个数字，所以匹配失败。`findall` 在不加边界时能找到开头的 `L001`。`sub` 只替换匹配到的部分，最后的 `2` 仍留在原处。

如果只想从一段话里提取独立编号，我会再检查左右两侧，排除紧挨英文字母、半角数字或下划线的情况，避免从更长的编号中误取一部分。
