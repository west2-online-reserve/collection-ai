# Python 语法学习笔记

有些方法名和定义我直接照着资料记了下来。光看定义有点干，下面也放了几个作业里的例子，方便我回头看。

## 一、基础容器

### 1.1 列表 (List)

拿卡牌游戏来说，一手牌里可以有好几张“杀”，摸到牌就往手牌里加，打出去再删掉。这里用列表就很方便。

*   **特点**：可以存储不同类型的元素；元素**有序**、可以**重复**、元素**可修改**。
*   **获取与修改**：
    *   正向索引：`s[0]`；反向索引：`s[-1]`。
    *   切片：`序列数据[开始索引:结束索引:步长]`。
    *   修改：`s[5] = "ABC"`。
    *   删除：`del s[6]`。
*   **遍历**：
    ```python
    for item in s:
        print(item)
    ```
*   **常用内置方法**：
    *   `append()`：在列表的尾部追加元素。 `s.append(10086)`
    *   `insert()`：在指定索引之前，插入元素。 `s.insert(0, 92)`
    *   `remove()`：移除列表中第一个匹配到的值。 `s.remove(75)`
    *   `pop()`：删除列表中指定索引位置的元素（未指定索引，默认删除最后一个）。 `s.pop(2)`
    *   `sort()`：对列表进行排序。 `s.sort()`
    *   `reverse()`：反转列表元素。 `s.reverse()`

### 1.2 字典 (Dict)

对战里要查属性克制，我用的是两层字典。比如 `TYPE_CHART.get("火", {}).get("草", 1.0)`，先找到火系对应的那张表，再查打草系的倍率。第一层没查到就给个空字典，这样后面还能接着用 `.get()`。第二层没查到就按 1 倍算。

*   **特点**：以键值对 `key:value` 存储；键 (key) 不重复。`value` 可以为任意类型的数据，`key` 不能为可变类型（如 list, set, dict）。
*   **常用操作**：
    *   **添加**：`字典名称[key] = value`
    *   **删除**：`字典名称.pop(key)`（删除指定的key，并返回对应的value）；`del 字典名称[key]`（删除指定的键值对）。
    *   **修改**：`字典名称[key] = value`
    *   **查询**：
        *   `字典名称[key]`（根据key获取value）
        *   `字典名称.get(key)`（根据key获取value，更安全）
        *   `字典名称.keys()` / `.values()` / `.items()`

### 1.3 集合 (Set)
*   **特点**：唯一性、无序、不重复、可修改。`S1 = { ... }` 或 `S2 = set()`。
*   **常用方法**：
    *   `add()`：添加元素。
    *   `remove()`：移除指定元素（不存在将报错）。
    *   `pop()` 会拿出并删除集合里的一个元素，不能指定拿哪一个。
    *   `clear()`：清空集合。
    *   `difference()` / `union()` / `intersection()`：差集 / 并集 / 交集。
    *   运算符：交集 `&`，并集 `|`。
    *   集合推导式用花括号，比如 `{x for x in [1, 1, 2, 3] if x > 1}`，结果是 `{2, 3}`。

### 1.4 元组 (Tuple)
*   **常用方法**：
    *   `count()`：统计某元素出现的次数。
    *   `index()`：查找某元素的索引位置（第一次出现的位置）。
*   **组包与解包**：`x, y, z = t2`

### 1.5 几种容器放在一起看
| 容器类型 | 有序性 | 重复元素 | 可变性 | 索引访问 | 切片操作 | 使用场景 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **字符串 (str)** | 有序 | 允许 | 不可变 | 支持 | 支持 | 文本处理 |
| **列表 (list)** | 有序 | 允许 | 可变 | 支持 | 支持 | 有序可重复数据集合 |
| **元组 (tuple)** | 有序 | 允许 | 不可变 | 支持 | 支持 | 固定数据记录 |
| **集合 (set)** | 无序 | 不允许 | 可变 | 不支持 | 不支持 | 去重数据集合 |
| **字典 (dict)** | 有序(3.7+) | key不允许 | 可变 | 不支持 | 不支持 | 键值对 |

---

## 二、 函数
### 2.1 函数和返回值

`print` 和 `return` 在终端里看起来容易混。比如下面这段代码，第一行输出是 5，第二行却是 `None`。

```python
def add(a, b):
    print(a + b)

result = add(2, 3)
print(result)
```

函数里只写了 `print`，所以 5 已经显示在终端里了，但 `result` 没拿到这个数。要拿它接着算，就得把函数里的那行换成 `return a + b`。如果写 `return a, b`，得到的就是一个元组。

*   **传参方式**：
    *   位置参数、关键字参数（顺序不影响）。
    *   混用：位置参数位于关键字参数前面。
    *   默认参数：有默认值的参数，放在最后。
    *   不定长参数：位置传递 `*args`（元组，适用于数量不确定的数据）；关键字传递 `**kwargs`（字典，适用于处理数量不确定的键值）。
*   **作用域**：`global` 声明全局变量。
*   **递归调用**：指函数中自己调用自己的情况，**必须有终点**。
*   **函数嵌套调用**：遵循栈结构，先进后出。
*   **常用内置函数**：`sum()`（求和）、`len()`（获取长度/个数）、`min()`、`max()`、`round(x, 1)`（保留一位小数）。

### 2.2 匿名函数 (Lambda)

如果只在排序时用一次，单独写一个函数就有点麻烦。比如把几条通知按下载次数从多到少排，可以这样写。

```python
notices = [("通知 A", 12), ("通知 B", 35)]
print(sorted(notices, key=lambda item: item[1], reverse=True))
```

这里的 `item` 是一个元组，`item[1]` 才是要比较的下载次数。`lambda` 后面只能写一个表达式，逻辑多的时候我还是觉得用 `def` 看得清楚些。

### 2.3 装饰器 (Decorator)

假如好几个函数都要在运行前后打印一句话，一个个进去改挺麻烦的。装饰器可以把这部分单独写出来，在想用的函数上面加一行 `@my_decorator` 就行。

*   **代码示例**：
    ```python
    def my_decorator(func):
        def wrapper(*args, **kwargs):
            print("函数执行前...")
            result = func(*args, **kwargs) # 执行原函数
            print("函数执行后...")
            return result
        return wrapper

    @my_decorator
    def say_hello(name):
        print(f"Hello, {name}!")

    say_hello("Python") # 会自动触发前置和后置功能
    ```
这个例子参考了 AI 的解释。把 `@my_decorator` 展开来看，就相当于写了一句 `say_hello = my_decorator(say_hello)`。之后调用 `say_hello`，先执行的是 `wrapper`，原来的函数在中间才被调用。

---

## 三、 面向对象编程 (OOP)
### 3.1 类和对象

卡牌游戏里，刘备和曹操都要摸牌、掉血和回血，所以我把这些操作写进了 `Player` 类。创建两个玩家以后，他们用的是同一套规则，手里的牌和剩余血量各算各的。

比如调用 `p1.take_damage(1)`，方法里的 `self` 指的就是 `p1`。换成 `p2.take_damage(1)`，扣的就是另一个人的血。这也是我理解面向对象最直观的例子。

类名一般写成 `Player`、`UserInfo` 这样。想看看某个对象现在存了哪些属性，可以用 `print(p1.__dict__)`。

### 3.2 属性分类
*   **实例属性**：属于每个具体对象的属性，各个实例独立。
*   **类属性**：属于类本身的属性，所有实例共享。

### 3.3 魔法方法 (Magic Methods)
像 `__init__`、`__str__` 这样前后都有两个下划线的方法，平时不一定会直接调用，但创建对象、打印对象时就用到了。

```python
class Player:
    def __init__(self, name):
        self.name = name
        self.hp = 4
        self.hand_cards = []

    def __str__(self):
        return f"{self.name} 还有 {self.hp} 点血"

p1 = Player("刘备")
print(p1)  # 刘备 还有 4 点血
```

这是把作业里的玩家类简化了一下。每次初始化都会新建一个手牌列表。`print(p1)` 的时候，显示的内容由 `__str__` 返回。

*   `__eq__`：比较两个对象是否相等（equal）。
*   `__lt__` / `__le__` / `__gt__` / `__ge__`：支持比较两个对象的大小（小于、小于等于、大于、大于等于）。

### 3.4 实例方法

`p1.take_damage(1)` 写在调用的地方只有一个参数，定义方法时却有 `self` 和 `amount` 两个参数。用对象调用时，Python 会把 `p1` 传给 `self`。

---

## 四、 文本处理
### 4.1 字符串 (str) 常用方法
*   `find()`：查找子串，返回第一次出现的索引位置，找不到返回 -1。
*   `count()`：统计子串出现的次数。
*   `upper()` / `lower()`：转换为大写 / 小写。
*   `split()`：按指定分隔符分割成列表。
*   `strip()`：去除两端的空白字符或指定字符。（把脏东西搞掉）
*   `replace()`：将指定子串替换为新的子串。
*   `startswith()`：检查是否以指定子串开头，返回布尔值。（像查户口）

### 4.2 正则表达式 (re)
*   **定义**：一种用于匹配字符串中字符组合的模式，常用于文本查找、替换和格式验证。
*   **导入**：`import re`
*   **常用方法**：
    *   `re.match(pattern, string)`：从字符串**开头**进行匹配，匹配成功返回Match对象，失败返回None。
    *   `re.search(pattern, string)`：扫描**整个字符串**，返回第一个成功的匹配。
    *   `re.findall(pattern, string)`：返回所有匹配的子串列表。
    *   `re.sub(pattern, repl, string)`：将匹配到的字符串替换为指定内容。
*   **常用元字符**：
    *   `.`：匹配任意字符（除换行符外）。
    *   `\d`：匹配数字。`\D`：匹配非数字。
    *   `\w`：匹配字母、数字、下划线。`\W`：匹配非单词字符。
    *   `*`：匹配前一个字符 0 次或多次。（贪吃鬼）
    *   `+`：匹配前一个字符 1 次或多次。
    *   `?`：匹配前一个字符 0 次或 1 次。
    *   `{n,m}`：匹配前一个字符 n 到 m 次。
*   **特别注意**：使用正则表达式时，字符串前通常加 `r`，如 `r'\d+'`，表示原生字符串，防止转义字符冲突。
    ```python
    import re
    text = "My phone number is 12345678901 and age is 18"
    print(re.findall(r'\d+', text)) # 输出: ['12345678901', '18']
    ```

要去掉首尾的空格，用 `strip()` 就够了。要从“下载次数: 30”里把数字找出来，用 `re.findall(r"\d+", text)` 更方便。
---

## 五、 代码格式
### 5.1 列表推导式

卡牌游戏结束时，要看还有谁活着。普通写法是先建一个空列表，遍历所有玩家，遇到存活的就加进去。用列表推导式可以写成一行。

```python
survivors = [p for p in self.players if p.is_alive]
```

读这行时，我习惯从 `for` 开始看，接着看 `if` 要留下谁，最后再看最前面放进列表的是什么。想要名字的话，把最前面的 `p` 换成 `p.name` 就行。

合并两个列表可以写 `num_list1 + num_list2`，也可以用解包的写法 `[*num_list1, *num_list2]`。

### 5.2 Type Hint (类型注解)

比如 `def is_fainted(self) -> bool:`，光看这一行就知道要返回真或假。类型注解也方便 Pyright 帮我检查传参和返回值，不过写了 `int` 并不会自动把输入的字符串转成整数。

*   变量：`变量名: 数据类型`。例如 `scores: int`。
*   支持联合类型：`str | int`（两种类型）。
*   函数签名示例：`def summarize(scores: list[int]) -> tuple[int, int, float]: ...`

---

## 六、 进阶技巧
### 6.1 生成器 (Generator) 与 yield

`yield` 最好理解的地方是它能记住上次停在哪。下面这个例子可以先猜一下，两句 `print` 分别会在什么时候执行。

*   **代码示例**：
    ```python
    def my_generator():
        print("开始执行")
        yield 1
        print("继续执行")
        yield 2

    gen = my_generator() # 此时不输出任何内容
    print(next(gen)) # 输出：开始执行 \n 1
    print(next(gen)) # 输出：继续执行 \n 2
    ```
*   **生成器表达式**：`(x for x in range(5))`
    *   与列表推导式 `[x for x in range(5)]` 的区别：列表推导式会立即计算并返回完整列表，占用内存；生成器表达式返回生成器对象，按需生成，节省内存。
---

## 七、异常处理

在终端里选技能，`input()` 读到的是字符串。输入 `abc` 时，`int()` 转换不了，会抛出 `ValueError`。输入 `99` 倒是能转成数字，但有没有第 99 个技能还要另外判断。

```python
try:
    choice = int(input("选第几个技能？"))
except ValueError:
    print("请输入数字")
else:
    if choice not in (1, 2):
        print("只能选 1 或 2")
```

## 八、 模块与包 (Module & Package)
### 8.1 模块 (Module)
在卡牌项目里，`main2.py` 用 `from game import Game` 就能用到 `game.py` 里的类。平时用的 `random`、`re` 等模块来自 Python 标准库。

*   **导入方式**：
    *   `import 模块名` (如 `import random, os`)
    *   `import 模块名 as 别名` (如 `import random as rd`)
    *   `from 模块名 import 功能名` (如 `from random import randint, choice`)
    *   `from 模块名 import 功能名 as 别名` (如 `from random import randint as rint`)
    *   `from 模块名 import *`
*   `__name__` 可以用来区分这个文件是直接运行的，还是被别的文件导入的。
    *   当模块**直接运行**时：`__name__` 的值为 `"__main__"`。
    *   当模块**被导入**时：`__name__` 等于模块的文件名（不含 `.py` 后缀）。
    *   经典用法：`if __name__ == "__main__":`
*   **`__all__` 变量**：控制 `import *` 导入哪些功能（不含 `.py` 后缀）。

### 8.2 软件包 (Package)
把几个相关的模块放到同一个包里，就能用 `包名.模块名` 来导入。普通包的目录里通常会有一个 `__init__.py`。

*   **导入包内模块**：
    *   `import 包名.模块名` (如 `import utils.my_fun`)
    *   `from 包名 import 模块名` (如 `from utils import my_fun`)
    *   `from 包名.模块名 import 功能` (如 `from utils.my_fun import log_separator`)
    *   `from 包名 import *`
*   在 `__init__.py` 里写 `__all__ = ["my_fun"]`，可以指定用 `import *` 时导出的名字。写成空列表就什么也不导出了。
