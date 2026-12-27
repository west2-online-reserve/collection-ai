## List 的使用
List 是 Python 基础的数据结构之一
List 可以在同一 List 中存储任意类型的数据，且可以任意初始化
```python
list1 = ['physics', 'chemistry', 1997, 2000]
list2 = [1, 2, 3, 4, 5 ]
list3 = ["a", "b", "c", "d"]
```
### 访问元素
与 CPP 相同
```python
print("list1[0]:", list1[0])
print("list2[1:5]: ", list2[1:5])
```
### 更新元素
```python
list.append('Google')
print(list)
```
### 删除元素
```python
del list1[0]
```
### 列表脚本操作符
```python
len([1, 2, 3]) # 长度
[1, 2, 3] + [4, 5, 6] # 组合
['Hi!'] * 4 # 重复
3 in [1, 2, 3] # 元素是否存在于列表中
for x in [1, 2, 3]: print(x), # 迭代
```
### 列表截取
```python
L[2] # 第二个元素
L[-2] # 倒数第二个元素
L[1:] # 从第二个元素开始截取列表
```
### List 函数与方法
```python
max(list) 
min(list)
len(list)
list(seq)
```
> ![note] 比较运算符与 key 参数
> 在 Python 3 中移除了 cmp() 和 sort 的 cmp 参数
> 对于类似 C++ 中 greater/less 的用法，直接使用比较运算符（<，>，==）等即可解决
> 列表会按照字典序逐个比较元素
> 当需要其他排序依据时，Python 的 sort 函数提供了 key 参数，提供len(元素长度)， abs(绝对值大小), (int, float, str) 转换为对应类型的值等更多默认选择
> 如果需要自定义排序，可以使用 `functools.cmp_to_key` 或者 lambda 函数实现自定义排序
> ```python
> from functools import cmp_to_key
> 
> def compare(a, b): # return 小于零时在前，大于零时在后，等于零时优先级相同
>     return a - b
> 
> nums = [3, 1, 2]
> nums.sort(key=cmp_to_key(compare))
> 
> print(nums)  # [1, 2, 3]
> ```
> 而 lambda 则返回一个可比较的排序键（或者说，一个具体的可排序的对象）由 sort 依据返回值的大小决定顺序（默认升序）
> `lambda x: (x[0], -x[1])` 第一项升序，第二项数值降序
> `lambda x: x ** 2` 平方值

```python
list.append(obj)
list.count(obj)
list.extend(seq)
list.index(obj)
list.insert(index,obj)
list.pop([index=-1])
list.remove(obj)
list.reverse()
list.sort(key=None,reverse=False) # 对sorted() 的 list 实现方法
```
## Dict 的使用
底层基于哈希表，类似 unordered_map,Python 3.7 及以后保证按照插入顺序遍历。
```python
# 初始化
d = {}
d = dict()

d = {"apple": 3, "banana": 5}
d = dict(a=1, b=2)
d = dict([(1, 10), (2, 20)])

# 字典推导式
d = {i: i * i for i in range(5)}

```

| 操作        | Python               | 对应 C++              |
| --------- | -------------------- | ------------------- |
| 插入或修改     | `d[k] = v`           | `mp[k] = v`         |
| 访问元素      | `d[k]`               | `mp.at(k)`（键不存在时报错） |
| 安全访问      | `d.get(k, default)`  | 无直接对应               |
| 判断键存在     | `k in d`             | `mp.count(k)`       |
| 删除元素      | `del d[k]`           | `mp.erase(k)`       |
| 删除并返回值    | `d.pop(k)`           | 无直接对应               |
| 获取长度      | `len(d)`             | `mp.size()`         |
| 清空        | `d.clear()`          | `mp.clear()`        |
| 获取所有键     | `d.keys()`           | 无直接对应               |
| 获取所有值     | `d.values()`         | 无直接对应               |
| 获取所有键值对   | `d.items()`          | 遍历 map              |
| 合并或更新     | `d.update(b)`        | 无完全对应               |
| 不存在时插入默认值 | `d.setdefault(k, v)` | `try_emplace()`     |
与 C++ 不同的是其需要安全访问字典，而不会自动初始化
```python
d[1] = d.get(1, 0) + 1 # 正确

d = {}
d[1] += 1       # KeyError
```

## Lambda 匿名函数
在写题的时候总是感觉没什么用所以看得不是很仔细，现在回顾一下

匿名函数，即不在写代码时分配名称的函数，
```python
lambda 参数列表: 表达式
```
基础声明结构如上

你也可以随时用一个名称来为这个匿名函数确定下一个名字
```python
square = lambda x: x * x

print(square(5))
```

这表明函数在 Python 中和整数、字符串、列表一样，**都是可以被保存、传递和返回的对象**

需要注意的是，在 lambda 函数中无法使用 while，for 等循环语句


## 正则表达式
Python 中使用 `re` **标准库**来处理正则表达式（Regex）
```python
import re
```
### 正则表达式语法

#### 1. 基本匹配字符

|表达式|含义|匹配示例|
|---|---|---|
|`.`|任意字符（默认不含换行符）|`a`、`1`、`中`|
|`\d`|数字字符|`1`、`2`|
|`\D`|非数字字符|`a`|
|`\w`|字母、数字、下划线等 Unicode 单词字符|`a`、`1`、`中`|
|`\W`|非单词字符|`!`、`@`|
|`\s`|空白字符|空格、换行、制表符|
|`\S`|非空白字符|`a`|
|`[abc]`|a、b、c 中任意一个|`b`|
|`[^abc]`|除 a、b、c 外的任意字符|`d`|
|`[a-z]`|小写英文字母|`x`|
|`[A-Z]`|大写英文字母|`X`|
|`[0-9]`|ASCII 数字|`5`|
|`a\\|b`|匹配 a 或 b|`a`|

注意，Python 默认支持 Unicode，因此 `\w` 也可以匹配中文，`\d` 也不局限于 ASCII 数字。

#### 2. 重复次数（量词）

|表达式|含义|示例|
|---|---|---|
|`*`|重复 0 次或多次|`a*`|
|`+`|重复 1 次或多次|`a+`|
|`?`|重复 0 次或 1 次|`a?`|
|`{n}`|恰好重复 n 次|`\d{4}`|
|`{n,}`|至少重复 n 次|`\d{4,}`|
|`{n,m}`|重复 n 到 m 次|`\d{2,4}`|

例如：

```
re.findall(r"\d{4}", "2026年12月16日")
```

```
['2026']
```

#### 3. 位置匹配

位置匹配不消耗字符，只检查当前位置是否满足条件。

|表达式|含义|
|---|---|
|`^`|字符串开头|
|`$`|字符串结尾（也可在末尾换行符之前匹配）|
|`\b`|单词边界|
|`\B`|非单词边界|
|`\A`|整个字符串开头|

例如：

```
re.findall(r"^hello", "hello world")
```

```
['hello']
```

而：

```
re.findall(r"^hello", "say hello")
```

```
[]
```

因为 `hello` 不在字符串开头。
### 常见函数
| 函数               | 作用          | 返回类型             |
| ---------------- | ----------- | ---------------- |
| `re.search()`    | 搜索第一个匹配结果   | `Match` 或 `None` |
| `re.match()`     | 从字符串开头匹配    | `Match` 或 `None` |
| `re.fullmatch()` | 匹配整个字符串     | `Match` 或 `None` |
| `re.findall()`   | 获取所有匹配结果    | `list`           |
| `re.finditer()`  | 遍历所有匹配结果    | 迭代器              |
| `re.sub()`       | 替换匹配内容      | `str`            |
| `re.split()`     | 根据匹配内容分割字符串 | `list`           |
| `re.compile()`   | 编译正则表达式     | `Pattern`        |
其中 sub，split 和 compile 与上面的几个函数不同，单独列出来

#### `re.sub()`
```python
re.sub(pattern, replacement, string)
```
例如，删除字符串中的所有空白字符：
```python
text = "  【教学\n  运行】  "
result = re.sub(r"\s+", "", text)
print(result)
```
输出：
```python
【教学运行】
```
#### `re.split()`
普通的 `str.split()` 只能指定一种分隔字符串，而 `re.split()` 可以指定匹配规则。
```python
text = "apple,banana;orange pear"result = re.split(r"[,;\s]+", text)
print(result)
```
输出：
```python
['apple', 'banana', 'orange', 'pear']
```
#### `re.compile()`
如果需要重复使用同一个正则表达式，可以先将其编译为 `Pattern` 对象。

```
pattern = re.compile(r"\d+")
print(pattern.findall("abc123"))
print(pattern.findall("def456"))
print(pattern.search("xyz789").group())
```

它相当于将匹配规则封装成一个可重复使用的对象。

还可以在编译时指定匹配选项：

```
pattern = re.compile(r"hello", re.IGNORECASE)
```

|参数|作用|
|---|---|
|`re.I` / `re.IGNORECASE`|忽略大小写|
|`re.M` / `re.MULTILINE`|让 `^` 和 `$` 匹配每行的起止位置|
|`re.S` / `re.DOTALL`|让 `.` 也能匹配换行符|
|`re.X` / `re.VERBOSE`|允许表达式使用排版空白和注释|
|`re.A` / `re.ASCII`|限制部分字符类别为 ASCII|

多个参数可以使用 `|` 组合。
## 面向对象（OOP）方法
### 类（Class）
基本上，类是对象的定义，而对象是类的实例（定义）

Python 中的类有初始化方法 `__init__`，在每次创建对象时自动调用以初始化对象
```python
class Character:
    def __init__(self, name, hp):
        self.name = name
        self.hp = hp
```
`self` 在 Python 中类似于 C++ 中的 `this`，表示当前操作的对象

Python 会自动传入对象中的函数*对象自身*作为第一个参数，我们一般用 `self` 关键字来使用它
也就是说，对于一般的*实例方法*，我们必须用 `self` 作为第一个参数以容纳 Python 传入的对象
```python
class Test:
    def hello():
        print("Hello")

t = Test()
t.hello()

# 报错结果：TypeError: Test.hello() takes 0 positional arguments
# but 1 was given
```
##### 属性
###### 实例属性与类属性
如果不能顾名思义的话，还有以下代码参考
```python
class Character:
    species = "Human"        # 类属性

    def __init__(self, name):
        self.name = name     # 实例属性
        self.hp = 100        # 实例属性
```
类属性是实例可以共同访问的属性
```python
Character.species = "Elf"

print(player1.species)  # Elf
print(player2.species)  # Elf
```
当我们直接对 `player1.species` 赋值时，一般会*创建一个同名实例属性*，而不是修改类属性

```python
class Character:
    inventory = []

    def add_item(self, item):
        self.inventory.append(item)
        
a = Character()
b = Character()

a.add_item("Sword")

print(b.inventory)  # ['Sword']
```
如上，对于列表之类的可变元素，它们会访问同一个类属性列表
###### 公有、受保护、私有属性
Python 中没有 C++ 的`public`、`protected`、`private` 关键字，整体上来说对属性的访问只有名义上的命名区分

|属性类型|Python 写法|对应 C++ 概念|外部访问|
|---|---|---|---|
|公有属性|`self.name`|`public`|可以|
|受保护属性|`self._name`|`protected`|可以，但约定不直接访问|
|私有属性|`self.__name`|`private`|不能直接通过原名称访问|
特殊地，对于私有属性的双下划线，Python 使用*名称改写*来防止从外部访问
其会将类中写的 `self.__score` 在编译时改写为 `self._Student__score` 
也就是说，即使是从外部，你依然可以通过访问 `s._Student__score` 来访问元素，这只是为了避免可能的命名冲突
```python
print(s._Student__score)  # 100
```

~~何等的轻松愉快，这就是 Python 吗~~

##### 方法
Python 类中常见的方法分为 *实例方法、类方法和静态方法*

```python
class Character:    
	count = 0
	def __init__(self, name):        
	self.name = name        
	Character.count += 1    
	# 实例方法    
	def introduce(self):        
		print(self.name)    
	# 类方法    
	@classmethod    
	def get_count(cls):        
		return cls.count    
	# 静态方法    
	@staticmethod    
	def calculate_damage(atk, defense):        
		return max(0, atk - defense)
```

|类型|第一个参数|主要用途|
|---|---|---|
|实例方法|`self`|操作实例的数据|
|`@classmethod`|`cls`|操作类、提供替代构造方法|
|`@staticmethod`|无自动传入参数|与类相关的独立工具函数|
类方法也可用于提供替代构造方法
```python
class Character:
    def __init__(self, name, hp):
        self.name = name
        self.hp = hp

    @classmethod
    def from_dict(cls, data):
        return cls(data["name"], data["hp"])
```

### 魔法方法（Magic Methods）
|Python 操作|对应魔法方法|
|---|---|
|`obj = MyClass()`|`__new__`、`__init__`|
|`print(obj)`|`__str__`|
|`repr(obj)`|`__repr__`|
|`len(obj)`|`__len__`|
|`obj1 + obj2`|`__add__`|
|`obj1 - obj2`|`__sub__`|
|`obj1 * obj2`|`__mul__`|
|`obj1 == obj2`|`__eq__`|
|`obj1 < obj2`|`__lt__`|
|`obj[key]`|`__getitem__`|
|`obj[key] = value`|`__setitem__`|
|`del obj[key]`|`__delitem__`|
|`x in obj`|`__contains__`|
|`for x in obj`|`__iter__` 等|
|`next(obj)`|`__next__`|
|`obj()`|`__call__`|
|`bool(obj)`|`__bool__`|
|`hash(obj)`|`__hash__`|
|`with obj`|`__enter__`、`__exit__`|
本质上来说，就是 `return` 对应的 `obj` 相应的结果

待补全...
### 面向对象（OOP）思想

待补全...
## 列表推导式

Python 里用一行表达式快速生成新列表的语法糖
```python
[表达式 for 变量 in 可迭代对象 if 条件]
```
举例
```python
# 普通 for 循环写法
squares = []
for x in range(10):
    if x % 2 == 0:
        squares.append(x ** 2)

# 列表推导式写法
squares = [x ** 2 for x in range(10) if x % 2 == 0]
# 结果：[0, 4, 16, 36, 64]
```
需要注意的是 For 和 if...else... 可以嵌套或交换顺序，由此可以有多种用法
```python
nums = [1, 2, 3, 4, 5]

# 只做“过滤”（符合条件的才留下）：if 写在后面
evens = [x for x in nums if x % 2 == 0]
# 结果：[2, 4]

# 做“分支变换”（每个元素都要，按条件改值）：if-else 写在前面
labels = ["偶数" if x % 2 == 0 else "奇数" for x in nums]
# 结果：['奇数', '偶数', '奇数', '偶数', '奇数']

# 多层嵌套循环
matrix = [[1, 2], [3, 4], [5, 6]]
flat = [x for row in matrix for x in row]
# 结果：[1, 2, 3, 4, 5, 6]

```

## 类型注释（Type Hint）
## 生成器（yield 关键字）

