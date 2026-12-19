# 自主学习笔记  

这里整理了图片中关于Python列表和字典的知识点：

## 1. 列表类型的概念

* 列表是一种序列类型，创建后可以随意被修改。
* 使用方括号 [] 或 list() 创建，元素间用逗号分隔。
* 列表中各元素类型可以不同，无长度限制。

## 2. 列表类型的操作

### 通用操作

* ls[i] = x：替换列表 ls 第 i 号元素为 x。
* s[i: j] = lt：用列表 lt 中的元素替换 ls 中第 i 到 j*1 号数据（不含第 j 号）。若 lt 中元素个数比 j*i 多，则 ls 膨胀，反之 ls 缩小。
* ls[i: j: k] = lt：用列表 lt 替换 ls 切片后所对应元素子列表（个数须相同）。
* del ls[i:j]：删除列表 ls 第 i 到 j*1 号数据，等价于 ls[i: j]=[]。
* del ls[i: j: k]：删除列表 ls 中第 i 到第 j*1 号以 k 为步长的元素。
* ls += lt 或 ls.extend(lt)：更新列表 ls，将列表 lt 元素增加到列表 ls 中。
* ls *= n：更新列表 ls，其元素重复 n 次。
* ls.append(x)：在列表 ls 最后增加一个元素 x #相当于 ls += [x]。
* ls.clear()：删除列表 ls 中所有元素 #相当于 del ls[:], ls[:]=[]。
* ls.copy()：生成一个新列表，复制 ls 中所有元素，s = ls.copy()，s 与 ls 独立。而 s = ls，s 与 ls 相关。
* ls.insert(i, x)：在列表 ls 序号为 i 的位置增加元素 x。
* ls.pop(i)：返回列表 ls 中序号为 i 的元素，并从 ls 中删除该元素。
* ls.remove(x)：将列表 ls 中出现的第一个 x 删除。
* ls.reverse()：将列表 ls 中的元素反转。

## 3. 列表的遍历

与元组一样，列表可以通过 for...in 语句对其元素进行遍历，基本语法结构如下：  

```python

for <任意变量名> in <列表名>:
    语句块
```

## 1. 字典类型定义  

* 字典是键值对的集合，键值对之间无序。
* 采用大括号 {} 或 dict() 创建，键值对用冒号 : 表示。
* 格式：{<键1>:<值1>, <键2>:<值2>, ... , <键n>:<值n>}
* 字典中键不能重复，而值可以重复。每个键对应于一个值。
* 键不能是可变数据类型。

## 2. 字典类型的用法

* 在字典变量中，通过键获得值，用中括号 [<键>] 访问值。  
格式：<字典变量>[<键>]  
用赋值语句和中括号 [<键>] 可以修改相应的值。  
格式：<字典变量>[<键>] = <值>  
通过中括号 [<键>] 可以增加新的元素。

## 3. 字典类型的操作

* del d[k]：删除字典 d 中键 k 对应的键值对 #也可写作 del(d[k])。
* k in d：判断键 k 是否在字典 d 中，如果在返回 True，否则返回 False。
* d.keys()：返回字典 d 中所有的键信息 #返回值类型是 dict_keys。
* d.values()：返回字典 d 中所有的值信息 #返回值类型是 dict_values。
* d.items()：返回字典 d 中所有的键值对信息 #返回值类型是 dict_items，其中的每个元素是由某个键值对构成的元组。
* d.get(k, )：若键 k 存在，则返回相应值，不在则返回  值。
* d.pop(k, )：若键 k 存在，则返回相应值，并从 d 中删除该键值对，不在则返回  值。
* d.popitem()：随机从字典 d 中取出一个键值对，以元组形式 (key, value) 返回，并从 d 中删除该键值对。
* d.clear()：删除所有的键值对。
* len(d)：返回字典 d 中元素的个数。
* d.copy()：创建字典 d 的副本。
* d.update(x)：x 为字典，将 x 中的键值对更新到字典 d 中（键相同则覆盖）。
* sorted(d) / sorted(d.keys())：返回 d 中的键的升序列表。
* sorted(d.values())：返回 d 中的值的升序列表。
* sorted(d.items())：返回以 (键, 值) 对为元素的升序列表，默认以键排序。

## 4. 字典的遍历

与其他组合类型一样，字典可以通过 for...in 语句对其元素进行遍历，基本语法结构如下：  

```python
for <变量名> in <字典名>:
    语句块
```

(注意：直接遍历访问的是字典中的键)

另外可通过：

* for i in d.keys() 与 for i in d 相同，访问键。
* for i in d.values() 访问值。
* for i in d.items() 访问键值对二元组。
* for k, v in d.items() 同时访问“键”和“值”。
访问字典 d 中相应的数据。

## 例题  (参考上个学期老师发的ppt中的题目)

```python  
#定义学生成绩字典
scores_dict = {
    '徐丽': {'语文': 88, '数学': 90, '英语': 98, '科学': 95},
    '张兴': {'语文': 85, '数学': 92, '英语': 95, '科学': 98},
    '刘宁': {'语文': 89, '数学': 89, '英语': 90, '科学': 92},
    '张旭': {'语文': 82, '数学': 86, '英语': 89, '科学': 90}
}

# 初始化最高分和最高分学生
max_score = 0
max_score_student = ""

# 遍历字典，计算每位学生的总分
for student, courses in scores_dict.items():
    total_score = 0
    # 遍历该学生所有课程的成绩
    for score in courses.values():
        total_score += score
    # 也可以用 total_score = sum(courses.values()) 简化
    
    # 如果当前学生的总分高于已记录的最高分，则更新
    if total_score > max_score:
        max_score = total_score
        max_score_student = student

# 输出总分最高的学生姓名和成绩
print("总分最高的是 " + max_score_student + "，" + str(max_score) + " 分")
```

## lambda匿名函数

没有函数名，使用 lambda 关键字定义，冒号左边是参数，右边是返回值（只能写一个表达式）

### 1. 无参数  

```python
f = lambda: "Hello world"
print(f())  # 输出 Hello world
```

### 2. 单个参数  

```python
square = lambda x: x**2
print(square(3))  # 输出 9
```

### 3. 多个参数  

```python
add = lambda a, b: a + b
print(add(3, 4))  # 输出 7
```

### 3. 常用函数  

**(1) 配合 map 处理数据 (注：map 是对序列中的每个元素执行函数，不是排序)**  

```python
nums = [1, 2, 3, 4, 5]
squared = list(map(lambda x: x**2, nums))  # 结果: [1, 4, 9, 16, 25]
print(squared)
```

**(2) filter 筛选数据**  

```python
scores = [78, 92, 65, 88, 54]
passed = list(filter(lambda x: x >= 60, scores))  # 筛选出大于等于60的分数
print(passed)  # 结果: [78, 92, 65, 88]
```  

**(3) sorted 自定义排序**  

>*假设 students 是一个包含 [姓名, 成绩] 的列表，例如: students = [['张三', 85], ['李四', 90], ['王五', 70]]  

```python
sorted_students = sorted(students, key=lambda x: x[1])  # 按第二个元素（成绩）排序
print(sorted_students)
```

**(4) 条件表达式应用**  

```python
is_leap = lambda y: y % 4 == 0 and y % 100 != 0 or y % 400 == 0
print(is_leap(2024))  # 判断2024是否为闰年，输出 True
```

## 一、装饰器核心定义

装饰器本质：​高阶函数
作用：​不修改原函数代码、不修改原函数调用方式，​给函数动态增加功能

语法糖：​
@装饰器 等价于 函数 = 装饰器(函数)

## 二、无参装饰器

固定万能模板（所有装饰器都长这样）  

```python
from functools import wraps

def decorator(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        # 1. 函数执行前 新增功能
        print("before")

        # 2. 执行原函数
        res = func(*args, **kwargs)

        # 3. 函数执行后 新增功能
        print("after")

        # 必须返回原函数结果
        return res
    return wrapper 
@decorator
def test():
    print("我是原函数")  

```  

## 三、带参数装饰器（多层嵌套）

结构：​三层函数

1. 最外层：​接收装饰器参数

2. 中层：​接收原函数

3. 内层：​包装执行逻辑

```python
from functools import wraps

def outer(msg):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            print(msg)
            res = func(*args,**kwargs)
            return res
        return wrapper
    return decorator

@outer("开始执行！​")
def f():
    print("running")
```

### 四、装饰器常见用途（简答题背诵）

1. 统计函数运行时间

2. 日志记录

3. 权限校验

4. 异常捕获

5. 缓存数据
**时间装饰器**  

```python
import time
from functools import wraps

def timer(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        res = func(*args,,**kwargs)
        end = time.time()
        print(f"运行耗时：​{end*start:.4f}秒")
        return res
    return wrapper

@timer
def test():
    time.sleep(0.5)

test()
```  

## 面向对象

### 1.类 class  

类（class）就是一个模板、图纸，用来批量造相同类型的东西（对象）。
类里面放两类东西：

• 属性：这个东西有什么（变量）

• 方法：这个东西能干什么（函数）

最简例子
**定义一个类：图纸**  

```python
class Cat:
    # 初始化：创建小猫的时候，给它名字、年龄
    def __init__(self, name, age):
        self.name = name
        self.age = age

    # 方法：小猫会叫
    def meow(self):
        print(f"{self.name}：喵喵！")

# 用模板造对象（实例）
cat1 = Cat("橘橘", 2)
cat2 = Cat("小黑", 1)

# 使用
print(cat1.name)
cat1.meow()
print(cat2.age)
cat2.meow()  
```  

### 魔法方法  （可用于定制对象的行为）  

常用魔法方法
init(self, ...): 构造函数，初始化实例属性
repr(self): 官方/开发者友好字符串，便于调试
str(self): 面向用户的字符串表示，print 时使用,必须使用return
len(self): len(obj) 的结果
表示对象的“大小/容量”等含义,return必须是整数
getitem/setitem/delitem(self, key): 支持下标取值
使对象像容器一样支持索引、切片
iter/next(self): 迭代协议
使对象可迭代
add（self，other）：对象+对象
del（self）：析构方法，对象被系统回收销毁时自动执行
call(self):可以让对象像函数一样调用

```python
class Dog:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return f"Dog:{self.name})"

    def __str__(self):
        return f"小狗：{self.name}"

    def __len__(self):
        return len(self.name)

    def __iter__(self):
        return iter(self.items)

    def __getitem__(self, idx):
        return self.name[idx]

    def __setitem__(self, idx, newname):
        self.name[idx] = newname
    def __del__(self):
        print(f"{self.name}被销毁了")

class Box:
    def __init__(self, num):
        self.num = num
    def __add__(self, other):
        return Box(self.num + other.num)

b1 = Box(3)
b2 = Box(5)
res = b1 + b2
print(res.num) # 8  

class Add:
    def __call__(self,a,b):
        return a + b

f = Add()
print(f(2,3)) # 5，对象直接加括号调用
```  

### 面向对象的思想（OOP）

1)封装（Encapsulation）  

* 核心点：隐藏对象的书写和现实细节，之对外提供必要的细节，之对外暴露“相关调用方法”，使用私有属性与私有方法来实现
* 为什么有用：把实现细节隐藏起来，改动内部不会影响外部使用；更安全、可维护。
* 简单类比：把手机的“联系人”信息和操作封装在一个应用里，外部只用联系人名字和电话来交互，不需要知道存储的具体方式。
* 简单例子：  

```python
  class A:
      def __init__(self, name,age):
          self.name = name  # 使用下划线表示“内部实现细节”
          self.__age = age
      def __work(self):
        print("good job!")
 e = A(zimo,18)
#调用时 print（e.age）则会报错 e.__work（）一样报错  
#正确应如：
print(e.__A__age)
e.__A__work()
```  

2)继承（Inheritance）  

* 核心点：一个类（子类）可以“继承”另一个类（父类）的属性和方法，和父类相比扩展或改写，一个子类可以继承多个父类
* 为什么有用：实现代码重用，形成层级结构，方便扩展。
* 简单类比：动物有共同的行为（吃、睡），不同动物（狗、猫）在具体实现上有差异，但都遵循“动物”的大框架。
* class 子类类名（父类）：

  ```python
  class Animal(object):
      def __init__(self,name,age):
        self.name = name
        self.age = age
      def speak(self):
          print(f"My name is {self.name}")

  class Dog(Animal):
      def __init__(self,nsme,age):
        Animal.__init__(self,name,age)
        #重写了父类的方法
      def speak(self):
          print(f"hello,I am {self.name}")

  class Cat(Animal):
      def speak(self):
          return "喵喵"
   ```  

需要注意的是，父类的私有属性，子类可以继承但是不能使用。但仍然可以用调用私有属性的方法调用。

3)多态（Polymorphism）  

* 核心点：不同的对象对同一个“接口”给出不同的实现；调用方不需要关心具体对象的类型，只关心行为（方法）是否可用及返回结果。比如同样的休息，可能张三是碎觉，李四是玩游戏，王二是看书且多态是方法多态，属性没有多态。
* 为什么有用：同一段代码可以处理多种对象，扩展性好。
* 简单示例（Python）：  

```python
class Man:#默认继承object
    def eat(self):
      print("eat foood")
class Chinese(Man):
    def eat(self):
        print("用筷子吃饭")
class Englishi(Man):
    def eat(self):
        print("用叉子吃饭")
```  

### 文本处理：re正则表达式  

`import re`  
**四个核心函数**

• re.match(pattern, string)：从字符串开头匹配，匹配成功返回match对象

• re.search(pattern, string)：在整个字符串搜索，找到第一个匹配项

• re.findall(pattern, string)：找到全部匹配，返回列表（考试最高频）

• re.sub(pattern, repl, string)：替换匹配到的内容
**常用元字符**

• .：任意单个字符（换行\n除外）

• \d：数字 0-9

• \w：字母、数字、下划线

• \s：空白字符（空格、tab、换行）

• *：前面字符 0次或多次

• +：前面字符 1次或多次

• ?：前面字符 0次或1次

• {n}：恰好n次

• {n,}：至少n次

• {n,m}：n ~ m 次

• []：字符集，匹配里面任意一个字符

• ^：匹配开头；写在[]内部代表取反

• $：匹配结尾

• ()：分组捕获，可以单独提取分组内容

```python
# 匹配手机号示例
pattern = r"1[3-9]\d{9}"
res = re.findall(pattern, "13800138000 abc13912345678")
print(res)
分组提取示例：
s = "name:kiki,age:20"
res = re.search(r"name:(\w+),age:(\d+)", s)
print(res.group(1)) # kiki
print(res.group(2)) # 20
```  

## 代码格式  

### 列表推导式  

定义：一种用单行代码快速生成列表（List）的语法糖，让代码更简洁、更具“Pythonic”风格。  

• 基础语法：[表达式 for 变量 in 可迭代对象]  

示例：`squares = [x**2 for x in range(5)]   结果：[0, 1, 4, 9, 16]`  

• 带条件筛选：[表达式 for 变量 in 可迭代对象 if 条件]  

示例：`evens = [x for x in range(10) if x % 2 == 0]  结果：[0, 2, 4, 6, 8]`  

• 嵌套/多重循环：[表达式 for x in 列表1 for y in 列表2]  

示例：`pairs = [(x, y) for x in [1, 2] for y in [3, 4]]`  

### Type Hint(类型注释)  

定义：Python 3.5+ 引入的特性，用于在代码中显式声明变量、函数参数和返回值的期望类型。注意：它只是提示，不影响运行（Python 依然是动态类型语言）。
• 基本用法：
变量：name: str = "Alice"
函数参数与返回值：

```python
def greet(name: str, age: int) -> str:
    return f"{name} is {age} years old"  
```  

• 复杂类型（需导入 typing 模块）：  
 List[int]：整数列表（Python 3.9+ 可直接用 list[int]）  
 Dict[str, int]：键为字符串，值为整数的字典  
 Optional[str]：等价于 Union[str, None]，表示可能是字符串，也可能是 None  
 Union[int, str]：表示类型可以是 int 或 str  

## 进阶技巧  

**1. Generator 生成器**  
定义：一种使用惰性求值（Lazy Evaluation）的迭代器。它不会一次性把所有数据计算并存储在内存中，而是按需生成（用一次，算一次），非常适合处理海量数据或无限序列。  

• 创建方式一：生成器表达式
语法：将列表推导式的方括号 [] 改为圆括号 ()。
示例：`gen = (x**2 for x in range(1000000))`  
 （此时并不会占用大量内存，只有用到时才算出一个值）  
• 创建方式二：生成器函数（使用 yield）
函数中包含 yield 关键字，该函数就变成了生成器函数。调用该函数不会执行函数体，而是返回一个生成器对象。  
与列表的对比：  
• 列表：占用内存大，一次性生成所有元素。  
• 生成器：占用内存极小，元素用完即销毁，支持无限大（如死循环）的数据流。  
**2. yield 关键字**  
核心作用：暂停并保存当前运行状态，交出控制权，等下一次调用时再恢复继续执行。
• 工作机制：  

1. 遇到 yield，函数暂停执行，把 yield 后面的值返回给调用者。  
2. 保留当前所有的局部变量和执行位置。
3. 当调用 next() 或再次遍历时，从上次暂停的地方继续往下执行。  
• return 彻底结束函数，返回所有结果，只执行一次。  
• yield 只是暂停，可以多次返回值，直到函数结束。  
• 代码示例：  

```python
def count_up_to(n):
    i = 1
    while i <= n:
        yield i  # 暂停并返回 i
        i += 1

for num in count_up_to(3):
    print(num) 
# 输出过程：1 (暂停) -> 2 (暂停) -> 3 (暂停)
```  
