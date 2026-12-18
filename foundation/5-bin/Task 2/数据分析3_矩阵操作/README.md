# 数据分析作业 3：矩阵操作（NumPy）· 完成报告

## 1. 任务与完成情况

**任务**（[foundation2.md 数据分析作业 3](https://github.com/5-bin/learn-AI/blob/main/docs/work-2026/foundation/foundation2.md)）：

- 3.1 NumPy 基本使用：arange + reshape 创建 10×10 矩阵，提取中心 4×4，布尔索引把大于 75 的元素置零，原地乘 0.8，定位最大值。
- 3.2 广播与向量化距离计算：随机生成 A (5, 2)、B (8, 2) 两组点，无循环计算 (5, 8) 距离矩阵，求每个 A 点的最近距离，找出与至少一个 A 点距离小于 20 的 B 点索引。

**结果**：全部在 [matrix.ipynb](matrix.ipynb) 中完成，Bonus（图像处理）未做。

| 题目 | 结果 |
| --- | --- |
| 3.1-1 数组创建 | `np.arange(100).reshape(10, 10)`，shape (10, 10)，dtype int64 |
| 3.1-2 中心 4×4 | 切片 `[3:7, 3:7]`，值 33–36 … 63–66；切片是视图，用 `.copy()` 保存原始子矩阵 |
| 3.1-3 条件置零 | `data_matrix > 75` 共 24 个元素，`data_matrix[mask] = 0`，无循环 |
| 3.1-4 原地缩放 | 先 `astype(np.float64)`，再 `data_matrix *= 0.8`（思考题答案：缩放前须转为浮点） |
| 3.1-5 最大值定位 | 最大值 60.0，`argmax` 得扁平下标 75，`unravel_index` 得第 7 行第 5 列 |
| 3.2-1 数据生成 | 种子 42，`np.random.randint(0, 101, size=...)` |
| 3.2-2 距离矩阵 | `A[:, np.newaxis, :] - B[np.newaxis, :, :]` 广播为 (5, 8, 2)，平方、`sum(axis=-1)`、开方得 (5, 8) |
| 3.2-3 最近距离 | `np.min(distance_matrix, axis=1)` = [25.5, 15.26, 1.0, 13.93, 28.18] |
| 3.2-4 复合查询 | `np.where(np.any(distance_matrix < 20, axis=0))[0]` = [0, 5, 6, 7] |

**核对方式**（Notebook 中的断言与检查）：

- 置零后没有大于 75 的元素，被选中的 24 个位置全为 0，其余 76 个位置与原值相同；
- 整数数组直接 `*= 0.8` 报 `UFuncTypeError`（`try/except` 演示）；缩放结果与独立重算一致，小数没有被截断；
- 原地缩放后仍是同一对象，缩放前取得的行视图同步变化；
- 最大值位置反向取值等于最大值，且最大值唯一；
- 距离矩阵中 `[3, 0]` 与手算、`math.dist` 一致，整表与 `np.linalg.norm(diff, axis=-1)` 一致；
- 3.2-4 结果与等价写法 `np.min(distance_matrix, axis=0) < 20` 一致。

**可复现性**：2026-12-08 重启内核后运行全部单元格，23 个代码格的执行计数从 1 到 23 连续，无报错。

## 2. 目录与文件

| 路径 | 说明 |
| --- | --- |
| `matrix.ipynb` | Notebook：3.1（创建 → 子矩阵与视图/副本 → 布尔置零 → dtype 与原地缩放 → 最大值定位）→ 3.2（数据生成 → 广播距离矩阵 → 轴向聚合 → 复合查询）→ 小结 |
| `requirements.txt` | 依赖版本 |

## 3. 运行方式

在 `Task 2` 目录中使用该目录的虚拟环境：

```bash
.venv/bin/python -m pip install -r 数据分析3_矩阵操作/requirements.txt
```

```bash
.venv/bin/jupyter lab
```

在 JupyterLab 中打开 `数据分析3_矩阵操作/matrix.ipynb`，内核选择 “Python 3 (ipykernel)”，然后选择菜单 **Kernel → Restart Kernel and Run All Cells**。

- Notebook 中有置零、类型转换、原地乘等会改变变量状态的步骤，单独重复运行某一格可能导致断言失败，请从头顺序运行。
- 整数原地乘小数、无法广播的直接相减，这两处报错都用 `try/except` 演示，属于预期输出，不会中断运行。

## 4. 限制

- 题目区间 [0, 100] 按两端都包含理解，因 `randint` 不含上界而写作 `randint(0, 101, ...)`。
- 固定随机种子 42 以便复现与断言；换种子后 3.2 的具体数值和索引会变化。
- 3.2-4 使用严格小于 20，距离恰为 20 的点不计入。