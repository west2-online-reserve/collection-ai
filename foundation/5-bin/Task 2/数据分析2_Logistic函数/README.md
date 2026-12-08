# 数据分析作业 2：Logistic 函数（Matplotlib）· 完成报告

## 1. 任务与完成情况

**任务**（[foundation2.md 数据分析作业 2](https://github.com/5-bin/learn-AI/blob/main/docs/work-2026/foundation/foundation2.md)）：用 matplotlib 绘制 Logistic 函数 $f(x)=\dfrac{L}{1+e^{-k(x-x_0)}}$。

1. 绘制标准 Logistic 函数（L=1、k=1、x0=0）。
2. 绘制不同 L、k、x0 下的曲线，用图例或文字说明每个参数如何影响函数形状。

**结果**：全部在 [logistic.ipynb](logistic.ipynb) 中完成。

| 要求 | 结果 |
| --- | --- |
| 标准曲线 | [figures/logistic_standard.png](figures/logistic_standard.png)：S 形单调递增，从渐近线 y=0 升到 y=1，在 x=0 处取 0.5 且最陡（斜率 kL/4 = 0.25），关于中点 (0, 0.5) 中心对称 |
| 参数比较 | [figures/logistic_parameters.png](figures/logistic_parameters.png)：三个子图每次只改变一个参数，其余取标准值 |
| L | 饱和值：曲线分别停在 0.5、1、2，上渐近线是 y=L |
| k | 陡峭程度：k 越大中点附近越陡；k=-1 时曲线从 1 降到 0，与 k=1 关于 y=0.5 镜像对称 |
| x0 | 水平位置：形状不变，曲线在 x=x0 处达到 L/2，改变 x0 只左右平移 |

**数值核对**（Notebook 中的断言与检查）：

- f(0) = 0.5；x=±20 处分别接近 1 和 0（`np.isclose`）；
- 201 个点的值都在 (0, 1) 内；
- `np.diff` 全部大于 0，即单调递增；
- k=-1 时 `np.diff` 全部小于 0；
- `np.allclose(f(x; k=-1), 1 - f(x; k=1))` 为 True。

**可复现性**：2026-12-07 重启内核后运行全部单元格，9 个代码格的执行计数从 1 到 9 连续，无报错，两张图均重新生成。

## 2. 目录与文件

| 路径 | 说明 |
| --- | --- |
| `logistic.ipynb` | Notebook：NumPy 向量化入门 → 封装 logistic 函数与数值核对 → 标准图 → 参数比较图 → 结论 |
| `figures/logistic_standard.png` | 标准 Logistic 曲线，含公式标题、渐近线、中点参考线 |
| `figures/logistic_parameters.png` | 1×3 子图：分别改变 L（0.5、1、2）、k（0.5、1、2、-1）、x0（-3、0、3） |
| `requirements.txt` | 依赖版本 |

## 3. 运行方式

在 `Task 2` 目录中使用该目录的虚拟环境：

```bash
.venv/bin/python -m pip install -r 数据分析2_Logistic函数/requirements.txt
```

```bash
.venv/bin/jupyter lab
```

在 JupyterLab 中打开 `数据分析2_Logistic函数/logistic.ipynb`，内核选择 “Python 3 (ipykernel)”，然后选择菜单 **Kernel → Restart Kernel and Run All Cells**。

- 图片保存在 Notebook 所在目录下的 `figures/`，目录不存在时会自动创建；重新运行会覆盖两张图。
- `math.exp` 作用于数组的报错、x=10 时断言失败，这两处都用 `try/except` 演示，属于预期输出，不会中断运行。

## 4. 限制

- x 只取 [-10, 10] 内间距 0.1 的 201 个点；L、x0 各取 3 个值，k 取 4 个值，结论是这些对照中的观察，配合公式推导说明。
- 中文字体依次使用 PingFang SC、Heiti SC、Arial Unicode MS（macOS 自带），在其他系统上需要换成本机已有的中文字体。