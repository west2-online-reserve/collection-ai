# 数据分析

| 任务 | 工具 | 进度 |
| --- | --- | --- |
| [教务通知统计](01_教务通知/analysis_full.ipynb) | Pandas、Matplotlib | 统计与绘图已运行，个人分析待补 |
| Logistic 函数绘图 | Matplotlib | 未开始 |
| 矩阵操作与广播 | NumPy | 未开始 |

## 运行教务通知分析

在 Foundation2 目录使用 Python 3.10 或更高版本，执行以下命令。

```bash
python -m pip install pandas matplotlib jupyterlab
python 数据分析/01_教务通知/analysis_tasks.py
python 数据分析/01_教务通知/analysis_more.py
python -m jupyterlab 数据分析/01_教务通知/analysis_full.ipynb
```

两个脚本使用虚构数据自测。在 Notebook 中按顺序运行全部单元格，读取本地 notices.csv，缺少时使用[虚构通知样例](../网页采集/01_教务通知/example.csv)，按发布方统计发文量、附件下载量和带附件比例，并绘制发文时间分布。筛选表保存在本节目录下的 `结果/`，重跑自动换名。仓库保留分析问题，未附执行输出。

[查看网页采集作业](../网页采集/)
