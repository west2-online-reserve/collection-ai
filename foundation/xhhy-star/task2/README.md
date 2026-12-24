# Foundation 2｜爬虫和数据分析

数据已经放在各自的文件夹里了。想看分析结果的话，直接从下面的 Notebook 开始就行，不用重新爬一遍。

我用的是 Python 3.13。先进入 `task2`，在自己的 Python 环境里安装依赖。

```powershell
python -m pip install requests beautifulsoup4 playwright pandas numpy matplotlib ipykernel
```

在 VS Code 里用 Jupyter 扩展打开 Notebook，选刚才装好依赖的环境作为内核。运行时的工作目录是 `task2`。

## 检查已有数据

- `python fuda/check_data.py` 检查通知 JSON 的去重、正文和附件计数。
- `python ospp/check_ospp.py` 检查项目 CSV 的五个字段和重名情况。

四份 Notebook 可以分开运行。检查时可以重启内核，再从头运行所有单元格。

| 文件 | 做了什么 |
|---|---|
| `fzu_analysis.ipynb` | 读取 `fuda/all_notices.csv`，统计各部门发了多少通知、附件下载量和发布时间。筛出的 15 条课程调整通知会另存到 `course_adjustment.csv` |
| `logistic.ipynb` | 分别改动 L、k 和 x0，对比曲线的变化 |
| `numpy_matrix.ipynb` | 截取子矩阵、按条件改值，再找最大值和它的位置 |
| `numpy_braodcasting.ipynb` | 用广播算两组点之间的距离 |

## 为什么交这一组天气数据？

两次查的都是 2024 年旗山校区的天气，有些数值却对不上。比如 1 月 1 日零点的气温，旧表里是 12.9°C，后来查到的是 13.4°C。只看这两张表，我没法确定差异是怎么来的。

所以这里用的是 2026 年 12 月 24 日同一次请求返回的两张表，[逐小时](weather/2024/hourly.csv) 有 8784 条，[逐日](weather/2024/daily.csv) 有 366 条。2024 年是闰年，正好是 366 × 24 = 8784 小时。请求用的坐标是北纬 26.05942、东经 119.198，时区是 `Asia/Shanghai`。旧表单独留在本地，没有混着用。

## 重新采集

想自己跑爬虫的话，建议先复制一份项目，避免覆盖原来的文件。天气脚本检测到已有数据就会退出，重跑前要先把副本里的 `weather/2024` 移开。

| 命令 | 数据来源及输出 |
| --- | --- |
| python fuda/step4_pagination.py | 教务通知，按详情链接跳过已有记录，逐条保存 JSON，最后导出 CSV |
| python ospp/summer_ospp.py | 项目列表与详情，输出 ospp/ospp_projects.csv |
| python weather/weather.py | 单次请求获取 2024 年旗山校区逐时和逐日数据，输出 weather/2024/hourly.csv 和 weather/2024/daily.csv |
| python zhihu.py | 使用本机 Edge 和 Playwright，仅在读到回答后写入 zhihu_answers.csv |

[Open-Meteo 历史天气接口](https://open-meteo.com/en/docs/historical-weather-api) 的总云量变量为 cloud_cover，对应题目中的 cloud_cover_total。

**知乎这部分还没做完。** 之前拿到了 20 个问题链接，但详情页返回了 403。后来连话题页也返回了 403，就先停在这里了。每题 10 条回答的数据还没拿到。

知乎脚本可读取本地已有的 zhihu_state.json。该文件可能包含登录凭据，禁止提交。遇到访问限制立即停止。
