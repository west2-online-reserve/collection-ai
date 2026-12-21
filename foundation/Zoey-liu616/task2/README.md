# Foundation 2 · 爬虫与数据分析

[西二在线 2026 作业要求](https://github.com/west2-online/learn-AI/blob/main/docs/work-2026/foundation/foundation2.md)

## 快速复现

在本目录打开终端。测试使用 Python 3.12。已有数据可以直接用于分析，答辩演示无需重新联网采集。

```powershell
python -m pip install requests lxml DrissionPage pandas numpy matplotlib jupyter ipykernel
python crawler/check_data.py
python numpy/numpy_task.py
python numpy/broadcasting.py
python data_analysis/logistic.py
```

`python crawler/check_data.py` 只读取正式文件，依次检查教务通知、课程调整、知乎、开源之夏和天气。显示 5/5 代表五项本地数据检查通过。若调整了课程筛选规则，请同步更新检查脚本中的规则。检查失败时退出码为 1。

在 VS Code 打开 `data_analysis/fzu_analysis.ipynb`，选用装好依赖的 Python 环境，重启内核后点击 **Run All**。也可运行 `python -m jupyter notebook` 后打开该文件。内核工作目录可选本目录或 `data_analysis`。执行时会重新生成 `data_analysis/course_adjust.csv`。

## 文件与数据

表中 CSV 和 JSON 与本说明文件位于同一目录。

| 入口 | 数据文件 | 当前样本检查 |
|---|---|---|
| `crawler/fzu_notice.py` | `fzu_notice.csv` | 500 条不同链接，236 条有附件 |
| `crawler/zhihu_topic.py` | `zhihu_topic.csv` | 20 个问题，每题 10 条回答 |
| `crawler/ospp_projects.py` | `ospp_projects.json` | 104 个项目，检查名称、难度、技术标签、简述、产出要求 |
| `crawler/open_meto.py` | `hourly_weather.csv`、`daily_weather.csv` | 2024 年 8784 个小时、366 天 |

## 采集与恢复

- 教务通知按详情链接去重。附件名、下载次数和链接用竖线分隔，同一位置对应同一附件。达到 500 条完整通知后会停止采集。
- 知乎使用 DrissionPage 和 Chromium 浏览器。回答信息用 JSON 数组保存，每项包含回答链接和纯文本正文。以回答 ID 去重，问题没有显示补充描述时保留空值。已有完整文件时直接校验。需要登录时用 `python crawler/zhihu_topic.py --login` 并在浏览器中手动完成。
- 开源之夏用 `python crawler/ospp_projects.py` 采集。先核对分页总数和项目编号，再逐项获取详情。每成功一项就保存断点，意外中断后重跑同一命令。请求超时或服务端错误最多尝试 3 次。项目缺失、重复编号或新列表比已有文件短时停止更新。成功导出后清理断点。离线检查只能验证已保存的数据，无法确认网站当前项目总数。
- 天气脚本一次请求福州大学旗山校区 2024 年的小时和每日数据，两份数据的字段、长度、时间顺序及数值全部通过检查后才更新 CSV。总云量采用 [Open-Meteo 的字段名](https://open-meteo.com/en/docs/historical-weather-api) `cloud_cover`。
- 本地缓存位于用户主目录的 `.foundation2-private/task2` 下。 其中的原始记录、浏览器资料、备份和断点请勿提交。

## 分析方法和复核结果

- 课程调整按标题关键词和正文规则筛选，命中 20 条。关键词筛选可能漏掉未使用这些表述的通知。
- 按通知汇总附件下载次数，再按部门分组。无附件的通知不参与平均值计算。教研教改的平均下载量最高，教学运行的总下载量最高。
- 2025 年 9 月有 33 条通知，样本中单日最多 6 条。标题长度与下载量的相关系数约为 −0.299，不能据此推断因果关系。
- Logistic 函数绘制 7 条曲线，分别改变上限、斜率参数与中点。矩阵缩放后最大值为 60，零基索引为 (7, 5)。两道 NumPy 作业运行后都会自动检查计算结果。
- 广播计算将两组点变成 (5, 1, 2) 和 (1, 8, 2)，相减后沿坐标轴求平方和并开根号，得到 (5, 8) 的距离矩阵。默认随机生成坐标。答辩时运行 `python numpy/broadcasting.py --seed 42` 可以重复展示同一组点。距离恰好为 20 时不满足条件，筛选使用未四舍五入的距离。
