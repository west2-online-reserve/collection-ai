# 作业 4：Open-Meteo 一次请求获取 2024 年天气数据 · 完成报告

## 1. 任务与完成情况

**任务**（[foundation2.md 作业 4](https://github.com/5-bin/learn-AI/blob/main/docs/work-2026/foundation/foundation2.md)）：只允许发起**一次**请求，从 [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) 获取福州大学旗山校区（纬度 26.05942，经度 119.198）2024 年 1 月至 12 月的 10 个小时变量和 5 个每日变量，保存为 CSV。

**结果**（2026-11-27 采集）：

| 指标 | 结果 |
| --- | --- |
| 请求次数 | **1**（无重试），HTTP 200，响应 517,175 字节 |
| 小时数据 | [data/weather_hourly_2024.csv](data/weather_hourly_2024.csv)：8,784 行 × 11 列（`time` + 10 个变量） |
| 每日数据 | [data/weather_daily_2024.csv](data/weather_daily_2024.csv)：366 行 × 6 列（`time` + 5 个变量） |
| 时间范围 | 小时 `2024-01-01T00:00` ～ `2024-12-31T23:00`；每日 `2024-01-01` ～ `2024-12-31` |
| 时区 | `Asia/Shanghai`（UTC+8） |
| 缺失值 | 两份 CSV 均为 0 |

8,784 = 366 × 24：2024 年是闰年，`Asia/Shanghai` 自 1992 年起不实行夏令时，每天都是 24 小时。

## 2. 目录与文件

| 路径 | 说明 |
| --- | --- |
| `fetch.py` | 构造请求、发送前核对 URL，发送唯一一次请求并保存原始响应 |
| `export.py` | 只读取本地原始响应，导出两份 CSV，不访问网络 |
| `raw/weather_2024.json` | 接口原样返回的 JSON，提交到仓库，用于离线复现导出 |
| `data/` | 两份结果 CSV；该目录下其他文件被 `.gitignore` 忽略 |
| `接口记录.md` | 参数与变量核对、预期结果、请求记录、响应核对 |
| `requirements.txt` | 依赖版本 |

## 3. 运行方式

在 `Task 2` 目录中使用该目录的虚拟环境：

```bash
python -m pip install -r 作业4_天气数据/requirements.txt
python 作业4_天气数据/export.py
```

依赖为 `requests`（`fetch.py` 使用）和 `pandas`（`export.py` 使用），版本见 `requirements.txt`。

- **复现结果只需运行 `export.py`**：它读取已提交的 `raw/weather_2024.json`，重新生成两份 CSV。2026-11-27 精简 `export.py` 后重新运行，两份 CSV 与原文件逐字节一致（`cmp` 无差异）。
- **`fetch.py` 不会再次请求**：`raw/weather_2024.json` 已存在时，脚本开头直接退出并提示“已存在原始数据文件……不再请求”。题目只允许一次请求，不应删除 raw 文件重新获取。

## 4. 只请求一次：实现与证据

| 项目 | 内容 |
| --- | --- |
| 发送时间 | 2026-11-27T16:38:45（本机时间） |
| 方法与地址 | `GET https://archive-api.open-meteo.com/v1/archive` |
| 结果 | 200，517,175 字节，保存为 `raw/weather_2024.json`；未产生错误文件 |

完整 URL 见 [接口记录.md](接口记录.md) 的“请求记录”。防止重复或浪费请求的做法：

1. **先离线核对**：参数名、变量名先对照官方文档整理；用 `prepare_request` 组装请求后，把 URL 解析回来，断言 `hourly`、`daily`、`timezone` 与代码常量一致，再发送。检查的对象就是发送的对象。
2. **DRY_RUN 开关**：审查代码期间设为 `True`，运行到发送前一行就退出；确认后改为 `False` 运行了一次。
3. **raw 文件存在即退出**：以磁盘上的原始响应作为“已经获取”的证据。
4. **不自动重试**：requests 默认适配器为 `Retry(total=0)`，代码中也没有重试循环；网络异常只打印类型和信息后退出。
5. **失败不占用 raw 文件**：状态码不是 200 时，响应写入 `raw/error_response.json`；成功响应先写 `.part` 临时文件，写完再改名，保证正式文件存在就一定完整。

## 5. 变量、列名与单位

**变量名映射**：题目中的 `cloud_cover_total` 是文档界面标签“Cloud Cover Total”，当前 API 名为 `cloud_cover`。请求和 CSV 都使用官方 API 名，其余 14 个变量名与题目一致。15 个名字均由真实响应的键名确认。

**单位写在表头**：列名格式为 `API名 (单位)`，单位直接取自响应中的 `hourly_units`、`daily_units`，没有手抄。

| 频率 | 列名 | 说明 |
| --- | --- | --- |
| 小时 | `time` | `Asia/Shanghai` 本地时间，ISO 8601 格式，不带单位 |
| 小时 | `temperature_2m (°C)`、`apparent_temperature (°C)` | 瞬时值 |
| 小时 | `relative_humidity_2m (%)`、`cloud_cover (%)` | 瞬时值 |
| 小时 | `precipitation (mm)` | 前一小时合计（雨 + 雪） |
| 小时 | `weather_code (wmo code)` | WMO 天气代码 |
| 小时 | `wind_speed_10m (km/h)`、`wind_direction_10m (°)` | 瞬时值 |
| 小时 | `shortwave_radiation_instant (W/m²)` | 短波辐射瞬时值（不是前一小时平均的 `shortwave_radiation`） |
| 小时 | `is_day` | 0 为夜间、1 为白天；接口返回的单位为空字符串，因此不加括号 |
| 每日 | `time` | 日期，按 `Asia/Shanghai` 自然日汇总 |
| 每日 | `temperature_2m_mean (°C)`、`temperature_2m_max (°C)`、`temperature_2m_min (°C)` | 当天小时值汇总 |
| 每日 | `precipitation_sum (mm)` | 当天降水总量 |
| 每日 | `sunshine_duration (s)` | 日照时长，单位为秒 |

每日变量由当天 24 个小时值汇总，“一天”的范围取决于时区，因此请求中指定了 `timezone=Asia/Shanghai`。若使用默认的 GMT，“2024-01-01”实际覆盖北京时间 1 月 1 日 08:00 至 1 月 2 日 08:00。

## 6. 数据核对

2026-11-27 对两份 CSV 做了以下核对，全部通过：

| 检查项 | 小时 | 每日 |
| --- | --- | --- |
| 行数 / 列数 | 8,784 / 11 | 366 / 6 |
| 时间唯一 | 是 | 是 |
| 时间连续（相邻间隔 1 小时 / 1 天） | 是 | 是 |
| 首末时间与请求范围一致 | 是 | 是 |
| 缺失值 | 0 | 0 |
| 各列与原始响应逐值比较 | 完全一致 | 完全一致 |
| 抽查首、中、末 3 行 | 一致 | 一致 |

**说明**：以上检查由 AI 一次性只读完成（学习者决定跳过检查任务），**本目录没有提供可重跑的检查脚本**。重新导出或修改 CSV 后，需要另行核对。

## 7. 已知限制

- **坐标是网格单元，不是精确点位**：请求坐标为 (26.05942, 119.198)，响应坐标为 (26.045692, 119.24508)，相距约 4.9 km（向南约 1.5 km、向东约 4.7 km），响应中的 `elevation` 为 3.0 m。推断原因是模型按网格计算，接口返回所用网格单元的位置；核对时未在文档页面文字中找到对此的正式说明，因此记为推断。数据代表该网格单元，不能当作校区的实测值。
- **数据为模型再分析结果**，不是气象站观测记录。
- 数据于 2026-11-27 获取。服务端日后若更新历史数据，重新请求的结果可能与本次不同；本作业以已提交的 raw 文件为准。

## 8. AI 协助说明

- **学习者完成**：请求参数与变量名核对、预期结果推算（[接口记录.md](接口记录.md) 前三节）；`fetch.py` 与 `export.py` 的核心代码；`.gitignore` 规则；运行那一次请求。
- **AI 讲解与审查**：各步骤的知识讲解、代码审查与问题指出（如成功保存分支误写在 `except` 中、`set_index` 导致 CSV 丢失 `time` 列）。
- **AI 编写**：`接口记录.md` 的“请求记录”和“响应核对”两节；第 6 节的数据核对；精简 `export.py` 中的调试打印（不改变导出结果）；本 README。
