# Open-Meteo 历史天气

[采集程序](weather.py) · [历史天气接口文档](https://open-meteo.com/en/docs/historical-weather-api)

一次 GET 同时请求 2024 年 1 月 1 日至 12 月 31 日的 hourly 和 daily 数据。查询纬度 26.05942、经度 119.198，时区为 Asia/Shanghai。两张表都以 time 为首列，行数不含表头。

| 文件 | 时间范围 | 数据行 | 列数 | 空值 |
| --- | --- | ---: | ---: | ---: |
| hourly.csv | 1 月 1 日 00:00 至 12 月 31 日 23:00 | 8784 | 11 | 0 |
| daily.csv | 1 月 1 日至 12 月 31 日 | 366 | 6 | 0 |

两张表的时间序列连续且无重复，包含闰日。总云量使用接口字段 cloud_cover，导出时列名按题面写作 cloud_cover_total。日照时长单位为秒。

## 运行与复现

在本目录使用 Python 3.10 或更高版本。默认运行只做离线自测，使用虚构数据和临时目录。

```sh
python -m pip install requests
python weather.py
```

若要重新采集，以下命令会向接口发起一次请求。输出目录必须尚不存在。

```sh
python weather.py --live --output weather_data
```

请求成功后程序先保存 response.json，再写两份 CSV。已有本地响应时可直接重放，无需再次联网。两张结果表和原始 JSON 均保留在本地。

```sh
python weather.py --replay weather_data/response.json --output weather_retry
```

发布前使用原始响应离线重放，生成的两份 CSV 与首次导出逐字节一致。
