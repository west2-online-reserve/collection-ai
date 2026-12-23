"""用一次请求获取福州大学旗山校区 2024 年的天气数据。"""

from pathlib import Path

import pandas as pd
import requests

params = {
    "latitude": 26.05942,
    "longitude": 119.198,
    "start_date": "2024-01-01",
    "end_date": "2024-12-31",
    "hourly": (
        "temperature_2m,relative_humidity_2m,apparent_temperature,"
        "precipitation,weather_code,cloud_cover,wind_speed_10m,"
        "wind_direction_10m,shortwave_radiation_instant,is_day"
    ),
    "daily": (
        "temperature_2m_mean,temperature_2m_max,temperature_2m_min,"
        "precipitation_sum,sunshine_duration"
    ),
    "timezone": "Asia/Shanghai",
}

data = requests.get(
    "https://archive-api.open-meteo.com/v1/archive",
    params=params,
    timeout=60,
).json()

# 接口里云量叫 cloud_cover，题目里要求叫 cloud_cover_total。
hourly = pd.DataFrame(data["hourly"]).rename(
    columns={"cloud_cover": "cloud_cover_total"}
)
daily = pd.DataFrame(data["daily"])

hourly["date"] = pd.to_datetime(hourly["time"]).dt.strftime("%Y-%m-%d")
daily["date"] = pd.to_datetime(daily["time"]).dt.strftime("%Y-%m-%d")

result = hourly.merge(daily.drop(columns=["time"]), on="date")
result = result.drop(columns=["date"])

output = Path(__file__).parent / "data" / "fzu_weather_2024.csv"
result.to_csv(output, index=False, encoding="utf-8-sig")
print("保存到：", output)
