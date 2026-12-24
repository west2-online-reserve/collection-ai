import requests
import csv
from pathlib import Path

url = "https://archive-api.open-meteo.com/v1/archive"

params = {
    "latitude": 26.05942,
    "longitude": 119.198,
    "start_date": "2024-01-01",
    "end_date": "2024-12-31",
    "timezone": "Asia/Shanghai",
    "hourly": [
    "temperature_2m",
    "relative_humidity_2m",
    "apparent_temperature",
    "precipitation",
    "weather_code",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "shortwave_radiation_instant",
    "is_day"
],
    "daily": [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "sunshine_duration"
]


}
base_dir = Path(__file__).parent / "2024"
if any((base_dir / name).exists() for name in ("hourly.csv", "daily.csv")):
    raise SystemExit("已有天气快照，请在空白副本中运行，避免覆盖。")

res = requests.get(url, params=params, timeout = 30)
res.raise_for_status()  # Raise an exception for HTTP errors

data = res.json()
hourly = data["hourly"]
daily = data["daily"]

def save_csv(filename, weather_data):
    with open(filename, 'w', encoding = "utf-8-sig", newline = "") as f:
        writer = csv.writer(f)
        writer.writerow(weather_data.keys())
        writer.writerows(zip(*weather_data.values()))

for key, values, count in (("hourly", hourly, 8784), ("daily", daily, 366)):
    if set(values) != {"time", *params[key]} or any(
        len(column) != count or None in column for column in values.values()
    ):
        raise ValueError(f"{key} 数据不完整，停止导出")

base_dir.mkdir(exist_ok=True)

save_csv(base_dir / "hourly.csv", hourly)
save_csv(base_dir / "daily.csv", daily)

print("逐小时数据数量：", len(hourly["time"]))
print("逐日数据数量：", len(daily["time"]))
print("数据保存成功")

for key in hourly.keys():
    print(f"{key}: {len(hourly[key])}")

for key in daily.keys():
    print(f"{key}: {len(daily[key])}")