import requests

url = "https://archive-api.open-meteo.com/v1/archive"

params = {
    "latitude": 26.05942,
    "longitude": 119.198,
    "start_date": "2024-01-01",
    "end_date": "2024-12-31",
    "timezone": "Asia/Shanghai",
    "hourly": ",".join([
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
    ]),
    "daily": ",".join([
        "temperature_2m_mean",
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_sum",
        "sunshine_duration"
    ]),
    "format": "csv"
}

resp = requests.get(url, params=params)
# 检查请求是否成功
resp.raise_for_status()

with open("fzu_qishan_2024_weather.csv", "wb") as f:
    f.write(resp.content)

print("CSV 已保存，大小：", len(resp.content), "bytes")