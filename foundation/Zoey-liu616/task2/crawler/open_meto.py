import requests
import csv

url = "https://archive-api.open-meteo.com/v1/archive"
import requests
import csv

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
        "is_day",
        "shortwave_radiation_instant"
    ],

    "daily": [
        "temperature_2m_max",
        "temperature_2m_min",
        "precipitation_sum",
        "sunshine_duration",
        "temperature_2m_mean"
    ]
}

params["hourly"]=",".join(params["hourly"])
params["daily"]=",".join(params["daily"])

response=requests.get(url,params=params,timeout=60)
response.raise_for_status()

data = response.json()
hourly =data["hourly"]
daily =data["daily"]

print("每小时数据数量：",len(hourly["time"]))
print("每日数据数量：",len(daily["time"]))

with open("hourly_weather.csv","w",newline="",encoding ="utf-8-sig")as f:
    writer=csv.writer(f)

    writer.writerow(hourly.keys())

    writer.writerows(zip(*hourly.values()))

with open("daily_weather.csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)

    writer.writerow(daily.keys())

    writer.writerows(zip(*daily.values()))

print("天气数据保存成功")