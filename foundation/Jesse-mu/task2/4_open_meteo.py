import csv
import json
from pathlib import Path

import requests


URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY = [
    "temperature_2m",
    "relative_humidity_2m",
    "apparent_temperature",
    "precipitation",
    "weather_code",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "shortwave_radiation_instant",
    "is_day",
]
DAILY = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "sunshine_duration",
]


def main():
    params = {
        "latitude": 26.05942,
        "longitude": 119.198,
        "start_date": "2024-01-01",
        "end_date": "2024-12-31",
        "hourly": ",".join(HOURLY),
        "daily": ",".join(DAILY),
        "timezone": "Asia/Shanghai",
    }

    response = requests.get(URL, params=params, timeout=120)
    response.raise_for_status()
    data = response.json()

    daily_by_date = {
        date: {
            "date": date,
            **{name: data["daily"][name][i] for name in DAILY},
        }
        for i, date in enumerate(data["daily"]["time"])
    }

    rows = []
    for i, time in enumerate(data["hourly"]["time"]):
        row = {"time": time}
        row.update({name: data["hourly"][name][i] for name in HOURLY})
        row.update(daily_by_date[time[:10]])
        rows.append(row)

    output = Path("data/open_meteo_fzu_2024.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    json_path = Path("data/open_meteo_fzu_2024_raw.json")
    json_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"已保存 {len(rows)} 条逐小时数据到 {output}")


if __name__ == "__main__":
    main()
