import csv
import math
from datetime import datetime, timedelta
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import requests
from local_records import ROOT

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

def validate_weather(data):
    """逐列检查，防止 zip 按最短列截断。"""
    start = datetime.fromisoformat(params["start_date"])
    days = (datetime.fromisoformat(params["end_date"]) - start).days + 1
    for kind, count, step, fmt in (
        ("hourly", days * 24, timedelta(hours=1), "%Y-%m-%dT%H:%M"),
        ("daily", days, timedelta(days=1), "%Y-%m-%d"),
    ):
        block = data[kind]
        for name in ["time", *params[kind]]:
            column = block[name]
            if not isinstance(column, list) or len(column) != count:
                raise ValueError(f"{kind}.{name} 应有 {count} 条数据")
            for i, value in enumerate(column):
                if name == "time":
                    if value != (start + i * step).strftime(fmt):
                        raise ValueError(f"{kind} 第 {i+1} 个时间点缺失或顺序错误")
                else:
                    try:
                        number = float(value)
                    except (ValueError, TypeError):
                        raise ValueError(f"{kind}.{name} 第 {i+1} 条不是数字") from None
                    if not math.isfinite(number):
                        raise ValueError(f"{kind}.{name} 第 {i+1} 条不是有限数值")


def save_weather(data):
    validate_weather(data)
    # 两份表均写好后再替换。若第二份被 Excel 锁住，恢复第一份。
    with TemporaryDirectory(dir=ROOT) as folder:
        temp = Path(folder)
        for kind in ("hourly", "daily"):
            fields = ["time", *params[kind]]
            with (temp / kind).open("w", newline="", encoding="utf-8-sig") as file:
                writer = csv.writer(file)
                writer.writerow(fields)
                writer.writerows(zip(*(data[kind][key] for key in fields), strict=True))
        hourly = ROOT / "hourly_weather.csv"
        daily = ROOT / "daily_weather.csv"
        backup = temp / "previous.csv"
        if hourly.exists():
            copyfile(hourly, backup)
        (temp / "hourly").replace(hourly)
        try:
            (temp / "daily").replace(daily)
        except OSError:
            if backup.exists():
                backup.replace(hourly)
            else:
                hourly.unlink(missing_ok=True)
            raise


def main():
    query = dict(params)
    for kind in ("hourly", "daily"):
        query[kind] = ",".join(params[kind])
    response = requests.get(url, params=query, timeout=60)
    response.raise_for_status()
    data = response.json()
    save_weather(data)
    print("天气数据已保存，小时", len(data["hourly"]["time"]), "日", len(data["daily"]["time"]))


if __name__ == "__main__":
    try:
        main()
    except (requests.RequestException, KeyError, ValueError, TypeError, OSError) as exc:
        raise SystemExit(f"天气采集失败，请检查网络、返回字段或文件占用情况。{exc}")
