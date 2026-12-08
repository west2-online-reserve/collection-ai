import requests
import sys
from datetime import datetime
from urllib.parse import parse_qs, urlsplit
from pathlib import Path

URL = "https://archive-api.open-meteo.com/v1/archive"
RAW_PATH = Path(__file__).parent / "raw" / "weather_2024.json"
ERROR_PATH = Path(__file__).parent / "raw" / "error_response.json"
PART_PATH = Path(__file__).parent / "raw" / "weather_2024.json.part"
DRY_RUN = False
LATITUDE = 26.05942
LONGITUDE = 119.198
START_DATE = "2024-01-01"
END_DATE = "2024-12-31"
TIMEZONE = "Asia/Shanghai"
HOURLY_VARIABLES = [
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
DAILY_VARIABLES = [
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "sunshine_duration",
]


def build_params():
    return {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "timezone": TIMEZONE,
        # 结构更简洁，和文档的逗号示例一致，parse_qs 解析后每个参数只有一个值，方便核对
        "hourly": ",".join(HOURLY_VARIABLES),
        "daily": ",".join(DAILY_VARIABLES),
    }


def build_request():
    return requests.Request("GET", URL, params=build_params())


if __name__ == "__main__":
    if RAW_PATH.exists():
        sys.exit(f"已存在原始数据文件 {RAW_PATH}，不再请求。")

    with requests.Session() as session:
        prepared = session.prepare_request(build_request())
        print("请求 URL：", prepared.url)

        query = parse_qs(urlsplit(prepared.url).query)

        assert query["hourly"][0].split(",") == HOURLY_VARIABLES
        assert query["daily"][0].split(",") == DAILY_VARIABLES
        assert query["timezone"][0] == TIMEZONE
        print("URL 检查通过")

        print(prepared.headers)

        print("发送时间：", datetime.now().isoformat(timespec="seconds"))
        if DRY_RUN:
            sys.exit("DRY_RUN：未发送")

        try:
            response = session.send(prepared, timeout=60)
        except requests.RequestException as error:
            print(f"请求失败：{type(error).__name__}: {error}")
            sys.exit(1)

        if response.status_code != 200:
            ERROR_PATH.write_bytes(response.content)
            print(response.status_code)
            sys.exit(f"请求失败，响应已保存到 {ERROR_PATH}")
        else:
            PART_PATH.write_bytes(response.content)
            PART_PATH.replace(RAW_PATH)
            print(response.status_code)
            print(len(response.content))
