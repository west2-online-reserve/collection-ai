import requests
import csv
from pathlib import Path


WEATHER_URL = 'https://archive-api.open-meteo.com/v1/archive'
headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36 Edg/159.0.0.0'
}


params = {
    'latitude': '26.05942',
    'longitude': '119.198',
    'start_date': '2024-01-01',
    'end_date': '2024-12-31',
    'daily': 'temperature_2m_mean,temperature_2m_max,temperature_2m_min,precipitation_sum,sunshine_duration',
    'hourly': 'temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,weather_code,cloud_cover,wind_speed_10m,wind_direction_10m,is_day,shortwave_radiation_instant',
    'format': 'json',
    'timeformat': 'unixtime'
}
def to_rows(block: dict) -> list[dict]:
    """把平行数组转成一行行的 dict：所有数组的第 i 个元素组成第 i 行"""
    columns = list(block.keys())
    return [dict(zip(columns, values)) for values in zip(*block.values())]

def dump(rows: list[dict], filename: str) -> None:
    if not rows:
        print(f'【警告】{filename} 无数据')
        return
    path = Path(__file__).parent / filename
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f'{path} 写入 {len(rows)} 行')

response = requests.get(url=WEATHER_URL, params=params, headers=headers, timeout=30)
response.raise_for_status()
json_resp = response.json()

data = json_resp[0] if isinstance(json_resp, list) else json_resp
print('hourly_units:', data.get('hourly_units'))
print('daily_units :', data.get('daily_units'))

dump(to_rows(data['hourly']), 'weather_hourly.csv')
dump(to_rows(data['daily']), 'weather_daily.csv')
