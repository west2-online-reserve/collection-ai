import csv
import requests

API_URL = 'https://archive-api.open-meteo.com/v1/archive'

PARAMS = {
    'latitude': 26.05942,
    'longitude': 119.198,
    'start_date': '2024-01-01',
    'end_date': '2024-12-31',
    'hourly': ','.join([
        'temperature_2m',
        'relative_humidity_2m',
        'apparent_temperature',
        'precipitation',
        'weather_code',
        'cloud_cover',
        'wind_speed_10m',
        'wind_direction_10m',
        'shortwave_radiation_instant',
        'is_day',
    ]),
    'daily': ','.join([
        'temperature_2m_mean',
        'temperature_2m_max',
        'temperature_2m_min',
        'precipitation_sum',
        'sunshine_duration',
    ]),
    'timezone': 'Asia/Shanghai',
}

HOURLY_CSV = 'openmeteo_hourly_2024.csv'
DAILY_CSV = 'openmeteo_daily_2024.csv'


def save_hourly(hourly):
    #hourly 是 {'time': [...], 'temperature_2m': [...], ...} 的字典
    names = list(hourly.keys())
    rows = zip(*[hourly[n] for n in names])

    with open(HOURLY_CSV, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(names)
        writer.writerows(rows)
    print('每小时数据', len(hourly['time']), '行 ->', HOURLY_CSV)


def save_daily(daily):
    names = list(daily.keys())
    rows = zip(*[daily[n] for n in names])

    with open(DAILY_CSV, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(names)
        writer.writerows(rows)
    print('每日数据', len(daily['time']), '行 ->', DAILY_CSV)


def main():
    r = requests.get(API_URL, params=PARAMS, timeout=60)
    r.raise_for_status()
    print('URL:', r.url)
    print('状态码:', r.status_code)
    print('前200字:', repr(r.text[:200]))

    data = r.json()

    if 'hourly' not in data or 'daily' not in data:
        print('返回内容不对：', str(data)[:300])
        return

    save_hourly(data['hourly'])
    save_daily(data['daily'])


if __name__ == '__main__':
    main()
