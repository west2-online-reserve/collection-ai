import requests
import json
import pandas as pd

headers = {
    'User-Agent' : 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36 Edg/159.0.0.0'
}

API_URL = 'https://climate-api.open-meteo.com/v1/climate'

params = {
    'latitude': 26.05942,
    'longitude': 119.198,
    'start_date': '2025-01-01',
    'end_date': '2025-12-01',
    'models': 'FGOALS_f3_H',
    'timezone': 'auto',
    'timeformat': 'iso8601',
    'daily': 'temperature_2m_mean,temperature_2m_max,temperature_2m_min,precipitation_sum'
}

response = requests.get(API_URL, params=params, headers=headers)

weather = []

data = response.json()['daily']

len = len(data['time'])

for i in range(len):
    weather.append({
        'time': data['time'][i],
        'temperature_2m_mean': data['temperature_2m_mean'][i],
        'temperature_2m_max': data['temperature_2m_max'][i],
        'temperature_2m_min': data['temperature_2m_min'][i],
        'precipitation_sum': data['precipitation_sum'][i]
    })

df = pd.DataFrame(weather)
df.to_csv('weather_data.csv', index=False, encoding='utf-8-sig')

print("数据已保存到 weather_data.csv 文件中。")