import csv
import requests


url = 'https://archive-api.open-meteo.com/v1/archive?latitude=26.05942&longitude=119.198&start_date=2024-01-01&end_date=2024-12-31&daily=temperature_2m_mean,temperature_2m_max,temperature_2m_min,precipitation_sum,sunshine_duration&hourly=temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,weather_code,cloud_cover,wind_speed_10m,wind_direction_10m,is_day,shortwave_radiation_instant&timezone=auto&format=json&timeformat=unixtime'
headers = {
    'user-agent' : 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36 Edg/158.0.0.0'
}
fieldnames = [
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
    'temperature_2m_mean',
    'temperature_2m_max',
    'temperature_2m_min',
    'precipitation_sum',
    'sunshine_duration'
]


if __name__ == "__main__":
    response = requests.get(url, headers=headers)
    weather_data = response.json()

    daily_weather = weather_data['daily']
    hourly_weather = weather_data['hourly']

    weather = {**daily_weather, **hourly_weather}

    with open('weather_data.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(weather.keys())
        writer.writerows(zip(*weather.values()))
