import pandas as pd
import json
import sys
from fetch import RAW_PATH, HOURLY_VARIABLES, DAILY_VARIABLES

HOURLY_CSV = RAW_PATH.parent.parent / "data" / "weather_hourly_2024.csv"
DAILY_CSV = RAW_PATH.parent.parent / "data" / "weather_daily_2024.csv"


def load_raw():
    return json.loads(RAW_PATH.read_text(encoding="utf-8"))


def build_hourly_frame(data):
    return pd.DataFrame(data["hourly"])


def build_daily_frame(data):
    return pd.DataFrame(data["daily"])


def add_units(df, units):
    mapping = {
        name: f"{name} ({unit})"
        for name, unit in units.items()
        if name != "time" and unit != ""
    }
    return df.rename(columns=mapping, errors="raise")


if __name__ == "__main__":
    data = load_raw()

    if list(data["hourly"]) != ["time"] + HOURLY_VARIABLES:
        sys.exit("小时数据的键名不一致")

    if list(data["daily"]) != ["time"] + DAILY_VARIABLES:
        sys.exit("每日数据的键名不一致")

    df = build_hourly_frame(data)
    df = add_units(df, data["hourly_units"])
    df.to_csv(HOURLY_CSV, index=False)
    print("小时数据", df.shape, HOURLY_CSV)

    df = build_daily_frame(data)
    df = add_units(df, data["daily_units"])
    df.to_csv(DAILY_CSV, index=False)
    print("每日数据", df.shape, DAILY_CSV)
