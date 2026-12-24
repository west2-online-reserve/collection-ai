import csv
from pathlib import Path

with open(Path(__file__).with_name("ospp_projects.csv"), encoding="utf-8-sig") as f:
    data = list(csv.DictReader(f))

print("项目总数:", len(data))

names = [item["项目名"] for item in data]
print("重复项目名称数量:", len(names) - len(set(names)))

for key in data[0].keys():
    missing = 0

    for item in data:
        if item[key].strip() in ("", "暂无"):
            missing += 1

    print(key, "缺失数量:", missing)