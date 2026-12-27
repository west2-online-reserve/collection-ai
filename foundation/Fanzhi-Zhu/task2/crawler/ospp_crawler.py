"""爬取开源之夏 2026 的项目列表。"""

import csv
import html
import json
import re
from pathlib import Path

import requests

base = "https://summer.ospp.ac.cn"
list_url = base + "/api/getProList"
detail_url = base + "/api/getProDetail"
output = Path(__file__).parent / "data" / "ospp_projects.csv"

headers = {
    "User-Agent": "Mozilla/5.0",
    "Content-Type": "application/json",
    "Origin": base,
    "Referer": base + "/org/projectlist",
}

fields = ["项目名称", "项目难度", "技术领域标签", "项目简述", "项目产出要求", "项目链接"]

# 1. 先拿项目列表。
projects = requests.post(
    list_url, headers=headers, json={"pageNum": 1, "pageSize": 500}, timeout=30
).json()["rows"]
print("共", len(projects), "个项目")

rows = []
for project in projects:
    code = project["programCode"]

    # 2. 再拿每个项目的详情。
    detail = requests.post(
        detail_url, headers=headers, json={"programId": code}, timeout=30
    ).json()

    # 技术领域标签原来是 [["os", "Compiler"], ...] 这样的格式。
    tags = json.loads(detail.get("techTag") or "[]")
    tag_text = "、".join(tag[1] for tag in tags)

    description = re.sub(r"<[^>]+>", " ", detail.get("programDesc") or "")
    description = re.sub(r"\s+", " ", html.unescape(description)).strip()

    requirements = []
    for item in detail.get("outputRequirement") or []:
        if item and item.get("title"):
            requirements.append(item["title"])
    requirement_text = " ".join(requirements)

    rows.append(
        [
            detail.get("programName", ""),
            detail.get("difficulty", ""),
            tag_text,
            description,
            requirement_text,
            base + "/org/prodetail/" + code,
        ]
    )

with output.open("w", encoding="utf-8-sig", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(fields)
    writer.writerows(rows)

print("完成：", output)
