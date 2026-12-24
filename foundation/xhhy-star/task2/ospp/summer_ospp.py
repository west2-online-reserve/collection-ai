
import requests
import csv
import re
import math
import time
from bs4 import BeautifulSoup
from pathlib import Path

url = "https://summer.ospp.ac.cn/api/getProList"

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36",
    "Content-Type": "application/json"
}

payload = {
    "supportLanguage": [],
    "techTag": [],
    "programmingLanguageTag": [],
    "completionTime": [],
    "difficulty": [],
    "lang": "zh",
    "orgName": [],
    "pageNum": "1",
    "pageSize": "100",
    "programName": "",
    "programType": 1
}

# 获取第一页
res = requests.post(url, headers=headers, json=payload, timeout=15)
res.raise_for_status()

data = res.json()
project_list = data.get("rows", [])
total = data["total"]
page_size = int(payload["pageSize"])
total_pages = math.ceil(total / page_size)

print("项目总数:", total)
print("总页数:", total_pages)

# 获取剩余页面
for page in range(2, total_pages + 1):
    payload["pageNum"] = str(page)

    res = requests.post(url, headers=headers, json=payload, timeout=15)
    res.raise_for_status()

    project_list.extend(res.json().get("rows", []))
    print("已获取第", page, "页")

print("实际获取数量:", len(project_list))


def get_titles(items):
    titles = []

    if isinstance(items, str):
        return [items] if items.strip() else []

    for item in items:
        if not item:
            continue

        if isinstance(item, str):
            titles.append(item)
            continue

        if isinstance(item, dict):
            if item.get("title"):
                titles.append(item["title"])

            if item.get("children"):
                titles.extend(get_titles(item["children"]))

    return titles


# 获取项目详情
def get_detail(program_code):
    detail_url = "https://summer.ospp.ac.cn/api/getProDetail"

    detail_payload = {
        "programId": program_code,
        "type": "org"
    }

    res = requests.post(
        detail_url,
        headers=headers,
        json=detail_payload,
        timeout=15
    )

    res.raise_for_status()
    detail_data = res.json()

    desc = detail_data.get("programDesc") or ""
    desc = BeautifulSoup(desc, "html.parser").get_text(" ", strip=True)

    requirements = detail_data.get("outputRequirement") or []
    output_list = get_titles(requirements)
    output = "\n".join(output_list)

    return desc, output


# 批量获取详情
for proj in project_list:
    try:
        desc, output = get_detail(proj["programCode"])

        proj["desc"] = desc
        proj["output"] = output

        print("已获取:", proj["programName"])

    except requests.RequestException as e:
        print("请求失败:", proj["programName"], e)

        proj["desc"] = ""
        proj["output"] = ""

        if e.response is not None and e.response.status_code in (403, 429):
            print("访问受限，停止请求")
            break

    time.sleep(1)


# 保存CSV
csv_path = Path(__file__).parent / "ospp_projects.csv"
if len(project_list) != total or not project_list or any(
    not p.get("desc") or not p.get("output") for p in project_list
):
    raise SystemExit("项目列表或详情不完整，保留已有 CSV。")
with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.writer(f)

    writer.writerow([
        "项目名",
        "项目难度",
        "技术领域标签",
        "项目简述",
        "项目产出要求"
    ])

    for proj in project_list:
        name = proj.get("programName") or "暂无"
        level = proj.get("difficulty") or "暂无"

        raw_tags = str(proj.get("techTag") or "")
        clean_str = re.sub(r'[\[\]\'"]', '', raw_tags)
        clean_str = clean_str.replace("  ", " ")
        tags_str = clean_str.strip() or "暂无"

        desc = proj.get("desc") or "暂无"
        output = proj.get("output") or "暂无"

        writer.writerow([name, level, tags_str, desc, output])

print("数据保存成功")
print("保存项目数量:", len(project_list))
