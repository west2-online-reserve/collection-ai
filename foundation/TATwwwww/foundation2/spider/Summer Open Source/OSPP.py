import requests
import json
import re

url_list = "https://m.summer.ospp.ac.cn/api/getProList"
url_detail = "https://m.summer.ospp.ac.cn/api/getProDetail"
headers = {
    "User-Agent": "Mozilla/5.0 (Linux; Android 16; Pixel 10)",
    "Content-Type": "application/json",
    "Referer": "https://m.summer.ospp.ac.cn/project"
}

resp_list = requests.post(url_list, json={"pageNum": 1, "pageSize": 3}, headers=headers)
projects = resp_list.json().get("rows", [])

for p in projects:
    name = p.get("programName")
    diff = p.get("difficulty")
    pro_id = p.get("proId")

    tags = []
    raw_tags = p.get("techTag", "[]")
    tag_list = json.loads(raw_tags)
    for t in tag_list:
        tags.append(t[1])

    print(f"项目名: {name}")
    print(f"难度: {diff} | 标签: {', '.join(tags)}")

    resp_detail = requests.post(url_detail, json={"programId": pro_id}, headers=headers)
    detail = resp_detail.json()

    raw_desc = detail.get("programDesc", "")
    # 用正则把 < 到 > 之间的东西全换成空白
    desc = re.sub(r'<[^>]+>', '', raw_desc)

    reqs = []
    raw_reqs = detail.get("outputRequirement", [])
    for item in raw_reqs:
        if isinstance(item, dict) and "title" in item:
            title_text = item["title"]
            if title_text:
                reqs.append(title_text)

    final_reqs = " ".join(reqs)

    print(f"简述: {desc[:100]}...")
    print(f"产出要求: {final_reqs[:100]}...")
    print("-" * 50)