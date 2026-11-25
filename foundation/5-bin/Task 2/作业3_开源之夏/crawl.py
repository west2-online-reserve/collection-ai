import requests
import json
import time
import csv
from lxml import etree
from pathlib import Path

API_URL = "https://summer.ospp.ac.cn/api/getProList"
DETAIL_URL = "https://summer.ospp.ac.cn/api/getProDetail"
RAW_DIR = Path(__file__).parent / "raw"
CSV_PATH = Path(__file__).parent / "data" / "ospp_projects.csv"
FAILURES_PATH = Path(__file__).parent / "data" / "ospp_failures.csv"
PAGE_SIZE = 50
FIELDNAMES = [
    "proId",
    "programCode",
    "programName",
    "difficulty",
    "tag_text",
    "program_desc",
    "output_requirement",
]
FAILURE_FIELDNAMES = ["program_code", "program_name", "reason"]


def post_with_retry(url, payload, label):
    for attempt in range(1, 4):
        try:
            response = requests.post(url, json=payload, timeout=10)
            response.raise_for_status()
            return response
        except (requests.Timeout, requests.ConnectionError) as error:
            print(f"  {label} {attempt}/3：{error}")
            if attempt == 3:
                raise
        time.sleep(2)


def fetch_page(page_num):
    payload = {
        "supportLanguage": [],
        "techTag": [],
        "programmingLanguageTag": [],
        "programName": "",
        "difficulty": [],
        "completionTime": [],
        "pageNum": str(page_num),
        "pageSize": str(PAGE_SIZE),
        "programType": 1,
        "lang": "zh",
        "orgName": [],
    }

    response = post_with_retry(API_URL, payload, f"抓取第 {page_num} 页")

    raw_path = RAW_DIR / f"prolist_page_{page_num}.json"
    bytes_num = raw_path.write_bytes(response.content)
    print(raw_path, bytes_num)

    return response.json()


def fetch_detail(program_code):
    payload = {"programId": program_code, "type": "org"}
    response = post_with_retry(DETAIL_URL, payload, f"抓取项目 {program_code} 详情")

    raw_path = RAW_DIR / f"detail_{program_code}.json"
    bytes_num = raw_path.write_bytes(response.content)
    print(raw_path, bytes_num)

    return response.json()


def parse_project(row):
    techTag = json.loads(row["techTag"]) if row["techTag"] else []
    tag_names = [pair[1] for pair in techTag]
    tag_text = "|".join(tag_names)
    return {
        "proId": row["proId"],
        "programCode": row["programCode"],
        "programName": row["programName"],
        "difficulty": row["difficulty"],
        "tag_text": tag_text,
    }


def clean_html(text):
    tree = etree.HTML(text)
    if tree is None:
        return ""
    tree_list = [e.xpath("string(.)").strip() for e in tree.xpath("//h3 | //p | //li")]
    return "\n".join([line for line in tree_list if line])


def clean_requirements(items):
    lines = []
    for item in items:
        if item is None:
            continue
        title = item["title"].strip()
        if title:
            lines.append(title)
        for child in item["children"]:
            child = child.strip()
            if child:
                lines.append(f"  {child}")

    return "\n".join(lines)


def main():
    all_rows = []

    data = fetch_page(1)
    total = data["total"]

    page_count = (total + PAGE_SIZE - 1) // PAGE_SIZE
    print(f"page_count: {page_count}")

    rows = [parse_project(row) for row in data["rows"]]
    all_rows.extend(rows)
    print(f"page: 1, rows: {len(data['rows'])}")

    for i in range(2, page_count + 1):
        time.sleep(1)
        data = fetch_page(i)
        if not data["rows"]:
            print(f"第 {i} 页没有数据，停止抓取")
            break
        rows = [parse_project(row) for row in data["rows"]]
        all_rows.extend(rows)
        print(f"page: {i}, rows: {len(data['rows'])}")

    print(f"all_rows: {len(all_rows)}")

    seen = set()
    unique_rows = []
    for row in all_rows:
        proId = row["proId"]
        if proId in seen:
            print(f"重复的 proId: {proId}")
        else:
            seen.add(proId)
            unique_rows.append(row)

    print(f"all_rows: {len(all_rows)}")
    print(f"unique_rows: {len(unique_rows)}")
    print(f"total: {total}")

    if len(unique_rows) != total:
        print("警告：抓取的项目数量与总数不一致！")
    else:
        print("数量一致")

    done = set()
    if not CSV_PATH.exists():
        with open(CSV_PATH, "w", newline="", encoding="utf-8") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=FIELDNAMES)
            writer.writeheader()
    else:
        with open(CSV_PATH, "r", newline="", encoding="utf-8") as csvfile:
            reader = csv.DictReader(csvfile)
            read_rows = list(reader)
            done = set(row["programCode"] for row in read_rows)

    batch = unique_rows
    failures = []
    success_count = 0
    todo = [row for row in batch if row["programCode"] not in done]
    print(f"已完成 {len(done)} 个，待处理 {len(todo)} 个")
    for n, row in enumerate(todo, start=1):
        time.sleep(1)
        try:
            detail_data = fetch_detail(row["programCode"])
            full_row = {
                **row,
                "program_desc": clean_html(detail_data["programDesc"]),
                "output_requirement": clean_requirements(
                    detail_data["outputRequirement"]
                ),
            }
            with open(CSV_PATH, "a", newline="", encoding="utf-8") as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=FIELDNAMES)
                writer.writerow(full_row)
        except requests.RequestException as error:
            reason = f"{type(error).__name__}: {error}"
            print(f"失败 {n} / {len(todo)}: {row['programName']}：{reason}")
            failures.append(
                {
                    "program_code": row["programCode"],
                    "program_name": row["programName"],
                    "reason": reason,
                }
            )
        else:
            success_count += 1
            print(f"已保存 {n} / {len(todo)}: {row['programName']}")

    with open(FAILURES_PATH, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=FAILURE_FIELDNAMES)
        writer.writeheader()
        writer.writerows(failures)

    print(f"成功 {success_count} 个，失败 {len(failures)} 个")


if __name__ == "__main__":
    main()
