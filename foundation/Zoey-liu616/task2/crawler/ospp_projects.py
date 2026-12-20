"""采集开源之夏项目。详情按项目编号保存断点，齐全后才更新正式文件。"""
import argparse
import json
import time
from tempfile import NamedTemporaryFile
from pathlib import Path

import requests
from lxml import etree

from local_records import ROOT, PRIVATE

OUTPUT = ROOT / "ospp_projects.json"
PROGRESS = PRIVATE / "ospp_progress.json"
API = "https://summer.ospp.ac.cn/api/"
QUERY = {
    "completionTime": [], "difficulty": [], "lang": "zh", "orgName": [],
    "pageSize": "50", "programName": "", "programType": 1,
    "programmingLanguageTag": [], "supportLanguage": [], "techTag": [],
}


def save(path, data):
    # 先完整写入同一目录的临时文件，避免中途退出破坏原有结果。
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        tmp = Path(temp.name)
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=4), encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def request(endpoint, payload):
    for attempt in range(3):
        time.sleep(2 ** attempt)
        try:
            response = requests.post(API + endpoint, json=payload, timeout=30)
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                raise ValueError("接口未返回对象")
            return data
        except requests.HTTPError:
            if response.status_code < 500 or attempt == 2:
                raise
        except (requests.ConnectionError, requests.Timeout, ValueError):
            if attempt == 2:
                raise


def get_projects():
    projects = {}
    page, total = 1, None
    while total is None or len(projects) < total:
        data = request("getProList", {**QUERY, "pageNum": str(page)})
        count = int(data["total"])
        if count <= 0 or (total is not None and total != count):
            raise ValueError("项目总数异常或发生变化")
        total = count
        if not data["rows"]:
            raise ValueError(f"第 {page} 页为空")
        for project in data["rows"]:
            code = str(project.get("programCode") or "").strip()
            if not code or code in projects:
                raise ValueError(f"第 {page} 页项目编号缺失或重复")
            projects[code] = project
        page += 1
    if len(projects) != total:
        raise ValueError("项目数量与接口总数不一致")
    return projects


def extract_requirements(value):
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, dict):
        value = [value.get("title"), value.get("children")]
    if isinstance(value, list):
        return [text for item in value for text in extract_requirements(item)]
    return []


def valid(row):
    if not isinstance(row, dict):
        return False
    for field in ("项目名称", "项目难度", "项目简述"):
        if not isinstance(row.get(field), str) or not row[field].strip():
            return False
    for field in ("技术标签", "项目产出要求"):
        values = row.get(field)
        if not isinstance(values, list) or not values:
            return False
        if not all(isinstance(item, str) and item.strip() for item in values):
            return False
    return True


def get_detail(project):
    code = project["programCode"]
    detail = request("getProDetail", {"programId": code, "type": "org"})
    if str(detail["programCode"]) != str(code):
        raise ValueError("项目编号不匹配")
    tags = project["techTag"]
    if isinstance(tags, str):
        tags = json.loads(tags)
    tree = etree.HTML(detail["programDesc"] or "")
    row = {
        "项目名称": project["programName"],
        "项目难度": project["difficulty"],
        "技术标签": [tag[1] for tag in tags if isinstance(tag, list) and len(tag) >= 2],
        "项目简述": "\n".join(tree.xpath("//text()")).strip() if tree is not None else "",
        "项目产出要求": extract_requirements(detail["outputRequirement"]),
    }
    if not valid(row):
        raise ValueError("必填字段不完整")
    return row


def collect():
    projects = get_projects()
    saved = json.loads(PROGRESS.read_text(encoding="utf-8")) if PROGRESS.exists() else {}
    if not isinstance(saved, dict):
        raise ValueError("断点文件格式错误")
    for i, (code, project) in enumerate(projects.items(), 1):
        if valid(saved.get(code)) and saved[code]["项目名称"] == project["programName"]:
            continue
        saved.pop(code, None)
        try:
            row = get_detail(project)
        except (requests.RequestException, ValueError, KeyError, TypeError, IndexError) as exc:
            print(f"项目 {code} 获取失败：{exc}")
            if isinstance(exc, requests.HTTPError) and exc.response.status_code in (401, 403, 429):
                raise
            continue
        saved[code] = row
        save(PROGRESS, saved)
        print(f"已保存第 {i}/{len(projects)} 个项目")
    missing = projects.keys() - saved.keys()
    if missing:
        raise ValueError(f"还缺 {len(missing)} 个项目，请重新运行以补采")
    rows = [saved[code] for code in projects]
    if OUTPUT.exists():
        old = json.loads(OUTPUT.read_text(encoding="utf-8-sig"))
        if not isinstance(old, list) or len(old) > len(rows):
            raise ValueError("已有文件格式异常或新结果比原文件少，请核对项目列表")
        save(PRIVATE / "ospp_previous.json", old)
    save(OUTPUT, rows)
    PROGRESS.unlink(missing_ok=True)
    print(f"已导出 {len(rows)} 个项目到 {OUTPUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="离线检查正式 JSON")
    if parser.parse_args().check:
        rows = json.loads(OUTPUT.read_text(encoding="utf-8-sig"))
        if not isinstance(rows, list) or not rows or not all(map(valid, rows)):
            raise SystemExit("项目列表为空或字段不完整")
        print(f"{len(rows)} 个项目，{len({r['项目名称'] for r in rows})} 个不同名称，五项字段完整")
    else:
        try:
            collect()
        except (requests.RequestException, ValueError, KeyError, TypeError, OSError) as exc:
            raise SystemExit(f"采集未完成：{exc}")
