import csv
import json
import re
from pathlib import Path

import requests
from bs4 import BeautifulSoup


BASE = "https://summer.ospp.ac.cn"
DOWNLOAD_PDF = True
HEADERS = {"Content-Type": "application/json"}


def api(path, data):
    response = requests.post(BASE + path, json=data, timeout=60)
    response.raise_for_status()
    result = response.json()
    if result.get("code") not in (None, 200):
        raise RuntimeError(result.get("message", "接口请求失败"))
    return result


def text(value):
    value = BeautifulSoup(str(value or ""), "html.parser").get_text(" ", strip=True)
    return re.sub(r"\s+", " ", value)


def json_list(value):
    if isinstance(value, list):
        return value
    try:
        return json.loads(value or "[]")
    except (TypeError, json.JSONDecodeError):
        return []


def requirements(value):
    result = []
    for item in json_list(value):
        if isinstance(item, dict):
            if item.get("title"):
                result.append(text(item["title"]))
            result.extend(text(child) for child in item.get("children") or [])
        elif item:
            result.append(text(item))
    return "；".join(filter(None, result))


def tags(value):
    result = []
    for tag in json_list(value):
        result.append(" / ".join(map(str, tag)) if isinstance(tag, list) else str(tag))
    return " | ".join(result)


def download_pdf(project, folder):
    if not project.get("matchedStudentName"):
        return ""

    name = re.sub(r'[\\/:*?"<>|]', "_", text(project["programName"]))
    path = folder / f"{project['programCode']}_{name[:80]}.pdf"
    if path.exists():
        with path.open("rb") as file:
            if file.read(4) == b"%PDF":
                return str(path)

    response = requests.post(
        BASE + "/api/publicApplication",
        json={"proId": project["proId"]},
        timeout=90,
    )
    if response.content.startswith(b"%PDF"):
        path.write_bytes(response.content)
        return str(path)
    return ""


def main():
    projects = []
    page = 1
    while True:
        data = api(
            "/api/getProList",
            {"pageNum": page, "pageSize": 100, "lang": "zh"},
        )
        projects.extend(data["rows"])
        if len(projects) >= data["total"]:
            break
        page += 1

    pdf_dir = Path("attachments/ospp_2026_applications")
    pdf_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for index, project in enumerate(projects, 1):
        detail = api(
            "/api/getProDetail",
            {"programId": project["programCode"], "type": "org"},
        )
        project.update(detail)
        pdf_path = download_pdf(project, pdf_dir) if DOWNLOAD_PDF else ""
        languages = " | ".join(map(str, json_list(project.get("programmingLanguageTag"))))

        rows.append(
            {
                "项目编号": project["programCode"],
                "项目名称": text(project["programName"]),
                "项目难度": text(project["difficulty"]),
                "技术领域标签": tags(project.get("techTag")),
                "项目简述": text(project.get("programDesc")),
                "项目产出要求": requirements(project.get("outputRequirement")),
                "项目技术要求": requirements(project.get("techRequirement")),
                "编程语言": languages,
                "组织": text(project.get("orgName")),
                "开发周期月": project.get("completionTime", ""),
                "详情链接": f"{BASE}/org/prodetail/{project['programCode']}?lang=zh&list=pro",
                "申请书预览链接": (
                    f"{BASE}/previewPdf/{project['proId']}"
                    if project.get("matchedStudentName")
                    else ""
                ),
                "申请书PDF本地路径": pdf_path,
            }
        )
        print(f"详情 {index}/{len(projects)}")

    output = Path("data/ospp_2026_projects.csv")
    with output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"CSV 已保存到 {output}")


if __name__ == "__main__":
    main()
