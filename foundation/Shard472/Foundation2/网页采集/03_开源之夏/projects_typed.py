"""开源之夏 2026 经典模式。F5 用虚构输入，--live 读取一页及其中一条详情。

输入示例：列表行 {"programCode": "26demo01", "techTag": "[[\"工具\",\"测试\"]]"}
详情参数：{"programId": "26demo01", "type": "org"}
输出示例：技术领域标签为 ["工具", "测试"]。只显示作业需要的字段，不保存原响应。
"""
import argparse
import json
from typing import Any, NotRequired, TypedDict, cast

import requests
from lxml import html

API = "https://summer.ospp.ac.cn/api/"


# 接口里的技术标签可能还是 JSON 字符串，也可能已经拆成列表。
RawTags = str | list[str | list[str]] | None


# 列表里的一行。这里只列出作业会用到的字段。
class ProjectRow(TypedDict):
    programCode: str
    programName: str
    difficulty: str
    techTag: RawTags


# 详情里的产出要求可以包含下一层子要求。
class RequirementItem(TypedDict):
    title: str
    children: NotRequired[list["Requirement"] | None]


Requirement = str | RequirementItem | list["Requirement"] | None


# 详情接口返回的内容。离线样本只模拟正文和产出要求。
class ProjectDetail(TypedDict):
    programCode: NotRequired[str]
    programDesc: str | None
    outputRequirement: Requirement


# 清洗后的一条记录。标签是列表，其余四列都是字符串。
class Project(TypedDict):
    项目名: str
    项目难度: str
    技术领域标签: list[str]
    项目简述: str
    项目产出要求: str


# 用途：向指定接口提交 JSON，检查 HTTP 状态并返回解析后的字典。
def post_json(endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
    response = requests.post(API + endpoint, json=payload, timeout=20)
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict):
        raise ValueError("接口返回格式变化，预期为字典")
    return data


# 用途：按官网经典模式的筛选条件读取一页，返回总项目数和当前页列表。
def get_page(page_num: int = 1) -> tuple[int, list[ProjectRow]]:
    payload = {
        "supportLanguage": [], "techTag": [], "programmingLanguageTag": [],
        "programName": "", "difficulty": [], "completionTime": [],
        "pageNum": page_num, "pageSize": 50, "programType": 1,
        "lang": "zh", "orgName": [],
    }
    data = post_json("getProList", payload)
    if data.get("code") != 200 or not isinstance(data.get("rows"), list):
        raise ValueError("列表请求未成功，请检查 code 和 rows")
    return data["total"], data["rows"]


# 用途：用列表里的项目编号请求详情，确认返回的项目与列表行一致。
def get_detail(code: str) -> ProjectDetail:
    payload = {"programId": code, "type": "org"}
    detail: ProjectDetail = cast(ProjectDetail, post_json("getProDetail", payload))
    if detail.get("programCode") != code:
        raise ValueError("详情中的 programCode 与列表不一致")
    return detail


# 用途：将字符串或嵌套列表里的技术标签展开，按首次出现顺序去重。
def read_tags(raw: RawTags) -> list[str]:
    if not raw:
        return []
    groups = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(groups, list):
        raise ValueError("技术标签格式变化")
    tags: list[str] = []
    for group in groups:
        items = group if isinstance(group, list) else [group]
        for item in items:
            if not isinstance(item, str):
                raise ValueError("标签应为字符串")
            tag = item.strip()
            if tag and tag not in tags:
                tags.append(tag)
    return tags


# 用途：保留段落、换行和行内文字，返回清理过的简述或要求标题。
def plain_text(raw: str | None) -> str:
    if not raw or not raw.strip():
        return ""
    root = html.fragment_fromstring(raw, create_parent="div")
    for node in root.xpath(".//script | .//style"):
        node.drop_tree()
    for node in root.xpath(".//br | .//p | .//li | .//div"):
        node.tail = "\n" + (node.tail or "")
    lines = root.text_content().splitlines()
    return "\n".join(line.strip() for line in lines if line.strip())


# 用途：按页面顺序读取产出要求，跳过空项，并递归读取子要求。
def read_requirements(value: Requirement) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return plain_text(value)
    if isinstance(value, dict):
        value = [value["title"], value.get("children")]
    if isinstance(value, list):
        parts = [read_requirements(item) for item in value]
        return "\n".join(part for part in parts if part)
    raise ValueError("产出要求格式变化")


# 用途：从同一个项目的列表行和详情中提取考核要求的五个字段。
def make_project(row: ProjectRow, detail: ProjectDetail) -> Project:
    return {
        "项目名": row["programName"],
        "项目难度": row["difficulty"],
        "技术领域标签": read_tags(row["techTag"]),
        "项目简述": plain_text(detail["programDesc"]),
        "项目产出要求": read_requirements(detail["outputRequirement"]),
    }


# 用途：打印前两段原始输入的关键字段和五项结果预览，长文本只展示开头。
def preview(row: ProjectRow, detail: ProjectDetail) -> None:
    print("列表输入", row["programCode"], "techTag =", repr(row["techTag"]))
    print("详情输入", {"programId": row["programCode"], "type": "org"})
    project = make_project(row, detail)
    for name, value in project.items():
        if isinstance(value, str) and len(value) > 80:
            print(name, f"共 {len(value)} 字符", repr(value[:80]), "…")
        else:
            print(name, repr(value))


# 用途：用虚构项目检查五个字段和标签边界，逐项打印预期、实际及总分。
def check() -> None:
    row: ProjectRow = {"programCode": "26demo01", "programName": "云朵计数器",
           "difficulty": "基础", "techTag": '[["工具","测试"],["测试"]]'}
    detail: ProjectDetail = {"programDesc": "<p>统计<b>云朵</b>数量。</p>",
              "outputRequirement": [None, {"title": "交付代码和测试。", "children": []}]}
    preview(row, detail)
    expected = {"项目名": "云朵计数器", "项目难度": "基础", "技术领域标签": ["工具", "测试"],
                "项目简述": "统计云朵数量。", "项目产出要求": "交付代码和测试。"}
    actual = make_project(row, detail)
    tests: list[tuple[str, object, object]] = [(field, value, actual.get(field)) for field, value in expected.items()]
    tests += [("空标签", [], read_tags(None)), ("单层列表", ["工具"], read_tags(["工具"]))]
    tests += [("段落换行", "甲\n乙\n丙", plain_text("<p>甲<br>乙</p><p>丙</p>")),
              ("嵌套要求", "甲\n乙", read_requirements({"title": "甲", "children": [{"title": "乙"}]})),
              ("空要求", "", read_requirements(None))]
    passed = 0
    for field, want, got in tests:
        print(field, "预期", repr(want), "实际", repr(got))
        passed += want == got
    print(f"测试已通过 {passed}/{len(tests)}")
    if passed != len(tests):
        raise SystemExit(1)


# 用途：默认启动自测，指定 --live 时按页码和页内序号读取一个真实项目。
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--page", type=int, default=1)
    parser.add_argument("--item", type=int, default=1)
    args = parser.parse_args()
    if not args.live:
        check()
        return
    if args.page < 1 or not 1 <= args.item <= 50:
        parser.error("页码从 1 开始，页内序号为 1～50")
    total, rows = get_page(args.page)
    print("总项目数", total, "本页数量", len(rows))
    if args.item > len(rows):
        parser.error("当前页没有该序号的项目")
    row = rows[args.item - 1]
    detail = get_detail(row["programCode"])
    preview(row, detail)


if __name__ == "__main__":
    try:
        main()
    except (requests.RequestException, ValueError, KeyError) as exc:
        raise SystemExit(f"读取停止，未重试。{exc}")
