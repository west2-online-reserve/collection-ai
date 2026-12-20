"""运行 python crawler/check_data.py，离线核对正式数据，不使用浏览器或本地断点。"""
import csv
import json
import re
from datetime import date

from fzu_notice import complete
from local_records import ROOT, TASK_DIR, read_csv
from open_meto import validate_weather
from ospp_projects import valid
from zhihu_topic import validate


def check_notices():
    rows = read_csv(ROOT / "fzu_notice.csv")
    if len(rows) < 500:
        raise ValueError(f"只有 {len(rows)} 条通知，至少需要 500 条")
    links = set()
    for i, row in enumerate(rows, 1):
        link = row["详细链接"]
        if not link or link in links:
            raise ValueError(f"第 {i} 条通知链接为空或重复")
        links.add(link)
        date.fromisoformat(row["发布日期"])
        if not row["标题"].strip() or not row["通知人"].strip() or not complete(row):
            raise ValueError(f"第 {i} 条通知内容缺失或附件字段不对应")
    print(f"{len(rows)} 条通知，{sum(bool(r['附件名称']) for r in rows)} 条含附件")


def check_courses():
    # 用与 Notebook 一致的标题、正文条件复算，避免误用上次生成的 CSV。
    title = re.compile(r"课程调整|课程安排调整|调整课程|调课|停课|补课|教学调整")
    body = re.compile(
        r"(?:期末|考试期间)停课考试(?:周|时间)"
        r"|(?:课程|上课|授课)(?:时间|安排)(?:统一)?调整(?:如下|为)"
        r"|(?:调课|停课|补课)(?:安排如下|时间调整为)"
    )
    source = read_csv(ROOT / "fzu_notice.csv")
    expected = [row for row in source if title.search("".join(row["标题"].split()))
                or body.search("".join(row["正文"].split()))]
    path = TASK_DIR / "data_analysis" / "course_adjust.csv"
    if not path.is_file() or read_csv(path) != expected:
        raise ValueError(f"应有 {len(expected)} 条且内容与原表一致，请重新运行 Notebook")
    print(f"{len(expected)} 条课程调整通知与复算结果一致")


def check_projects():
    rows = json.loads((ROOT / "ospp_projects.json").read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("项目列表为空或格式错误")
    for i, row in enumerate(rows, 1):
        if not valid(row):
            raise ValueError(f"第 {i} 个项目包含空字段或格式错误")
    print(f"{len(rows)} 个项目，{len({r['项目名称'] for r in rows})} 个不同名称")


def check_weather():
    data = {}
    for kind in ("hourly", "daily"):
        rows = read_csv(ROOT / f"{kind}_weather.csv")
        if not rows:
            raise ValueError(f"{kind} 文件为空或不存在")
        data[kind] = {key: [row[key] for row in rows] for key in rows[0]}
    validate_weather(data)
    print("2024 年 8784 个小时、366 天，时间连续，必需字段均为有效数值")


def main():
    checks = {
        "教务通知": check_notices,
        "课程调整": check_courses,
        "知乎": lambda: validate(read_csv(ROOT / "zhihu_topic.csv")),
        "开源之夏": check_projects,
        "天气": check_weather,
    }
    failures = 0
    for name, check in checks.items():
        print(f"【{name}】", end="")
        try:
            check()
        except (OSError, csv.Error, ValueError, TypeError, KeyError, AttributeError) as exc:
            failures += 1
            print(f"未通过，{exc}")
    print(f"离线检查通过 {len(checks) - failures}/{len(checks)} 项")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
