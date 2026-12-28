"""第 24 课三个原函数及进度保存。"""
import csv
import json
from pathlib import Path

from answers import collection_status

QUESTION_LIMIT = 10
FIELDS = ["问题名", "问题具体内容", "回答信息"]


# 用途：把合格问题列表展开为一条回答一行的字典列表。
def make_rows(ready: list[dict]) -> list[dict]:
    rows = []
    for record in ready:
        for answer in record["answers"]:
            row = {
                "问题名": record["title"],
                "问题具体内容": record["description"],
                "回答信息": answer
            }
            rows.append(row)
    return rows


# 用途：将三列字典列表保存为 CSV，保留中文、引号和换行。
def save_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


# 用途：从磁盘读回 CSV，返回与动手 1 格式相同的列表。
def load_csv(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        return list(reader)


# 用途：每完成一题新建一份本地记录，保留编号和原始顺序。
def save_progress(folder, log):
    path = folder / (log["id"] + ".json")
    with path.open("x", encoding="utf-8") as file:
        json.dump(log, file, ensure_ascii=False)


# 用途：只读回编号一致且有十条回答的历史记录。
def load_progress(folder):
    logs = []
    for path in sorted(folder.glob("*.json"), key=lambda p: p.stat().st_mtime_ns):
        log = json.loads(path.read_text(encoding="utf-8"))
        record = log["record"]
        if (log["id"] != path.stem or not path.stem.isdecimal() or log["status"] != "达标"
                or collection_status(record) != "达标" or len(record["answers"]) != 10
                or not all(text.strip() for text in record["answers"])):
            raise ValueError("进度异常 " + path.name)
        logs.append(log)
    return logs


# 用途：用第 24 课的三步导出 100 行，并逐行读回核对。
def export(ready, path):
    if len(ready) != QUESTION_LIMIT or any(len(r["answers"]) != 10 for r in ready):
        raise ValueError("需要 10 题，每题 10 条")
    rows = make_rows(ready)
    save_csv(path, rows)
    result = load_csv(path)
    if result != rows:
        raise ValueError("CSV 读回不一致")
    return len(result)
