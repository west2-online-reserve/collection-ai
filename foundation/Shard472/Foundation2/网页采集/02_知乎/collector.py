"""第 23 课。用实际问题页或本地文件替换模拟网页生成器。"""
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from answers import CARDS, collect_question, collection_status
from browser import check_access, load_sample, visit
from questions import topic_questions
from storage import QUESTION_LIMIT, export, load_progress, save_progress


# 用途：打开指定编号的本地样本或线上问题，受限时停止整批任务。
def open_question(page, qid, samples):
    if samples is None:
        visit(page, f"https://www.zhihu.com/question/{qid}", CARDS)
    else:
        load_sample(page, samples[qid])
        check_access(page)


# 用途：尝试采集一个问题，返回含问题 ID、状态、原始记录的字典。
def try_question(page, qid: str, target: int = 10, samples=None) -> dict:
    try:
        open_question(page, qid, samples)
        record = collect_question(page, qid, target, live=samples is None)

    except ValueError as exc:
        return {"id": qid, "status": str(exc), "record": None}
    except PlaywrightTimeoutError:
        check_access(page)
        return {
            "id": qid,
            "status": "超时",
            "record": None
        }
    status = collection_status(record,target)
    return {
        "id": qid,
        "status": status,
        "record": record
    }


# 用途：按顺序尝试不同问题，达到合格题数上限或候选用尽后返回全部尝试日志。
def collect_batch(page, ids: list[str], folder, samples=None, limit=QUESTION_LIMIT) -> list[dict]:
    logs = load_progress(folder)
    seen = {log["id"] for log in logs}
    success_count = len(logs)
    for qid in ids:

        if success_count >= limit:
            break

        if qid in seen:
            continue

        seen.add(qid)
        if samples is None:
            page.wait_for_timeout(2500)
        log = try_question(page, qid, samples=samples)
        print(qid, log["status"])
        logs.append(log)

        if log["status"] == "达标":
            save_progress(folder, log)
            success_count += 1

    return logs


# 用途：分出可供下一课导出的记录和需要检查的问题，返回含 ready 和 issues 的字典。
def split_results(logs: list[dict]) -> dict:
    ready = []
    issues = {}
    for log in logs:
        if log["status"] == "达标":
            ready.append(log["record"])
        else:
            issues[log["id"]] = log["status"]
    return {
        "ready": ready,
        "issues": issues
    }


# 用途：串联候选编号、断点续采、状态分类和 CSV 读回，返回达标数。
def run_batch(page, folder, samples=None):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "answers.csv"
    if path.exists():
        print("已有 answers.csv，未覆盖")
        return len(load_progress(folder))
    ids = []
    if len(load_progress(folder)) < QUESTION_LIMIT:
        ids = topic_questions(page) if samples is None else list(samples)
    logs = collect_batch(page, ids, folder, samples)
    results = split_results(logs)
    ready = results["ready"]
    print(f"达标 {len(ready)}/{QUESTION_LIMIT}，待检查", results["issues"])
    if len(ready) == QUESTION_LIMIT:
        print("读回一致，数据行数", export(ready, path))
    return len(ready)
