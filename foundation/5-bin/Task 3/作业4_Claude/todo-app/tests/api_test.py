"""TODO List API 自动化测试脚本（基于 requests）。

用法（在 todo-app/ 目录下）：
    .venv/bin/python tests/api_test.py
        默认模式：用临时 SQLite 库自动启动一个后端进程，测完自动关闭并删除临时库，不影响开发数据。

    .venv/bin/python tests/api_test.py --base-url http://127.0.0.1:8000 --yes
        对已运行的服务测试。注意：测试会调用“删除所有事项”，会逻辑删除该服务里的全部数据，
        因此必须显式加 --yes 确认。

全部通过时退出码为 0，否则为 1。
"""

from __future__ import annotations

import argparse
import os
import socket
import sqlite3
import subprocess
import sys
import time
import traceback
from pathlib import Path
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT / "backend"
TEST_DB = Path(__file__).resolve().parent / ".api_test.db"

BASE = ""  # 形如 http://127.0.0.1:8000/api/v1，在 main() 中设置
TESTS = []


# ---------------- 小型测试框架 ----------------


def case(func):
    TESTS.append(func)
    return func


def expect(cond: bool, message: str) -> None:
    if not cond:
        raise AssertionError(message)


def api(method: str, path: str, expected_status: int = 200, **kwargs) -> dict:
    """发请求并检查 HTTP 状态码与统一响应格式，返回响应 JSON。"""
    resp = requests.request(method, BASE + path, timeout=10, **kwargs)
    expect(
        resp.status_code == expected_status,
        f"{method} {path} 期望 HTTP {expected_status}，实际 {resp.status_code}：{resp.text[:300]}",
    )
    expect(resp.headers.get("content-type", "").startswith("application/json"), f"{method} {path} 未返回 JSON")
    body = resp.json()
    expect({"code", "message", "data"} <= body.keys(), f"{method} {path} 响应缺少 code/message/data：{body}")
    expected_code = 0 if expected_status < 400 else expected_status
    expect(body["code"] == expected_code, f"{method} {path} 期望 code={expected_code}，实际 {body['code']}")
    return body


def create(title: str, description: str = "", tags: list[str] | None = None) -> dict:
    return api("POST", "/todos", 201, json={"title": title, "description": description, "tags": tags or []})["data"]


def reset() -> None:
    api("DELETE", "/todos")


def ids(page_data: dict) -> set[int]:
    return {item["id"] for item in page_data["items"]}


# ---------------- 测试用例 ----------------


@case
def test_health():
    resp = requests.get(BASE.removesuffix("/api/v1") + "/api/health", timeout=10)
    expect(resp.status_code == 200 and resp.json()["data"]["status"] == "ok", f"健康检查失败：{resp.text}")


@case
def test_create_todo():
    reset()
    todo = create("  学习 FastAPI  ", "看官方文档", ["学习", "紧急", "学习", " 学习 "])
    expect(todo["id"] > 0, "id 应为正整数")
    expect(todo["title"] == "学习 FastAPI", "标题应去除首尾空格")
    expect(todo["description"] == "看官方文档", "描述不正确")
    expect(todo["is_completed"] is False, "新建事项应为待办状态")
    expect(sorted(todo["tags"]) == sorted(["学习", "紧急"]), f"标签应去重，实际 {todo['tags']}")
    expect(todo["completed_at"] is None, "新建事项 completed_at 应为空")


@case
def test_create_validation():
    api("POST", "/todos", 422, json={"title": ""})
    api("POST", "/todos", 422, json={"title": "   "})
    api("POST", "/todos", 422, json={})
    api("POST", "/todos", 422, json={"title": "x" * 201})
    api("POST", "/todos", 422, json={"title": "ok", "tags": [str(i) for i in range(11)]})
    api("POST", "/todos", 422, json={"title": "ok", "tags": [""]})


@case
def test_get_by_id():
    todo = create("按 id 查询")
    got = api("GET", f"/todos/{todo['id']}")["data"]
    expect(got == todo, "按 id 查询结果与创建结果不一致")
    api("GET", "/todos/999999", 404)
    api("GET", "/todos/abc", 422)
    api("GET", "/todos/0", 422)


@case
def test_list_pagination():
    reset()
    created = [create(f"分页事项 {i}") for i in range(12)]
    for todo in created[:4]:
        api("PATCH", f"/todos/{todo['id']}/mark-completed")

    page1 = api("GET", "/todos", params={"page": 1, "size": 5})["data"]
    expect(page1["total"] == 12 and page1["pages"] == 3 and len(page1["items"]) == 5, f"分页信息错误：{page1}")
    page3 = api("GET", "/todos", params={"page": 3, "size": 5})["data"]
    expect(len(page3["items"]) == 2, "第 3 页应有 2 条")
    all_ids = set()
    for p in (1, 2, 3):
        all_ids |= ids(api("GET", "/todos", params={"page": p, "size": 5})["data"])
    expect(all_ids == {t["id"] for t in created}, "翻页结果应不重不漏")
    expect(api("GET", "/todos", params={"page": 9, "size": 5})["data"]["items"] == [], "超出页码应返回空列表")

    completed = api("GET", "/todos/completed", params={"size": 100})["data"]
    pending = api("GET", "/todos/pending", params={"size": 100})["data"]
    expect(completed["total"] == 4 and all(t["is_completed"] for t in completed["items"]), "已完成列表错误")
    expect(pending["total"] == 8 and not any(t["is_completed"] for t in pending["items"]), "待办列表错误")

    default_page = api("GET", "/todos")["data"]
    expect(default_page["page"] == 1 and default_page["size"] == 10, "默认分页参数应为 page=1,size=10")

    api("GET", "/todos", 422, params={"page": 0})
    api("GET", "/todos", 422, params={"size": 0})
    api("GET", "/todos", 422, params={"size": 101})


@case
def test_mark_one():
    todo = create("单条状态切换")
    done = api("PATCH", f"/todos/{todo['id']}/mark-completed")["data"]
    expect(done["is_completed"] is True and done["completed_at"], "设置已完成失败")
    again = api("PATCH", f"/todos/{todo['id']}/mark-completed")["data"]
    expect(again["completed_at"] == done["completed_at"], "重复设置已完成应幂等")
    undone = api("PATCH", f"/todos/{todo['id']}/mark-pending")["data"]
    expect(undone["is_completed"] is False and undone["completed_at"] is None, "设置为待办失败")
    api("PATCH", "/todos/999999/mark-completed", 404)
    api("PATCH", "/todos/999999/mark-pending", 404)


@case
def test_mark_all():
    reset()
    a, b, c = create("A"), create("B"), create("C")
    api("PATCH", f"/todos/{a['id']}/mark-completed")

    result = api("PATCH", "/todos/mark-all-completed")["data"]
    expect(result["affected"] == 2, f"应有 2 条待办被设为已完成，实际 {result}")
    expect(api("GET", "/todos/pending")["data"]["total"] == 0, "全部完成后待办应为 0")

    result = api("PATCH", "/todos/mark-all-pending")["data"]
    expect(result["affected"] == 3, f"应有 3 条已完成被设为待办，实际 {result}")
    expect(api("GET", "/todos/completed")["data"]["total"] == 0, "全部设为待办后已完成应为 0")
    expect(api("PATCH", "/todos/mark-all-pending")["data"]["affected"] == 0, "无已完成事项时影响条数应为 0")
    _ = b, c


@case
def test_tags():
    reset()
    t1 = create("背单词", tags=["学习"])
    t2 = create("交水电费", tags=["生活", "紧急"])
    t3 = create("没有标签")

    updated = api("PUT", f"/todos/{t3['id']}/tags", json={"tags": ["学习", "紧急"]})["data"]
    expect(sorted(updated["tags"]) == ["学习", "紧急"], f"打标签失败：{updated['tags']}")
    updated = api("PUT", f"/todos/{t1['id']}/tags", json={"tags": ["生活"]})["data"]
    expect(updated["tags"] == ["生活"], "修改标签应整体替换")

    tags = {t["name"]: t["count"] for t in api("GET", "/tags")["data"]}
    expect(tags == {"学习": 1, "生活": 2, "紧急": 2}, f"标签统计错误：{tags}")

    urgent = api("GET", f"/tags/{quote('紧急')}/todos")["data"]
    expect(ids(urgent) == {t2["id"], t3["id"]}, "按标签筛选结果错误")
    api("PATCH", f"/todos/{t2['id']}/mark-completed")
    urgent_pending = api("GET", f"/tags/{quote('紧急')}/todos", params={"status": "pending"})["data"]
    expect(ids(urgent_pending) == {t3["id"]}, "按标签 + 状态筛选结果错误")
    paged = api("GET", f"/tags/{quote('紧急')}/todos", params={"page": 1, "size": 1})["data"]
    expect(paged["total"] == 2 and paged["pages"] == 2 and len(paged["items"]) == 1, "按标签筛选分页错误")
    expect(api("GET", f"/tags/{quote('不存在')}/todos")["data"]["total"] == 0, "不存在的标签应返回空列表")

    cleared = api("PUT", f"/todos/{t3['id']}/tags", json={"tags": []})["data"]
    expect(cleared["tags"] == [], "传空列表应清空标签")
    api("PUT", f"/todos/{t3['id']}/tags", 422, json={})
    api("PUT", "/todos/999999/tags", 404, json={"tags": ["学习"]})
    api("GET", "/tags/x/todos", 422, params={"status": "unknown"})


@case
def test_search():
    reset()
    a = create("复习 Python 装饰器", "第 3 章")
    b = create("写周报", "总结 python 学习进度")
    c = create("折扣 100%_off", "")
    create("去超市")
    api("PATCH", f"/todos/{b['id']}/mark-completed")

    found = api("GET", "/todos/search", params={"keyword": "Python"})["data"]
    expect(ids(found) == {a["id"], b["id"]}, "关键字应同时匹配标题和描述，且忽略大小写")
    found = api("GET", "/todos/search", params={"keyword": "python", "status": "completed"})["data"]
    expect(ids(found) == {b["id"]}, "关键字 + 状态过滤错误")
    found = api("GET", "/todos/search", params={"keyword": "%_"})["data"]
    expect(ids(found) == {c["id"]}, "关键字中的 % 和 _ 应按普通字符匹配")
    found = api("GET", "/todos/search", params={"keyword": "python", "page": 2, "size": 1})["data"]
    expect(found["total"] == 2 and found["page"] == 2 and len(found["items"]) == 1, "搜索分页错误")
    expect(api("GET", "/todos/search", params={"keyword": "不存在的词"})["data"]["total"] == 0, "无匹配应为空")
    api("GET", "/todos/search", 422)
    api("GET", "/todos/search", 422, params={"keyword": "   "})


@case
def test_update_title_description():
    todo = create("旧标题", "旧描述")
    updated = api("PATCH", f"/todos/{todo['id']}", json={"title": "新标题"})["data"]
    expect(updated["title"] == "新标题" and updated["description"] == "旧描述", "只应修改传入的字段")
    api("PATCH", f"/todos/{todo['id']}", 422, json={})
    api("PATCH", "/todos/999999", 404, json={"title": "x"})


@case
def test_delete_one_is_logical_and_hidden():
    reset()
    keep = create("保留", tags=["学习"])
    gone = create("将被删除 关键字", tags=["学习"])

    expect(api("DELETE", f"/todos/{gone['id']}")["data"] is None, "删除成功 data 应为 null")

    # 已删除的数据：查不到
    api("GET", f"/todos/{gone['id']}", 404)
    expect(ids(api("GET", "/todos")["data"]) == {keep["id"]}, "列表不应返回已删除数据")
    expect(api("GET", "/todos/search", params={"keyword": "关键字"})["data"]["total"] == 0, "搜索不应返回已删除数据")
    expect(ids(api("GET", f"/tags/{quote('学习')}/todos")["data"]) == {keep["id"]}, "标签筛选不应返回已删除数据")
    expect({t["name"]: t["count"] for t in api("GET", "/tags")["data"]} == {"学习": 1}, "标签统计不应计入已删除数据")

    # 已删除的数据：改不到、删不到
    api("PATCH", f"/todos/{gone['id']}/mark-completed", 404)
    api("PATCH", f"/todos/{gone['id']}/mark-pending", 404)
    api("PATCH", f"/todos/{gone['id']}", 404, json={"title": "x"})
    api("PUT", f"/todos/{gone['id']}/tags", 404, json={"tags": []})
    api("DELETE", f"/todos/{gone['id']}", 404)
    expect(api("PATCH", "/todos/mark-all-completed")["data"]["affected"] == 1, "批量完成不应影响已删除数据")

    assert_row_soft_deleted(gone["id"])


@case
def test_delete_batches():
    reset()
    done1, done2 = create("完成1"), create("完成2")
    p1, p2, p3 = create("待办1"), create("待办2"), create("待办3")
    for t in (done1, done2):
        api("PATCH", f"/todos/{t['id']}/mark-completed")

    expect(api("DELETE", "/todos/completed")["data"]["affected"] == 2, "应删除 2 条已完成")
    expect(api("GET", "/todos/completed")["data"]["total"] == 0, "已完成列表应为空")
    expect(api("GET", "/todos/pending")["data"]["total"] == 3, "待办不应受影响")
    expect(api("PATCH", "/todos/mark-all-pending")["data"]["affected"] == 0, "已删除的已完成事项不应被恢复为待办")

    expect(api("DELETE", "/todos/pending")["data"]["affected"] == 3, "应删除 3 条待办")
    expect(api("GET", "/todos")["data"]["total"] == 0, "全部列表应为空")

    create("新事项1")
    create("新事项2")
    expect(api("DELETE", "/todos")["data"]["affected"] == 2, "删除所有应只影响 2 条未删除事项")
    expect(api("DELETE", "/todos")["data"]["affected"] == 0, "重复删除所有应影响 0 条")

    for t in (done1, p1, p2, p3):
        assert_row_soft_deleted(t["id"])


@case
def test_unknown_api_returns_json_404():
    api("GET", "/not-exist", 404)


# ---------------- 数据库直查：验证是逻辑删除而非物理删除 ----------------

DB_CHECK_ENABLED = False


def assert_row_soft_deleted(todo_id: int) -> None:
    if not DB_CHECK_ENABLED:
        return
    with sqlite3.connect(TEST_DB) as conn:
        row = conn.execute("SELECT is_deleted, deleted_at FROM todos WHERE id = ?", (todo_id,)).fetchone()
    expect(row is not None, f"id={todo_id} 的记录被物理删除了，应只做逻辑删除")
    expect(row[0] == 1 and row[1] is not None, f"id={todo_id} 未正确打上删除标记：{row}")


# ---------------- 启动与运行 ----------------


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server() -> tuple[subprocess.Popen, str]:
    TEST_DB.unlink(missing_ok=True)
    port = free_port()
    env = {
        **os.environ,
        "TODO_DATABASE_URL": f"sqlite:///{TEST_DB}",
        "TODO_FRONTEND_DIST": str(TEST_DB.parent / "__no_frontend__"),
    }
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=BACKEND_DIR,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + 20
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"后端进程启动失败：\n{proc.stderr.read()}")
        try:
            if requests.get(base + "/api/health", timeout=1).ok:
                return proc, base
        except requests.ConnectionError:
            time.sleep(0.2)
    proc.terminate()
    raise RuntimeError("等待后端启动超时")


def run_all() -> bool:
    passed = 0
    for test in TESTS:
        try:
            test()
            passed += 1
            print(f"  PASS  {test.__name__}")
        except Exception as exc:  # noqa: BLE001  测试框架需要捕获所有异常并汇报
            print(f"  FAIL  {test.__name__}: {exc}")
            if not isinstance(exc, AssertionError):
                traceback.print_exc()
    print(f"\n共 {len(TESTS)} 组用例，通过 {passed}，失败 {len(TESTS) - passed}")
    return passed == len(TESTS)


def main() -> int:
    global BASE, DB_CHECK_ENABLED
    parser = argparse.ArgumentParser(description="TODO List API 测试")
    parser.add_argument("--base-url", help="测试已运行的服务，例如 http://127.0.0.1:8000")
    parser.add_argument("--yes", action="store_true", help="确认允许测试逻辑删除目标服务中的全部数据")
    args = parser.parse_args()

    proc = None
    if args.base_url:
        if not args.yes:
            print("对已运行服务测试会删除其中所有事项（逻辑删除），请加 --yes 确认。")
            return 2
        base = args.base_url.rstrip("/")
    else:
        proc, base = start_server()
        DB_CHECK_ENABLED = True
        print(f"已用临时数据库启动后端：{base}")

    BASE = base + "/api/v1"
    try:
        return 0 if run_all() else 1
    finally:
        if proc:
            proc.terminate()
            proc.wait(timeout=10)
            TEST_DB.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
