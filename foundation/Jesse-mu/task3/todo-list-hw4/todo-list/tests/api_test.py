"""API 黑盒测试脚本：通过真实 HTTP 请求验证全部接口。

用法：
    先启动服务：python -m uvicorn backend.app.main:app
    再运行：    python tests/api_test.py [http://127.0.0.1:8000]

注意：脚本会调用“删除所有事项”，请不要在保存了重要数据的库上运行。
"""
import sys
import time
from typing import Any

import requests

BASE_URL = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")
passed = 0


def check(name: str, cond: bool, detail: Any = "") -> None:
    global passed
    if not cond:
        raise AssertionError(f"[FAIL] {name}: {detail}")
    passed += 1
    print(f"[PASS] {name}")


def call(method: str, path: str, expect_status: int = 200, **kwargs) -> Any:
    r = requests.request(method, BASE_URL + path, timeout=10, **kwargs)
    try:
        body = r.json()
    except Exception as exc:
        raise AssertionError(f"{method} {path} 返回的不是 JSON: {r.text}") from exc
    check(f"{method} {path} 返回统一 JSON 格式", {"code", "message", "data"} <= set(body), body)
    if r.status_code != expect_status:
        raise AssertionError(f"{method} {path} 期望 HTTP {expect_status}，实际 {r.status_code}: {body}")
    return body


def ok(method: str, path: str, expect_status: int = 200, **kwargs) -> Any:
    body = call(method, path, expect_status, **kwargs)
    check(f"{method} {path} code == 0", body["code"] == 0, body)
    return body["data"]


def ids(page: dict) -> set[int]:
    return {i["id"] for i in page["items"]}


def wait_ready() -> None:
    for _ in range(30):
        try:
            requests.get(BASE_URL + "/api/health", timeout=2)
            return
        except requests.RequestException:
            time.sleep(0.5)
    raise SystemExit(f"服务 {BASE_URL} 未启动")


def main() -> None:
    print(f"Testing {BASE_URL}")
    wait_ready()
    ok("GET", "/api/health")

    # 清空，保证可重复运行
    ok("DELETE", "/api/todos")

    # 增
    a = ok("POST", "/api/todos", 201, json={"title": "学习 FastAPI", "description": "完成后端", "tags": ["学习", "紧急"]})
    b = ok("POST", "/api/todos", 201, json={"title": "买牛奶", "description": "晚上回家路上", "tags": ["生活"]})
    c = ok("POST", "/api/todos", 201, json={"title": "跑步 5 公里", "description": "锻炼身体", "tags": ["生活", "运动"]})
    d = ok("POST", "/api/todos", 201, json={"title": "复习 Python", "description": "FastAPI 相关", "tags": []})
    check("新建事项默认为待办", a["state"] == "todo" and a["tags"] == ["学习", "紧急"], a)
    bad = call("POST", "/api/todos", 422, json={"title": "   "})
    check("空标题被拒绝", bad["code"] == 422, bad)

    # 改：单条状态
    done = ok("PATCH", f"/api/todos/{a['id']}/complete")
    check("单条设为已完成", done["state"] == "done", done)
    reopened = ok("PATCH", f"/api/todos/{a['id']}/reopen")
    check("单条设为待办", reopened["state"] == "todo", reopened)

    # 改：标签
    tagged = ok("PUT", f"/api/todos/{b['id']}/tags", json={"tags": ["生活", "采购"]})
    check("修改标签", tagged["tags"] == ["生活", "采购"], tagged)
    edited = ok("PATCH", f"/api/todos/{d['id']}", json={"description": "复习 Python 与 FastAPI"})
    check("修改描述", edited["description"] == "复习 Python 与 FastAPI", edited)

    # 改：全部状态
    ok("PATCH", f"/api/todos/{b['id']}/complete")
    res = ok("PATCH", "/api/todos/complete")
    check("全部待办设为已完成，affected=3", res["affected"] == 3, res)
    page = ok("GET", "/api/todos", params={"state": "done", "page": 1, "page_size": 10})
    check("已完成列表共 4 条", page["total"] == 4, page)
    res = ok("PATCH", "/api/todos/reopen")
    check("全部已完成设为待办，affected=4", res["affected"] == 4, res)

    # 查：分页
    p1 = ok("GET", "/api/todos", params={"page": 1, "page_size": 3})
    p2 = ok("GET", "/api/todos", params={"page": 2, "page_size": 3})
    check("分页：总数 4，第一页 3 条，第二页 1 条，共 2 页",
          p1["total"] == 4 and len(p1["items"]) == 3 and len(p2["items"]) == 1 and p1["total_pages"] == 2, (p1, p2))
    check("分页两页不重复", not (ids(p1) & ids(p2)))

    # 查：关键字
    kw = ok("GET", "/api/todos", params={"keyword": "FastAPI"})
    check("关键字搜索匹配标题和描述", ids(kw) == {a["id"], d["id"]}, kw)

    # 查：标签
    tg = ok("GET", "/api/todos", params={"tag": "生活"})
    check("标签筛选", ids(tg) == {b["id"], c["id"]}, tg)
    tg2 = ok("GET", "/api/todos", params={"tag": "生"})
    check("标签筛选为精确匹配", tg2["total"] == 0, tg2)

    # 查：状态 + 组合
    ok("PATCH", f"/api/todos/{c['id']}/complete")
    combo = ok("GET", "/api/todos", params={"state": "todo", "tag": "生活"})
    check("状态 + 标签组合筛选", ids(combo) == {b["id"]}, combo)
    todo_page = ok("GET", "/api/todos", params={"state": "todo"})
    done_page = ok("GET", "/api/todos", params={"state": "done"})
    check("待办 3 条、已完成 1 条", todo_page["total"] == 3 and done_page["total"] == 1, (todo_page, done_page))

    # 查：id
    one = ok("GET", f"/api/todos/{a['id']}")
    check("按 id 查询", one["id"] == a["id"], one)
    nf = call("GET", "/api/todos/999999", 404)
    check("不存在的 id 返回 404", nf["code"] == 404, nf)

    # 删：单条逻辑删除
    ok("DELETE", f"/api/todos/{a['id']}")
    call("GET", f"/api/todos/{a['id']}", 404)
    check("逻辑删除后按 id 查询返回 404", True)
    call("PATCH", f"/api/todos/{a['id']}/complete", 404)
    check("逻辑删除后不能再修改", True)
    call("PUT", f"/api/todos/{a['id']}/tags", 404, json={"tags": ["x"]})
    check("逻辑删除后不能再改标签", True)
    call("DELETE", f"/api/todos/{a['id']}", 404)
    check("重复删除已删除事项返回 404", True)
    kw = ok("GET", "/api/todos", params={"keyword": "FastAPI"})
    check("逻辑删除后不出现在关键字搜索中", a["id"] not in ids(kw), kw)
    tg = ok("GET", "/api/todos", params={"tag": "紧急"})
    check("逻辑删除后不出现在标签筛选中", a["id"] not in ids(tg), tg)

    # 删：按范围
    res = ok("DELETE", "/api/todos", params={"state": "done"})
    check("删除所有已完成 affected=1", res["affected"] == 1, res)
    check("已完成被删除后列表为空", ok("GET", "/api/todos", params={"state": "done"})["total"] == 0)
    ok("PATCH", f"/api/todos/{b['id']}/complete")
    res = ok("DELETE", "/api/todos", params={"state": "todo"})
    check("删除所有待办 affected=1", res["affected"] == 1, res)
    left = ok("GET", "/api/todos")
    check("删除待办后只剩已完成的 b", ids(left) == {b["id"]}, left)
    res = ok("DELETE", "/api/todos")
    check("删除所有事项 affected=1", res["affected"] == 1, res)
    check("全部删除后列表为空", ok("GET", "/api/todos")["total"] == 0)
    res = ok("PATCH", "/api/todos/reopen")
    check("批量操作不影响已删除数据", res["affected"] == 0, res)

    # 前端
    r = requests.get(BASE_URL + "/", timeout=10)
    check("前端首页可访问且为 Vue 3 页面", r.status_code == 200 and "vue" in r.text.lower(), r.status_code)

    print(f"\nAll API tests passed. ({passed} checks)")


if __name__ == "__main__":
    main()
