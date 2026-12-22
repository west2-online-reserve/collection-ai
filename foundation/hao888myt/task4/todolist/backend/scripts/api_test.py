import argparse
import json
import sys
from datetime import datetime

import requests

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
API_PREFIX = "/api/v1"

pass_count = 0
fail_count = 0
failures: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    # 记录单条断言结果并打印
    global pass_count, fail_count
    if condition:
        pass_count += 1
        print(f"[PASS] {name}")
        return
    fail_count += 1
    failures.append(f"{name} {detail}")
    print(f"[FAIL] {name} {detail}")


def request_json(method: str, url: str, **kwargs) -> tuple[int, dict]:
    # 发送请求并返回状态码与 JSON 体
    response = requests.request(method, url, timeout=10, **kwargs)
    try:
        body = response.json()
    except json.JSONDecodeError:
        body = {}
    return response.status_code, body


def main() -> int:
    # 逐个用例覆盖增删改查与逻辑删除
    parser = argparse.ArgumentParser(description="TodoList API 端到端测试")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    args = parser.parse_args()
    base = args.base_url.rstrip("/") + API_PREFIX
    started = datetime.now()

    status, body = request_json("GET", f"{args.base_url}/health")
    check("健康检查", status == 200 and body.get("code") == 0, str(body))

    status, body = request_json(
        "DELETE",
        f"{base}/tasks",
        params={"status": "all", "confirm": "true"},
    )
    check("清空历史事项", status == 200, str(body))

    status, body = request_json(
        "POST",
        f"{base}/tasks",
        json={"title": "整理接口文档", "description": "覆盖全部端点", "tags": ["学习", "紧急"]},
    )
    first = body.get("data") or {}
    task_id = first.get("id")
    check("新增事项", status == 201 and task_id is not None, str(body))
    check("新增带标签", len(first.get("tags", [])) == 2, str(first.get("tags")))

    status, body = request_json(
        "POST",
        f"{base}/tasks",
        json={"title": "买牛奶", "description": "顺路", "tags": ["生活"]},
    )
    second_id = (body.get("data") or {}).get("id")
    check("新增第二条事项", status == 201 and second_id is not None, str(body))

    status, _ = request_json("POST", f"{base}/tasks", json={"title": ""})
    check("空标题被拒绝", status == 422, f"status={status}")

    status, body = request_json("GET", f"{base}/tasks", params={"page": 1, "page_size": 1})
    page = body.get("data") or {}
    check("分页返回结构", status == 200 and page.get("page_size") == 1, str(page))
    check("分页字段齐全", {"items", "total", "total_pages"} <= set(page.keys()), str(page.keys()))

    status, body = request_json("GET", f"{base}/tasks", params={"status": "pending"})
    check("查询待办事项", status == 200 and body["data"]["total"] >= 2, str(body["data"]))

    status, body = request_json("GET", f"{base}/tasks/{task_id}")
    check("按 id 查询", status == 200 and body["data"]["id"] == task_id, str(body))

    status, body = request_json("GET", f"{base}/tasks/search", params={"keyword": "牛奶"})
    check("关键字检索", status == 200 and body["data"]["total"] == 1, str(body["data"]))

    status, body = request_json("PATCH", f"{base}/tasks/{task_id}", json={"title": "整理接口文档 V2"})
    check("修改标题", status == 200 and body["data"]["title"] == "整理接口文档 V2", str(body))

    status, body = request_json("PATCH", f"{base}/tasks/{task_id}/status", json={"status": "completed"})
    completed = body.get("data") or {}
    check("单条置为已完成", status == 200 and completed.get("status") == "completed", str(body))
    check("完成时间已写入", completed.get("completed_at") is not None, str(completed))

    status, body = request_json("GET", f"{base}/tasks", params={"status": "completed"})
    check("查询已完成事项", status == 200 and body["data"]["total"] == 1, str(body["data"]))

    status, body = request_json("PATCH", f"{base}/tasks/{task_id}/status", json={"status": "pending"})
    check("单条改回待办", status == 200 and body["data"]["completed_at"] is None, str(body))

    status, body = request_json("PATCH", f"{base}/tasks/status", json={"status": "completed"})
    check("全部置为已完成", status == 200 and body["data"]["affected"] >= 2, str(body))

    status, body = request_json("PATCH", f"{base}/tasks/status", json={"status": "pending"})
    check("全部改回待办", status == 200 and body["data"]["affected"] >= 2, str(body))

    status, body = request_json("PUT", f"{base}/tasks/{task_id}/tags", json={"tags": ["学习"]})
    check("替换标签", status == 200 and [t["name"] for t in body["data"]["tags"]] == ["学习"], str(body))

    status, body = request_json("GET", f"{base}/tags")
    tag_map = {item["name"]: item for item in body.get("data", [])}
    check("标签列表", status == 200 and "学习" in tag_map, str(body))

    tag_id = tag_map["学习"]["id"] if "学习" in tag_map else 0
    status, body = request_json("GET", f"{base}/tags/{tag_id}/tasks")
    check("按标签筛选", status == 200 and body["data"]["total"] == 1, str(body["data"]))

    status, body = request_json("GET", f"{base}/tags/999999/tasks")
    check("不存在的标签返回 404", status == 404 and body.get("code") == 404, str(body))

    status, body = request_json("DELETE", f"{base}/tasks/{task_id}")
    check("逻辑删除单条", status == 200 and body["data"]["affected"] == 1, str(body))

    status, body = request_json("GET", f"{base}/tasks/{task_id}")
    check("已删除事项查不到", status == 404, f"status={status}")

    status, body = request_json("GET", f"{base}/tasks", params={"status": "all", "page_size": 100})
    ids = [item["id"] for item in body["data"]["items"]]
    check("已删除事项不出现", task_id not in ids, str(ids))

    status, body = request_json("GET", f"{base}/tasks/search", params={"keyword": "整理接口文档"})
    check("已删除事项不被检索", status == 200 and body["data"]["total"] == 0, str(body["data"]))

    status, body = request_json("GET", f"{base}/tasks/{task_id}")
    check("重复删除返回 404", status == 404, f"status={status}")

    status, body = request_json("DELETE", f"{base}/tasks", params={"status": "all"})
    check("删除全部需确认", status == 400 and body.get("code") == 400, str(body))

    status, body = request_json("PATCH", f"{base}/tasks/status", json={"status": "completed"})
    check("准备已完成数据", status == 200 and body["data"]["affected"] >= 1, str(body))

    status, body = request_json("DELETE", f"{base}/tasks", params={"status": "completed"})
    check("删除全部已完成", status == 200 and body["data"]["affected"] >= 1, str(body))

    status, body = request_json("GET", f"{base}/tasks", params={"status": "completed"})
    check("已完成已清空", status == 200 and body["data"]["total"] == 0, str(body["data"]))

    status, body = request_json("DELETE", f"{base}/tasks", params={"status": "all", "confirm": "true"})
    check("删除全部事项", status == 200, str(body))

    status, body = request_json("GET", f"{base}/tasks", params={"page_size": 100})
    check("全部事项已清空", status == 200 and body["data"]["total"] == 0, str(body["data"]))

    status, body = request_json("DELETE", f"{base}/tasks", params={"status": "pending"})
    check("空库删除不报错", status == 200 and body["data"]["affected"] == 0, str(body))

    elapsed = (datetime.now() - started).total_seconds()
    print(f"\n合计 {pass_count + fail_count} 项，通过 {pass_count} 项，失败 {fail_count} 项，耗时 {elapsed:.1f}s")
    if failures:
        print("失败明细：")
        for item in failures:
            print(f"  - {item}")
        return 1
    print("全部用例通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
