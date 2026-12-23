"""Run with python -m tests.api_smoke from the project root."""
import json
import os
import socket
import sqlite3
import tempfile
import threading
import time
from contextlib import closing
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import uvicorn

ROOT = Path(__file__).resolve().parents[1]


def request(base, method="GET", path="", data=None, expected=200, **query):
    url = base + path
    if query:
        url += "?" + urlencode(query)
    body = json.dumps(data).encode() if data is not None else None
    req = Request(url, data=body, method=method, headers={"Content-Type": "application/json"})
    try:
        response = urlopen(req, timeout=5)
    except HTTPError as error:
        response = error
    with response:
        result = json.load(response)
        assert response.headers.get_content_type() == "application/json", (method, url)
        assert response.code == expected, (method, url, expected, response.code, result)
    return result


def check_api(base, db_path):
    def api(*args, **kwargs):
        return request(base, *args, **kwargs)

    def create(title, tags=()):
        return api("POST", data={"title": title, "tags": tags}, expected=201)

    def status(status_value, item_id=None):
        path = f"/{item_id}" if item_id is not None else ""
        return api("PATCH", path, {"status": status_value})

    def ids(**query):
        return [item["id"] for item in api(**query)["items"]]

    def assert_deleted(item_id):
        path = f"/{item_id}"
        api("GET", path, expected=404)
        api("PATCH", path, {"status": "completed"}, expected=404)
        api("PUT", f"{path}/tags", {"tags": ["无效"]}, expected=404)
        api("DELETE", path, expected=404)

    assert api() == {"items": [], "total": 0, "page": 1, "page_size": 10, "total_pages": 0}
    first = create(" 整理学习资料 100% ", [" 学习 ", "学习", "紧急"])
    second = create("学习 Vue", ["学习"])
    third = create("采购食材", ["生活"])
    assert first == {
        "id": first["id"], "title": "整理学习资料 100%", "status": "pending", "tags": ["学习", "紧急"],
    }
    a, b, c = first["id"], second["id"], third["id"]
    assert api(path=f"/{a}") == first
    assert api(page_size=2)["total_pages"] == 2
    assert api(page_size=2)["total"] == 3
    assert ids(page_size=2) == [c, b]
    assert ids(page_size=2, page=2) == [a]
    assert ids(page_size=2, page=3) == []
    assert ids(keyword="学习", page_size=1, page=1) == [b]
    assert ids(keyword="学习", page_size=1, page=2) == [a]
    assert ids(keyword="vue") == [b]
    assert ids(keyword="%") == [a]
    assert ids(tag="学习", page_size=1, page=2) == [a]
    assert ids(tag="学") == []

    assert status("completed", a)["status"] == "completed"
    assert ids(status="completed", keyword="学习", tag="紧急") == [a]
    assert ids(status="pending") == [c, b]
    assert status("pending", a)["status"] == "pending"
    assert api("PUT", f"/{b}/tags", {"tags": ["项目", "紧急", "紧急"]})["tags"] == ["项目", "紧急"]
    assert ids(tag="学习") == [a]
    assert api("PUT", f"/{b}/tags", {"tags": []})["tags"] == []

    assert api("DELETE", f"/{a}") == {"affected": 1}
    assert_deleted(a)
    assert ids(keyword="100%") == []
    assert ids(tag="学习") == []
    assert api()["total"] == 2
    assert status("completed") == {"affected": 2}
    assert status("completed") == {"affected": 0}
    assert ids(status="completed") == [c, b]
    assert status("pending") == {"affected": 2}
    assert status("pending") == {"affected": 0}
    assert ids(status="pending") == [c, b]

    status("completed", b)
    assert api("DELETE", status="completed") == {"affected": 1}
    assert ids() == [c]
    assert_deleted(b)
    assert api("DELETE", status="pending") == {"affected": 1}
    assert_deleted(c)
    fourth = create("最后一项", ["稍后"])
    fifth = create("另一项")
    status("completed", fifth["id"])
    assert api("DELETE") == {"affected": 2}
    assert api("DELETE") == {"affected": 0}
    assert status("completed") == {"affected": 0}
    assert api()["total"] == 0

    api("POST", data={"title": " "}, expected=422)
    api("POST", data={"title": "事项", "tags": [""]}, expected=422)
    api(page=0, expected=422)
    api(page_size=101, expected=422)
    api(status="deleted", expected=422)
    api(path="/99999", expected=404)
    api(path="/0", expected=422)
    api("PATCH", data={"status": "deleted"}, expected=422)

    with closing(sqlite3.connect(db_path)) as db:
        records = db.execute("SELECT id, status, is_deleted FROM todos ORDER BY id").fetchall()
    assert records == [
        (a, "pending", 1), (b, "completed", 1), (c, "pending", 1),
        (fourth["id"], "pending", 1), (fifth["id"], "completed", 1),
    ], records


def main():
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".test-data-") as directory:
        db_path = Path(directory) / "smoke.sqlite3"
        os.environ["TODO_DB_PATH"] = str(db_path)
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            origin = f"http://127.0.0.1:{listener.getsockname()[1]}"
            server = uvicorn.Server(uvicorn.Config("backend.main:app", log_level="warning"))
            worker = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
            worker.start()
            try:
                deadline = time.monotonic() + 10
                while not server.started and worker.is_alive() and time.monotonic() < deadline:
                    time.sleep(0.05)
                if not server.started:
                    raise RuntimeError("测试服务器启动失败")
                spec = request(origin, path="/openapi.json")
                assert "/api/todos" in spec["paths"]
                check_api(origin + "/api/todos", db_path)
            except URLError as error:
                raise RuntimeError("无法连接本地测试服务器") from error
            finally:
                server.should_exit = True
                worker.join(timeout=10)
    print("API 测试通过：分页、查询、标签、状态更新、逻辑删除及输入校验。")


if __name__ == "__main__":
    main()
