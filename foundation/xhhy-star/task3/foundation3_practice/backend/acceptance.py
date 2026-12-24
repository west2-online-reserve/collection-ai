"""通过临时端口和全新 SQLite 数据库验证 18 项要求。"""
import socket
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import patch

import httpx
import uvicorn
import main


def check(client):
    def call(method, suffix="", body=None, expected=200, **params):
        response = client.request(method, "/api/todos" + suffix, params=params, json=body)
        print(method, response.url.raw_path.decode(), response.status_code, response.text)
        assert response.status_code == expected, response.text
        return response.json()

    def create(title):
        return call("POST", body={"title": title}, expected=201)

    def passed(number, name):
        print(f"PASS {number:02d}  {name}")

    assert client.get("/api/health").json()["status"] == "ok"
    first = create("学习 Vue")
    assert first == {"id": 1, "title": "学习 Vue", "completed": False, "tags": []}
    passed(1, "新建")
    create("学习 SQL")
    create("购物")
    assert call("PATCH", "/1", {"completed": True})["completed"]
    passed(2, "单条完成")
    assert call("PATCH", body={"completed": True})["affected"] == 2
    assert call("GET", completed=True)["total"] == 3
    passed(3, "全部完成")
    assert not call("PATCH", "/1", {"completed": False})["completed"]
    passed(4, "单条恢复")
    assert call("PATCH", body={"completed": False})["affected"] == 2
    assert call("GET", completed=False)["total"] == 3
    passed(5, "全部恢复")
    assert call("PATCH", "/1", {"tags": ["旧"]})["tags"] == ["旧"]
    for path in ["/1", "/2"]:
        assert call("PATCH", path, {"tags": ["课程", "紧急"]})["tags"] == ["课程", "紧急"]
    assert call("GET", tag="旧")["total"] == 0
    passed(6, "添加和替换标签")
    create("散步")
    for path in ["/1", "/3"]:
        call("PATCH", path, {"completed": True})

    def pages(ids, **params):
        for page, item_id in enumerate(ids, 1):
            data = call("GET", page=page, page_size=1, **params)
            assert data["total"] == len(ids)
            assert [row["id"] for row in data["items"]] == [item_id]

    pages([4, 3, 2, 1])
    passed(7, "全部分页")
    pages([3, 1], completed=True)
    passed(8, "已完成分页")
    pages([4, 2], completed=False)
    passed(9, "待办分页")
    pages([2, 1], keyword="学习")
    passed(10, "关键词分页")
    assert call("GET", "/2")["title"] == "学习 SQL"
    passed(11, "按 ID 查询")
    pages([2, 1], tag="课程")
    passed(12, "标签分页")
    assert call("DELETE", "/1")["affected"] == 1
    passed(13, "单条删除")
    assert call("DELETE", scope="completed")["affected"] == 1
    pages([4, 2])
    passed(14, "删除所有已完成")
    call("PATCH", "/2", {"completed": True})
    assert call("DELETE", scope="pending")["affected"] == 1
    pages([2])
    passed(15, "删除所有待办")
    create("待办样本")
    assert call("DELETE", scope="all")["affected"] == 2
    assert call("GET")["all"] == 0
    passed(16, "删除全部")
    with main.database() as db:
        before = db.execute("SELECT * FROM todos ORDER BY id").fetchall()
        assert len(before) == 5 and all(row["deleted_at"] for row in before)
        print("SQLite rows:", len(before), "deleted_at NOT NULL:", len(before))
    passed(17, "物理记录保留且均有删除时间")
    for i in range(1, 6):
        call("GET", f"/{i}", expected=404)
        call("PATCH", f"/{i}", {"completed": False, "tags": ["修改"]}, expected=404)
    for state in [False, True]:
        assert call("PATCH", body={"completed": state})["affected"] == 0
    for params in [{"tag": "课程"}, {"keyword": "学习"}, {"id": 1}]:
        assert call("GET", **params)["total"] == 0
    with main.database() as db:
        assert before == db.execute("SELECT * FROM todos ORDER BY id").fetchall()
    passed(18, "删除后不可见、不可修改")
    call("POST", body={"title": " "}, expected=422)
    call("DELETE", expected=422)
    call("GET", page_size=101, expected=422)
    print("PASS invalid inputs")


def run():
    if not __debug__:
        raise RuntimeError("请关闭 Python 优化模式，确保断言生效")
    with tempfile.TemporaryDirectory() as folder, patch.object(main, "DB", Path(folder) / "test.db"), socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(main.app, log_level="warning"))
        worker = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        worker.start()
        try:
            for _ in range(200):
                if server.started:
                    break
                time.sleep(0.05)
            assert server.started
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False) as client:
                check(client)
        finally:
            server.should_exit = True
            worker.join(timeout=5)


if __name__ == "__main__":
    run()
