"""End-to-end API test script for Vibe Todo 2.0.

Run from the backend directory:

    python tests/test_api.py

The script starts its OWN uvicorn process on a free local port using a
throwaway SQLite database under ``tests/.runtime/``. It never touches the
development database, and it shuts the server down when finished.

Exit code 0 means every assertion passed.
"""

from __future__ import annotations

import argparse
import os
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import requests

BACKEND_DIR = Path(__file__).resolve().parent.parent
RUNTIME_DIR = Path(__file__).resolve().parent / ".runtime"
TEST_DB = RUNTIME_DIR / "api-test.db"
LOG_FILE = RUNTIME_DIR / "server.log"

GREEN = "\033[92m"
RED = "\033[91m"
DIM = "\033[2m"
RESET = "\033[0m"

passed = 0
failed = 0
case_no = 0


def section(title: str) -> None:
    print(f"\n{DIM}── {title} ────────────────────────────────────────{RESET}")


def check(condition: bool, description: str, detail: Any = None) -> None:
    global passed, failed, case_no
    case_no += 1
    if condition:
        passed += 1
        print(f"  {GREEN}✓{RESET} [{case_no:02d}] {description}")
    else:
        failed += 1
        print(f"  {RED}✗{RESET} [{case_no:02d}] {description}")
        if detail is not None:
            print(f"      {DIM}{detail}{RESET}")


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def cleanup_runtime() -> None:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("", "-wal", "-shm"):
        path = Path(str(TEST_DB) + suffix)
        if path.exists():
            path.unlink()
    if LOG_FILE.exists():
        LOG_FILE.unlink()


def wait_for_server(base_url: str, process: subprocess.Popen, timeout: float = 40.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"Server exited early with code {process.returncode}.\n"
                f"{LOG_FILE.read_text(encoding='utf-8', errors='replace')[-4000:]}"
            )
        try:
            response = requests.get(f"{base_url}/health", timeout=1.0)
            if response.status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(0.25)
    raise TimeoutError(f"Server did not become ready within {timeout}s")


class Api:
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()

    def request(self, method: str, path: str, *, expected: int = 200, **kwargs) -> dict:
        response = self.session.request(
            method, f"{self.base_url}{path}", timeout=10, **kwargs
        )
        try:
            body = response.json()
        except ValueError:
            raise AssertionError(
                f"{method} {path} returned non-JSON ({response.status_code}): {response.text[:500]}"
            ) from None
        if response.status_code != expected:
            raise AssertionError(
                f"{method} {path}: expected HTTP {expected}, got {response.status_code}\n{body}"
            )
        expected_code = 0 if expected < 400 else expected
        if body.get("code") != expected_code:
            raise AssertionError(
                f"{method} {path}: expected body.code={expected_code}, got {body.get('code')}\n{body}"
            )
        if not isinstance(body.get("msg"), str) or "data" not in body:
            raise AssertionError(
                f"{method} {path}: response must contain string 'msg' and 'data'\n{body}"
            )
        return body

    def data(self, method: str, path: str, *, expected: int = 200, **kwargs) -> Any:
        return self.request(method, path, expected=expected, **kwargs)["data"]


def make_todo(
    api: Api,
    title: str,
    description: str | None = None,
    tags: list[str] | None = None,
) -> dict:
    return api.data(
        "POST",
        "/todos",
        expected=201,
        json={"title": title, "description": description, "tags": tags or []},
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Vibe Todo 2.0 API end-to-end tests")
    parser.add_argument(
        "--external",
        action="store_true",
        help="Test an already-running server selected by TODO_API_URL instead of spawning one.",
    )
    args = parser.parse_args()

    cleanup_runtime()
    process: subprocess.Popen | None = None
    base_url = os.getenv("TODO_API_URL", "http://127.0.0.1:8765/api/v1")

    if args.external:
        print(f"Testing external server: {base_url}")
    else:
        port = free_port()
        base_url = f"http://127.0.0.1:{port}/api/v1"
        env = os.environ.copy()
        env["TODO_DATABASE_URL"] = f"sqlite:///{TEST_DB.as_posix()}"
        env.setdefault("PYTHONUTF8", "1")
        log = LOG_FILE.open("w", encoding="utf-8")
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--log-level",
                "warning",
            ],
            cwd=BACKEND_DIR,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        try:
            wait_for_server(base_url, process)
        except Exception as exc:
            print(f"{RED}Could not start test server: {exc}{RESET}")
            if process and process.poll() is None:
                process.terminate()
            log.close()
            return 1
        print(f"Test server: {base_url}  (database: {TEST_DB})")

    api = Api(base_url)
    try:
        section("系统")
        health = api.data("GET", "/health")
        check(health["status"] == "healthy", "健康检查返回 healthy", health)
        check("version" in health, "健康检查包含版本号", health)

        root_url = base_url.removesuffix("/api/v1")
        frontend = requests.get(root_url + "/", timeout=10)
        check(
            frontend.status_code == 200
            and "Vibe Todo 2.0" in frontend.text
            and "vue.global.prod.js" in frontend.text,
            "根路径返回 Vue 3 前端页面",
            frontend.status_code,
        )
        openapi = requests.get(root_url + "/openapi.json", timeout=10)
        paths = openapi.json().get("paths", {}) if openapi.status_code == 200 else {}
        check(
            openapi.status_code == 200
            and "/api/v1/todos" in paths
            and "/api/v1/todos/{todo_id}/completion" in paths,
            "OpenAPI 文档包含核心接口",
            openapi.status_code,
        )

        api.request("DELETE", "/todos", params={"scope": "all"})
        section("新增：POST /todos")
        alpha = make_todo(
            api,
            "读完《人类简史》第三章",
            "重点看认知革命，做三页笔记。",
            ["学习", " 阅读 ", "#学习"],
        )
        check(alpha["id"] > 0, "创建事项 alpha 并获得 id", alpha)
        check(alpha["completed"] is False, "新事项默认为待办")
        check(sorted(alpha["tags"]) == ["学习", "阅读"], "创建时规范化并去重标签", alpha["tags"])
        check(alpha["completed_at"] is None, "新事项 completed_at 为空")

        beta = make_todo(api, "买牛奶和咖啡豆", "下班路过超市", ["生活"])
        gamma = make_todo(api, "整理房间", None, ["生活", "紧急"])
        check(len({alpha["id"], beta["id"], gamma["id"]}) == 3, "三条事项 id 唯一")

        stats = api.data("GET", "/todos/stats")
        check(
            stats == {"total": 3, "active": 3, "completed": 0, "completion_rate": 0.0},
            "统计接口：3 条待办、完成率 0",
            stats,
        )

        bad = api.request(
            "POST", "/todos", expected=422, json={"title": "   ", "tags": []}
        )
        check(
            bad["msg"] == "请求参数校验失败" and bool(bad.get("errors")),
            "空标题返回 422 与字段错误",
            bad,
        )

        section("查询：分页 / 状态 / 关键字 / 标签 / ID")
        by_id = api.data("GET", f"/todos/{alpha['id']}")
        check(by_id["title"].startswith("读完"), "按 ID 查询单条事项", by_id)

        page_one = api.data("GET", "/todos", params={"page": 1, "page_size": 2})
        check(page_one["pagination"]["total"] == 3, "全部事项 total=3", page_one["pagination"])
        check(page_one["pagination"]["total_pages"] == 2, "每页 2 条时共 2 页")
        check(len(page_one["items"]) == 2, "第 1 页返回 2 条")
        check(page_one["pagination"]["has_next"] is True, "第 1 页 has_next=true")
        page_two = api.data("GET", "/todos", params={"page": 2, "page_size": 2})
        check(len(page_two["items"]) == 1, "第 2 页返回 1 条")
        check(page_two["pagination"]["has_next"] is False, "最后一页 has_next=false")

        active = api.data("GET", "/todos", params={"status": "active", "page_size": 100})
        completed = api.data("GET", "/todos", params={"status": "completed", "page_size": 100})
        check(active["pagination"]["total"] == 3, "待办筛选返回 3 条")
        check(completed["pagination"]["total"] == 0, "已完成筛选返回 0 条")

        search = api.data("GET", "/todos", params={"q": "牛奶"})
        check(
            search["pagination"]["total"] == 1 and search["items"][0]["id"] == beta["id"],
            "关键字搜索命中描述",
            search,
        )
        search_none = api.data("GET", "/todos", params={"q": "不存在的关键字xyz"})
        check(search_none["pagination"]["total"] == 0, "无结果关键字返回空列表")

        tagged = api.data("GET", "/todos", params={"tag": "生活", "page_size": 100})
        check(tagged["pagination"]["total"] == 2, "按标签筛选返回 2 条", tagged)
        check(
            all("生活" in item["tags"] for item in tagged["items"]),
            "标签筛选结果均带该标签",
        )

        tag_summary = api.data("GET", "/tags")
        counts = {item["name"]: item["count"] for item in tag_summary["items"]}
        check(counts.get("生活") == 2, "标签统计：生活=2", counts)
        check(counts.get("学习") == 1, "标签统计：学习=1", counts)

        section("修改：完成 / 恢复 / 内容 / 标签")
        done = api.data(
            "PATCH", f"/todos/{alpha['id']}/completion", json={"completed": True}
        )
        check(done["completed"] is True, "单条事项可设为已完成")
        check(done["completed_at"] is not None, "完成后写入 completed_at")
        check(
            api.data("GET", "/todos", params={"status": "completed"})["pagination"]["total"] == 1,
            "已完成列表变为 1 条",
        )
        stats = api.data("GET", "/todos/stats")
        check(
            stats["active"] == 2 and stats["completed"] == 1 and stats["completion_rate"] == 33.3,
            "统计接口随完成状态更新",
            stats,
        )

        undone = api.data(
            "PATCH", f"/todos/{alpha['id']}/completion", json={"completed": False}
        )
        check(undone["completed"] is False, "单条已完成事项可恢复待办")
        check(undone["completed_at"] is None, "恢复待办后 completed_at 清空")

        bulk_done = api.data("PATCH", "/todos/completion", json={"completed": True})
        check(bulk_done["affected"] == 3, "批量完成影响 3 条", bulk_done)
        all_done = api.data("GET", "/todos", params={"status": "completed", "page_size": 100})
        check(all_done["pagination"]["total"] == 3, "全部事项均为已完成")
        check(all(item["completed"] for item in all_done["items"]), "批量完成状态正确")
        stats = api.data("GET", "/todos/stats")
        check(
            stats["active"] == 0 and stats["completed"] == 3 and stats["completion_rate"] == 100.0,
            "统计接口：完成率 100%",
            stats,
        )

        bulk_undone = api.data("PATCH", "/todos/completion", json={"completed": False})
        check(bulk_undone["affected"] == 3, "批量恢复影响 3 条", bulk_undone)
        all_active = api.data("GET", "/todos", params={"status": "active", "page_size": 100})
        check(all_active["pagination"]["total"] == 3, "全部事项恢复为待办")

        updated = api.data(
            "PATCH",
            f"/todos/{alpha['id']}",
            json={"title": "读完《人类简史》第四、五章", "description": "补充农业革命笔记"},
        )
        check(updated["title"].endswith("第四、五章"), "PATCH 修改标题")
        check(updated["description"] == "补充农业革命笔记", "PATCH 修改描述")
        check(sorted(updated["tags"]) == ["学习", "阅读"], "PATCH 未传 tags 时标签保持不变")

        retagged = api.data(
            "PUT", f"/todos/{alpha['id']}/tags", json={"tags": ["学习", "紧急"]}
        )
        check(sorted(retagged["tags"]) == ["学习", "紧急"], "PUT 整体替换标签", retagged)
        cleared = api.data("PUT", f"/todos/{beta['id']}/tags", json={"tags": []})
        check(cleared["tags"] == [], "传空数组可清空标签", cleared)

        section("删除：逻辑删除与不可见性")
        api.data("DELETE", f"/todos/{gamma['id']}")
        missing = api.request("GET", f"/todos/{gamma['id']}", expected=404)
        check(missing["msg"].startswith("待办事项不存在"), "单条删除后按 ID 查询 404")
        check(
            api.data("GET", "/todos", params={"page_size": 100})["pagination"]["total"] == 2,
            "单条删除后列表 total=2",
        )
        stats = api.data("GET", "/todos/stats")
        check(stats["total"] == 2, "统计接口不包含已逻辑删除数据", stats)
        check(
            api.data("GET", "/todos", params={"q": "整理房间"})["pagination"]["total"] == 0,
            "已删除数据无法被关键字搜到",
        )
        api.request(
            "PATCH", f"/todos/{gamma['id']}/completion", expected=404, json={"completed": True}
        )
        api.request("PATCH", f"/todos/{gamma['id']}", expected=404, json={"title": "复活"})
        check(True, "已删除数据无法被修改或切换完成状态")

        if not args.external:
            with sqlite3.connect(TEST_DB) as connection:
                row = connection.execute(
                    "SELECT is_deleted, deleted_at FROM todos WHERE id = ?", (gamma["id"],)
                ).fetchone()
                raw_count = connection.execute("SELECT COUNT(*) FROM todos").fetchone()[0]
            check(row is not None and row[0] == 1, "数据库中的行仍存在且 is_deleted=1", row)
            check(row is not None and row[1] is not None, "逻辑删除写入 deleted_at", row)
            check(raw_count == 3, "物理表仍有 3 条记录，未执行 DELETE", raw_count)

        api.data(
            "PATCH", f"/todos/{alpha['id']}/completion", json={"completed": True}
        )
        deleted_completed = api.data("DELETE", "/todos", params={"scope": "completed"})
        check(deleted_completed["deleted"] == 1, "删除全部已完成：1 条", deleted_completed)
        check(
            api.request("GET", f"/todos/{alpha['id']}", expected=404)["code"] == 404,
            "已完成事项删除后不可见",
        )

        deleted_active = api.data("DELETE", "/todos", params={"scope": "active"})
        check(deleted_active["deleted"] == 1, "删除全部待办：1 条", deleted_active)
        empty = api.data("GET", "/todos", params={"status": "all"})
        check(empty["pagination"]["total"] == 0, "删除后全部列表为空")

        delta = make_todo(api, "临时事项 D", tags=["临时"])
        epsilon = make_todo(api, "临时事项 E", tags=["临时"])
        deleted_all = api.data("DELETE", "/todos", params={"scope": "all"})
        check(deleted_all["deleted"] == 2, "删除全部事项：2 条", deleted_all)
        check(
            api.data("GET", "/todos", params={"status": "all"})["pagination"]["total"] == 0,
            "全部删除后列表为空",
        )
        if not args.external:
            with sqlite3.connect(TEST_DB) as connection:
                raw_count = connection.execute("SELECT COUNT(*) FROM todos").fetchone()[0]
            check(raw_count == 5, "累计 5 条记录仍物理存在（逻辑删除）", raw_count)

        section("边界与错误格式")
        api.request("GET", "/todos/999999", expected=404)
        check(True, "不存在 ID 返回统一 404 信封")
        bad_page = api.request("GET", "/todos", expected=422, params={"page": 0})
        check(
            bad_page["code"] == 422 and bad_page["data"] is None,
            "非法页码返回统一 422 信封",
            bad_page,
        )
        check(
            api.request("DELETE", "/todos", expected=422).get("code") == 422,
            "批量删除缺少 scope 返回 422",
        )
        unknown = api.request("GET", "/not-a-real-endpoint", expected=404)
        check(
            unknown["msg"].startswith("接口不存在"),
            "未知接口也返回统一 404 信封",
            unknown,
        )

        section("结果")
        total = passed + failed
        if failed:
            print(f"{RED}FAILED{RESET}: {passed}/{total} passed, {failed} failed")
            return 1
        print(f"{GREEN}PASSED{RESET}: {passed}/{total} assertions passed 🎉")
        return 0

    except AssertionError as exc:
        print(f"\n{RED}ASSERTION FAILED{RESET}\n{exc}")
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"\n{RED}TEST ERROR{RESET}: {type(exc).__name__}: {exc}")
        return 1
    finally:
        if process is not None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
            if "log" in locals():
                log.close()
        print(f"{DIM}Server stopped. Log: {LOG_FILE}{RESET}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
