#!/usr/bin/env python3
"""后端全量自测脚本（requests + sqlite3 直查数据库）。

用法（在项目根目录执行）::

    .venv/bin/python backend/tests/self_test.py

脚本自行启动隔离的 uvicorn 实例：
- 主功能测试使用 backend/data/_selftest_main.db 与一个不存在的静态目录（保证根路径返回 API 简介）；
- 静态托管、CORS 覆盖、TODO_DB_PATH 相对路径、500 兜底分别使用独立实例与临时数据库；
- 不触碰默认数据库 backend/data/todo.db，也不修改真实 frontend/dist（仅在其已存在时做只读验证）。

退出码 0 表示全部断言通过；失败时打印断言与相关响应并保留 backend/tests/_tmp 下的日志。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
import traceback
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
PYTHON = ROOT / ".venv" / "bin" / "python"
DATA_DIR = BACKEND / "data"
TMP_DIR = BACKEND / "tests" / "_tmp"

TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")
UID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")

CURRENT_DB: Path | None = None
CHECKS = 0
SESSION = requests.Session()
BASE = ""


# ---------------------------------------------------------------------------
# 断言 / 通用工具
# ---------------------------------------------------------------------------


def check(condition: object, label: str) -> None:
    global CHECKS
    CHECKS += 1
    if not condition:
        raise AssertionError(label)


def section(title: str) -> None:
    print(f"\n=== {title}")


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class Server:
    """隔离的 uvicorn 实例：独立端口、可选环境变量与日志文件。"""

    def __init__(self, name: str, env: dict[str, str] | None = None) -> None:
        self.name = name
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.env = env or {}
        self.log_path = TMP_DIR / f"{name}.log"
        self.proc: subprocess.Popen[bytes] | None = None
        self._log = None

    def start(self) -> "Server":
        env = os.environ.copy()
        for key in ("TODO_DB_PATH", "TODO_CORS_ORIGINS", "TODO_FRONTEND_DIST", "PYTHONPATH"):
            env.pop(key, None)
        env["PYTHONUNBUFFERED"] = "1"
        env.update(self.env)
        self._log = open(self.log_path, "wb")
        self.proc = subprocess.Popen(
            [
                str(PYTHON),
                "-m",
                "uvicorn",
                "app.main:app",
                "--app-dir",
                "backend",
                "--host",
                "127.0.0.1",
                "--port",
                str(self.port),
                "--log-level",
                "info",
            ],
            cwd=str(ROOT),
            env=env,
            stdout=self._log,
            stderr=subprocess.STDOUT,
        )
        deadline = time.time() + 30
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"服务 {self.name} 提前退出 rc={self.proc.returncode}\n{self.logs()}"
                )
            try:
                resp = requests.get(self.base + "/health", timeout=1)
                if resp.status_code == 200:
                    return self
            except requests.RequestException:
                pass
            time.sleep(0.15)
        raise RuntimeError(f"服务 {self.name} 启动超时\n{self.logs()}")

    def logs(self) -> str:
        try:
            return self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        if self._log is not None:
            self._log.close()
            self._log = None


# ---------------------------------------------------------------------------
# HTTP 与数据库辅助
# ---------------------------------------------------------------------------


def api_get(path: str, **kwargs):
    return SESSION.get(BASE + path, timeout=20, **kwargs)


def api_post(path: str, **kwargs):
    return SESSION.post(BASE + path, timeout=20, **kwargs)


def api_patch(path: str, **kwargs):
    return SESSION.patch(BASE + path, timeout=20, **kwargs)


def api_delete(path: str, **kwargs):
    return SESSION.delete(BASE + path, timeout=20, **kwargs)


def expect_ok(resp, status: int = 200):
    """断言成功响应：HTTP 200 + 统一信封 {code:200,msg:"success",data}。"""
    check(
        resp.status_code == status,
        f"{resp.request.method} {resp.request.path_url}: HTTP {resp.status_code} != {status}; body={resp.text[:300]}",
    )
    check(
        resp.headers.get("content-type", "").startswith("application/json"),
        f"成功响应 Content-Type 应为 JSON，实际 {resp.headers.get('content-type')}",
    )
    body = resp.json()
    check(isinstance(body, dict) and set(body.keys()) == {"code", "msg", "data"}, f"信封字段异常: {list(body)[:6]}")
    check(body["code"] == status, f"信封 code={body['code']} 应等于 HTTP {status}")
    check(body["msg"] == "success", f"成功 msg 应为 success，实际 {body['msg']!r}")
    return body["data"]


def expect_err(
    resp,
    status: int,
    *,
    msg_exact: str | None = None,
    msg_contains: str | None = None,
    field: str | None = None,
    msg_part: str | None = None,
):
    """断言错误响应：HTTP 与 code 一致、统一信封、中文 msg；422 校验 data.errors。"""
    check(
        resp.status_code == status,
        f"{resp.request.method} {resp.request.path_url}: 期望 HTTP {status}，实际 {resp.status_code}; body={resp.text[:300]}",
    )
    check(
        resp.headers.get("content-type", "").startswith("application/json"),
        f"错误响应 Content-Type 应为 JSON，实际 {resp.headers.get('content-type')}; body={resp.text[:200]}",
    )
    body = resp.json()
    check(isinstance(body, dict) and set(body.keys()) == {"code", "msg", "data"}, f"错误信封字段异常: {list(body)[:6]}")
    check(body["code"] == status, f"错误信封 code={body['code']} 应等于 HTTP {status}")
    check(isinstance(body["msg"], str) and body["msg"].strip(), "错误 msg 不能为空")
    if msg_exact is not None:
        check(body["msg"] == msg_exact, f"msg 应精确等于 {msg_exact!r}，实际 {body['msg']!r}")
    if msg_contains is not None:
        check(msg_contains in body["msg"], f"msg 应包含 {msg_contains!r}，实际 {body['msg']!r}")
    if status == 422:
        check(body["msg"].startswith("参数校验失败："), f"422 msg 应以「参数校验失败：」开头，实际 {body['msg']!r}")
        data = body["data"]
        check(isinstance(data, dict) and set(data.keys()) == {"errors"}, f"422 data 应为 {{'errors': [...]}}，实际 {data!r}")
        errors = data["errors"]
        check(isinstance(errors, list) and errors, f"422 data.errors 应为非空数组，实际 {errors!r}")
        for item in errors:
            check(set(item.keys()) == {"field", "message", "type"}, f"errors 项字段应为 field/message/type，实际 {item}")
            check(isinstance(item["field"], str) and item["field"], f"field 不能为空: {item}")
            # 请求体本身非法（JSON 解析失败 / 不是对象 / 缺失）时没有具体字段，统一用 "body" 表示；
            # 其余字段名不得带 body/query/path 前缀。
            check(
                item["field"] not in ("query", "path", "request")
                and not str(item["field"]).startswith(("body.", "query.", "path.")),
                f"field 不应带 body/query/path 前缀: {item}",
            )
            if field != "body":
                check(item["field"] != "body", f"只有请求体整体非法时才使用 field=body: {item}")
            check(isinstance(item["message"], str) and item["message"], f"message 不能为空: {item}")
            check(item["type"] == "value_error", f"type 应统一为 value_error: {item}")
        if field is not None:
            fields = [item["field"] for item in errors]
            check(field in fields, f"期望 errors 含 field={field!r}，实际 {fields}")
        if msg_part is not None:
            check(
                any(msg_part in item["message"] for item in errors),
                f"期望某条 errors.message 含 {msg_part!r}，实际 {errors}",
            )
    else:
        check(body["data"] is None, f"非 422 错误 data 应为 null，实际 {body['data']!r}")
    return body


def db_connect() -> sqlite3.Connection:
    assert CURRENT_DB is not None
    conn = sqlite3.connect(str(CURRENT_DB), timeout=20)
    conn.row_factory = sqlite3.Row
    return conn


def snapshot() -> dict[int, dict]:
    """读取 todos 全表（含已删除行）作为数据库真实状态。"""
    conn = db_connect()
    try:
        rows = conn.execute(
            "SELECT id, title, status, tag, is_deleted, created_at, updated_at FROM todos ORDER BY id"
        ).fetchall()
    finally:
        conn.close()
    return {int(row["id"]): dict(row) for row in rows}


def db_column_types() -> list[tuple]:
    conn = db_connect()
    try:
        return [
            tuple(row)
            for row in conn.execute(
                "SELECT typeof(is_deleted), typeof(title), typeof(status), typeof(created_at), typeof(updated_at) FROM todos ORDER BY id"
            )
        ]
    finally:
        conn.close()


def oracle_stats(rows) -> dict:
    active = [r for r in rows if r["is_deleted"] == 0]
    counts: dict[str, int] = {}
    for row in active:
        if row["tag"]:
            counts[row["tag"]] = counts.get(row["tag"], 0) + 1
    tags = [
        {"tag": tag, "count": count}
        for tag, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    return {
        "total": len(active),
        "pending": sum(1 for r in active if r["status"] == "pending"),
        "done": sum(1 for r in active if r["status"] == "done"),
        "tags": tags,
    }


def oracle_list(
    rows,
    *,
    status: str = "all",
    keyword: str | None = None,
    tag: str | None = None,
    page: int = 1,
    size: int = 10,
) -> dict:
    """按 docs/API.md 语义在 Python 侧独立计算结果，作为列表接口的对照。"""
    active = [dict(r) for r in rows if r["is_deleted"] == 0]
    if status != "all":
        active = [r for r in active if r["status"] == status]
    if keyword is not None:
        kw = keyword.strip()
        if kw:
            active = [r for r in active if kw.lower() in r["title"].lower()]
    if tag is not None:
        tg = tag.strip()
        if tg:
            active = [r for r in active if r["tag"] == tg]
    active.sort(key=lambda r: (r["created_at"], r["id"]), reverse=True)
    total = len(active)
    start = (page - 1) * size
    return {
        "items": active[start:start + size],
        "total": total,
        "page": page,
        "size": size,
    }


def check_list(params: dict | None = None) -> dict:
    """请求 GET /todos 并与数据库对照结果做全量比较。"""
    params = params or {}
    rows = list(snapshot().values())
    data = expect_ok(api_get("/todos", params=params))
    expected = oracle_list(
        rows,
        status=params.get("status", "all"),
        keyword=params.get("keyword"),
        tag=params.get("tag"),
        page=params.get("page", 1),
        size=params.get("size", 10),
    )
    check(
        data == expected,
        f"列表结果与对照不一致 params={params}\n  API={json.dumps(data, ensure_ascii=False)}\n  EXP={json.dumps(expected, ensure_ascii=False)}",
    )
    return data


def check_stats() -> dict:
    rows = list(snapshot().values())
    data = expect_ok(api_get("/todos/stats"))
    expected = oracle_stats(rows)
    check(
        data == expected,
        f"统计结果与对照不一致\n  API={json.dumps(data, ensure_ascii=False)}\n  EXP={json.dumps(expected, ensure_ascii=False)}",
    )
    return data


def check_invariants(created_titles: int) -> None:
    """最终数据库不变量：行只增不减、id 连续、is_deleted 为整数 0/1、字段合法。"""
    rows = list(snapshot().values())
    check(len(rows) == created_titles, f"数据库行数应保持为创建总数 {created_titles}（逻辑删除不物理删行），实际 {len(rows)}")
    check([r["id"] for r in rows] == list(range(1, len(rows) + 1)), f"id 应为 1..{len(rows)} 连续自增，实际 {[r['id'] for r in rows]}")
    for row in rows:
        check(row["is_deleted"] in (0, 1), f"is_deleted 只能是 0/1: {row}")
        check(isinstance(row["title"], str) and 1 <= len(row["title"]) <= 200, f"title 不合法: {row}")
        check(row["title"] == row["title"].strip(), f"title 应已去首尾空白: {row['title']!r}")
        check(row["status"] in ("pending", "done"), f"status 不合法: {row}")
        check(row["tag"] is None or (isinstance(row["tag"], str) and row["tag"] and len(row["tag"]) <= 30 and row["tag"] == row["tag"].strip()), f"tag 不合法: {row}")
        check(bool(TS_RE.match(row["created_at"])) and bool(TS_RE.match(row["updated_at"])), f"时间格式应为 UTC 毫秒 ...Z: {row}")
        check(row["created_at"] <= row["updated_at"], f"created_at 应 <= updated_at: {row}")
    types = db_column_types()
    for idx, type_row in enumerate(types, start=1):
        check(type_row[0] == "integer", f"id={idx} 的 is_deleted 在 SQLite 中应为 integer，实际 {type_row[0]}")
        check(type_row[1] == "text" and type_row[2] == "text" and type_row[3] == "text" and type_row[4] == "text", f"id={idx} 列类型异常: {type_row}")


# ---------------------------------------------------------------------------
# 主功能测试
# ---------------------------------------------------------------------------


def test_metadata(server: Server) -> None:
    section("1. 文档 / OpenAPI / 根路径 / 健康检查")
    data = expect_ok(api_get("/health"))
    check(data == {"status": "ok"}, f"health data 异常: {data}")

    root = expect_ok(api_get("/"))
    check(root.get("docs") == "/docs" and root.get("openapi") == "/openapi.json", f"根路径简介缺少文档入口: {root}")
    check(root.get("name") == "拾光清单 API" and root.get("version") == "1.0.0", f"根路径简介 name/version 异常: {root}")

    docs = api_get("/docs")
    check(docs.status_code == 200 and "text/html" in docs.headers.get("content-type", ""), f"/docs 应返回 HTML: {docs.status_code}")
    check("swagger" in docs.text.lower(), "/docs 页面应包含 Swagger UI")
    redoc = api_get("/redoc")
    check(redoc.status_code == 200 and "text/html" in redoc.headers.get("content-type", ""), f"/redoc 应返回 HTML: {redoc.status_code}")
    check("redoc" in redoc.text.lower(), "/redoc 页面应包含 ReDoc")

    spec_resp = api_get("/openapi.json")
    check(spec_resp.status_code == 200 and spec_resp.headers.get("content-type", "").startswith("application/json"), "/openapi.json 应为 JSON")
    spec = spec_resp.json()
    check(spec.get("openapi", "").startswith("3."), f"OpenAPI 版本异常: {spec.get('openapi')}")
    info = spec["info"]
    check(info["title"] == "拾光清单 API", f"OpenAPI 标题异常: {info['title']}")
    check(info["version"] == "1.0.0", f"OpenAPI 版本异常: {info['version']}")
    check(isinstance(info.get("description"), str) and len(info["description"]) > 100, "OpenAPI 描述应非空且完整")
    check("逻辑删除" in info["description"] and "统一响应格式" in info["description"], "OpenAPI 描述应涵盖信封与逻辑删除约定")
    tag_names = [t["name"] for t in spec.get("tags", [])]
    check("待办事项" in tag_names and "系统" in tag_names, f"OpenAPI tags 元数据异常: {tag_names}")

    # 路径与方法集合
    paths = spec["paths"]
    expected_ops = {
        ("/todos", "get"), ("/todos", "post"), ("/todos", "delete"),
        ("/todos/stats", "get"),
        ("/todos/status", "patch"),
        ("/todos/{id}", "get"), ("/todos/{id}", "delete"),
        ("/todos/{id}/status", "patch"), ("/todos/{id}/tag", "patch"),
        ("/health", "get"),
    }
    actual_ops = {(path, method) for path, ops in paths.items() for method in ops}
    check(actual_ops == expected_ops, f"OpenAPI 路径/方法集合不符: 多={actual_ops - expected_ops} 少={expected_ops - actual_ops}")
    check("/" not in paths, "根路径简介按约定不进入 OpenAPI")

    schemas = spec["components"]["schemas"]
    check("HTTPValidationError" not in schemas, "不应出现 FastAPI 默认的 HTTPValidationError schema")
    for name in ("TodoCreate", "StatusUpdate", "TagUpdate", "TodoOut", "TodoListData", "StatsData", "ErrorResponse", "ErrorItem"):
        check(name in schemas, f"OpenAPI 缺少 schema: {name}")
    check(schemas["TodoCreate"].get("additionalProperties") is False, "TodoCreate 应 additionalProperties=false（多余字段 forbid）")
    check("title" in schemas["TodoCreate"].get("required", []), "TodoCreate.title 应为必填")
    check(schemas["StatusUpdate"].get("additionalProperties") is False, "StatusUpdate 应 forbid 多余字段")
    check(schemas["TagUpdate"].get("additionalProperties") is False, "TagUpdate 应 forbid 多余字段")
    check("examples" in schemas["TodoCreate"] and "examples" in schemas["TodoOut"], "请求/响应模型应带 examples")
    check("examples" in schemas["ErrorResponse"], "ErrorResponse 应带 examples")
    for field in ("id", "title", "status", "tag", "is_deleted", "created_at", "updated_at"):
        check(field in schemas["TodoOut"]["properties"], f"TodoOut 缺少字段 {field}")
    check(set(schemas["TodoOut"]["properties"]) == {"id", "title", "status", "tag", "is_deleted", "created_at", "updated_at"}, "TodoOut 字段集合应与文档一致")

    # 每个 operation 的元数据 / 响应 / 示例
    for path, ops in paths.items():
        for method, op in ops.items():
            ctx = f"{method.upper()} {path}"
            check(bool(op.get("summary")), f"{ctx} 缺少 summary")
            check(bool(op.get("description")) and len(op["description"]) > 20, f"{ctx} 缺少 description")
            check(bool(op.get("operationId")), f"{ctx} 缺少 operationId")
            check(len(op.get("tags", [])) == 1, f"{ctx} 应带有一个 tag")
            responses = op["responses"]
            for code in ("200", "405", "500"):
                check(code in responses, f"{ctx} 缺少 {code} 响应说明")
                content = responses[code]["content"]["application/json"]
                check("schema" in content, f"{ctx} {code} 缺少 schema")
                check(bool(content.get("examples")), f"{ctx} {code} 缺少响应示例")
            check(responses["200"]["content"]["application/json"]["schema"].get("$ref", "").startswith("#/components/schemas/"), f"{ctx} 200 schema 应引用组件模型")
            for code in ("405", "500"):
                ref = responses[code]["content"]["application/json"]["schema"].get("$ref", "")
                check(ref.endswith("/ErrorResponse"), f"{ctx} {code} 应引用 ErrorResponse，实际 {ref}")
            if path != "/health" and path != "/todos/stats":
                check("422" in responses, f"{ctx} 缺少 422 响应说明")
                ref = responses["422"]["content"]["application/json"]["schema"].get("$ref", "")
                check(ref.endswith("/ErrorResponse"), f"{ctx} 422 应引用 ErrorResponse（而非 FastAPI 默认格式），实际 {ref}")
                check(bool(responses["422"]["content"]["application/json"].get("examples")), f"{ctx} 422 缺少示例")
            if path in ("/todos/{id}", "/todos/{id}/status", "/todos/{id}/tag"):
                check("404" in responses, f"{ctx} 缺少 404 响应说明")
                ref = responses["404"]["content"]["application/json"]["schema"].get("$ref", "")
                check(ref.endswith("/ErrorResponse"), f"{ctx} 404 应引用 ErrorResponse，实际 {ref}")
                check(bool(responses["404"]["content"]["application/json"].get("examples")), f"{ctx} 404 缺少示例")
            if method in ("post", "patch"):
                body = op.get("requestBody")
                check(body and body.get("required") is True, f"{ctx} 缺少必填 requestBody")
                media = body["content"]["application/json"]
                check(media["schema"].get("$ref", "").startswith("#/components/schemas/"), f"{ctx} requestBody 应引用请求模型")
                check(bool(media.get("examples")), f"{ctx} requestBody 缺少请求示例")

    # 查询参数 / 路径参数
    list_params = {p["name"]: p for p in paths["/todos"]["get"]["parameters"]}
    check(set(list_params) == {"status", "keyword", "tag", "page", "size"}, f"GET /todos 参数集合异常: {set(list_params)}")
    check(list_params["page"]["schema"]["type"] == "integer" and list_params["page"]["schema"]["minimum"] == 1, "page 应为 integer 且 minimum=1")
    check(list_params["size"]["schema"]["type"] == "integer" and list_params["size"]["schema"]["maximum"] == 100, "size 应为 integer 且 maximum=100")
    check(list_params["status"]["schema"]["enum"] == ["all", "pending", "done"], "status 应为枚举 all/pending/done")
    check(list_params["page"]["required"] is False and list_params["size"]["required"] is False, "page/size 应可选")
    delete_params = paths["/todos"]["delete"]["parameters"]
    check(len(delete_params) == 1 and delete_params[0]["name"] == "status" and delete_params[0]["required"] is True, "DELETE /todos 的 status 应为必填查询参数")
    check(delete_params[0]["schema"]["enum"] == ["all", "pending", "done"], "DELETE /todos 的 status 枚举异常")
    for path in ("/todos/{id}", "/todos/{id}/status", "/todos/{id}/tag"):
        for method in paths[path]:
            id_params = [p for p in paths[path][method]["parameters"] if p["name"] == "id"]
            check(len(id_params) == 1 and id_params[0]["in"] == "path" and id_params[0]["required"] is True, f"{method.upper()} {path} 的 id 路径参数异常")
            check(id_params[0]["schema"]["type"] == "integer" and id_params[0]["schema"].get("minimum", id_params[0]["schema"].get("ge")) == 1, f"{method.upper()} {path} 的 id 应为 integer>=1: {id_params[0]['schema']}")
            check("ge" not in id_params[0]["schema"], f"{method.upper()} {path} 的 id schema 不应出现非标准 ge 字段")
    check("parameters" in paths["/todos/{id}/status"]["patch"] and paths["/todos/{id}/status"]["patch"]["parameters"][0]["name"] == "id", "单条状态接口应有 id 路径参数")

    # OpenAPI 可被 ReDoc / Swagger 正常引用（文档 HTML 内引用 /openapi.json）
    check("/openapi.json" in docs.text or "openapi.json" in docs.text, "/docs 应引用 openapi.json")
    check("openapi.json" in redoc.text, "/redoc 应引用 openapi.json")
    return spec


def test_empty_state() -> None:
    section("2. 空库行为：空列表 / 空统计 / 空批量操作 / 404")
    check(expect_ok(api_get("/todos")) == {"items": [], "total": 0, "page": 1, "size": 10}, "空库列表应为默认分页空结果")
    check(expect_ok(api_get("/todos/stats")) == {"total": 0, "pending": 0, "done": 0, "tags": []}, "空库统计应全 0 / tags=[]")
    check(expect_ok(api_patch("/todos/status", json={"status": "done"})) == {"status": "done", "updated": 0}, "空库批量设状态应 updated=0")
    check(expect_ok(api_patch("/todos/status", json={"status": "pending"})) == {"status": "pending", "updated": 0}, "空库批量恢复待办应 updated=0")
    check(expect_ok(api_delete("/todos", params={"status": "all"})) == {"status": "all", "deleted": 0}, "空库批量删除应 deleted=0")
    check(expect_ok(api_delete("/todos", params={"status": "done"})) == {"status": "done", "deleted": 0}, "空库按状态删除应 deleted=0")
    check(expect_ok(api_delete("/todos", params={"status": "pending"})) == {"status": "pending", "deleted": 0}, "空库按状态删除应 deleted=0")
    expect_err(api_get("/todos/1"), 404, msg_exact="待办事项不存在")
    expect_err(api_get("/todos/999999"), 404, msg_exact="待办事项不存在")
    expect_err(api_delete("/todos/1"), 404, msg_exact="待办事项不存在")
    expect_err(api_delete("/todos/999999"), 404, msg_exact="待办事项不存在")
    expect_err(api_patch("/todos/1/status", json={"status": "done"}), 404, msg_exact="待办事项不存在")
    expect_err(api_patch("/todos/1/tag", json={"tag": "学习"}), 404, msg_exact="待办事项不存在")
    check(snapshot() == {}, "空库阶段不应有任何数据库行")


def test_create() -> dict:
    section("3. 创建：空白/长度归一、默认字段、422 校验")
    a = expect_ok(api_post("/todos", json={"title": "  整理本周读书笔记  ", "tag": " 学习 "}))
    check(
        a == {
            "id": 1,
            "title": "整理本周读书笔记",
            "status": "pending",
            "tag": "学习",
            "is_deleted": 0,
            "created_at": a["created_at"],
            "updated_at": a["created_at"],
        },
        f"创建结果字段/归一异常: {a}",
    )
    check(bool(TS_RE.match(a["created_at"])), f"created_at 应为 UTC 毫秒 ...Z: {a['created_at']}")
    check(a["created_at"] == a["updated_at"], "新建时 created_at 与 updated_at 应相同")

    b = expect_ok(api_post("/todos", json={"title": "给绿植浇水"}))
    check(b["id"] == 2 and b["tag"] is None and b["status"] == "pending" and b["is_deleted"] == 0, f"省略 tag 应为 null: {b}")
    c = expect_ok(api_post("/todos", json={"title": "预约牙医", "tag": ""}))
    check(c["id"] == 3 and c["tag"] is None, f"空串 tag 应归一 null: {c}")
    d = expect_ok(api_post("/todos", json={"title": "阅读计划", "tag": "   "}))
    check(d["id"] == 4 and d["tag"] is None, f"纯空白 tag 应归一 null: {d}")
    e = expect_ok(api_post("/todos", json={"title": "null", "tag": None}))
    check(e["id"] == 5 and e["title"] == "null" and e["tag"] is None, f"显式 tag:null 应接受: {e}")

    title_200 = "读" * 197 + "abc"
    f = expect_ok(api_post("/todos", json={"title": "  " + title_200 + "  ", "tag": "  " + "标" * 30 + "  "}))
    check(f["id"] == 6 and f["title"] == title_200 and len(f["title"]) == 200, f"200 字符标题应接受并 strip: {f['title'][:10]}... len={len(f['title'])}")
    check(f["tag"] == "标" * 30 and len(f["tag"]) == 30, f"30 字符标签应接受并 strip: len={len(f['tag']) if f['tag'] else None}")
    check(expect_ok(api_post("/todos", json={"title": "x", "tag": "   " + "标" * 30 + "   "}))["tag"] == "标" * 30, "标签 strip 后 30 字符应接受")
    g = expect_ok(api_post("/todos", json={"title": "  多个   内部空格  保留  "}))
    check(g["title"] == "多个   内部空格  保留", f"内部空白应保留: {g['title']!r}")

    bad_creates = [
        ({"title": ""}, "title", "待办内容不能为空", "参数校验失败：待办内容不能为空"),
        ({"title": "   \t\n "}, "title", "待办内容不能为空", "参数校验失败：待办内容不能为空"),
        ({"tag": "学习"}, "title", "待办内容不能为空", "参数校验失败：待办内容不能为空"),
        ({"title": None}, "title", "待办内容不能为空", "参数校验失败：待办内容不能为空"),
        ({"title": 123}, "title", "待办内容必须是字符串", None),
        ({"title": ["a"]}, "title", "待办内容必须是字符串", None),
        ({"title": True}, "title", "待办内容必须是字符串", None),
        ({"title": {"a": 1}}, "title", "待办内容必须是字符串", None),
        ({"title": "a" * 201}, "title", "待办内容长度不能超过 200 个字符", "参数校验失败：待办内容长度不能超过 200 个字符"),
        ({"title": "  " + "a" * 201 + "  "}, "title", "待办内容长度不能超过 200 个字符", None),
        ({"title": "x", "tag": 123}, "tag", "标签必须是字符串或 null", None),
        ({"title": "x", "tag": True}, "tag", "标签必须是字符串或 null", None),
        ({"title": "x", "tag": ["学习"]}, "tag", "标签必须是字符串或 null", None),
        ({"title": "x", "tag": {"a": 1}}, "tag", "标签必须是字符串或 null", None),
        ({"title": "x", "tag": "标" * 31}, "tag", "标签长度不能超过 30 个字符", None),
        ({"title": "x", "status": "done"}, "status", "不支持的字段：status", "参数校验失败：不支持的字段：status"),
        ({"title": "x", "is_deleted": 1}, "is_deleted", "不支持的字段：is_deleted", None),
        ({"title": "x", "id": 99}, "id", "不支持的字段：id", None),
        ({"title": "x", "unknown": 1}, "unknown", "不支持的字段：unknown", None),
        ({"title": "x", "tag": "学习", "created_at": "2020-01-01T00:00:00.000Z"}, "created_at", "不支持的字段：created_at", None),
    ]
    before = snapshot()
    for payload, field, msg_part, msg_exact in bad_creates:
        resp = api_post("/todos", json=payload)
        expect_err(resp, 422, field=field, msg_part=msg_part, msg_exact=msg_exact)
    # 非对象 / 非法 JSON 请求体
    expect_err(api_post("/todos", data="{bad", headers={"Content-Type": "application/json"}), 422, field="body", msg_exact="参数校验失败：请求体不是合法的 JSON")
    expect_err(api_post("/todos", headers={"Content-Type": "application/json"}), 422, field="body", msg_exact="参数校验失败：请求体不能为空")
    for raw in ("[]", '"text"', "123", "null", "true"):
        resp = api_post("/todos", data=raw, headers={"Content-Type": "application/json"})
        expect_err(resp, 422, field="body", msg_part="请求体")
    check(snapshot() == before, "所有 422 创建请求都不应写入数据库")
    return {r["title"]: r["id"] for r in snapshot().values()}


def test_read_and_list(server: Server) -> None:
    section("4. 读取：列表排序 / 分页 / 单条查询 / 422 路径参数")
    # 追加 5 条带标签的测试数据（id 9..13；创建阶段共产出 id 1..8）
    extra = [
        ("alpha book", "学习"),
        ("BETA 计划", "工作"),
        ("Gamma 100% 完成", "学习"),
        ("alpha_beta", "生活"),
        ("无标签", None),
    ]
    for title, tag in extra:
        payload = {"title": title}
        if tag is not None:
            payload["tag"] = tag
        expect_ok(api_post("/todos", json=payload))

    rows = list(snapshot().values())
    data = expect_ok(api_get("/todos"))
    expected = oracle_list(rows, page=1, size=10)
    check(data == expected, f"默认列表应与 created_at DESC,id DESC 一致\nAPI={data}\nEXP={expected}")
    check(data["total"] == 13 and len(data["items"]) == 10, f"默认分页 size=10,total=13: total={data['total']}, len={len(data['items'])}")
    check(data["page"] == 1 and data["size"] == 10, "默认 page=1,size=10")
    check([i["id"] for i in data["items"]] == [13, 12, 11, 10, 9, 8, 7, 6, 5, 4], f"默认列表前 10 条 id 顺序异常: {[i['id'] for i in data['items']]}")

    # 分页
    for params in (
        {"page": 1, "size": 5}, {"page": 2, "size": 5}, {"page": 3, "size": 5},
        {"page": 1, "size": 1}, {"page": 12, "size": 1}, {"page": 13, "size": 1},
        {"page": 1, "size": 100}, {"page": 2, "size": 10}, {"page": 99, "size": 10},
    ):
        check_list(params)
    page2 = check_list({"page": 2, "size": 5})
    check([i["id"] for i in page2["items"]] == [8, 7, 6, 5, 4], f"page=2,size=5 的 id 异常: {[i['id'] for i in page2['items']]}")
    last = check_list({"page": 3, "size": 5})
    check([i["id"] for i in last["items"]] == [3, 2, 1] and last["total"] == 13, f"最后一页条数异常: {last}")
    beyond = check_list({"page": 14, "size": 1})
    check(beyond["items"] == [] and beyond["total"] == 13, f"超过最后一页应返回空 items 与真实 total: {beyond}")
    check(expect_ok(api_get("/todos", params={"page": 999, "size": 2}))["total"] == 13, "超大页码仍是 200 且 total 真实")
    # 逐页拼接 == 全量列表
    collected: list[int] = []
    for page in range(1, 8):
        collected += [i["id"] for i in expect_ok(api_get("/todos", params={"page": page, "size": 2}))["items"]]
    check(collected == [i["id"] for i in oracle_list(rows, page=1, size=13)["items"]], f"分页拼接结果应与全量顺序一致: {collected}")

    # 单条查询
    for row in rows:
        got = expect_ok(api_get(f"/todos/{row['id']}"))
        check(got == row, f"GET /todos/{row['id']} 应与数据库一致: {got} vs {row}")
    expect_err(api_get("/todos/99999"), 404, msg_exact="待办事项不存在")
    expect_err(api_get("/todos/2147483648"), 404, msg_exact="待办事项不存在")
    for bad_id in ("abc", "0", "-1", "1.0", "1.5", "abc123", "1e2", "%20"):
        expect_err(api_get(f"/todos/{bad_id}"), 422, field="id", msg_part="事项 id 必须是正整数", msg_exact=None if bad_id == "%20" else "参数校验失败：事项 id 必须是正整数")
    # 其他动态路由的非法 id 同样 422
    for method, suffix, kwargs in (
        ("patch", "/status", {"json": {"status": "done"}}),
        ("patch", "/tag", {"json": {"tag": "学习"}}),
        ("delete", "", {}),
    ):
        for bad_id in ("abc", "0", "-1", "1.0"):
            call = {"patch": api_patch, "delete": api_delete}[method]
            expect_err(call(f"/todos/{bad_id}{suffix}", **kwargs), 422, field="id", msg_part="事项 id 必须是正整数")


def test_filters() -> None:
    section("5. 筛选：status / keyword / tag 组合、LIKE 通配符字面量、排序、边界")
    # 先清空有效数据（全部逻辑删除），再构造一套可精确核对的数据
    before = snapshot()
    deleted_before = sum(1 for r in before.values() if r["is_deleted"] == 1)
    data = expect_ok(api_delete("/todos", params={"status": "all"}))
    check(data == {"status": "all", "deleted": 13 - deleted_before}, f"清空有效数据时批量删除计数异常: {data}")
    check(oracle_stats(list(snapshot().values()))["total"] == 0, "清空后应无有效事项")

    filter_items = [
        ("Alpha 读书笔记", "学习"),
        ("alpha 生活计划", "生活"),
        ("读书笔记 100% 完成", "学习"),
        ("100X 完成", "学习"),
        ("a_b 关键词", "工作"),
        ("axb 关键词", "工作"),
        ("路径 a/b 测试", "工作"),
        ("混合 Mixed CASE 标签", "学习"),
        ("无标签标题", None),
        ("生活小记", "生活"),
        ("工作复盘", "工作"),
    ]
    ids: list[int] = []
    for title, tag in filter_items:
        payload = {"title": title}
        if tag is not None:
            payload["tag"] = tag
        ids.append(expect_ok(api_post("/todos", json=payload))["id"])
    check(ids == list(range(14, 25)), f"筛选数据集 id 应为 14..24，实际 {ids}")
    # f1(14)=done, f4(17)=done
    expect_ok(api_patch("/todos/14/status", json={"status": "done"}))
    expect_ok(api_patch("/todos/17/status", json={"status": "done"}))
    check_stats()

    cases: list[dict] = [
        {},
        {"status": "all"},
        {"status": "done"},
        {"status": "pending"},
        {"keyword": "alpha"},
        {"keyword": "ALPHA"},
        {"keyword": "Alpha"},
        {"keyword": "aLPHA"},
        {"keyword": "读书"},
        {"keyword": "读书笔记"},
        {"keyword": "100%"},
        {"keyword": "100"},
        {"keyword": "a_b"},
        {"keyword": "A_B"},
        {"keyword": "a/b"},
        {"keyword": "a%b"},
        {"keyword": "mixed case"},
        {"keyword": "完成"},
        {"keyword": "学习"},  # 只匹配 title，不匹配 tag
        {"keyword": "工作"},  # 只匹配 title，不匹配 tag
        {"keyword": "  alpha  "},
        {"keyword": ""},
        {"keyword": "   "},
        {"keyword": "不存在的关键字"},
        {"keyword": "不存在"},
        {"tag": "学习"},
        {"tag": " 学习 "},
        {"tag": "工作"},
        {"tag": "生活"},
        {"tag": "不存在"},
        {"tag": ""},
        {"tag": "   "},
        {"tag": "学"},
        {"status": "done", "tag": "学习"},
        {"status": "pending", "tag": "学习"},
        {"status": "pending", "tag": "工作"},
        {"status": "pending", "tag": "学习", "keyword": "读书"},
        {"status": "done", "tag": "学习", "keyword": "读书"},
        {"status": "pending", "keyword": "alpha"},
        {"status": "done", "keyword": "alpha"},
        {"status": "pending", "tag": "工作", "keyword": "a"},
        {"tag": "学习", "keyword": "完成"},
        {"status": "all", "keyword": "x"},
        {"page": 2, "size": 3},
        {"page": 4, "size": 3},
        {"page": 5, "size": 3},
        {"page": 1, "size": 1},
        {"page": 11, "size": 1},
        {"page": 12, "size": 1},
        {"page": 99, "size": 10},
        {"page": 1, "size": 100},
        {"page": 1, "size": 11},
        {"status": "pending", "page": 2, "size": 4},
        {"tag": "工作", "page": 2, "size": 2},
        {"keyword": "a", "page": 2, "size": 2},
        {"status": "pending", "tag": "学习", "page": 1, "size": 1},
        {"status": "pending", "tag": "学习", "page": 2, "size": 1},
        {"status": "pending", "tag": "学习", "page": 3, "size": 1},
    ]
    for params in cases:
        check_list(params)

    # 显式核对若干关键结果（不依赖对照函数）
    def titles(params: dict) -> list[str]:
        return [i["title"] for i in expect_ok(api_get("/todos", params=params))["items"]]

    check(titles({"keyword": "alpha"}) == ["alpha 生活计划", "Alpha 读书笔记"], f"keyword=alpha 应仅匹配两个 alpha 标题: {titles({'keyword': 'alpha'})}")
    check(titles({"keyword": "ALPHA"}) == ["alpha 生活计划", "Alpha 读书笔记"], "keyword 应 ASCII 不区分大小写")
    check(titles({"keyword": "读书"}) == ["读书笔记 100% 完成", "Alpha 读书笔记"], f"keyword=读书 异常: {titles({'keyword': '读书'})}")
    check(titles({"keyword": "100%"}) == ["读书笔记 100% 完成"], f"keyword=100% 应按字面量 % 匹配: {titles({'keyword': '100%'})}")
    check(titles({"keyword": "a_b"}) == ["a_b 关键词"], f"keyword=a_b 应按字面量 _ 匹配: {titles({'keyword': 'a_b'})}")
    check(titles({"keyword": "A_B"}) == ["a_b 关键词"], "keyword 大小写 + _ 字面量应匹配")
    check(titles({"keyword": "a/b"}) == ["路径 a/b 测试"], f"keyword=a/b 应匹配含 / 的标题: {titles({'keyword': 'a/b'})}")
    check(titles({"keyword": "a%b"}) == [], "keyword=a%b 中的 % 不应作为通配符")
    check(titles({"keyword": "学习"}) == [], "keyword 只匹配 title，不应匹配 tag")
    check(titles({"tag": "学"}) == [], "tag 必须精确匹配")
    check(titles({"tag": "学习"}) == ["混合 Mixed CASE 标签", "100X 完成", "读书笔记 100% 完成", "Alpha 读书笔记"], f"tag=学习 异常: {titles({'tag': '学习'})}")
    check(len(titles({"tag": "学习"})) == 4 and len(titles({"tag": "工作"})) == 4 and len(titles({"tag": "生活"})) == 2, "标签分组数量应为 学习4 / 工作4 / 生活2")
    check(titles({"status": "pending", "tag": "学习", "keyword": "读书"}) == ["读书笔记 100% 完成"], "三条件 AND 组合异常")
    check(titles({"status": "done", "tag": "学习", "keyword": "读书"}) == ["Alpha 读书笔记"], "三条件 AND 组合（done）异常")
    check(titles({"status": "done", "keyword": "alpha"}) == ["Alpha 读书笔记"], "status+keyword 组合异常")
    stats = check_stats()
    check(stats["total"] == 11 and stats["pending"] == 9 and stats["done"] == 2, f"筛选数据集统计异常: {stats}")
    check(stats["tags"] == [{"tag": "学习", "count": 4}, {"tag": "工作", "count": 4}, {"tag": "生活", "count": 2}], f"标签分布应按 count 降序、tag 升序（同数按 tag 升序）: {stats['tags']}")
    check(api_get("/todos", params={"tag": "学习"}).json()["data"]["total"] == 4, "tag 筛选 total 应为 4")

    # 合法边界
    kw100 = "长" * 100
    r = api_get("/todos", params={"keyword": kw100})
    check(r.status_code == 200 and expect_ok(r)["total"] == 0, "长度恰为 100 的 keyword 应接受")
    r = api_get("/todos", params={"keyword": "  " + kw100 + "  "})
    check(r.status_code == 200 and expect_ok(r)["items"] == [], "strip 后 100 字符的 keyword 应接受")
    r = api_get("/todos", params={"tag": "标" * 30})
    check(r.status_code == 200 and expect_ok(r)["total"] == 0, "长度恰为 30 的 tag 应接受")
    r = api_get("/todos", params={"size": 100})
    check(r.status_code == 200 and expect_ok(r)["size"] == 100, "size=100 应接受")
    r = api_get("/todos", params={"size": 1})
    check(r.status_code == 200 and len(expect_ok(r)["items"]) == 1, "size=1 应接受")

    # 非法参数
    bad_queries = [
        ({"status": "abc"}, "status", "status 只能是 all、pending 或 done", "参数校验失败：status 只能是 all、pending 或 done"),
        ({"status": ""}, "status", "status 只能是 all、pending 或 done", None),
        ({"status": "DONE"}, "status", "status 只能是 all、pending 或 done", None),
        ({"page": 0}, "page", "page 必须大于等于 1", None),
        ({"page": -1}, "page", "page 必须大于等于 1", None),
        ({"page": "abc"}, "page", "page 必须是整数", None),
        ({"page": "1.5"}, "page", "page 必须是整数", None),
        ({"page": "1.0"}, "page", "page 必须是整数", None),
        ({"page": ""}, "page", "page 必须是整数", None),
        ({"size": 0}, "size", "size 必须在 1–100 之间", None),
        ({"size": 101}, "size", "size 必须在 1–100 之间", None),
        ({"size": -5}, "size", "size 必须在 1–100 之间", None),
        ({"size": "abc"}, "size", "size 必须是整数", None),
        ({"size": "10.0"}, "size", "size 必须是整数", None),
        ({"size": 1000}, "size", "size 必须在 1–100 之间", None),
        ({"keyword": "长" * 101}, "keyword", "keyword 长度不能超过 100 个字符", None),
        ({"keyword": "  " + "长" * 101 + "  "}, "keyword", "keyword 长度不能超过 100 个字符", None),
        ({"tag": "标" * 31}, "tag", "tag 长度不能超过 30 个字符", None),
        ({"foo": "bar"}, "foo", "不支持的查询参数：foo", None),
        ({"page": 1, "size": 10, "unknown": "1"}, "unknown", "不支持的查询参数：unknown", None),
    ]
    before_snapshot = snapshot()
    for params, field, msg_part, msg_exact in bad_queries:
        expect_err(api_get("/todos", params=params), 422, field=field, msg_part=msg_part, msg_exact=msg_exact)
    multi = expect_err(api_get("/todos", params={"status": "abc", "page": 0, "size": 101}), 422)
    fields = {e["field"] for e in multi["data"]["errors"]}
    check(fields == {"status", "page", "size"}, f"多个非法参数应一次返回全部错误: {fields}")
    check(multi["msg"] == "参数校验失败：status 只能是 all、pending 或 done；page 必须大于等于 1；size 必须在 1–100 之间", f"多错误 msg 应拼接: {multi['msg']}")
    check(snapshot() == before_snapshot, "非法查询不应修改数据库")


def test_single_update() -> None:
    section("6. 单条状态 / 标签更新：幂等、updated_at 刷新、422/404")
    # 当前有效数据为 id 14..24（11 条），14、17 为 done
    rows = snapshot()
    todo_id = 15  # pending, tag=生活
    old = rows[todo_id]
    got = expect_ok(api_patch(f"/todos/{todo_id}/status", json={"status": "done"}))
    check(got["id"] == todo_id and got["status"] == "done", f"单条设已完成失败: {got}")
    check(got["updated_at"] > old["updated_at"], f"updated_at 应刷新（严格变大）: {old['updated_at']} -> {got['updated_at']}")
    for key in ("title", "tag", "is_deleted", "created_at"):
        check(got[key] == old[key], f"更新状态不应改动 {key}: {got[key]!r} vs {old[key]!r}")
    check(snapshot()[todo_id] == got, "PATCH status 响应应与数据库一致")
    # 幂等：再次设为 done 仍成功，updated_at 继续刷新
    again = expect_ok(api_patch(f"/todos/{todo_id}/status", json={"status": "done"}))
    check(again["status"] == "done" and again["updated_at"] > got["updated_at"], f"幂等设置 done 应刷新 updated_at: {got['updated_at']} -> {again['updated_at']}")
    # 设为 pending
    pending = expect_ok(api_patch(f"/todos/{todo_id}/status", json={"status": "pending"}))
    check(pending["status"] == "pending" and pending["updated_at"] > again["updated_at"], "设回 pending 应成功并刷新 updated_at")
    check(snapshot()[todo_id] == pending, "PATCH pending 响应应与数据库一致")

    # 非法 status
    invalid_status_bodies = [
        ({}, "status", "status 不能为空，只能是 done 或 pending", "参数校验失败：status 不能为空，只能是 done 或 pending"),
        ({"status": "all"}, "status", "status 只能是 done 或 pending", None),
        ({"status": "abc"}, "status", "status 只能是 done 或 pending", None),
        ({"status": "DONE"}, "status", "status 只能是 done 或 pending", None),
        ({"status": ""}, "status", "status 只能是 done 或 pending", None),
        ({"status": None}, "status", "status 只能是 done 或 pending", None),
        ({"status": 1}, "status", "status 只能是 done 或 pending", None),
        ({"status": ["done"]}, "status", "status 只能是 done 或 pending", None),
        ({"status": "done", "extra": 1}, "extra", "不支持的字段：extra", None),
        ({"status": "done", "title": "x"}, "title", "不支持的字段：title", None),
        ({"target": "done"}, "status", "status 不能为空，只能是 done 或 pending", None),
    ]
    before = snapshot()
    for payload, field, msg_part, msg_exact in invalid_status_bodies:
        expect_err(api_patch(f"/todos/{todo_id}/status", json=payload), 422, field=field, msg_part=msg_part, msg_exact=msg_exact)
    check(snapshot() == before, "非法 status 请求不应修改数据库")
    expect_err(api_patch(f"/todos/{todo_id}/status", data="{bad", headers={"Content-Type": "application/json"}), 422, field="body", msg_part="请求体")
    expect_err(api_post(f"/todos/{todo_id}/status", json={"status": "done"}), 405, msg_exact="请求方法不被允许")
    # 不存在的 id 返回 404
    for method, suffix, body in (("patch", "/status", {"status": "done"}), ("patch", "/tag", {"tag": "x"})):
        call = api_patch
        expect_err(call(f"/todos/99999{suffix}", json=body), 404, msg_exact="待办事项不存在")

    # 标签：设置 / 修改 / 清除 / 给已完成事项打标签
    tag_id = 16  # pending, tag=学习
    t0 = snapshot()[tag_id]
    got = expect_ok(api_patch(f"/todos/{tag_id}/tag", json={"tag": "  紧急  "}))
    check(got["tag"] == "紧急" and got["updated_at"] > t0["updated_at"], f"设置标签并 strip 失败: {got}")
    for key in ("title", "status", "is_deleted", "created_at"):
        check(got[key] == t0[key], f"更新标签不应改动 {key}")
    check(snapshot()[tag_id] == got, "PATCH tag 响应应与数据库一致")
    t1 = got
    got = expect_ok(api_patch(f"/todos/{tag_id}/tag", json={"tag": None}))
    check(got["tag"] is None and got["updated_at"] > t1["updated_at"], f"tag:null 应清除标签并刷新 updated_at: {got}")
    t2 = got
    got = expect_ok(api_patch(f"/todos/{tag_id}/tag", json={"tag": ""}))
    check(got["tag"] is None and got["updated_at"] > t2["updated_at"], "tag 空串应清除标签并刷新 updated_at")
    t3 = got
    got = expect_ok(api_patch(f"/todos/{tag_id}/tag", json={"tag": "   "}))
    check(got["tag"] is None and got["updated_at"] > t3["updated_at"], "tag 纯空白应清除标签")
    t4 = got
    got = expect_ok(api_patch(f"/todos/{tag_id}/tag", json={"tag": " 工作 "}))
    check(got["tag"] == "工作" and got["updated_at"] > t4["updated_at"], f"再次设置标签失败: {got}")
    # 已完成事项也可以改标签
    done_id = 17
    d0 = snapshot()[done_id]
    got = expect_ok(api_patch(f"/todos/{done_id}/tag", json={"tag": "紧急"}))
    check(got["status"] == "done" and got["tag"] == "紧急" and got["updated_at"] > d0["updated_at"], f"已完成事项应可改标签: {got}")

    invalid_tag_bodies = [
        ({}, "tag", "缺少必填字段 tag（清除标签请传 null）", "参数校验失败：缺少必填字段 tag（清除标签请传 null）"),
        ({"tag": 123}, "tag", "标签必须是字符串或 null", None),
        ({"tag": True}, "tag", "标签必须是字符串或 null", None),
        ({"tag": ["a"]}, "tag", "标签必须是字符串或 null", None),
        ({"tag": {"tag": "a"}}, "tag", "标签必须是字符串或 null", None),
        ({"tag": "标" * 31}, "tag", "标签长度不能超过 30 个字符", None),
        ({"tag": "x", "extra": 1}, "extra", "不支持的字段：extra", None),
        ({"tag": "x", "status": "done"}, "status", "不支持的字段：status", None),
    ]
    before = snapshot()
    for payload, field, msg_part, msg_exact in invalid_tag_bodies:
        expect_err(api_patch(f"/todos/{tag_id}/tag", json=payload), 422, field=field, msg_part=msg_part, msg_exact=msg_exact)
    check(snapshot() == before, "非法 tag 请求不应修改数据库")
    check_stats()


def test_delete_one_and_batch() -> None:
    section("7. 逻辑删除：单条删除 / 批量状态 / 批量删除 / 已删除记录不受影响")
    # --- 7.1 单条删除 ---
    rows = snapshot()
    victim = 16
    old = rows[victim]
    data = expect_ok(api_delete(f"/todos/{victim}"))
    check(data == {"id": victim, "deleted": 1}, f"单条删除响应异常: {data}")
    after = snapshot()
    row = after[victim]
    check(row["is_deleted"] == 1, f"数据库行应保留且 is_deleted=1: {row}")
    for key in ("title", "status", "tag", "created_at"):
        check(row[key] == old[key], f"逻辑删除应保留原始 {key}: {row[key]!r} vs {old[key]!r}")
    check(row["updated_at"] > old["updated_at"], f"逻辑删除应刷新 updated_at: {old['updated_at']} -> {row['updated_at']}")
    check(len(after) == len(rows), "逻辑删除不应减少数据库行数")
    for other_id, other in rows.items():
        if other_id != victim:
            check(after[other_id] == other, f"删除 id={victim} 不应影响其他行 id={other_id}")

    # 删除后：查询 / 改状态 / 改标签 / 再删 全部 404，且数据库不变
    deleted_row = dict(row)
    for resp in (
        api_get(f"/todos/{victim}"),
        api_patch(f"/todos/{victim}/status", json={"status": "done"}),
        api_patch(f"/todos/{victim}/tag", json={"tag": "x"}),
        api_delete(f"/todos/{victim}"),
    ):
        expect_err(resp, 404, msg_exact="待办事项不存在")
    check(snapshot()[victim] == deleted_row, "对已删除记录的任何操作都不应改动其字段")
    # 列表 / 统计 / 关键字不再包含
    check(all(i["id"] != victim for i in expect_ok(api_get("/todos", params={"size": 100}))["items"]), "已删除记录不应出现在列表")
    check(expect_ok(api_get("/todos", params={"keyword": "读书"}))["total"] == 0 or victim not in [i["id"] for i in expect_ok(api_get("/todos", params={"keyword": "读书"}))["items"]], "已删除记录不应出现在关键字搜索结果")
    check_stats()
    check_list({"size": 100})

    # --- 7.2 批量设置状态 ---
    rows_before = snapshot()
    active_ids = [i for i, r in rows_before.items() if r["is_deleted"] == 0]
    deleted_before = {i: dict(r) for i, r in rows_before.items() if r["is_deleted"] == 1}
    check(len(active_ids) == 10, f"批量状态前有效事项应为 10，实际 {len(active_ids)}")
    data = expect_ok(api_patch("/todos/status", json={"status": "done"}))
    check(data == {"status": "done", "updated": 10}, f"批量设 done 计数应为有效总数 10: {data}")
    rows_after = snapshot()
    check(len(rows_after) == len(rows_before), "批量设状态不应增删数据库行")
    for i in active_ids:
        r0, r1 = rows_before[i], rows_after[i]
        check(r1["status"] == "done" and r1["is_deleted"] == 0, f"有效事项 id={i} 应变为 done 且仍有效: {r1}")
        check(r1["updated_at"] > r0["updated_at"], f"批量更新应刷新每个有效事项的 updated_at: id={i} {r0['updated_at']} -> {r1['updated_at']}")
        for key in ("title", "tag", "created_at"):
            check(r1[key] == r0[key], f"批量设状态不应改动 id={i} 的 {key}")
    for i, r0 in deleted_before.items():
        check(rows_after[i] == r0, f"批量设状态不应改动已删除记录 id={i}: {r0} -> {rows_after[i]}")
    check_stats()

    # 再次 done（含原本已 done 的）→ updated 仍为有效总数，updated_at 再次刷新；已删除不变
    rows2 = snapshot()
    data = expect_ok(api_patch("/todos/status", json={"status": "done"}))
    check(data == {"status": "done", "updated": 10}, f"重复批量设 done 计数仍应为有效总数: {data}")
    rows3 = snapshot()
    for i in active_ids:
        check(rows3[i]["status"] == "done" and rows3[i]["updated_at"] > rows2[i]["updated_at"], f"重复批量设 done 仍应刷新 updated_at: id={i}")
    for i, r0 in deleted_before.items():
        check(rows3[i] == r0, f"重复批量设状态不应改动已删除记录 id={i}")

    # 全部恢复 pending
    data = expect_ok(api_patch("/todos/status", json={"status": "pending"}))
    check(data == {"status": "pending", "updated": 10}, f"批量设 pending 计数异常: {data}")
    rows4 = snapshot()
    for i in active_ids:
        check(rows4[i]["status"] == "pending" and rows4[i]["updated_at"] > rows3[i]["updated_at"], f"批量设 pending 后 id={i} 状态或时间异常")
    for i, r0 in deleted_before.items():
        check(rows4[i] == r0, f"批量设 pending 不应改动已删除记录 id={i}")
    check_stats()

    # 批量状态非法请求体：422 且数据库不变
    before = snapshot()
    for payload, field, msg_part in (
        ({}, "status", "status 不能为空，只能是 done 或 pending"),
        ({"status": "all"}, "status", "status 只能是 done 或 pending"),
        ({"status": "abc"}, "status", "status 只能是 done 或 pending"),
        ({"status": None}, "status", "status 只能是 done 或 pending"),
        ({"status": 1}, "status", "status 只能是 done 或 pending"),
        ({"status": "done", "extra": 1}, "extra", "不支持的字段：extra"),
        ({"status": "done", "id": 1}, "id", "不支持的字段：id"),
    ):
        expect_err(api_patch("/todos/status", json=payload), 422, field=field, msg_part=msg_part)
    check(snapshot() == before, "非法批量状态请求不应修改数据库")
    expect_err(api_get("/todos/status"), 422, field="id", msg_part="事项 id 必须是正整数")

    # --- 7.3 批量删除 ---
    # 先把 14、17 设为 done，其余有效为 pending
    expect_ok(api_patch("/todos/14/status", json={"status": "done"}))
    expect_ok(api_patch("/todos/17/status", json={"status": "done"}))
    rows_before = snapshot()
    active_ids = [i for i, r in rows_before.items() if r["is_deleted"] == 0]
    deleted_before = {i: dict(r) for i, r in rows_before.items() if r["is_deleted"] == 1}
    check(active_ids == [14, 15, 17, 18, 19, 20, 21, 22, 23, 24], f"批量删除前有效 id 异常: {active_ids}")
    check(snapshot()[14]["status"] == "done" and snapshot()[17]["status"] == "done", "14/17 应为 done")
    expect_err(api_delete("/todos"), 422, field="status", msg_part="缺少必填查询参数 status", msg_exact="参数校验失败：缺少必填查询参数 status，可选值为 all、pending 或 done")
    expect_err(api_delete("/todos", params={"status": ""}), 422, field="status", msg_part="status 只能是 all、pending 或 done")
    expect_err(api_delete("/todos", params={"status": "abc"}), 422, field="status", msg_part="status 只能是 all、pending 或 done")
    expect_err(api_delete("/todos", params={"status": "DONE"}), 422, field="status", msg_part="status 只能是 all、pending 或 done")
    expect_err(api_delete("/todos", params={"status": "done", "foo": "1"}), 422, field="foo", msg_part="不支持的查询参数：foo")
    expect_err(api_delete("/todos", params={"foo": "1"}), 422, field="status", msg_part="缺少必填查询参数 status")
    check(snapshot() == rows_before, "非法批量删除参数不应修改数据库")

    data = expect_ok(api_delete("/todos", params={"status": "done"}))
    check(data == {"status": "done", "deleted": 2}, f"删除全部已完成应 deleted=2: {data}")
    rows_after = snapshot()
    for i in (14, 17):
        r0, r1 = rows_before[i], rows_after[i]
        check(r1["is_deleted"] == 1 and r1["status"] == "done", f"已完成的 id={i} 应被逻辑删除且保留 done: {r1}")
        check(r1["updated_at"] > r0["updated_at"], f"批量逻辑删除应刷新 id={i} 的 updated_at")
        for key in ("title", "tag", "created_at"):
            check(r1[key] == r0[key], f"批量逻辑删除不应改动 id={i} 的 {key}")
    for i in active_ids:
        if i not in (14, 17):
            check(rows_after[i] == rows_before[i], f"删除 done 不应影响 pending 的有效事项 id={i}")
    for i, r0 in deleted_before.items():
        check(rows_after[i] == r0, f"批量删除 done 不应改动此前的已删除记录 id={i}: {r0} -> {rows_after[i]}")
    check(len(rows_after) == len(rows_before), "批量逻辑删除不应减少数据库行数")
    check_stats()
    check_list({"size": 100})
    check(all(i["id"] not in (14, 17) for i in expect_ok(api_get("/todos", params={"size": 100}))["items"]), "已删除的 14/17 不应出现在列表")
    check(expect_ok(api_get("/todos", params={"status": "done"}))["total"] == 0, "删除全部已完成后 done 列表应为空")

    # 重复删除 done → 0，且已删除行完全不变（updated_at 也不变）
    before = snapshot()
    data = expect_ok(api_delete("/todos", params={"status": "done"}))
    check(data == {"status": "done", "deleted": 0}, f"没有可删的 done 时应 deleted=0: {data}")
    check(snapshot() == before, "重复批量删除不应改动任何行（含 updated_at）")
    # 已删除记录上的单条操作全部 404，行不变
    for i in (14, 17):
        row_before = dict(before[i])
        for resp in (
            api_get(f"/todos/{i}"),
            api_patch(f"/todos/{i}/status", json={"status": "pending"}),
            api_patch(f"/todos/{i}/tag", json={"tag": "x"}),
            api_delete(f"/todos/{i}"),
        ):
            expect_err(resp, 404, msg_exact="待办事项不存在")
        check(snapshot()[i] == row_before, f"已删除记录 id={i} 不应被后续操作改动")

    # 删除全部 pending：deleted 应为剩余有效数 8
    pending_ids = [i for i, r in before.items() if r["is_deleted"] == 0]
    check(pending_ids == [15, 18, 19, 20, 21, 22, 23, 24], f"待删除的 pending id 列表异常: {pending_ids}")
    data = expect_ok(api_delete("/todos", params={"status": "pending"}))
    check(data == {"status": "pending", "deleted": 8}, f"删除全部待办应 deleted=8: {data}")
    rows_after = snapshot()
    for i in pending_ids:
        r0, r1 = before[i], rows_after[i]
        check(r1["is_deleted"] == 1 and r1["status"] == "pending", f"pending 的 id={i} 应被逻辑删除且保留 pending: {r1}")
        check(r1["updated_at"] > r0["updated_at"], f"批量删除 pending 应刷新 id={i} 的 updated_at")
        for key in ("title", "tag", "created_at"):
            check(r1[key] == r0[key], f"批量删除不应改动 id={i} 的 {key}")
    for i, r0 in before.items():
        if i not in pending_ids:
            check(rows_after[i] == r0, f"删除 pending 不应改动其他行 id={i}")
    check(len(rows_after) == len(rows_before), "批量删除 pending 不应减少数据库行数")

    # 清空后：全部统计为 0、剩余批量操作返回 0
    check(expect_ok(api_get("/todos", params={"size": 100})) == {"items": [], "total": 0, "page": 1, "size": 100}, "全部逻辑删除后列表应为空")
    check_stats()
    check(expect_ok(api_delete("/todos", params={"status": "all"})) == {"status": "all", "deleted": 0}, "无有效事项时 all 删除应为 0")
    data = expect_ok(api_patch("/todos/status", json={"status": "done"}))
    check(data == {"status": "done", "updated": 0}, f"无有效事项时批量设状态应为 updated=0: {data}")
    check(snapshot() == rows_after, "空库上的批量操作不应改动已删除行")

    # 再次创建新事项并走 status=all 批量删除
    x1 = expect_ok(api_post("/todos", json={"title": "新事项一", "tag": "学习"}))
    x2 = expect_ok(api_post("/todos", json={"title": "新事项二"}))
    check(x1["id"] == 25 and x2["id"] == 26, f"逻辑删除后新 id 应继续自增: {x1['id']}, {x2['id']}")
    expect_ok(api_patch(f"/todos/{x2['id']}/status", json={"status": "done"}))
    before = snapshot()
    data = expect_ok(api_delete("/todos", params={"status": "all"}))
    check(data == {"status": "all", "deleted": 2}, f"删除全部有效事项应 deleted=2: {data}")
    rows_after = snapshot()
    for i in (x1["id"], x2["id"]):
        check(rows_after[i]["is_deleted"] == 1, f"all 删除后 id={i} 应为已删除")
        check(rows_after[i]["status"] == before[i]["status"], f"all 删除不应改变 id={i} 的状态")
        check(rows_after[i]["updated_at"] > before[i]["updated_at"], f"all 删除应刷新 id={i} 的 updated_at")
    for i, r0 in before.items():
        if i not in (x1["id"], x2["id"]):
            check(rows_after[i] == r0, f"all 删除不应改动已删除记录 id={i}")
    check_stats()
    check(expect_ok(api_delete("/todos", params={"status": "pending"}))["deleted"] == 0, "全部删除后 pending 删除应为 0")
    check(expect_ok(api_delete("/todos", params={"status": "done"}))["deleted"] == 0, "全部删除后 done 删除应为 0")
    check(snapshot() == rows_after, "空批量删除不应改动已删除行")
    check_invariants(created_titles=26)


def test_error_semantics() -> None:
    section("8. 统一错误语义：404 / 405 / 非法 JSON / 未知路由")
    for method, path in (("get", "/nope"), ("get", "/api/unknown"), ("get", "/todos/1/unknown"), ("post", "/nope"), ("put", "/unknown"), ("delete", "/unknown")):
        resp = getattr(SESSION, method)(BASE + path, timeout=20)
        expect_err(resp, 404, msg_exact="接口不存在")
    for method, path, kwargs in (
        ("put", "/todos", {}),
        ("patch", "/todos", {}),
        ("put", "/todos/1", {}),
        ("post", "/todos/1", {}),
        ("put", "/todos/status", {}),
        ("post", "/todos/status", {}),
        ("delete", "/health", {}),
        ("post", "/health", {}),
        ("post", "/todos/stats", {}),
        ("put", "/todos/1/status", {}),
        ("delete", "/todos/1/tag", {}),
        ("post", "/", {}),
    ):
        resp = getattr(SESSION, method)(BASE + path, timeout=20, **kwargs)
        expect_err(resp, 405, msg_exact="请求方法不被允许")
    # 405 的 Allow 头（Starlette 原生路由会带；不强制具体内容，但必须存在）
    r = api_put = SESSION.put(BASE + "/todos/1", timeout=20)
    check("allow" in {k.lower() for k in r.headers.keys()}, f"405 响应应带 Allow 头: {dict(r.headers)}")


def test_cors_main() -> None:
    section("9. CORS：默认允许 5173/4173 的 localhost 与 127.0.0.1")
    origins = ["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:4173", "http://127.0.0.1:4173"]
    for origin in origins:
        pre = SESSION.options(
            BASE + "/todos",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
            timeout=20,
        )
        check(pre.status_code == 200, f"预检 {origin} 应返回 200，实际 {pre.status_code}: {pre.text[:120]}")
        check(pre.headers.get("access-control-allow-origin") == origin, f"预检应回显允许的来源 {origin}: {pre.headers.get('access-control-allow-origin')!r}")
        methods = pre.headers.get("access-control-allow-methods", "")
        check("*" in methods or "POST" in methods, f"预检应允许 POST: {methods!r}")
        headers = pre.headers.get("access-control-allow-headers", "").lower()
        check("*" in headers or "content-type" in headers, f"预检应允许 content-type: {headers!r}")
        for method in ("get", "post", "patch", "delete"):
            resp = getattr(SESSION, method)(BASE + "/todos", headers={"Origin": origin}, timeout=20)
            check(resp.headers.get("access-control-allow-origin") == origin, f"{method.upper()} 实际响应应带 ACAO={origin}: {resp.headers.get('access-control-allow-origin')!r}")
    # 错误响应也带 CORS 头，便于前端读取错误信封
    for origin in origins:
        resp = api_get("/todos", params={"page": 0}, headers={"Origin": origin})
        check(resp.headers.get("access-control-allow-origin") == origin, f"422 响应应带 ACAO={origin}")
    resp = api_get("/todos/99999", headers={"Origin": origins[0]})
    check(resp.headers.get("access-control-allow-origin") == origins[0], "404 响应应带 ACAO")
    # 非白名单来源：不返回 ACAO
    resp = api_get("/todos", headers={"Origin": "http://evil.example"})
    check("access-control-allow-origin" not in resp.headers, f"非白名单来源不应获得 ACAO: {resp.headers.get('access-control-allow-origin')!r}")
    check(resp.status_code == 200, "非白名单来源的普通请求仍可被服务端处理（只是浏览器不暴露响应）")


# ---------------------------------------------------------------------------
# 独立实例测试
# ---------------------------------------------------------------------------


def test_dynamic_static() -> None:
    section("10. 静态托管（临时 dist）：动态出现、资源、API 优先、404/405 语义")
    dist = TMP_DIR / "dist_dynamic"
    if dist.exists():
        shutil.rmtree(dist)
    (dist / "assets").mkdir(parents=True)
    db_path = DATA_DIR / "_selftest_static.db"
    for suffix in ("", "-journal", "-wal", "-shm"):
        Path(str(db_path) + suffix).unlink(missing_ok=True)
    server = Server(
        "static_dynamic",
        env={"TODO_DB_PATH": str(db_path), "TODO_FRONTEND_DIST": str(dist)},
    )
    server.start()
    try:
        # 尚未写入 index.html：根路径返回 API 简介 JSON，资源不存在 → 统一 404
        root = expect_ok(SESSION.get(server.base + "/", timeout=20))
        check(root.get("docs") == "/docs" and root.get("name") == "拾光清单 API", f"index.html 不存在时 / 应返回 API 简介: {root}")
        r = SESSION.get(server.base + "/assets/app.js", timeout=20)
        expect_err(r, 404, msg_exact="接口不存在")

        # 前端构建产物在服务运行期间出现（无需重启）
        index_html = (
            '<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8"><title>拾光清单</title></head>'
            '<body><div id="app">拾光清单前端占位</div><script type="module" src="/assets/app.js"></script></body></html>'
        )
        (dist / "index.html").write_text(index_html, encoding="utf-8")
        (dist / "assets" / "app.js").write_text("window.__TODO_APP__ = '拾光清单';", encoding="utf-8")
        (dist / "assets" / "app.css").write_text("body { color: #333; }", encoding="utf-8")
        (dist / "favicon.ico").write_text("icon-bytes", encoding="utf-8")

        r = SESSION.get(server.base + "/", timeout=20)
        check(r.status_code == 200 and "text/html" in r.headers.get("content-type", ""), f"dist 出现后 / 应返回 HTML: {r.status_code} {r.headers.get('content-type')}")
        check('id="app"' in r.text and "拾光清单前端占位" in r.text, "GET / 应返回 index.html 内容")
        r = SESSION.get(server.base + "/assets/app.js", timeout=20)
        check(r.status_code == 200 and "__TODO_APP__" in r.text, f"/assets/app.js 应返回构建资源: {r.status_code}")
        check("javascript" in r.headers.get("content-type", "") or "text/plain" in r.headers.get("content-type", ""), f"JS 资源 Content-Type 异常: {r.headers.get('content-type')}")
        r = SESSION.get(server.base + "/assets/app.css", timeout=20)
        check(r.status_code == 200 and "text/css" in r.headers.get("content-type", "") and "color" in r.text, f"/assets/app.css 异常: {r.status_code} {r.headers.get('content-type')}")
        r = SESSION.get(server.base + "/favicon.ico", timeout=20)
        check(r.status_code == 200 and r.text == "icon-bytes", "dist 根目录静态文件 favicon.ico 应可访问")
        r = SESSION.get(server.base + "/index.html", timeout=20)
        check(r.status_code == 200 and 'id="app"' in r.text, "/index.html 应可直接访问")

        # API / 文档 / OpenAPI / 健康检查优先，不被静态站点遮蔽
        r = SESSION.get(server.base + "/docs", timeout=20)
        check(r.status_code == 200 and "swagger" in r.text.lower(), f"静态托管启用后 /docs 仍应正常: {r.status_code}")
        r = SESSION.get(server.base + "/redoc", timeout=20)
        check(r.status_code == 200 and "redoc" in r.text.lower(), f"静态托管启用后 /redoc 仍应正常: {r.status_code}")
        r = SESSION.get(server.base + "/openapi.json", timeout=20)
        check(r.status_code == 200 and r.json()["info"]["title"] == "拾光清单 API", f"静态托管启用后 /openapi.json 仍应正常: {r.status_code}")
        r = SESSION.get(server.base + "/health", timeout=20)
        check(r.status_code == 200 and r.json() == {"code": 200, "msg": "success", "data": {"status": "ok"}}, "静态托管启用后 /health 仍应正常")
        r = SESSION.get(server.base + "/todos", timeout=20)
        check(r.status_code == 200 and r.json()["data"] == {"items": [], "total": 0, "page": 1, "size": 10}, f"静态托管启用后 /todos 仍应返回 JSON 列表: {r.status_code} {r.text[:120]}")
        r = SESSION.post(server.base + "/todos", json={"title": "静态托管下的新待办", "tag": "学习"}, timeout=20)
        created = expect_ok(r)
        check(created["id"] == 1 and created["title"] == "静态托管下的新待办", f"静态托管启用后 POST /todos 应正常: {r.status_code}")
        r = SESSION.get(server.base + "/todos/stats", timeout=20)
        check(r.status_code == 200 and r.json()["data"]["total"] == 1, "静态托管启用后 /todos/stats 应正常")

        # 未知路径 / 缺失资源 → 统一 404 JSON；错误方法 → 405 JSON，语义与无前端时一致
        for path in ("/nope", "/assets/missing.js", "/todos/99999", "/unknown/route"):
            r = SESSION.get(server.base + path, timeout=20)
            if path == "/todos/99999":
                expect_err(r, 404, msg_exact="待办事项不存在")
            else:
                expect_err(r, 404, msg_exact="接口不存在")
        for method, path in (("put", "/todos/1"), ("delete", "/health"), ("post", "/"), ("patch", "/todos")):
            r = getattr(SESSION, method)(server.base + path, timeout=20)
            expect_err(r, 405, msg_exact="请求方法不被允许")
        # 非 GET/HEAD 的未知路径与资源路径交回后端路由：未知路由 404（不会误报 405）
        for method, path in (("post", "/nope"), ("put", "/unknown"), ("post", "/assets/app.js")):
            r = getattr(SESSION, method)(server.base + path, timeout=20)
            expect_err(r, 404, msg_exact="接口不存在")

        # 静态资源同样带 CORS 头
        r = SESSION.get(server.base + "/", headers={"Origin": "http://localhost:5173"}, timeout=20)
        check(r.headers.get("access-control-allow-origin") == "http://localhost:5173", "静态首页响应也应带 CORS 头")

        # 服务端日志中不应出现未处理异常
        logs = server.logs()
        check("Traceback" not in logs, f"静态托管测试期间不应有异常堆栈:\n{logs[-1500:]}")
    finally:
        server.stop()


def test_env_override() -> None:
    section("11. 环境变量：TODO_DB_PATH 相对路径（含空格/多级自动建目录）与 TODO_CORS_ORIGINS 覆盖")
    rel_db = Path("backend") / "data" / "_selftest_env" / "deep" / "custom db.db"
    abs_db = ROOT / rel_db
    env_dir = DATA_DIR / "_selftest_env"
    if env_dir.exists():
        shutil.rmtree(env_dir)
    server = Server(
        "env_override",
        env={
            "TODO_DB_PATH": str(rel_db),
            "TODO_CORS_ORIGINS": "http://example.test:1234, http://foo.test",
            "TODO_FRONTEND_DIST": str(TMP_DIR / "no_dist"),
        },
    )
    server.start()
    try:
        check(abs_db.is_file(), f"TODO_DB_PATH 相对路径应自动创建多级目录与数据库文件: {abs_db}")
        conn = sqlite3.connect(str(abs_db))
        try:
            cols = [row[1] for row in conn.execute("PRAGMA table_info(todos)")]
        finally:
            conn.close()
        check(cols == ["id", "title", "status", "tag", "is_deleted", "created_at", "updated_at"], f"todos 表列名/顺序应与文档一致: {cols}")
        r = SESSION.get(server.base + "/health", timeout=20)
        expect_ok(r)
        created = expect_ok(SESSION.post(server.base + "/todos", json={"title": "环境变量覆盖测试"}, timeout=20))
        check(created["id"] == 1, "自定义路径数据库应可正常读写")
        # 覆盖后的白名单生效，默认来源不再允许
        allowed = "http://example.test:1234"
        pre = SESSION.options(
            server.base + "/todos",
            headers={"Origin": allowed, "Access-Control-Request-Method": "PATCH", "Access-Control-Request-Headers": "content-type"},
            timeout=20,
        )
        check(pre.status_code == 200 and pre.headers.get("access-control-allow-origin") == allowed, f"TODO_CORS_ORIGINS 覆盖应允许 {allowed}: {pre.status_code} {dict(pre.headers)}")
        r = SESSION.get(server.base + "/todos", headers={"Origin": allowed}, timeout=20)
        check(r.headers.get("access-control-allow-origin") == allowed, "覆盖后的来源实际请求应带 ACAO")
        r = SESSION.get(server.base + "/todos", headers={"Origin": "http://localhost:5173"}, timeout=20)
        check("access-control-allow-origin" not in r.headers, "TODO_CORS_ORIGINS 覆盖后默认的 5173 来源不应再被允许")
        # 覆盖值为 "*" 时任意来源允许
        second = Server(
            "cors_star",
            env={"TODO_DB_PATH": str(DATA_DIR / "_selftest_star.db"), "TODO_CORS_ORIGINS": "*", "TODO_FRONTEND_DIST": str(TMP_DIR / "no_dist")},
        )
        second.start()
        try:
            r = SESSION.get(second.base + "/todos", headers={"Origin": "http://anywhere.example"}, timeout=20)
            check(r.headers.get("access-control-allow-origin") in ("*", "http://anywhere.example"), f"TODO_CORS_ORIGINS=* 应放开所有来源: {r.headers.get('access-control-allow-origin')!r}")
        finally:
            second.stop()
    finally:
        server.stop()


def test_500_response() -> None:
    section("12. 500 兜底：统一 JSON 信封 + 服务端日志记录堆栈")
    db_path = DATA_DIR / "_selftest_500.db"
    for suffix in ("", "-journal", "-wal", "-shm"):
        Path(str(db_path) + suffix).unlink(missing_ok=True)
    server = Server("errors_500", env={"TODO_DB_PATH": str(db_path), "TODO_FRONTEND_DIST": str(TMP_DIR / "no_dist")})
    server.start()
    try:
        expect_ok(SESSION.get(server.base + "/todos", timeout=20))
        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute("DROP TABLE todos")
            conn.commit()
        finally:
            conn.close()
        for method, path, kwargs in (
            ("get", "/todos", {}),
            ("get", "/todos/stats", {}),
            ("get", "/todos/1", {}),
            ("post", "/todos", {"json": {"title": "触发 500"}}),
            ("patch", "/todos/status", {"json": {"status": "done"}}),
            ("delete", "/todos", {"params": {"status": "all"}}),
        ):
            resp = getattr(SESSION, method)(server.base + path, timeout=20, **kwargs)
            body = expect_err(resp, 500, msg_exact="服务器内部错误，请稍后重试")
            check(set(body.keys()) == {"code", "msg", "data"} and body["data"] is None, "500 错误信封格式异常")
        # 未知路由与参数校验不依赖数据表，语义不变
        expect_err(SESSION.get(server.base + "/nope", timeout=20), 404, msg_exact="接口不存在")
        expect_err(SESSION.get(server.base + "/todos", params={"page": 0}, timeout=20), 422, field="page")
        expect_err(SESSION.put(server.base + "/todos/1", timeout=20), 405, msg_exact="请求方法不被允许")
    finally:
        server.stop()
    logs = server.logs()
    check("未处理的服务端异常" in logs, f"500 应在日志中记录「未处理的服务端异常」:\n{logs[-2000:]}")
    check("Traceback (most recent call last)" in logs, f"500 日志应包含完整堆栈:\n{logs[-2000:]}")
    check("OperationalError" in logs and "no such table" in logs, f"500 日志应包含底层异常信息:\n{logs[-2000:]}")


def test_default_settings() -> None:
    section("13. 默认配置与非法 TODO_DB_PATH：backend/data/todo.db、frontend/dist、CORS 默认值")
    env = os.environ.copy()
    for key in ("TODO_DB_PATH", "TODO_CORS_ORIGINS", "TODO_FRONTEND_DIST"):
        env.pop(key, None)
    code = (
        "import json, sys; sys.path.insert(0, 'backend'); "
        "from app.config import load_settings; s = load_settings(); "
        "print(json.dumps({'db': str(s.db_path), 'dist': str(s.frontend_dist), 'cors': list(s.cors_origins)}, ensure_ascii=False))"
    )
    out = subprocess.run([str(PYTHON), "-c", code], cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=60)
    check(out.returncode == 0, f"读取默认配置失败: {out.stderr}")
    conf = json.loads(out.stdout)
    check(conf["db"] == str(BACKEND / "data" / "todo.db"), f"默认数据库应为 backend/data/todo.db: {conf['db']}")
    check(conf["dist"] == str(ROOT / "frontend" / "dist"), f"默认前端目录应为 frontend/dist: {conf['dist']}")
    check(conf["cors"] == ["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:4173", "http://127.0.0.1:4173"], f"默认 CORS 白名单异常: {conf['cors']}")

    # TODO_DB_PATH 指向目录（不是文件路径）→ 启动失败并给出明确错误
    for bad in ("backend/data/", "backend/data"):
        env_bad = env.copy()
        env_bad["TODO_DB_PATH"] = bad
        res = subprocess.run([str(PYTHON), "-c", "import sys; sys.path.insert(0, 'backend'); import app.main"], cwd=str(ROOT), env=env_bad, capture_output=True, text=True, timeout=60)
        check(res.returncode != 0, f"TODO_DB_PATH={bad!r} 指向目录时应拒绝启动")
        check("TODO_DB_PATH 必须是 SQLite 文件路径" in (res.stderr + res.stdout), f"目录路径的错误信息应明确:\n{res.stderr[-500:]}")


def test_real_frontend_dist() -> None:
    section("14. 真实 frontend/dist：如已构建则验证静态首页、资源与 API 文档")
    real_dist = ROOT / "frontend" / "dist"
    index = real_dist / "index.html"
    if not index.is_file():
        print("  [跳过] frontend/dist/index.html 尚未生成；待前端构建后需重启/新起服务再次验证。")
        return
    db_path = DATA_DIR / "_selftest_real.db"
    for suffix in ("", "-journal", "-wal", "-shm"):
        Path(str(db_path) + suffix).unlink(missing_ok=True)
    server = Server("real_dist", env={"TODO_DB_PATH": str(db_path)})  # 不设 TODO_FRONTEND_DIST → 使用真实 frontend/dist
    server.start()
    try:
        r = SESSION.get(server.base + "/", timeout=20)
        check(r.status_code == 200 and "text/html" in r.headers.get("content-type", ""), f"真实 dist 下 / 应返回 HTML: {r.status_code} {r.headers.get('content-type')}")
        check("<html" in r.text.lower() and 'id="app"' in r.text.replace("'", '"'), "真实 dist 的 index.html 应包含挂载节点 #app")
        check("拾光清单" in r.text or "<title>" in r.text.lower(), "真实首页应包含页面标题")
        r = SESSION.get(server.base + "/docs", timeout=20)
        check(r.status_code == 200 and "swagger" in r.text.lower(), "真实 dist 下 /docs 应正常")
        r = SESSION.get(server.base + "/redoc", timeout=20)
        check(r.status_code == 200 and "redoc" in r.text.lower(), "真实 dist 下 /redoc 应正常")
        r = SESSION.get(server.base + "/openapi.json", timeout=20)
        check(r.status_code == 200 and r.json()["info"]["title"] == "拾光清单 API", "真实 dist 下 /openapi.json 应正常")
        r = SESSION.get(server.base + "/todos", timeout=20)
        check(r.status_code == 200 and r.json()["code"] == 200 and "items" in r.json()["data"], "真实 dist 下 /todos 应返回 JSON")
        r = SESSION.get(server.base + "/health", timeout=20)
        check(r.status_code == 200 and r.json()["data"] == {"status": "ok"}, "真实 dist 下 /health 应正常")
        # 找出 index.html 引用的 /assets/... 资源并验证可访问
        asset_refs = sorted(set(re.findall(r'(?:src|href)="(/assets/[^"]+)"', index.read_text(encoding="utf-8"))))
        check(bool(asset_refs), "真实 index.html 应引用 /assets/... 构建资源")
        for asset in asset_refs[:6]:
            rr = SESSION.get(server.base + asset, timeout=20)
            check(rr.status_code == 200, f"真实静态资源 {asset} 应可访问，实际 {rr.status_code}")
            check(len(rr.content) > 0, f"真实静态资源 {asset} 不应为空")
        r = SESSION.get(server.base + "/nope", timeout=20)
        expect_err(r, 404, msg_exact="接口不存在")
        r = SESSION.put(server.base + "/todos/1", timeout=20)
        expect_err(r, 405, msg_exact="请求方法不被允许")
        # 真实前端下创建一条数据，确认 API 正常
        created = expect_ok(SESSION.post(server.base + "/todos", json={"title": "真实 dist 下的自测事项", "tag": "学习"}, timeout=20))
        check(created["id"] == 1, "真实 dist 下创建待办应成功")
        print(f"  真实 dist 验证通过：index.html 引用资源 {len(asset_refs)} 个（已验证 {min(len(asset_refs), 6)} 个）")
    finally:
        server.stop()


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------


def main() -> int:
    global BASE, CURRENT_DB
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    main_db = DATA_DIR / "_selftest_main.db"
    for suffix in ("", "-journal", "-wal", "-shm"):
        Path(str(main_db) + suffix).unlink(missing_ok=True)
    CURRENT_DB = main_db
    no_dist = TMP_DIR / "no_dist"
    if no_dist.exists():
        shutil.rmtree(no_dist)

    servers: list[Server] = []
    main_server = Server(
        "main",
        env={"TODO_DB_PATH": str(main_db), "TODO_FRONTEND_DIST": str(no_dist)},
    )
    servers.append(main_server)
    main_server.start()
    BASE = main_server.base
    failed = False
    try:
        print(f"主测试服务：{main_server.base}（数据库 {main_db}）")
        test_metadata(main_server)
        test_empty_state()
        test_create()
        test_read_and_list(main_server)
        test_filters()
        test_single_update()
        test_delete_one_and_batch()
        test_error_semantics()
        test_cors_main()
        main_server.stop()

        test_dynamic_static()
        test_env_override()
        test_500_response()
        test_default_settings()
        test_real_frontend_dist()
    except Exception:
        failed = True
        traceback.print_exc()
        print("\n主测试服务日志（末尾）：")
        print(main_server.logs()[-3000:])
        raise
    finally:
        for server in servers:
            server.stop()
        SESSION.close()

    if failed:
        return 1
    # 成功：清理临时数据库与临时目录（保留 backend/data/.gitignore）
    for pattern in ("_selftest_*.db", "_selftest_*.db-*"):
        for p in DATA_DIR.glob(pattern):
            p.unlink(missing_ok=True)
    env_dir = DATA_DIR / "_selftest_env"
    if env_dir.exists():
        shutil.rmtree(env_dir)
    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)
    print(f"\n全部通过：{CHECKS} 项断言 ✅")
    return 0


if __name__ == "__main__":
    sys.exit(main())
