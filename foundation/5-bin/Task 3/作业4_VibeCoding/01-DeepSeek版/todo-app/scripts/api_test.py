#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""todo-app API 自动化测试脚本（仅依赖标准库 + requests）。

契约来源：docs/API.md（已锁定）、../需求验收清单.md（只读）。
覆盖：统一响应信封、/health、OpenAPI 与 /docs、POST /todos、GET/PATCH/DELETE 单条、
列表筛选/关键字/标签/组合/排序/分页、/todos/stats、批量状态、批量删除、逻辑删除 DB 直查。

默认模式（推荐，一条命令）：
    .venv/bin/python scripts/api_test.py
  在 scripts/.tmp/ 下创建独立临时 SQLite 与随机空闲端口，以子进程启动 uvicorn：
      .venv/bin/python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port <free>
  环境变量 TODO_DB_PATH 指向临时库（不触碰 backend/data/todo.db），轮询 /health 就绪后执行全部用例，
  结束时终止服务并清理临时库 / WAL / SHM / 服务日志。任何失败退出码非 0。

测试已运行实例：
    .venv/bin/python scripts/api_test.py --base-url http://127.0.0.1:8000
    .venv/bin/python scripts/api_test.py --base-url http://127.0.0.1:8000 --db-path backend/data/todo.db
  * 不自动启动/停止服务，不删除目标数据库文件；
  * 只创建并操作本次运行带唯一标记的数据，结束时清理本次创建的事项（--no-cleanup 可保留）；
  * 为保护已有数据，若目标实例初始已有有效事项，依赖“全量空库”的批量用例会被明确跳过；
    使用默认隔离模式或空实例即可跑满全部用例；
  * 未提供 --db-path 时跳过数据库直查断言并打印说明（提供后仍会校验逻辑删除的 DB 行）。

退出码：0 = 全部通过；1 = 存在失败用例；2 = 环境/启动/参数错误；130 = 用户中断。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

try:
    import requests
except ImportError:  # pragma: no cover
    print(
        "错误：当前 Python 环境未安装 requests。\n"
        "请使用项目虚拟环境运行：.venv/bin/python scripts/api_test.py",
        file=sys.stderr,
    )
    sys.exit(2)

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
BACKEND_DIR = ROOT / "backend"
VENV_PY = ROOT / ".venv" / "bin" / "python"
RUN_ID = uuid.uuid4().hex[:8]

TIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")
TODO_KEYS = {"id", "title", "status", "tag", "is_deleted", "created_at", "updated_at"}
UNSET = object()

# docs/API.md §2 接口总览的 10 个接口（含辅助接口 /health、/todos/stats）对应的 OpenAPI 路径/方法
REQUIRED_OPENAPI: dict[str, set[str]] = {
    "/health": {"get"},
    "/todos": {"get", "post", "delete"},
    "/todos/stats": {"get"},
    "/todos/status": {"patch"},
    "/todos/{id}": {"get", "delete"},
    "/todos/{id}/status": {"patch"},
    "/todos/{id}/tag": {"patch"},
}

GROUP_G1 = "1. 基础契约：/health、OpenAPI、/docs、统一错误格式"
GROUP_G2 = "2. 添加待办 POST /todos"
GROUP_G3 = "3. 按 id 查询 GET /todos/{id}"
GROUP_G4 = "4. 单条设置状态 PATCH /todos/{id}/status"
GROUP_G5 = "5. 设置/修改/清除标签 PATCH /todos/{id}/tag"
GROUP_G6 = "6. 单条删除（逻辑删除）DELETE /todos/{id}"
GROUP_G7 = "7. 列表、筛选、排序与分页 GET /todos"
GROUP_G8 = "8. 概览统计 GET /todos/stats"
GROUP_G9 = "9. 批量设置状态 PATCH /todos/status"
GROUP_G10 = "10. 批量删除 DELETE /todos?status=…"


# ---------------------------------------------------------------------------
# 通用小工具
# ---------------------------------------------------------------------------
def _short(value: Any, limit: int = 1600) -> str:
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, default=str)
        except Exception:
            text = repr(value)
    if len(text) > limit:
        text = text[:limit] + f"…（已截断，总长 {len(text)} 字符）"
    return text


def _has_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def _params_text(params: Optional[dict]) -> str:
    if not params:
        return ""
    return "?" + "&".join(f"{k}={v}" for k, v in params.items())


def _sleep(seconds: float = 0.03) -> None:
    time.sleep(seconds)


def log_tail(path: Path, lines: int = 40) -> str:
    try:
        content = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return f"（无法读取日志 {path}: {exc}）"
    if not content:
        return "（日志为空）"
    return "\n".join(content[-lines:])


def file_fingerprint(path: Path) -> Optional[tuple[int, str]]:
    try:
        digest = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                digest.update(chunk)
        return path.stat().st_size, digest.hexdigest()
    except OSError:
        return None


class SetupError(Exception):
    """环境/启动/参数错误（退出码 2）。"""


class CaseFailure(AssertionError):
    def __init__(
        self,
        message: str,
        *,
        expected: Any = UNSET,
        actual: Any = UNSET,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.expected = expected
        self.actual = actual


class SkipCase(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


# ---------------------------------------------------------------------------
# HTTP 客户端（记录最近请求用于失败诊断）
# ---------------------------------------------------------------------------
class Api:
    def __init__(self, base_url: str, *, verbose: bool = False, timeout: float = 15.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.verbose = verbose
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"Accept": "application/json"})
        self.last: Optional[dict[str, Any]] = None
        self.request_count = 0

    def request(
        self,
        method: str,
        path: str,
        *,
        params: Optional[dict[str, Any]] = None,
        body: Any = UNSET,
        raw_body: Optional[str] = None,
        headers: Optional[dict[str, str]] = None,
    ) -> requests.Response:
        url = self.base_url + path
        kwargs: dict[str, Any] = {"params": params, "timeout": self.timeout}
        if body is not UNSET:
            kwargs["json"] = body
        if raw_body is not None:
            kwargs["data"] = raw_body.encode("utf-8")
        if headers:
            kwargs["headers"] = headers
        started = time.perf_counter()
        self.request_count += 1
        try:
            resp = self.session.request(method, url, **kwargs)
        except requests.RequestException as exc:
            self.last = {
                "method": method,
                "path": path,
                "url": url + _params_text(params),
                "error": f"{type(exc).__name__}: {exc}",
                "status": None,
            }
            raise CaseFailure(
                f"HTTP 请求失败：{method} {path} → {type(exc).__name__}: {exc}",
                expected="服务可访问并返回 HTTP 响应",
                actual=f"{type(exc).__name__}: {exc}",
            ) from exc
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        record: dict[str, Any] = {
            "method": method,
            "path": path,
            "url": resp.url,
            "status": resp.status_code,
            "text": resp.text,
            "elapsed_ms": elapsed_ms,
        }
        if body is not UNSET:
            record["body"] = body
        if raw_body is not None:
            record["body"] = raw_body
        self.last = record
        if self.verbose:
            extra = f" body={_short(body, 300)}" if body is not UNSET else ""
            print(
                f"      → {method} {resp.url} [{resp.status_code}, {elapsed_ms:.0f}ms]"
                f"{extra}",
                flush=True,
            )
        return resp


# ---------------------------------------------------------------------------
# SQLite 直查（只读 SELECT；仅用于逻辑删除的 DB 行断言）
# ---------------------------------------------------------------------------
class DbInspector:
    def __init__(self, path: Optional[Path]) -> None:
        self.path = Path(path) if path is not None else None

    @property
    def available(self) -> bool:
        return self.path is not None

    def rows(self) -> dict[int, dict[str, Any]]:
        if self.path is None:
            raise CaseFailure("未配置数据库路径，无法执行 DB 直查", expected="--db-path", actual="None")
        conn = None
        try:
            conn = sqlite3.connect(str(self.path), timeout=8.0)
            conn.row_factory = sqlite3.Row
            cur = conn.execute("SELECT * FROM todos ORDER BY id")
            result = {int(row["id"]): dict(row) for row in cur.fetchall()}
            return result
        except sqlite3.Error as exc:
            raise CaseFailure(
                f"读取数据库失败（{self.path}）：{exc}",
                expected="可读取的 SQLite 数据库，含 todos 表（列：id,title,status,tag,is_deleted,created_at,updated_at）",
                actual=f"{type(exc).__name__}: {exc}",
            ) from exc
        finally:
            if conn is not None:
                conn.close()

    def row(self, todo_id: int) -> Optional[dict[str, Any]]:
        return self.rows().get(int(todo_id))


# ---------------------------------------------------------------------------
# 测试注册
# ---------------------------------------------------------------------------
TESTS: list[dict[str, Any]] = []


def test(
    group: str,
    name: str,
    *,
    requires_empty: bool = False,
    needs_db: bool = False,
) -> Callable[[Callable[["Suite"], None]], Callable[["Suite"], None]]:
    """注册一条用例。

    requires_empty: 目标实例初始必须没有有效事项（全量批量操作会改动所有有效数据）。
    needs_db:       需要可直接读取 SQLite（默认模式或 --base-url + --db-path）。
    """

    def deco(fn: Callable[["Suite"], None]) -> Callable[["Suite"], None]:
        TESTS.append(
            {
                "group": group,
                "name": name,
                "fn": fn,
                "requires_empty": requires_empty,
                "needs_db": needs_db,
            }
        )
        return fn

    return deco


# ---------------------------------------------------------------------------
# 测试套件：断言、夹具、数据构造
# ---------------------------------------------------------------------------
class Suite:
    def __init__(self, api: Api, db: DbInspector, *, verbose: bool = False, isolated: bool = False) -> None:
        self.api = api
        self.db = db
        self.verbose = verbose
        self.isolated = isolated
        self.created: set[int] = set()
        self._token_seq = 0
        self.baseline_count = 0
        self.can_global = False
        self.group_stats: dict[str, dict[str, int]] = {}
        self.failures: list[tuple[str, str, str]] = []
        self.skips: list[tuple[str, str, str]] = []
        self.warnings: list[str] = []
        self.passed = 0
        self.failed = 0
        self.skipped = 0
        self.started_at = 0.0

    # ---- 断言 ------------------------------------------------------------
    def fail(self, message: str, *, expected: Any = UNSET, actual: Any = UNSET) -> None:
        raise CaseFailure(message, expected=expected, actual=actual)

    def check(self, condition: bool, message: str, *, expected: Any = UNSET, actual: Any = UNSET) -> None:
        if not condition:
            raise CaseFailure(message, expected=expected, actual=actual)

    def eq(self, actual: Any, expected: Any, message: str) -> None:
        if actual != expected:
            raise CaseFailure(message, expected=expected, actual=actual)

    def warn(self, message: str) -> None:
        self.warnings.append(message)
        print(f"  WARN  {message}", flush=True)

    def skip_now(self, reason: str) -> None:
        raise SkipCase(reason)

    def _check_content_type(self, resp: requests.Response, label: str) -> None:
        raw = resp.headers.get("Content-Type", "")
        media = raw.split(";")[0].strip().lower()
        self.eq(media, "application/json", f"{label}：Content-Type 应为 application/json，实际 {raw!r}")
        match = re.search(r"charset\s*=\s*([^;\s]+)", raw, re.I)
        if match:
            self.eq(
                match.group(1).strip('"').strip("'").lower(),
                "utf-8",
                f"{label}：Content-Type 的 charset 应为 utf-8，实际 {raw!r}",
            )

    def _json_body(self, resp: requests.Response, label: str) -> Any:
        try:
            return resp.json()
        except ValueError:
            self.fail(
                f"{label}：响应体不是合法 JSON（HTTP {resp.status_code}）",
                expected="统一 JSON 信封 {code, msg, data}",
                actual=resp.text[:800],
            )

    def _envelope(self, resp: requests.Response, label: str) -> dict[str, Any]:
        self._check_content_type(resp, label)
        body = self._json_body(resp, label)
        self.check(isinstance(body, dict), f"{label}：响应应为统一 JSON 信封对象", expected="{code, msg, data}", actual=body)
        self.eq(set(body.keys()), {"code", "msg", "data"}, f"{label}：统一信封顶层字段应恰为 code / msg / data")
        self.check(type(body["code"]) is int, f"{label}：信封 code 应为整数", expected="int", actual=body["code"])
        return body

    def ok(self, resp: requests.Response, note: str = "") -> Any:
        """断言成功响应：HTTP 200 + 信封 {code:200, msg:'success', data}；返回 data。"""
        label = note or "请求"
        self.eq(
            resp.status_code,
            200,
            f"{label}：成功响应 HTTP 状态码应为 200（契约规定创建/删除等成功也一律 200，不存在 201）",
        )
        body = self._envelope(resp, label)
        self.eq(body["code"], 200, f"{label}：成功响应业务 code 应为 200")
        self.eq(body["msg"], "success", f"{label}：成功响应 msg 应固定为 'success'")
        return body["data"]

    def err(
        self,
        resp: requests.Response,
        status: int,
        *,
        msg_exact: Optional[str] = None,
        field: Any = None,
        data_null: bool = False,
        relaxed: bool = False,
        note: str = "",
    ) -> dict[str, Any]:
        """断言错误响应：HTTP == code == status、统一信封、中文 msg、422 的 errors 明细。"""
        label = note or "请求"
        self.eq(resp.status_code, status, f"{label}：HTTP 状态码应为 {status}")
        body = self._envelope(resp, label)
        self.eq(body["code"], status, f"{label}：错误响应业务 code 应与 HTTP 状态码一致（{status}）")
        msg = body["msg"]
        self.check(isinstance(msg, str) and msg.strip() != "", f"{label}：错误响应 msg 应为非空字符串", expected="中文错误提示", actual=msg)
        if msg_exact is not None:
            self.eq(msg, msg_exact, f"{label}：错误提示 msg 应与 docs/API.md 一致")
        if not relaxed:
            self.check(_has_cjk(msg), f"{label}：错误响应 msg 应为可直接展示的中文提示", expected="包含中文的错误提示", actual=msg)
        data = body["data"]
        if status == 422:
            self.check(
                isinstance(data, dict),
                f"{label}：422 的 data 应为错误明细对象 {{'errors': [...]}}",
                expected="{errors: [...]}",
                actual=data,
            )
            errors = data.get("errors")
            self.check(
                isinstance(errors, list) and len(errors) > 0,
                f"{label}：422 的 data.errors 应为非空数组",
                expected="非空 errors 数组",
                actual=data,
            )
            fields: list[str] = []
            for idx, item in enumerate(errors):
                self.check(isinstance(item, dict), f"{label}：data.errors[{idx}] 应为对象", expected="{field, message, type}", actual=item)
                for key in ("field", "message", "type"):
                    self.check(
                        key in item and isinstance(item[key], str),
                        f"{label}：data.errors[{idx}] 缺少字符串字段 {key}",
                        expected="{field, message, type}（均为字符串）",
                        actual=item,
                    )
                self.check(item["message"].strip() != "", f"{label}：data.errors[{idx}].message 不应为空", expected="非空说明", actual=item)
                self.check(item["type"].strip() != "", f"{label}：data.errors[{idx}].type 不应为空", expected="非空 type", actual=item)
                if not relaxed:
                    self.check(
                        _has_cjk(item["message"]),
                        f"{label}：data.errors[{idx}].message 应为中文说明",
                        expected="中文说明",
                        actual=item["message"],
                    )
                    raw_field = item["field"]
                    self.check(
                        raw_field != ""
                        and raw_field not in {"body", "query", "path"}
                        and not re.match(r"^(body|query|path)[.\[\]]", raw_field),
                        f"{label}：data.errors[{idx}].field 应去掉 body/query/path 前缀并直接使用字段名或查询参数名，实际 {raw_field!r}",
                        expected="字段名（如 title / status / page / id）",
                        actual=raw_field,
                    )
                fields.append(item["field"])
            if field is not None:
                required = (field,) if isinstance(field, str) else tuple(field)
                for required_field in required:
                    self.check(
                        required_field in fields,
                        f"{label}：data.errors 应指向出错字段 {required_field!r}，实际字段 {fields}",
                        expected=f"field 包含 {required_field!r}",
                        actual=fields,
                    )
        else:
            if data_null:
                self.eq(data, None, f"{label}：HTTP {status} 错误响应的 data 应为 null")
        return body

    # ---- Todo / 分页 / 统计 结构校验 --------------------------------------
    def _validate_time(self, value: Any, name: str) -> None:
        self.check(
            isinstance(value, str) and bool(TIME_RE.match(value)),
            f"{name} 应为 UTC ISO 8601 毫秒时间字符串（形如 2026-12-16T15:40:00.123Z）",
            expected="YYYY-MM-DDTHH:MM:SS.mmmZ",
            actual=value,
        )
        try:
            datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%fZ")
        except ValueError:
            self.fail(f"{name} 不是合法的时间值", expected="合法的 UTC 时间", actual=value)

    def validate_todo(self, todo: Any, label: str = "Todo") -> None:
        self.check(isinstance(todo, dict), f"{label} 应为 JSON 对象", expected="Todo 对象", actual=todo)
        self.eq(set(todo.keys()), TODO_KEYS, f"{label} 字段集合应与 docs/API.md §1.3 定义的 7 个字段一致")
        self.check(type(todo["id"]) is int and todo["id"] > 0, f"{label}.id 应为正整数", expected="正整数", actual=todo["id"])
        title = todo["title"]
        self.check(isinstance(title, str) and title.strip() != "", f"{label}.title 应为非空字符串", expected="非空 title", actual=title)
        self.eq(title, title.strip(), f"{label}.title 不应带首尾空白（写入时应已裁剪）")
        self.check(len(title) <= 200, f"{label}.title 长度不应超过 200 字符", expected="len(title) <= 200", actual=len(title))
        self.check(todo["status"] in {"pending", "done"}, f"{label}.status 只能是 pending 或 done", expected="pending|done", actual=todo["status"])
        tag = todo["tag"]
        self.check(
            tag is None or (isinstance(tag, str) and tag.strip() != ""),
            f"{label}.tag 应为 null 或非空字符串（无标签统一为 null）",
            expected="null 或非空字符串",
            actual=tag,
        )
        if isinstance(tag, str):
            self.eq(tag, tag.strip(), f"{label}.tag 不应带首尾空白")
            self.check(len(tag) <= 30, f"{label}.tag 长度不应超过 30 字符", expected="len(tag) <= 30", actual=len(tag))
        self.check(type(todo["is_deleted"]) is int and todo["is_deleted"] == 0, f"{label}.is_deleted 应恒为整数 0（所有查询只返回未删除记录）", expected="0（int）", actual=todo["is_deleted"])
        self._validate_time(todo["created_at"], f"{label}.created_at")
        self._validate_time(todo["updated_at"], f"{label}.updated_at")
        self.check(todo["created_at"] <= todo["updated_at"], f"{label}：created_at 不应晚于 updated_at", expected="created_at <= updated_at", actual=f"{todo['created_at']} / {todo['updated_at']}")

    def validate_page(self, data: Any, *, page: int, size: int) -> None:
        label = f"GET /todos data（page={page}, size={size}）"
        self.check(isinstance(data, dict), f"{label} 应为对象", expected="分页对象", actual=data)
        self.eq(set(data.keys()), {"items", "total", "page", "size"}, f"{label} 字段集合应恰为 items/total/page/size")
        total = data["total"]
        self.check(type(total) is int and total >= 0, f"{label}.total 应为非负整数", expected="非负 int", actual=total)
        self.check(type(data["page"]) is int, f"{label}.page 应为整数", expected=f"int {page}", actual=data["page"])
        self.eq(data["page"], page, f"{label}.page 应回显请求页码")
        self.check(type(data["size"]) is int, f"{label}.size 应为整数", expected=f"int {size}", actual=data["size"])
        self.eq(data["size"], size, f"{label}.size 应回显请求的每页条数")
        items = data["items"]
        self.check(isinstance(items, list), f"{label}.items 应为数组", expected="Todo[]", actual=items)
        for idx, item in enumerate(items):
            self.validate_todo(item, label=f"{label}.items[{idx}]")
        expected_len = max(0, min(size, total - (page - 1) * size))
        self.eq(len(items), expected_len, f"{label}：items 条数应与 total/page/size 一致（total={total}）")
        ids = [item["id"] for item in items]
        self.eq(len(ids), len(set(ids)), f"{label}：同一页不应出现重复 id")
        keys = [(item["created_at"], item["id"]) for item in items]
        self.eq(keys, sorted(keys, reverse=True), f"{label}：items 应按 created_at DESC、id DESC 排序（最新创建在前）")

    def validate_stats(self, data: Any) -> None:
        label = "GET /todos/stats data"
        self.check(isinstance(data, dict), f"{label} 应为对象", expected="统计对象", actual=data)
        self.eq(set(data.keys()), {"total", "pending", "done", "tags"}, f"{label} 字段集合应恰为 total/pending/done/tags")
        for key in ("total", "pending", "done"):
            self.check(type(data[key]) is int and data[key] >= 0, f"{label}.{key} 应为非负整数", expected="非负 int", actual=data[key])
        self.eq(data["pending"] + data["done"], data["total"], f"{label}：pending + done 应等于 total")
        tags = data["tags"]
        self.check(isinstance(tags, list), f"{label}.tags 应为数组", expected="[{tag, count}]", actual=tags)
        seen: set[str] = set()
        previous: Optional[tuple[int, str]] = None
        for idx, entry in enumerate(tags):
            self.check(isinstance(entry, dict), f"{label}.tags[{idx}] 应为对象", expected="{tag, count}", actual=entry)
            self.eq(set(entry.keys()), {"tag", "count"}, f"{label}.tags[{idx}] 字段集合应恰为 tag/count")
            tag, count = entry["tag"], entry["count"]
            self.check(isinstance(tag, str) and tag.strip() != "", f"{label}.tags[{idx}].tag 应为非空字符串", expected="非空 tag", actual=tag)
            self.check(type(count) is int and count > 0, f"{label}.tags[{idx}].count 应为正整数", expected="正整数", actual=count)
            self.check(tag not in seen, f"{label}.tags 中标签 {tag!r} 不应重复出现", expected="每个 tag 仅一项", actual=[x["tag"] for x in tags])
            seen.add(tag)
            sort_key = (-count, tag)
            if previous is not None:
                self.check(previous <= sort_key, f"{label}.tags 应按 count 降序、tag 升序排列", expected="count DESC, tag ASC", actual=tags)
            previous = sort_key
        self.check(len(seen) == len(tags), f"{label}.tags 条数应与去重后一致", expected=len(seen), actual=len(tags))

    # ---- 数据构造与查询辅助 ----------------------------------------------
    def token(self) -> str:
        self._token_seq += 1
        return f"QA{RUN_ID}{self._token_seq:02d}"

    def create(self, title: str, *, tag: Any = UNSET) -> dict[str, Any]:
        body: dict[str, Any] = {"title": title}
        if tag is not UNSET:
            body["tag"] = tag
        resp = self.api.request("POST", "/todos", body=body)
        data = self.ok(resp, note="POST /todos")
        if isinstance(data, dict) and type(data.get("id")) is int:
            self.created.add(data["id"])
        self.validate_todo(data, label="POST /todos data")
        return data

    def item(self, tok: str, suffix: str = "", *, tag: Any = UNSET, done: bool = False) -> dict[str, Any]:
        title = f"{tok} {suffix}" if suffix else f"{tok} 事项"
        todo = self.create(title, tag=tag)
        if done:
            todo = self.patch_status(todo["id"], "done")
        return todo

    def patch_status(self, todo_id: int, status: str) -> dict[str, Any]:
        resp = self.api.request("PATCH", f"/todos/{todo_id}/status", body={"status": status})
        data = self.ok(resp, note=f"PATCH /todos/{todo_id}/status")
        self.validate_todo(data, label="PATCH status data")
        return data

    def delete_todo(self, todo_id: int) -> dict[str, Any]:
        resp = self.api.request("DELETE", f"/todos/{todo_id}")
        data = self.ok(resp, note=f"DELETE /todos/{todo_id}")
        self.eq(data, {"id": todo_id, "deleted": 1}, f"DELETE /todos/{todo_id} 的 data 应为 {{id, deleted: 1}}")
        return data

    def reset_all(self) -> dict[str, Any]:
        """仅用于 requires_empty 用例：清空本测试创建的全部有效事项（已删除行保留在 DB）。"""
        resp = self.api.request("DELETE", "/todos", params={"status": "all"})
        data = self.ok(resp, note="DELETE /todos?status=all（重置本次测试数据）")
        self.check(isinstance(data, dict) and set(data.keys()) == {"status", "deleted"}, "批量删除 data 应仅含 status/deleted", expected={"status": "all", "deleted": "int"}, actual=data)
        self.eq(data["status"], "all", "批量删除 all 的 data.status 应为 'all'")
        self.check(type(data["deleted"]) is int and data["deleted"] >= 0, "批量删除 data.deleted 应为非负整数", expected="非负 int", actual=data["deleted"])
        return data

    def get_list(self, **params: Any) -> tuple[dict[str, Any], requests.Response]:
        clean = {k: v for k, v in params.items() if v is not None}
        resp = self.api.request("GET", "/todos", params=clean or None)
        data = self.ok(resp, note=f"GET /todos{_params_text(clean)}")
        page = clean.get("page", 1)
        size = clean.get("size", 10)
        self.validate_page(data, page=page, size=size)
        return data, resp

    def collect(self, **params: Any) -> tuple[list[dict[str, Any]], int]:
        """按 size=100 翻完所有页，返回 (全部事项, total)。"""
        params = dict(params)
        size = int(params.pop("size", 100))
        self.check(1 <= size <= 100, "collect 的 size 应在 1..100", expected="1..100", actual=size)
        collected: list[dict[str, Any]] = []
        total: Optional[int] = None
        page = 1
        while True:
            data, _ = self.get_list(page=page, size=size, **params)
            if total is None:
                total = data["total"]
            else:
                self.eq(data["total"], total, "翻页过程中 total 应保持一致")
            collected.extend(data["items"])
            if len(collected) >= total or not data["items"]:
                break
            page += 1
            if page > 5000:
                self.fail("分页收集超过 5000 页，疑似分页实现异常", expected="有限页数", actual=page)
        if total is None:
            total = 0
        self.eq(len(collected), total, "逐页收集的 items 总数应等于 total")
        ids = [item["id"] for item in collected]
        self.eq(len(ids), len(set(ids)), "逐页收集的 items 不应出现重复 id")
        return collected, total

    def get_stats(self) -> dict[str, Any]:
        resp = self.api.request("GET", "/todos/stats")
        data = self.ok(resp, note="GET /todos/stats")
        self.validate_stats(data)
        return data

    def missing_id(self) -> int:
        """返回一个当前不存在的事项 id（用于 404 断言）。"""
        if self.db.available and self.db.path is not None and self.db.path.is_file():
            try:
                rows = self.db.rows()
                return max(rows.keys(), default=0) + 1_000_000
            except CaseFailure:
                pass
        for candidate in range(2_000_000_000, 2_000_000_050):
            resp = self.api.request("GET", f"/todos/{candidate}")
            if resp.status_code == 404:
                return candidate
            if resp.status_code == 200:
                continue
            self.fail(
                f"探测不存在 id 时收到意外响应 HTTP {resp.status_code}",
                expected="404（id 不存在）",
                actual=resp.text[:500],
            )
        self.fail("无法找到不存在的 id 用于 404 测试", expected="不存在的 id", actual="2_000_000_000..2_000_000_049 全部存在")
        return -1

    @staticmethod
    def merge_stats(
        base: dict[str, Any],
        *,
        total: int = 0,
        pending: int = 0,
        done: int = 0,
        tag_deltas: Optional[dict[str, int]] = None,
    ) -> dict[str, Any]:
        counts = {entry["tag"]: entry["count"] for entry in base["tags"]}
        for tag, delta in (tag_deltas or {}).items():
            counts[tag] = counts.get(tag, 0) + delta
        tags = [{"tag": tag, "count": count} for tag, count in counts.items() if count > 0]
        tags.sort(key=lambda entry: (-entry["count"], entry["tag"]))
        return {
            "total": base["total"] + total,
            "pending": base["pending"] + pending,
            "done": base["done"] + done,
            "tags": tags,
        }

    # ---- 清理本次创建的事项（--base-url 模式）-----------------------------
    def cleanup_created(self) -> list[tuple[int, Any]]:
        leftovers: list[tuple[int, Any]] = []
        for todo_id in sorted(self.created):
            try:
                resp = self.api.request("DELETE", f"/todos/{todo_id}")
                if resp.status_code not in (200, 404):
                    leftovers.append((todo_id, resp.status_code))
            except Exception as exc:  # noqa: BLE001 - 清理尽力而为
                leftovers.append((todo_id, repr(exc)))
        return leftovers

    # ---- 运行 ------------------------------------------------------------
    def prepare(self) -> None:
        try:
            _, total = self.collect(status="all")
        except CaseFailure as exc:
            raise SetupError(f"获取初始有效事项基线失败：{exc.message}") from exc
        self.baseline_count = total
        if self.isolated and total != 0:
            raise SetupError(
                f"隔离测试库初始应有 0 条有效事项，实际 {total} 条。"
                "请检查后端是否尊重 TODO_DB_PATH，避免测试读写主库或复用旧数据。"
            )
        self.can_global = total == 0
        if self.can_global:
            print("[基线] 初始有效事项 0 条 → 全量批量用例可安全执行")
        else:
            print(
                f"[基线] 初始有效事项 {total} 条（非空实例）→ 仅操作本次创建的数据；"
                "依赖空库的全量批量用例将跳过，避免修改/删除已有数据"
            )

    def _record(self, group: str, key: str) -> None:
        self.group_stats.setdefault(group, {"passed": 0, "failed": 0, "skipped": 0})[key] += 1

    def _print_failure_detail(self, exc: CaseFailure) -> None:
        print(f"        {exc.message}")
        if exc.expected is not UNSET:
            print(f"        期望: {_short(exc.expected)}")
        if exc.actual is not UNSET:
            print(f"        实际: {_short(exc.actual)}")
        last = self.api.last
        if last:
            print(f"        最近请求: {last.get('method')} {last.get('url')}")
            if "body" in last:
                print(f"        请求体: {_short(last['body'])}")
            if last.get("error"):
                print(f"        请求异常: {last['error']}")
            elif last.get("status") is not None:
                print(f"        响应: HTTP {last['status']} {_short(last.get('text', ''))}")

    def run_all(self) -> int:
        self.started_at = time.perf_counter()
        self.prepare()
        current_group: Optional[str] = None
        for index, meta in enumerate(TESTS, 1):
            ident = f"T{index:03d}"
            group = meta["group"]
            name = meta["name"]
            if group != current_group:
                current_group = group
                print(f"\n── {group} ──", flush=True)
            self.group_stats.setdefault(group, {"passed": 0, "failed": 0, "skipped": 0})

            skip_reason: Optional[str] = None
            if meta["requires_empty"] and not self.can_global:
                skip_reason = (
                    f"目标实例初始已有 {self.baseline_count} 条有效事项，"
                    "全量批量操作会修改/删除非本次测试的数据，为保护数据跳过（默认隔离模式或空实例可执行）"
                )
            elif meta["needs_db"] and not self.db.available:
                skip_reason = "未提供 --db-path（--base-url 模式），跳过数据库直查断言"
            if skip_reason is not None:
                self.skipped += 1
                self._record(group, "skipped")
                self.skips.append((ident, name, skip_reason))
                print(f"  SKIP  {ident}  {name}\n        原因: {skip_reason}", flush=True)
                continue

            self.api.last = None
            started = time.perf_counter()
            try:
                meta["fn"](self)
            except SkipCase as exc:
                self.skipped += 1
                self._record(group, "skipped")
                self.skips.append((ident, name, exc.reason))
                print(f"  SKIP  {ident}  {name}\n        原因: {exc.reason}", flush=True)
                continue
            except CaseFailure as exc:
                elapsed = time.perf_counter() - started
                self.failed += 1
                self._record(group, "failed")
                self.failures.append((ident, name, exc.message))
                print(f"  FAIL  {ident}  {name}  ({elapsed:.2f}s)", flush=True)
                self._print_failure_detail(exc)
                continue
            except Exception as exc:  # noqa: BLE001 - 单条用例意外异常不影响其余用例
                elapsed = time.perf_counter() - started
                self.failed += 1
                self._record(group, "failed")
                message = f"未预期异常 {type(exc).__name__}: {exc}"
                self.failures.append((ident, name, message))
                print(f"  FAIL  {ident}  {name}  ({elapsed:.2f}s)", flush=True)
                print(f"        {message}")
                tb_lines = traceback.format_exc().strip().splitlines()
                for line in tb_lines[-8:]:
                    print(f"        {line}")
                continue
            elapsed = time.perf_counter() - started
            self.passed += 1
            self._record(group, "passed")
            suffix = f"  ({elapsed:.2f}s)" if self.verbose else ""
            print(f"  PASS  {ident}  {name}{suffix}", flush=True)

        elapsed = time.perf_counter() - self.started_at
        total_cases = self.passed + self.failed + self.skipped
        print("\n" + "=" * 72)
        print("测试汇总")
        print(f"  用例总数: {total_cases} | 通过: {self.passed} | 失败: {self.failed} | 跳过: {self.skipped} | 耗时: {elapsed:.2f}s")
        print("  分组统计:")
        for group, stats in self.group_stats.items():
            print(f"    - {group}: 通过 {stats['passed']} / 失败 {stats['failed']} / 跳过 {stats['skipped']}")
        if self.warnings:
            print(f"  提示（非阻塞）: {len(self.warnings)} 条")
            for warning in self.warnings:
                print(f"    - {warning}")
        if self.failures:
            print(f"  失败用例（{len(self.failures)}）:")
            for ident, name, message in self.failures:
                print(f"    - {ident} {name}: {message}")
        if self.skips:
            print(f"  跳过用例（{len(self.skips)}）:")
            for ident, name, reason in self.skips:
                print(f"    - {ident} {name}：{reason}")
        if self.failed == 0:
            print("  结果: 全部通过 ✅（退出码 0）")
        else:
            print(f"  结果: 存在 {self.failed} 个失败用例 ❌（退出码 1）")
        print("=" * 72)
        return 0 if self.failed == 0 else 1


# ---------------------------------------------------------------------------
# 隔离服务进程管理
# ---------------------------------------------------------------------------
def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def stop_process(proc: subprocess.Popen) -> None:
    """可靠终止 uvicorn 子进程（含其进程组）。"""
    if proc.poll() is not None:
        return
    try:
        if hasattr(os, "killpg"):
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        else:  # pragma: no cover
            proc.terminate()
    except (ProcessLookupError, PermissionError):
        try:
            proc.terminate()
        except ProcessLookupError:
            return
    try:
        proc.wait(timeout=8)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        if hasattr(os, "killpg"):
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        else:  # pragma: no cover
            proc.kill()
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:  # pragma: no cover
        pass


class Runner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.proc: Optional[subprocess.Popen] = None
        self.tmpdir: Optional[Path] = None
        self.log_path: Optional[Path] = None
        self.db_path: Optional[Path] = None
        self.db: Optional[DbInspector] = None
        self.api: Optional[Api] = None
        self.suite: Optional[Suite] = None
        self.external = False
        self.main_db_before: Optional[tuple[int, str]] = None
        self.port: Optional[int] = None

    # ---- 启动 ------------------------------------------------------------
    def setup(self) -> None:
        if self.args.base_url:
            self._setup_external()
        else:
            self._setup_isolated()

    def _setup_external(self) -> None:
        args = self.args
        base = args.base_url.strip().rstrip("/")
        if not re.match(r"^https?://", base):
            raise SetupError(f"--base-url 需以 http:// 或 https:// 开头，实际：{args.base_url!r}")
        self.external = True
        if args.keep_db:
            print("[提示] --base-url 模式不会删除目标实例数据或数据库文件；--keep-db 仅对默认隔离模式生效")
        if args.db_path:
            path = Path(args.db_path).expanduser()
            if not path.is_absolute():
                path = Path.cwd() / path
            path = path.resolve()
            if not path.is_file():
                raise SetupError(f"--db-path 指定的数据库文件不存在：{path}")
            self.db_path = path
            db_note = f"启用（--db-path {path}）"
        else:
            self.db_path = None
            db_note = "未启用（未提供 --db-path，将跳过依赖数据库直查的断言）"
        try:
            probe = requests.get(base + "/health", timeout=5.0)
        except requests.RequestException as exc:
            raise SetupError(f"无法连接目标实例 {base}/health：{type(exc).__name__}: {exc}") from exc
        self.api = Api(base, verbose=args.verbose)
        self.db = DbInspector(self.db_path)
        print(f"[环境] 目标实例: {base}（不自动启动/停止服务，不删除目标数据库文件）")
        print(f"[环境] DB 直查: {db_note}")
        print(f"[环境] 预检 /health: HTTP {probe.status_code}")

    def _setup_isolated(self) -> None:
        args = self.args
        if args.db_path:
            raise SetupError("--db-path 仅可与 --base-url 一起使用；默认模式会自动创建隔离临时测试库")
        if not VENV_PY.exists():
            raise SetupError(
                f"未找到项目虚拟环境解释器：{VENV_PY}\n"
                "请先按 README 创建 .venv 并安装 backend 依赖，例如：\n"
                "  python3 -m venv .venv && .venv/bin/python -m pip install -r backend/requirements.txt"
            )
        entry = BACKEND_DIR / "app" / "main.py"
        if not entry.is_file():
            raise SetupError(
                f"未找到后端入口：{entry}\n"
                "请确认后端已实现（backend/app/main.py 提供 app.main:app），或使用 --base-url 测试已运行实例。"
            )
        main_db = BACKEND_DIR / "data" / "todo.db"
        self.main_db_before = file_fingerprint(main_db)

        parent = SCRIPTS_DIR / ".tmp"
        parent.mkdir(parents=True, exist_ok=True)
        self.tmpdir = Path(tempfile.mkdtemp(prefix=f"api_test_{RUN_ID}_", dir=str(parent)))
        self.db_path = self.tmpdir / "test_todo.db"
        self.log_path = self.tmpdir / "server.log"
        self.port = find_free_port()

        env = os.environ.copy()
        env["TODO_DB_PATH"] = str(self.db_path)
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        cmd = [
            str(VENV_PY),
            "-m",
            "uvicorn",
            "app.main:app",
            "--app-dir",
            str(BACKEND_DIR),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--log-level",
            "info",
        ]
        try:
            log_fh = open(self.log_path, "w", encoding="utf-8")
        except OSError as exc:
            raise SetupError(f"无法创建服务日志文件 {self.log_path}：{exc}") from exc
        try:
            self.proc = subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            raise SetupError(f"无法启动 uvicorn 子进程（{cmd[0]}）：{exc}") from exc
        finally:
            log_fh.close()

        base = f"http://127.0.0.1:{self.port}"
        self.api = Api(base, verbose=args.verbose)
        self.db = DbInspector(self.db_path)
        print(f"[环境] 启动隔离测试服务: {base}（pid={self.proc.pid}，等待 /health 就绪，最多 {args.startup_timeout:.0f}s）")
        print(f"[环境] 临时测试库: {self.db_path}（环境变量 TODO_DB_PATH，独立于 backend/data/todo.db）")
        print(f"[环境] 服务日志: {self.log_path}")
        self._wait_ready(base, args.startup_timeout)
        print(f"[环境] 服务已就绪: {base}")

    def _wait_ready(self, base: str, timeout: float) -> None:
        assert self.proc is not None and self.log_path is not None
        deadline = time.monotonic() + timeout
        last_err = "尚未收到 /health 响应"
        while time.monotonic() < deadline:
            rc = self.proc.poll()
            if rc is not None:
                raise SetupError(
                    f"测试服务进程提前退出（exit={rc}），启动失败。\n"
                    f"启动日志尾部（{self.log_path}）:\n{log_tail(self.log_path)}"
                )
            try:
                resp = requests.get(base + "/health", timeout=1.5)
                if resp.status_code == 200:
                    try:
                        payload = resp.json()
                    except ValueError:
                        payload = None
                    if (
                        isinstance(payload, dict)
                        and payload.get("code") == 200
                        and isinstance(payload.get("data"), dict)
                        and payload["data"].get("status") == "ok"
                    ):
                        return
                    last_err = f"/health 返回 HTTP 200 但内容非预期: {resp.text[:200]}"
                else:
                    last_err = f"/health 返回 HTTP {resp.status_code}: {resp.text[:200]}"
            except requests.RequestException as exc:
                last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(0.25)
        raise SetupError(
            f"等待 /health 就绪超时（{timeout:.0f}s）。最后状态：{last_err}\n"
            f"启动日志尾部（{self.log_path}）:\n{log_tail(self.log_path)}"
        )

    # ---- 清理 ------------------------------------------------------------
    def teardown(self, exit_code: int) -> None:
        if self.proc is not None:
            pid = self.proc.pid
            stop_process(self.proc)
            self.proc = None
            print(f"[清理] 已停止测试服务进程（pid={pid}）")
        if self.external:
            if self.suite is not None and not self.args.no_cleanup:
                leftovers = self.suite.cleanup_created()
                if leftovers:
                    print(f"[清理] 注意：{len(leftovers)} 条本次创建的事项未能清理：{leftovers[:5]}")
                else:
                    print(
                        f"[清理] 已清理本次创建的事项（共创建 {len(self.suite.created)} 个 id，对仍有效的执行逻辑删除，"
                        "已删除的自动跳过）；未改动测试前已存在的数据"
                    )
            elif self.args.no_cleanup:
                print("[清理] --no-cleanup：保留本次创建的事项在目标实例中")
            return
        if self.tmpdir is None:
            return
        if self.args.keep_db:
            print(f"[保留] --keep-db：已保留临时目录（测试库 / WAL / SHM / 服务日志）：{self.tmpdir}")
            return
        target = self.tmpdir
        shutil.rmtree(target, ignore_errors=True)
        try:
            target.parent.rmdir()  # 仅当 .tmp 为空时删除
        except OSError:
            pass
        if target.exists():
            print(f"[清理] 警告：临时目录未能完全删除：{target}", file=sys.stderr)
        else:
            print(f"[清理] 已删除临时目录（测试库 / WAL / SHM / 服务日志）：{target}")
        main_db = BACKEND_DIR / "data" / "todo.db"
        after = file_fingerprint(main_db)
        if self.main_db_before is not None and after != self.main_db_before:
            print(
                "[提示] backend/data/todo.db 在测试期间发生变化（可能由其他进程写入）；"
                "本脚本使用独立临时 TODO_DB_PATH，未写入主库。"
            )

    # ---- 主流程 ----------------------------------------------------------
    def run(self) -> int:
        exit_code = 2
        print("=" * 72)
        print("todo-app API 自动化测试（scripts/api_test.py）")
        print(f"运行标识: {RUN_ID}")
        print("=" * 72)
        try:
            self.setup()
            assert self.api is not None and self.db is not None
            self.suite = Suite(self.api, self.db, verbose=self.args.verbose, isolated=not self.external)
            exit_code = self.suite.run_all()
        except SetupError as exc:
            print(f"\n[环境错误] {exc}", file=sys.stderr)
            exit_code = 2
        except KeyboardInterrupt:
            print("\n[中断] 测试被用户中断（SIGINT/SIGTERM）", file=sys.stderr)
            exit_code = 130
        except Exception:  # noqa: BLE001
            print("\n[内部错误] 测试脚本发生未预期异常：", file=sys.stderr)
            traceback.print_exc()
            exit_code = 2
        finally:
            try:
                self.teardown(exit_code)
            except Exception:  # noqa: BLE001
                print("[清理错误] 清理阶段发生异常：", file=sys.stderr)
                traceback.print_exc()
                if exit_code == 0:
                    exit_code = 2
        return exit_code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="api_test.py",
        description="todo-app 后端 API 自动化测试（requests）：默认自动启动隔离测试服务与临时 SQLite，跑完全部用例并清理。",
        epilog=(
            "示例：\n"
            "  .venv/bin/python scripts/api_test.py\n"
            "  .venv/bin/python scripts/api_test.py --base-url http://127.0.0.1:8000\n"
            "  .venv/bin/python scripts/api_test.py --base-url http://127.0.0.1:8000 --db-path backend/data/todo.db\n"
            "  .venv/bin/python scripts/api_test.py --verbose\n"
            "  .venv/bin/python scripts/api_test.py --keep-db   # 保留临时库与启动日志用于诊断\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--base-url",
        metavar="URL",
        default=None,
        help="测试已运行的实例（如 http://127.0.0.1:8000）：不自动起停服务、不删除目标数据库；批量全量用例在实例非空时会跳过",
    )
    parser.add_argument(
        "--db-path",
        metavar="PATH",
        default=None,
        help="仅与 --base-url 连用：指定目标实例使用的 SQLite 文件以启用逻辑删除的 DB 直查；不指定则跳过 DB 断言并说明",
    )
    parser.add_argument(
        "--keep-db",
        action="store_true",
        help="默认隔离模式：保留临时目录（测试库/WAL/SHM/server.log）不清理，便于诊断；路径会在结束时打印",
    )
    parser.add_argument(
        "--no-cleanup",
        action="store_true",
        help="--base-url 模式：保留本次创建的事项（默认结束时仅逻辑删除本次创建的事项，不动已有数据）",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="打印每个 HTTP 请求、响应耗时与每条用例耗时",
    )
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=45.0,
        metavar="SECONDS",
        help="默认隔离模式等待 /health 就绪的最长秒数（默认 45）",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.startup_timeout <= 0:
        print("[环境错误] --startup-timeout 必须大于 0", file=sys.stderr)
        return 2
    try:
        signal.signal(signal.SIGTERM, lambda signum, frame: (_ for _ in ()).throw(KeyboardInterrupt()))
    except (ValueError, OSError):  # pragma: no cover
        pass
    return Runner(args).run()


# ===========================================================================
# 1. 基础契约：/health、OpenAPI、/docs、统一响应与错误格式
# ===========================================================================
@test(GROUP_G1, "GET /health 返回 HTTP 200 + 统一信封 + data.status == 'ok'")
def t_health(s: Suite) -> None:
    resp = s.api.request("GET", "/health")
    data = s.ok(resp, note="GET /health")
    s.eq(data, {"status": "ok"}, "GET /health 的 data 应为 {'status': 'ok'}（含数据库可访问性检查）")


@test(GROUP_G1, "OpenAPI 含全部 10 个接口的路径与方法（含辅助接口 /health、/todos/stats）")
def t_openapi(s: Suite) -> None:
    resp = s.api.request("GET", "/openapi.json")
    s.eq(resp.status_code, 200, "GET /openapi.json 应返回 HTTP 200")
    s._check_content_type(resp, "GET /openapi.json")
    try:
        spec = resp.json()
    except ValueError:
        s.fail("GET /openapi.json 不是合法 JSON", expected="OpenAPI JSON 文档", actual=resp.text[:600])
    s.check(isinstance(spec, dict), "OpenAPI 文档应为 JSON 对象", expected="object", actual=type(spec).__name__)
    paths = spec.get("paths")
    s.check(isinstance(paths, dict) and paths, "OpenAPI 应包含非空 paths 对象", expected="paths 对象", actual=_short(spec, 500))
    http_methods = {"get", "post", "put", "patch", "delete", "options", "head"}
    missing: list[str] = []
    for path, methods in REQUIRED_OPENAPI.items():
        actual = {str(m).lower() for m in (paths.get(path) or {}).keys() if str(m).lower() in http_methods} if isinstance(paths.get(path), dict) else set()
        for method in sorted(methods):
            if method not in actual:
                missing.append(f"{method.upper()} {path}")
    s.check(
        not missing,
        f"OpenAPI 缺少必需接口：{missing}；实际 paths={sorted(paths.keys())}",
        expected={path: sorted(methods) for path, methods in sorted(REQUIRED_OPENAPI.items())},
        actual={"missing": missing, "paths": sorted(paths.keys())},
    )
    # 10 个接口必须在 /docs 中“可见并调用”：Swagger UI 由 /openapi.json 驱动，故 OpenAPI 完整即可见。


@test(GROUP_G1, "Swagger /docs 可达（200 HTML）；/redoc 仅非阻塞提示")
def t_docs(s: Suite) -> None:
    resp = s.api.request("GET", "/docs")
    s.eq(resp.status_code, 200, "GET /docs 应返回 HTTP 200")
    ctype = resp.headers.get("Content-Type", "").lower()
    s.check("text/html" in ctype, f"GET /docs 的 Content-Type 应为 HTML，实际 {ctype!r}", expected="text/html", actual=ctype)
    low = resp.text.lower()
    s.check(
        "swagger" in low or "openapi" in low,
        "GET /docs 页面应包含 Swagger UI 内容（swagger/openapi 字样）",
        expected="Swagger UI HTML",
        actual=resp.text[:300],
    )
    redoc = s.api.request("GET", "/redoc")
    if redoc.status_code == 200 and "text/html" in redoc.headers.get("Content-Type", "").lower():
        s.warn("/redoc 可达（200 HTML，非本次阻塞验收项）")
    else:
        s.warn(f"/redoc 返回 HTTP {redoc.status_code}（docs 提及但非阻塞验收项，仅提示）")


@test(GROUP_G1, "根路径 / 可达：HTML 或统一 JSON 均可，不因前端未构建误判")
def t_root(s: Suite) -> None:
    resp = s.api.request("GET", "/")
    if resp.status_code != 200:
        s.warn(f"GET / 返回 HTTP {resp.status_code}（非阻塞；/docs 与 /openapi.json 已单独阻塞验收）")
        return
    ctype = resp.headers.get("Content-Type", "").lower()
    if "text/html" in ctype:
        s.check(len(resp.text.strip()) > 0, "GET / 返回 HTML 时内容不应为空")
        s.warn("GET / 返回前端 HTML（frontend/dist 已构建）")
    else:
        s.check("application/json" in ctype, f"GET / 的 Content-Type 应为 HTML 或 JSON，实际 {ctype!r}", expected="text/html 或 application/json", actual=ctype)
        try:
            body = resp.json()
        except ValueError:
            s.fail("GET / 返回 JSON Content-Type 但响应不是合法 JSON", expected="统一 JSON 信封", actual=resp.text[:400])
        s.check(
            isinstance(body, dict) and body.get("code") == 200 and "data" in body and "msg" in body,
            "前端未构建时 GET / 应返回统一 JSON（code=200，含 msg/data）",
            expected="统一 JSON 信封",
            actual=body,
        )
        s.warn("GET / 返回 API 简介 JSON（frontend/dist 尚未构建，按契约不视为失败）")


@test(GROUP_G1, "未知路由 404 也返回统一错误信封（code=404、data=null、中文 msg）")
def t_unknown_route(s: Suite) -> None:
    resp = s.api.request("GET", f"/no-such-route-{RUN_ID}")
    s.err(resp, 404, data_null=True, note="未知路由 GET")
    resp2 = s.api.request("POST", f"/no-such-route-{RUN_ID}/sub", body={"x": 1})
    s.err(resp2, 404, data_null=True, note="未知路由 POST")


@test(GROUP_G1, "不支持的方法 405 返回统一错误信封（PUT /todos → 405 请求方法不被允许）")
def t_method_not_allowed(s: Suite) -> None:
    resp = s.api.request("PUT", "/todos", body={"title": "x"})
    s.err(resp, 405, msg_exact="请求方法不被允许", data_null=True, note="PUT /todos")
    resp2 = s.api.request("DELETE", "/health")
    s.err(resp2, 405, msg_exact="请求方法不被允许", data_null=True, note="DELETE /health")


@test(GROUP_G1, "非法 JSON 请求体返回 422 统一错误信封（data.errors 结构）")
def t_malformed_json(s: Suite) -> None:
    resp = s.api.request(
        "POST",
        "/todos",
        raw_body="{not valid json",
        headers={"Content-Type": "application/json"},
    )
    s.err(resp, 422, relaxed=True, note="POST /todos 非法 JSON 请求体")


# ===========================================================================
# 2. 添加待办 POST /todos
# ===========================================================================
@test(GROUP_G2, "添加带中文标题与标签：空白裁剪、默认 pending、HTTP 200/code 200、完整 Todo 字段")
def t_create_basic(s: Suite) -> None:
    tok = s.token()
    raw_title = f"  {tok} 整理本周读书笔记  "
    resp = s.api.request("POST", "/todos", body={"title": raw_title, "tag": "  学习  "})
    data = s.ok(resp, note="POST /todos 创建")
    s.eq(resp.status_code, 200, "创建成功也必须返回 HTTP 200（契约明确不存在 201）")
    s.validate_todo(data, label="POST /todos 创建结果 data")
    s.eq(data["title"], f"{tok} 整理本周读书笔记", "title 应去掉首尾空白后保存")
    s.eq(data["tag"], "学习", "tag 应去掉首尾空白后保存")
    s.eq(data["status"], "pending", "新建事项 status 默认应为 pending")
    s.eq(data["is_deleted"], 0, "新建事项 is_deleted 应为 0")
    s.check(type(data["id"]) is int and data["id"] > 0, "新建事项 id 应为正整数", expected="正整数", actual=data["id"])
    s.created.add(data["id"])
    if s.isolated and len(s.created) == 1:
        s.eq(data["id"], 1, "隔离库首次创建的 id 应为 1（自增从 1 开始）")
    got = s.ok(s.api.request("GET", f"/todos/{data['id']}"), note="GET 刚创建的事项")
    s.eq(got, data, "按 id 查询应返回与创建响应完全一致的 Todo")


@test(GROUP_G2, "添加不带标签的四种写法（省略/null/空串/纯空白）均保存为 null，id 递增")
def t_create_tag_variants(s: Suite) -> None:
    tok = s.token()
    ids: list[int] = []
    for label, tag in [("省略", UNSET), ("null", None), ("空串", ""), ("纯空白", "   ")]:
        data = s.create(f"{tok} 标签{label}", tag=tag)
        s.eq(data["tag"], None, f"tag 为{label}时应保存为 null")
        s.eq(data["status"], "pending", f"tag 为{label}时新建事项仍应为 pending")
        ids.append(data["id"])
    s.check(ids == sorted(ids) and len(set(ids)) == len(ids), "连续创建的 id 应严格递增且互不相同", expected="严格递增", actual=ids)


@test(GROUP_G2, "允许重复标题：同名事项均可创建并各自可查")
def t_create_duplicate_title(s: Suite) -> None:
    tok = s.token()
    title = f"{tok} 重复标题"
    a = s.create(title)
    b = s.create(title)
    s.check(a["id"] != b["id"] and b["id"] > a["id"], "重复标题应允许创建，并生成不同且递增的 id", expected="不同且递增的 id", actual=[a["id"], b["id"]])
    s.eq(a["title"], title, "第一条重复标题事项 title 应保持原值")
    s.eq(b["title"], title, "第二条重复标题事项 title 应保持原值")
    data, _ = s.get_list(keyword=title, size=100)
    s.eq(data["total"], 2, "关键字应能匹配到两条重复标题的事项")
    s.eq({item["id"] for item in data["items"]}, {a["id"], b["id"]}, "列表应同时返回两条重复标题的事项")


@test(GROUP_G2, "title 长度边界：去空白后 200 字符允许（中文按字符计），201 字符 → 422")
def t_create_title_boundaries(s: Suite) -> None:
    t200 = "a" * 200
    data = s.create("  " + t200 + "  ")
    s.eq(data["title"], t200, "title 去首尾空白后恰好 200 字符应允许创建，并保存裁剪后的值")
    s.eq(len(data["title"]), 200, "保存后的 title 长度应为 200")
    zh200 = "测" * 200
    data2 = s.create(zh200)
    s.eq(data2["title"], zh200, "200 个中文字符的 title 应允许创建（docs：200 字符）")
    s.eq(len(data2["title"]), 200, "200 个中文字符保存后长度仍应为 200")
    before = s.get_stats()
    for bad, label in [
        ("a" * 201, "201 个 ASCII 字符"),
        ("测" * 201, "201 个中文字符"),
        ("  " + "a" * 200 + "x  ", "去空白后 201 字符"),
    ]:
        resp = s.api.request("POST", "/todos", body={"title": bad})
        s.err(resp, 422, field="title", note=f"POST /todos title 超长（{label}）")
    s.eq(s.get_stats(), before, "title 超长的创建失败后不应产生新事项（统计不变）")


@test(GROUP_G2, "非法 title（缺失/空串/纯空白/非字符串）→ 422，field=title，且不新增数据")
def t_create_invalid_title(s: Suite) -> None:
    before = s.get_stats()
    cases: list[tuple[dict[str, Any], str]] = [
        ({}, "缺失 title"),
        ({"title": ""}, "空串"),
        ({"title": "   "}, "纯空格"),
        ({"title": "\t\n "}, "空白字符"),
        ({"title": 123}, "数字"),
        ({"title": None}, "null"),
        ({"title": ["x"]}, "数组"),
        ({"title": {"a": 1}}, "对象"),
    ]
    for body, label in cases:
        resp = s.api.request("POST", "/todos", body=body)
        s.err(resp, 422, field="title", note=f"POST /todos 非法 title（{label}）")
    s.eq(s.get_stats(), before, "非法 title 的创建请求不应新增数据（统计不变）")


@test(GROUP_G2, "非法 tag（超 30 字符/非字符串）→ 422，field=tag，且不新增数据")
def t_create_invalid_tag(s: Suite) -> None:
    tok = s.token()
    before = s.get_stats()
    cases: list[tuple[dict[str, Any], str]] = [
        ({"title": f"{tok} 非法tag31", "tag": "a" * 31}, "31 个 ASCII 字符"),
        ({"title": f"{tok} 非法tag中文31", "tag": "标" * 31}, "31 个中文字符"),
        ({"title": f"{tok} 非法tag数字", "tag": 123}, "数字"),
        ({"title": f"{tok} 非法tag数组", "tag": ["x"]}, "数组"),
        ({"title": f"{tok} 非法tag对象", "tag": {"a": 1}}, "对象"),
    ]
    for body, label in cases:
        resp = s.api.request("POST", "/todos", body=body)
        s.err(resp, 422, field="tag", note=f"POST /todos 非法 tag（{label}）")
    s.eq(s.get_stats(), before, "非法 tag 的创建请求不应新增数据（统计不变）")


@test(GROUP_G2, "tag 长度边界：去空白后 30 字符允许（ASCII 与中文），并保存裁剪后的值")
def t_create_tag_30_allowed(s: Suite) -> None:
    tok = s.token()
    base = f"T{tok}"
    tag30 = base + "x" * (30 - len(base))
    s.eq(len(tag30), 30, "构造的 tag 应恰好 30 字符")
    data = s.create(f"{tok} 30字符标签", tag=f"  {tag30}  ")
    s.eq(data["tag"], tag30, "tag 去首尾空白后恰好 30 字符应允许，并保存裁剪后的值")
    zh30 = "标" * 30
    data2 = s.create(f"{tok} 30中文标签", tag=zh30)
    s.eq(data2["tag"], zh30, "30 个中文字符的 tag 应允许（docs：最长 30 个字符）")


@test(GROUP_G2, "创建时多余字段（status/is_deleted/id/created_at/未知字段）→ 422 且不新增数据")
def t_create_extra_fields(s: Suite) -> None:
    tok = s.token()
    before = s.get_stats()
    cases: list[tuple[dict[str, Any], str]] = [
        ({"title": f"{tok} extra status", "status": "done"}, "status"),
        ({"title": f"{tok} extra is_deleted", "is_deleted": 1}, "is_deleted"),
        ({"title": f"{tok} extra id", "id": 999999}, "id"),
        ({"title": f"{tok} extra created_at", "created_at": "2026-01-01T00:00:00.000Z"}, "created_at"),
        ({"title": f"{tok} extra unknown", "foo": "bar"}, "foo"),
    ]
    for body, field in cases:
        resp = s.api.request("POST", "/todos", body=body)
        s.err(resp, 422, field=field, note=f"POST /todos 多余字段 {field}")
    s.eq(s.get_stats(), before, "含多余字段的创建请求不应新增数据（统计不变）")
    data, _ = s.get_list(keyword=tok, size=100)
    s.eq(data["total"], 0, "含多余字段的创建请求不应留下任何事项")
    s.eq(data["items"], [], "含多余字段的创建请求后 keyword 查询结果应为空")


# ===========================================================================
# 3. 按 id 查询 GET /todos/{id}
# ===========================================================================
@test(GROUP_G3, "按 id 查询返回完整 Todo；不存在 → 404；非正整数 id → 422（field=id）")
def t_get_by_id(s: Suite) -> None:
    tok = s.token()
    created = s.item(tok, "按id查询", tag=f"标签{tok}")
    got = s.ok(s.api.request("GET", f"/todos/{created['id']}"), note=f"GET /todos/{created['id']}")
    s.validate_todo(got, label="GET 单条 data")
    s.eq(got, created, "GET /todos/{id} 应返回与创建一致的完整 Todo（含时间字段）")
    missing = s.missing_id()
    resp = s.api.request("GET", f"/todos/{missing}")
    s.err(resp, 404, msg_exact="待办事项不存在", data_null=True, note=f"GET /todos/{missing}（不存在）")
    for raw, label in [("abc", "非数字"), ("0", "0"), ("-1", "负数"), ("1.5", "小数")]:
        resp = s.api.request("GET", f"/todos/{raw}")
        s.err(resp, 422, field="id", note=f"GET /todos/{raw}（{label} id）")


# ===========================================================================
# 4. 单条设置状态 PATCH /todos/{id}/status
# ===========================================================================
@test(GROUP_G4, "单条状态 done → done（幂等且刷新 updated_at）→ pending；其余字段保持不变")
def t_status_lifecycle(s: Suite) -> None:
    tok = s.token()
    created = s.item(tok, "状态切换", tag=f"学习{tok}")
    _sleep()
    done = s.patch_status(created["id"], "done")
    s.eq(done["status"], "done", "PATCH status=done 后 status 应为 done")
    s.eq(done["created_at"], created["created_at"], "status 更新不应改变 created_at")
    s.check(
        done["updated_at"] > created["updated_at"],
        "单条设置状态后 updated_at 应刷新（严格晚于之前）",
        expected=f"> {created['updated_at']}",
        actual=done["updated_at"],
    )
    for key in ("id", "title", "tag", "is_deleted"):
        s.eq(done[key], created[key], f"status 更新不应改变 {key}")
    _sleep()
    done2 = s.patch_status(created["id"], "done")
    s.eq(done2["status"], "done", "对已完成事项再次设为 done 应幂等成功")
    s.check(
        done2["updated_at"] > done["updated_at"],
        "幂等重复设为 done 时 updated_at 仍应刷新（docs §3.6）",
        expected=f"> {done['updated_at']}",
        actual=done2["updated_at"],
    )
    s.eq(done2["created_at"], created["created_at"], "幂等更新不应改变 created_at")
    got = s.ok(s.api.request("GET", f"/todos/{created['id']}"), note="GET 幂等更新后的事项")
    s.eq(got, done2, "GET 应返回最新状态与 updated_at")
    _sleep()
    pending = s.patch_status(created["id"], "pending")
    s.eq(pending["status"], "pending", "PATCH status=pending 后 status 应为 pending")
    s.check(
        pending["updated_at"] > done2["updated_at"],
        "done → pending 后 updated_at 应再次刷新",
        expected=f"> {done2['updated_at']}",
        actual=pending["updated_at"],
    )
    for key in ("id", "title", "tag", "is_deleted", "created_at"):
        s.eq(pending[key], created[key], f"pending 更新不应改变 {key}")
    got2 = s.ok(s.api.request("GET", f"/todos/{created['id']}"), note="GET 恢复 pending 后的事项")
    s.eq(got2, pending, "GET 应返回恢复 pending 后的 Todo")


@test(GROUP_G4, "单条状态非法值/缺失/多余字段 → 422（field 正确）且事项完全不变")
def t_status_validation(s: Suite) -> None:
    tok = s.token()
    a = s.item(tok, "状态校验", tag=f"校验{tok}")
    snap = s.ok(s.api.request("GET", f"/todos/{a['id']}"), note="GET 状态校验前快照")
    before = s.get_stats()
    cases: list[tuple[dict[str, Any], str, str]] = [
        ({}, "缺失 status", "status"),
        ({"status": "all"}, "all", "status"),
        ({"status": "abc"}, "abc", "status"),
        ({"status": "DONE"}, "大写 DONE", "status"),
        ({"status": "PENDING"}, "大写 PENDING", "status"),
        ({"status": 123}, "数字", "status"),
        ({"status": None}, "null", "status"),
        ({"status": "done", "force": True}, "多余字段 force", "force"),
        ({"status": "done", "updated_at": "x"}, "多余字段 updated_at", "updated_at"),
    ]
    for body, label, field in cases:
        resp = s.api.request("PATCH", f"/todos/{a['id']}/status", body=body)
        s.err(resp, 422, field=field, note=f"PATCH status 非法请求体（{label}）")
    after = s.ok(s.api.request("GET", f"/todos/{a['id']}"), note="GET 非法请求后的事项")
    s.eq(after, snap, "非法 status 请求不应修改事项任何字段（含 updated_at）")
    s.eq(s.get_stats(), before, "非法 status 请求不应影响统计")


@test(GROUP_G4, "单条状态：非法 id → 422（field=id）；不存在 id → 404")
def t_status_invalid_or_missing_id(s: Suite) -> None:
    for raw in ["abc", "0", "-1"]:
        resp = s.api.request("PATCH", f"/todos/{raw}/status", body={"status": "done"})
        s.err(resp, 422, field="id", note=f"PATCH /todos/{raw}/status（非法 id）")
    missing = s.missing_id()
    resp = s.api.request("PATCH", f"/todos/{missing}/status", body={"status": "done"})
    s.err(resp, 404, msg_exact="待办事项不存在", data_null=True, note=f"PATCH /todos/{missing}/status（不存在）")


# ===========================================================================
# 5. 标签 PATCH /todos/{id}/tag
# ===========================================================================
@test(GROUP_G5, "标签设置/修改/清空（null、空串、纯空白）：裁剪、updated_at 刷新、其余字段不变")
def t_tag_lifecycle(s: Suite) -> None:
    tok = s.token()
    created = s.item(tok, "标签生命周期")
    t1, t2, t3, t4 = f"学习{tok}", f"紧急{tok}", f"生活{tok}", f"工作{tok}"
    steps: list[tuple[Any, Optional[str], str]] = [
        (f"  {t1}  ", t1, "设置标签（含首尾空白裁剪）"),
        (t2, t2, "修改标签"),
        (None, None, "tag=null 清除标签"),
        (t3, t3, "重新设置标签"),
        ("", None, "tag=空串清除标签"),
        (t4, t4, "再次设置标签"),
        ("   ", None, "tag=纯空白清除标签"),
    ]
    previous = created
    for body_tag, expected_tag, label in steps:
        _sleep()
        resp = s.api.request("PATCH", f"/todos/{created['id']}/tag", body={"tag": body_tag})
        data = s.ok(resp, note=f"PATCH /todos/{created['id']}/tag {label}")
        s.validate_todo(data, label=f"tag 更新（{label}）结果")
        s.eq(data["tag"], expected_tag, f"{label}：tag 应为 {expected_tag!r}")
        s.check(
            data["updated_at"] > previous["updated_at"],
            f"{label}：updated_at 应刷新（严格晚于上一次）",
            expected=f"> {previous['updated_at']}",
            actual=data["updated_at"],
        )
        for key in ("id", "title", "status", "created_at", "is_deleted"):
            s.eq(data[key], created[key], f"{label}：不应改变 {key}")
        got = s.ok(s.api.request("GET", f"/todos/{created['id']}"), note=f"GET {label} 后的事项")
        s.eq(got, data, f"{label}：GET 应返回更新后的完整 Todo")
        previous = data


@test(GROUP_G5, "允许给已完成的有效事项修改标签，status 保持 done")
def t_tag_on_done_item(s: Suite) -> None:
    tok = s.token()
    a = s.item(tok, "已完成事项改标签")
    done = s.patch_status(a["id"], "done")
    snap = s.ok(s.api.request("GET", f"/todos/{a['id']}"), note="GET 已完成事项快照")
    s.eq(snap, done, "快照应为 done 状态")
    _sleep()
    new_tag = f"完成{tok}"
    resp = s.api.request("PATCH", f"/todos/{a['id']}/tag", body={"tag": new_tag})
    data = s.ok(resp, note="PATCH 已完成事项 tag")
    s.eq(data["tag"], new_tag, "已完成事项应允许打标签")
    s.eq(data["status"], "done", "修改标签不应改变 status（仍为 done）")
    s.check(data["updated_at"] > snap["updated_at"], "修改已完成事项标签后 updated_at 应刷新", expected=f"> {snap['updated_at']}", actual=data["updated_at"])
    got = s.ok(s.api.request("GET", f"/todos/{a['id']}"), note="GET 改标签后的已完成事项")
    s.eq(got, data, "GET 应返回修改标签后的完整 Todo")


@test(GROUP_G5, "标签长度边界：30 字符允许（含裁剪），31 字符 → 422 且不改变已有标签")
def t_tag_boundaries(s: Suite) -> None:
    tok = s.token()
    a = s.item(tok, "标签长度边界")
    base = f"T{tok}"
    tag30 = base + "x" * (30 - len(base))
    s.eq(len(tag30), 30, "构造的 tag 应恰好 30 字符")
    _sleep()
    resp = s.api.request("PATCH", f"/todos/{a['id']}/tag", body={"tag": f"  {tag30}  "})
    data = s.ok(resp, note="PATCH tag 30 字符")
    s.eq(data["tag"], tag30, "tag 去空白后 30 字符应允许，并保存裁剪后的值")
    s.eq(len(data["tag"]), 30, "保存后的 tag 长度应为 30")
    snap = s.ok(s.api.request("GET", f"/todos/{a['id']}"), note="GET 30 字符标签后快照")
    for bad, label in [("a" * 31, "31 个 ASCII 字符"), ("标" * 31, "31 个中文字符")]:
        resp = s.api.request("PATCH", f"/todos/{a['id']}/tag", body={"tag": bad})
        s.err(resp, 422, field="tag", note=f"PATCH tag 超长（{label}）")
        got = s.ok(s.api.request("GET", f"/todos/{a['id']}"), note=f"GET {label} 超长失败后的事项")
        s.eq(got, snap, f"{label} 超长 tag 更新失败后事项不应改变（tag/updated_at 均保持）")
    _sleep()
    zh30 = "标" * 30
    resp = s.api.request("PATCH", f"/todos/{a['id']}/tag", body={"tag": zh30})
    data2 = s.ok(resp, note="PATCH tag 30 个中文字符")
    s.eq(data2["tag"], zh30, "30 个中文字符的 tag 应允许")
    s.eq(len(data2["tag"]), 30, "保存后的中文 tag 长度应为 30")
    s.check(data2["updated_at"] > snap["updated_at"], "30 字符中文 tag 更新后 updated_at 应刷新", expected=f"> {snap['updated_at']}", actual=data2["updated_at"])


@test(GROUP_G5, "标签校验：缺字段/非字符串/多余字段 → 422（field 正确）且事项完全不变")
def t_tag_validation(s: Suite) -> None:
    tok = s.token()
    original = f"原{tok}"
    a = s.item(tok, "标签校验", tag=original)
    snap = s.ok(s.api.request("GET", f"/todos/{a['id']}"), note="GET 标签校验前快照")
    s.eq(snap["tag"], original, "初始 tag 应为原标签")
    before = s.get_stats()
    cases: list[tuple[dict[str, Any], str, str]] = [
        ({}, "缺失 tag", "tag"),
        ({"tag": 123}, "数字", "tag"),
        ({"tag": ["x"]}, "数组", "tag"),
        ({"tag": {"a": 1}}, "对象", "tag"),
        ({"tag": "ok", "extra": "x"}, "多余字段 extra", "extra"),
        ({"tag": "ok", "status": "done"}, "多余字段 status", "status"),
    ]
    for body, label, field in cases:
        resp = s.api.request("PATCH", f"/todos/{a['id']}/tag", body=body)
        s.err(resp, 422, field=field, note=f"PATCH tag 非法请求体（{label}）")
    after = s.ok(s.api.request("GET", f"/todos/{a['id']}"), note="GET 非法标签请求后的事项")
    s.eq(after, snap, "非法 tag 请求不应修改事项任何字段（含 updated_at）")
    s.eq(s.get_stats(), before, "非法 tag 请求不应影响统计")


@test(GROUP_G5, "标签：非法 id → 422（field=id）；不存在 id → 404")
def t_tag_invalid_or_missing_id(s: Suite) -> None:
    for raw in ["abc", "0", "-1"]:
        resp = s.api.request("PATCH", f"/todos/{raw}/tag", body={"tag": "x"})
        s.err(resp, 422, field="id", note=f"PATCH /todos/{raw}/tag（非法 id）")
    missing = s.missing_id()
    resp = s.api.request("PATCH", f"/todos/{missing}/tag", body={"tag": "x"})
    s.err(resp, 404, msg_exact="待办事项不存在", data_null=True, note=f"PATCH /todos/{missing}/tag（不存在）")


# ===========================================================================
# 6. 单条删除 DELETE /todos/{id}
# ===========================================================================
@test(GROUP_G6, "单条删除返回 deleted=1；之后 GET/PATCH 状态/PATCH 标签/DELETE 全 404；列表与统计排除且不误伤他人")
def t_delete_single_api(s: Suite) -> None:
    tok = s.token()
    tag_a, tag_b = f"删除A{tok}", f"保留B{tok}"
    before = s.get_stats()
    a = s.item(tok, "待删除事项", tag=tag_a)
    b = s.item(tok, "保留事项", tag=tag_b)
    mid = s.get_stats()
    s.eq(mid["total"], before["total"] + 2, "创建两条后统计 total 应 +2")
    s.eq(mid["pending"], before["pending"] + 2, "创建两条 pending 后统计 pending 应 +2")
    _sleep()
    resp = s.api.request("DELETE", f"/todos/{a['id']}")
    data = s.ok(resp, note=f"DELETE /todos/{a['id']}")
    s.eq(data, {"id": a["id"], "deleted": 1}, "单条删除 data 应恰为 {'id': id, 'deleted': 1}")
    s.err(
        s.api.request("GET", f"/todos/{a['id']}"),
        404,
        msg_exact="待办事项不存在",
        data_null=True,
        note="删除后 GET 已删除事项",
    )
    s.err(
        s.api.request("PATCH", f"/todos/{a['id']}/status", body={"status": "done"}),
        404,
        msg_exact="待办事项不存在",
        data_null=True,
        note="删除后 PATCH status 已删除事项",
    )
    s.err(
        s.api.request("PATCH", f"/todos/{a['id']}/tag", body={"tag": "x"}),
        404,
        msg_exact="待办事项不存在",
        data_null=True,
        note="删除后 PATCH tag 已删除事项",
    )
    s.err(
        s.api.request("DELETE", f"/todos/{a['id']}"),
        404,
        msg_exact="待办事项不存在",
        data_null=True,
        note="重复 DELETE 已删除事项",
    )
    got_b = s.ok(s.api.request("GET", f"/todos/{b['id']}"), note="GET 未被删除的 B")
    s.eq(got_b, b, "删除 A 不应影响 B 的任何字段（含 updated_at）")
    for status, expected_ids, label in [
        ("all", [b["id"]], "all"),
        ("pending", [b["id"]], "pending"),
        ("done", [], "done"),
    ]:
        page, _ = s.get_list(keyword=tok, status=status, size=100)
        s.eq(page["total"], len(expected_ids), f"删除后 keyword+status={label} 的 total 应为 {len(expected_ids)}（已删除 A 被排除）")
        s.eq([item["id"] for item in page["items"]], expected_ids, f"删除后 keyword+status={label} 的 items 应只含未删除事项")
    page_all, _ = s.get_list(keyword=tok, size=100)
    s.eq(page_all["total"], 1, "删除后按 keyword 查全部应只剩 1 条")
    s.eq(page_all["items"], [b], "列表中保留的 B 应与创建时完全一致（未受影响）")
    page_tag_a, _ = s.get_list(tag=tag_a, size=100)
    s.eq(page_tag_a["total"], 0, "按已删除事项的标签筛选应为空（逻辑删除项不参与查询）")
    s.eq(page_tag_a["items"], [], "按已删除事项的标签筛选 items 应为空数组")
    expected_after = s.merge_stats(mid, total=-1, pending=-1, tag_deltas={tag_a: -1})
    s.eq(s.get_stats(), expected_after, "删除后统计应排除已删除事项：total/pending 各 -1，tag A 消失，tag B 保留")


@test(
    GROUP_G6,
    "单条删除 DB 直查：行保留、is_deleted=1、title/status/tag/created_at 保留、updated_at 刷新；失败操作后行不变",
    needs_db=True,
)
def t_delete_single_db(s: Suite) -> None:
    tok = s.token()
    tag = f"数据库{tok}"
    a = s.item(tok, "数据库校验删除", tag=tag)
    rows0 = s.db.rows()
    s.check(a["id"] in rows0, f"新事项 id={a['id']} 应已写入 todos 表", expected="DB 中存在该行", actual=sorted(rows0.keys()))
    snap = dict(rows0[a["id"]])
    s.eq(snap["is_deleted"], 0, "删除前 DB 行 is_deleted 应为整数 0")
    s.check(type(snap["is_deleted"]) is int, "DB 中 is_deleted 应以整数存储", expected="int 0", actual=snap["is_deleted"])
    for key in ("id", "title", "status", "tag", "created_at"):
        s.eq(snap[key], a[key], f"删除前 DB 行 {key} 应与创建响应一致")
    _sleep()
    resp = s.api.request("DELETE", f"/todos/{a['id']}")
    data = s.ok(resp, note=f"DELETE /todos/{a['id']}")
    s.eq(data, {"id": a["id"], "deleted": 1}, "单条删除 data 应为 {'id': id, 'deleted': 1}")
    rows1 = s.db.rows()
    s.eq(set(rows1.keys()), set(rows0.keys()), "逻辑删除后 DB 主键集合不应变化（不得物理删除行）")
    row1 = dict(rows1[a["id"]])
    s.eq(row1["is_deleted"], 1, "逻辑删除后 DB 行应保留且 is_deleted=1")
    s.check(type(row1["is_deleted"]) is int, "DB 中 is_deleted 应为整数 1", expected="int 1", actual=row1["is_deleted"])
    for key in ("id", "title", "status", "tag", "created_at"):
        s.eq(row1[key], snap[key], f"逻辑删除后 DB 行 {key} 应保留原值（仅 is_deleted/updated_at 变化）")
    s.check(
        row1["updated_at"] != snap["updated_at"],
        "逻辑删除应刷新 DB 行的 updated_at（docs §3.8）",
        expected=f"!= {snap['updated_at']}",
        actual=row1["updated_at"],
    )
    # 对已删除行执行 GET / PATCH status / PATCH tag / DELETE：全部 404 且 DB 行完全不变
    failed_ops = [
        ("GET 已删除行", s.api.request("GET", f"/todos/{a['id']}")),
        ("PATCH status 已删除行", s.api.request("PATCH", f"/todos/{a['id']}/status", body={"status": "done"})),
        ("PATCH tag 已删除行", s.api.request("PATCH", f"/todos/{a['id']}/tag", body={"tag": "should-not-write"})),
        ("DELETE 已删除行", s.api.request("DELETE", f"/todos/{a['id']}")),
    ]
    for label, r in failed_ops:
        s.err(r, 404, msg_exact="待办事项不存在", data_null=True, note=label)
    rows2 = s.db.rows()
    s.eq(rows2, rows1, "对已删除记录执行 GET/PATCH status/PATCH tag/DELETE 全部失败后，DB 行应完全不变（含 updated_at/is_deleted/tag/status）")


@test(GROUP_G6, "单条删除：非法 id → 422（field=id）；不存在 id → 404")
def t_delete_invalid_or_missing_id(s: Suite) -> None:
    for raw in ["abc", "0", "-1"]:
        resp = s.api.request("DELETE", f"/todos/{raw}")
        s.err(resp, 422, field="id", note=f"DELETE /todos/{raw}（非法 id）")
    missing = s.missing_id()
    resp = s.api.request("DELETE", f"/todos/{missing}")
    s.err(resp, 404, msg_exact="待办事项不存在", data_null=True, note=f"DELETE /todos/{missing}（不存在）")


# ===========================================================================
# 7. 列表、筛选、排序与分页 GET /todos
# ===========================================================================
@test(GROUP_G7, "列表默认参数：page=1/size=10/status=all，按 created_at DESC、id DESC 排序（最新创建在前）")
def t_list_defaults(s: Suite) -> None:
    tok = s.token()
    todos = [s.item(tok, f"默认参数{i:02d}", done=(i % 4 == 0)) for i in range(12)]
    created_ids = [t["id"] for t in todos]
    expected = list(reversed(created_ids))
    data, _ = s.get_list(keyword=tok)
    s.eq(data["total"], 12, "keyword 过滤后 total 应为 12")
    s.eq(data["page"], 1, "未传 page 应默认回显 1")
    s.eq(data["size"], 10, "未传 size 应默认回显 10")
    s.eq(len(data["items"]), 10, "默认每页 10 条，12 条数据第一页应有 10 条")
    s.eq([t["id"] for t in data["items"]], expected[:10], "默认列表第一页应按 created_at DESC、id DESC（最新创建在前）")
    # 未传 status 等价于 status=all（无 keyword 的全局默认）
    d_default, _ = s.get_list()
    d_all, _ = s.get_list(status="all", page=1, size=10)
    d_all_total, _ = s.get_list(status="all", page=1, size=1)
    s.eq(d_default["page"], 1, "全局默认列表 page 应为 1")
    s.eq(d_default["size"], 10, "全局默认列表 size 应为 10")
    s.eq(d_default["total"], d_all_total["total"], "未传 status 的 total 应等于 status=all 的 total（默认 all）")
    s.eq(d_default["items"], d_all["items"], "未传 status 的 items 应与 status=all 完全一致（含顺序与字段）")
    # 全部 12 条排序
    full, _ = s.get_list(keyword=tok, page=1, size=100)
    s.eq(full["total"], 12, "size=100 时 keyword 过滤后 total 应为 12")
    s.eq([t["id"] for t in full["items"]], expected, "完整列表应按创建时间倒序、id 倒序排列（新创建的在前）")
    keys = [(t["created_at"], t["id"]) for t in full["items"]]
    s.eq(keys, sorted(keys, reverse=True), "排序键应为 (created_at DESC, id DESC)")
    s.eq(len({t["id"] for t in full["items"]}), 12, "完整列表应包含 12 条互不重复的事项")


@test(GROUP_G7, "状态筛选：默认/all 含全部，done 仅已完成，pending 仅待办；结果按状态过滤且排序正确")
def t_list_status_filters(s: Suite) -> None:
    tok = s.token()
    pending = [s.item(tok, f"待办{i}") for i in range(3)]
    done = [s.item(tok, f"完成{i}", done=True) for i in range(2)]
    all_ids = [t["id"] for t in pending + done][::-1]
    data, _ = s.get_list(keyword=tok, size=100)
    s.eq(data["total"], 5, "不传 status 时应包含 pending 与 done 全部 5 条")
    s.eq([t["id"] for t in data["items"]], all_ids, "不传 status 时排序应为 created_at DESC、id DESC")
    data_all, _ = s.get_list(keyword=tok, status="all", size=100)
    s.eq(data_all["total"], 5, "status=all 应返回全部 5 条有效事项")
    s.eq([t["id"] for t in data_all["items"]], all_ids, "status=all 的 items 与默认一致")
    data_pending, _ = s.get_list(keyword=tok, status="pending", size=100)
    s.eq(data_pending["total"], 3, "status=pending 的 total 应为 3")
    s.eq([t["id"] for t in data_pending["items"]], [t["id"] for t in pending][::-1], "status=pending 应仅返回 3 条待办且最新在前")
    s.check(all(t["status"] == "pending" for t in data_pending["items"]), "status=pending 返回的每条事项 status 均应为 pending", expected="全部 pending", actual=[t["status"] for t in data_pending["items"]])
    data_done, _ = s.get_list(keyword=tok, status="done", size=100)
    s.eq(data_done["total"], 2, "status=done 的 total 应为 2")
    s.eq([t["id"] for t in data_done["items"]], [t["id"] for t in done][::-1], "status=done 应仅返回 2 条已完成且最新在前")
    s.check(all(t["status"] == "done" for t in data_done["items"]), "status=done 返回的每条事项 status 均应为 done", expected="全部 done", actual=[t["status"] for t in data_done["items"]])


@test(GROUP_G7, "非法 status（abc/DONE/其他）→ 422（field=status）")
def t_list_status_invalid(s: Suite) -> None:
    for bad in ["abc", "DONE", "Done", "donee", "pendingx", "all2", "1"]:
        resp = s.api.request("GET", "/todos", params={"status": bad})
        s.err(resp, 422, field="status", note=f"GET /todos?status={bad}")


@test(GROUP_G7, "关键字：中文子串、ASCII 不区分大小写、首尾空白忽略；keyword 只匹配 title 不匹配 tag")
def t_list_keyword(s: Suite) -> None:
    tok = s.token()
    a = s.item(tok, "读书笔记整理")
    b = s.item(tok, "Read API Docs")
    c = s.item(tok, "read api guide")
    d = s.item(tok, "其他事项")
    data, _ = s.get_list(keyword=f"{tok} 读书", size=100)
    s.eq(data["total"], 1, "中文关键字子串应匹配到 1 条")
    s.eq([t["id"] for t in data["items"]], [a["id"]], "中文关键字应命中“读书笔记整理”")
    data, _ = s.get_list(keyword=f"{tok} read api", size=100)
    s.eq(data["total"], 2, "ASCII 关键字应不区分大小写（命中 Read API Docs 与 read api guide）")
    s.eq({t["id"] for t in data["items"]}, {b["id"], c["id"]}, "不区分大小写应同时命中大小写不同的两条")
    data, _ = s.get_list(keyword=f"{tok} READ API DOCS", size=100)
    s.eq(data["total"], 1, "大写关键字应能匹配大小写混合的标题")
    s.eq([t["id"] for t in data["items"]], [b["id"]], "大写关键字应仅命中 Read API Docs")
    data, _ = s.get_list(keyword=f"  {tok} 读书  ", size=100)
    s.eq(data["total"], 1, "keyword 首尾空白应被忽略后仍能匹配")
    s.eq([t["id"] for t in data["items"]], [a["id"]], "带首尾空白的 keyword 应命中“读书笔记整理”")
    data, _ = s.get_list(keyword=tok, size=100)
    s.eq(data["total"], 4, "keyword=唯一标记应匹配本次创建的 4 条")
    s.eq({t["id"] for t in data["items"]}, {a["id"], b["id"], c["id"], d["id"]}, "keyword=唯一标记应命中全部 4 条")
    # keyword 只匹配 title，不匹配 tag
    tok2 = s.token()
    tag = f"标签词{tok2}"
    e = s.item(tok2, "标题不含那个词", tag=tag)
    data, _ = s.get_list(keyword=f"{tok2} 标签词", size=100)
    s.eq(data["total"], 0, "keyword 只匹配 title，不应匹配 tag：标题不含“标签词”时应无结果")
    s.eq(data["items"], [], "keyword 不应匹配 tag 的 items 应为空")
    data, _ = s.get_list(tag=tag, size=100)
    s.eq(data["total"], 1, "按 tag 精确筛选应能找到该事项")
    s.eq([t["id"] for t in data["items"]], [e["id"]], "tag 筛选应命中该事项")


@test(GROUP_G7, "关键字中的 % 与 _ 按字面量匹配，不作为 SQL 通配符（也不因通配符扩大结果）")
def t_list_keyword_wildcards(s: Suite) -> None:
    tok = s.token()
    t1 = s.item(tok, "%进度50完成")
    t2 = s.item(tok, "X进度50完成")
    t3 = s.item(tok, "_前缀a_b")
    t3b = s.item(tok, "a_b")
    t4 = s.item(tok, "Y前缀axb")
    t4b = s.item(tok, "axb")
    normal = s.item(tok, "普通")

    def one(keyword: str, expected_ids: list[int], label: str) -> None:
        data, _ = s.get_list(keyword=keyword, size=100)
        s.eq(data["total"], len(expected_ids), f"{label}：total 应为 {len(expected_ids)}（%/_ 均按字面量匹配）")
        s.eq({t["id"] for t in data["items"]}, set(expected_ids), f"{label}：命中的事项集合应正确")

    one(f"{tok} %", [t1["id"]], "keyword 单独 % 按字面量匹配，不得作为通配符匹配全部事项")
    one(f"{tok} %进度", [t1["id"]], "keyword 含字面量 %（不得当作通配符匹配 X进度50完成）")
    one(f"{tok} X进度", [t2["id"]], "不含 % 的对照标题应只按字面量匹配")
    one(f"{tok} _", [t3["id"]], "keyword 单独 _ 按字面量匹配，不得作为通配符匹配全部事项")
    one(f"{tok} _前缀", [t3["id"]], "keyword 含字面量 _（不得匹配 Y前缀axb）")
    one(f"{tok} a_b", [t3b["id"]], "keyword 含字面量 _（完整短语 a_b，不得匹配 axb）")
    one(f"{tok} a_", [t3b["id"]], "keyword 含字面量 _（前缀 a_，不得匹配 axb）")
    all_ids = {t["id"] for t in (t1, t2, t3, t3b, t4, t4b, normal)}
    s.eq(len(all_ids), 7, "测试数据应包含 % 与 _ 的对照项及普通事项共 7 条")


@test(GROUP_G7, "关键字空串/纯空白视为未传；无匹配时返回 total=0、items=[] 且分页字段回显")
def t_list_keyword_empty_and_nomatch(s: Suite) -> None:
    tok = s.token()
    s.item(tok, "空关键字A")
    s.item(tok, "空关键字B")
    scoped, _ = s.get_list(keyword=tok, size=100)
    s.eq(scoped["total"], 2, "keyword=唯一标记应命中 2 条")
    base, _ = s.get_list(size=100)
    for keyword, label in [("", "空串"), ("   ", "纯空白")]:
        data, _ = s.get_list(keyword=keyword, size=100)
        s.eq(data["total"], base["total"], f"keyword={label} 应视为未传（total 与不传 keyword 一致）")
        s.eq(data["page"], 1, f"keyword={label} 时 page 应默认 1")
        s.eq(data["size"], 100, f"keyword={label} 时 size 应回显 100")
        s.eq([t["id"] for t in data["items"]], [t["id"] for t in base["items"]], f"keyword={label} 的 items 应与不传 keyword 完全一致")
    for keyword, label in [
        (f"{tok} 绝对不存在的关键字zzz", "带唯一标记但无匹配"),
        (f"ZZZ不存在的关键字{RUN_ID}ZZZ", "全局无匹配"),
    ]:
        data, _ = s.get_list(keyword=keyword)
        s.eq(data["total"], 0, f"无匹配关键字（{label}）：total 应为 0")
        s.eq(data["items"], [], f"无匹配关键字（{label}）：items 应为空数组")
        s.eq(data["page"], 1, f"无匹配关键字（{label}）：page 应默认回显 1")
        s.eq(data["size"], 10, f"无匹配关键字（{label}）：size 应默认回显 10")


@test(GROUP_G7, "keyword 长度边界：100 字符允许（ASCII/中文），101 字符 → 422（field=keyword）")
def t_list_keyword_length(s: Suite) -> None:
    data, _ = s.get_list(keyword="k" * 100, size=100)
    s.check(isinstance(data["items"], list), "100 字符 ASCII keyword 应返回正常分页结果")
    data, _ = s.get_list(keyword="测" * 100, size=100)
    s.check(isinstance(data["items"], list), "100 字符中文 keyword 应返回正常分页结果")
    for bad, label in [("k" * 101, "101 个 ASCII 字符"), ("测" * 101, "101 个中文字符")]:
        resp = s.api.request("GET", "/todos", params={"keyword": bad})
        s.err(resp, 422, field="keyword", note=f"GET /todos keyword 超长（{label}）")


@test(GROUP_G7, "标签筛选：精确匹配（不做子串）、查询值去首尾空白后匹配；可与 keyword 组合")
def t_list_tag_exact(s: Suite) -> None:
    tok = s.token()
    t_a, t_b = f"学习{tok}", f"工作{tok}"
    t_a2 = t_a + "计划"
    a1 = s.item(tok, "标签A1", tag=t_a)
    a2 = s.item(tok, "标签A2", tag=t_a)
    b = s.item(tok, "标签B", tag=t_b)
    ab = s.item(tok, "标签A计划", tag=t_a2)
    s.item(tok, "无标签")
    data, _ = s.get_list(tag=t_a, size=100)
    s.eq(data["total"], 2, "按标签精确筛选 total 应为 2（不应命中 标签A计划）")
    s.eq([t["id"] for t in data["items"]], [a2["id"], a1["id"]], "标签筛选结果应按最新创建在前排序")
    s.eq([t["tag"] for t in data["items"]], [t_a, t_a], "标签筛选结果每条 tag 应为精确匹配的标签")
    data, _ = s.get_list(tag=t_b, size=100)
    s.eq(data["total"], 1, "按标签 B 筛选 total 应为 1")
    s.eq([t["id"] for t in data["items"]], [b["id"]], "按标签 B 筛选应仅命中标签 B 的事项")
    data, _ = s.get_list(tag=t_a2, size=100)
    s.eq(data["total"], 1, "标签应精确匹配：查询 标签A计划 只命中标签为 标签A计划 的事项")
    s.eq([t["id"] for t in data["items"]], [ab["id"]], "按标签 标签A计划 筛选应命中对应事项")
    data, _ = s.get_list(tag=f"  {t_a}  ", size=100)
    s.eq(data["total"], 2, "tag 查询参数应去首尾空白后精确匹配")
    s.eq([t["id"] for t in data["items"]], [a2["id"], a1["id"]], "带首尾空白的 tag 参数应命中标签 A")
    data, _ = s.get_list(keyword=tok, tag=t_a, size=100)
    s.eq(data["total"], 2, "keyword 与 tag 应同时生效（AND）")
    s.eq({t["id"] for t in data["items"]}, {a1["id"], a2["id"]}, "keyword+tag 组合应只命中同时满足两条的事项")


@test(GROUP_G7, "tag 查询空串/纯空白视为未传（与不传 tag 结果一致）")
def t_list_tag_empty(s: Suite) -> None:
    tok = s.token()
    s.item(tok, "tag空A", tag=f"A{tok}")
    s.item(tok, "tag空B")
    base, _ = s.get_list(keyword=tok, size=100)
    s.eq(base["total"], 2, "keyword=唯一标记应命中 2 条（含一条无标签）")
    for value, label in [("", "空串"), ("   ", "纯空白")]:
        data, _ = s.get_list(keyword=tok, tag=value, size=100)
        s.eq(data["total"], 2, f"tag={label} 应视为未传，total 与不传 tag 一致")
        s.eq([t["id"] for t in data["items"]], [t["id"] for t in base["items"]], f"tag={label} 的 items 应与不传 tag 完全一致")
    full_default, _ = s.get_list(size=100)
    for value, label in [("", "空串"), ("   ", "纯空白")]:
        data, _ = s.get_list(tag=value, size=100)
        s.eq(data["total"], full_default["total"], f"不带 keyword 且 tag={label} 应视为未传（total 与默认一致）")
        s.eq([t["id"] for t in data["items"]], [t["id"] for t in full_default["items"]], f"不带 keyword 且 tag={label} 的 items 应与默认一致")


@test(GROUP_G7, "tag 查询长度边界：30 字符允许、31 字符 → 422（field=tag）")
def t_list_tag_length(s: Suite) -> None:
    data, _ = s.get_list(tag="t" * 30, size=100)
    s.check(isinstance(data["items"], list), "30 字符 tag 查询应返回正常分页结果")
    for bad, label in [("t" * 31, "31 个 ASCII 字符"), ("标" * 31, "31 个中文字符")]:
        resp = s.api.request("GET", "/todos", params={"tag": bad})
        s.err(resp, 422, field="tag", note=f"GET /todos tag 超长（{label}）")


@test(GROUP_G7, "组合筛选：status、keyword、tag 任意组合为 AND 关系")
def t_list_combined(s: Suite) -> None:
    tok = s.token()
    t1, t2 = f"组合一{tok}", f"组合二{tok}"
    p1 = s.item(tok, "读书 分类A", tag=t1)
    p2 = s.item(tok, "读书 分类B", tag=t1, done=True)
    p3 = s.item(tok, "读书 分类C", tag=t2)
    p4 = s.item(tok, "运动 分类D", tag=t1)
    p5 = s.item(tok, "运动 分类E", tag=t1, done=True)

    def query(**kwargs: Any) -> dict[str, Any]:
        data, _ = s.get_list(size=100, **kwargs)
        return data

    data = query(keyword=f"{tok} 读书", status="pending", tag=t1)
    s.eq(data["total"], 1, "keyword+status=pending+tag 三条件 AND 应只剩 p1")
    s.eq([t["id"] for t in data["items"]], [p1["id"]], "三条件 AND 结果应为 p1")
    data = query(keyword=f"{tok} 读书", status="pending")
    s.eq(data["total"], 2, "keyword+status=pending 应命中 p1、p3")
    s.eq({t["id"] for t in data["items"]}, {p1["id"], p3["id"]}, "keyword+status=pending 的命中集合")
    data = query(keyword=tok, tag=t1, status="done")
    s.eq(data["total"], 2, "keyword+tag+status=done 应命中 p2、p5")
    s.eq({t["id"] for t in data["items"]}, {p2["id"], p5["id"]}, "keyword+tag+status=done 的命中集合")
    data = query(keyword=f"{tok} 读书", tag=t1)
    s.eq(data["total"], 2, "keyword+tag 应命中 p1、p2")
    s.eq({t["id"] for t in data["items"]}, {p1["id"], p2["id"]}, "keyword+tag 的命中集合")
    data = query(keyword=f"{tok} 运动", tag=t2, status="pending")
    s.eq(data["total"], 0, "无交集的三条件组合应返回 total=0")
    s.eq(data["items"], [], "无交集的三条件组合 items 应为空数组")
    data = query(keyword=f"{tok} 运动", tag=t1, status="pending")
    s.eq(data["total"], 1, "keyword=运动+tag=t1+status=pending 应只命中 p4")
    s.eq([t["id"] for t in data["items"]], [p4["id"]], "组合筛选结果应为 p4")


@test(GROUP_G7, "分页完整：total/items/page/size、最后一页条数、超界页、size 边界（1/7/100）与逐页拼接")
def t_list_pagination(s: Suite) -> None:
    tok = s.token()
    todos = [s.item(tok, f"分页{i}") for i in range(7)]
    expected = [t["id"] for t in todos][::-1]

    def page(number: int, size: int) -> dict[str, Any]:
        data, _ = s.get_list(keyword=tok, page=number, size=size)
        return data

    data = page(1, 3)
    s.eq(data["total"], 7, "total 应为筛选后的全部条数 7")
    s.eq(data["page"], 1, "第 1 页页号应回显 1")
    s.eq(data["size"], 3, "size 应回显 3")
    s.eq([t["id"] for t in data["items"]], expected[0:3], "第 1 页应返回最新创建的 3 条")
    data = page(2, 3)
    s.eq(data["total"], 7, "第 2 页 total 仍应为 7")
    s.eq([t["id"] for t in data["items"]], expected[3:6], "第 2 页应返回接下来的 3 条")
    data = page(3, 3)
    s.eq(len(data["items"]), 1, "最后一页（第 3 页）应只有 1 条")
    s.eq([t["id"] for t in data["items"]], expected[6:], "最后一页应返回最后 1 条")
    s.eq(data["total"], 7, "最后一页 total 仍应为 7")
    data = page(4, 3)
    s.eq(data["items"], [], "超过最后一页应返回空 items（HTTP 200 非错误）")
    s.eq(data["total"], 7, "超界页 total 仍应为真实总数 7")
    s.eq(data["page"], 4, "超界页应回显请求页码 4")
    s.eq(data["size"], 3, "超界页应回显请求 size 3")
    data = page(999999, 10)
    s.eq(data["items"], [], "超大页码应返回空 items")
    s.eq(data["total"], 7, "超大页码 total 仍应为 7")
    s.eq(data["page"], 999999, "超大页码应回显请求值")
    s.eq(data["size"], 10, "超大页码应回显请求 size")
    data = page(1, 1)
    s.eq(len(data["items"]), 1, "size=1 下界应允许，每页 1 条")
    s.eq(data["items"][0]["id"], expected[0], "size=1 第 1 页应为最新一条")
    s.eq(data["size"], 1, "size=1 应回显 1")
    data = page(7, 1)
    s.eq([t["id"] for t in data["items"]], [expected[6]], "size=1 时第 7 页应恰好是最后一条")
    s.eq(data["page"], 7, "第 7 页应回显 7")
    data = page(1, 7)
    s.eq(len(data["items"]), 7, "size=7 恰好一页应返回全部 7 条")
    s.eq(data["total"], 7, "size=7 时 total 仍为 7")
    data = page(1, 100)
    s.eq(len(data["items"]), 7, "size=100 上界应允许，返回全部 7 条")
    s.eq(data["size"], 100, "size=100 应回显 100")
    collected: list[int] = []
    for number in (1, 2, 3):
        collected.extend(t["id"] for t in page(number, 3)["items"])
    s.eq(collected, expected, "逐页拼接应完整覆盖全部 7 条且顺序一致、无重复遗漏")


@test(GROUP_G7, "分页参数校验：page=0/-1/非整数、size=0/-1/101/非整数/超大 → 422（field 正确）")
def t_list_pagination_invalid(s: Suite) -> None:
    single: list[tuple[dict[str, Any], str, str]] = [
        ({"page": 0}, "page", "page=0"),
        ({"page": -1}, "page", "page=-1"),
        ({"page": "abc"}, "page", "page=abc"),
        ({"page": "1.5"}, "page", "page=1.5"),
        ({"size": 0}, "size", "size=0"),
        ({"size": -1}, "size", "size=-1"),
        ({"size": 101}, "size", "size=101"),
        ({"size": "abc"}, "size", "size=abc"),
        ({"size": "1.5"}, "size", "size=1.5"),
        ({"size": 1000}, "size", "size=1000"),
    ]
    for params, field, label in single:
        resp = s.api.request("GET", "/todos", params=params)
        s.err(resp, 422, field=field, note=f"GET /todos?{label}")
    resp = s.api.request("GET", "/todos", params={"page": 0, "size": 0})
    s.err(resp, 422, field=("page", "size"), note="GET /todos?page=0&size=0（两个字段都非法）")
    resp = s.api.request("GET", "/todos", params={"page": 0, "size": 101})
    s.err(resp, 422, field=("page", "size"), note="GET /todos?page=0&size=101（两个字段都非法）")


# ===========================================================================
# 8. 概览统计 GET /todos/stats
# ===========================================================================
@test(
    GROUP_G8,
    "统计空态：无有效事项时 total/pending/done=0、tags=[]（逻辑删除行不计入）",
    requires_empty=True,
)
def t_stats_empty(s: Suite) -> None:
    reset = s.reset_all()
    s.check(type(reset["deleted"]) is int, "重置后 deleted 应为整数", expected="int", actual=reset["deleted"])
    data = s.get_stats()
    s.eq(
        data,
        {"total": 0, "pending": 0, "done": 0, "tags": []},
        "无有效事项（仅剩逻辑删除行或空库）时 stats 应为零值、tags 为空数组",
    )
    page, _ = s.get_list(status="all")
    s.eq(page["total"], 0, "无有效事项时列表 total 应为 0")
    s.eq(page["items"], [], "无有效事项时列表 items 应为空数组")


@test(GROUP_G8, "统计与标签分布：total/pending/done 准确；tags 仅含非空标签、count 正确、按 count 降序与 tag 升序；排除已删除；删除后恢复基线")
def t_stats_delta(s: Suite) -> None:
    s0 = s.get_stats()
    tok = s.token()
    ta, tb, tc, td = f"A{tok}", f"B{tok}", f"C{tok}", f"D{tok}"
    p1 = s.item(tok, "统计p1", tag=ta)
    p2 = s.item(tok, "统计p2", tag=ta)
    p3 = s.item(tok, "统计p3", tag=tb)
    p4 = s.item(tok, "统计p4", tag=tb)
    p5 = s.item(tok, "统计p5", tag=tc)
    p6 = s.item(tok, "统计p6", tag=tc)
    d1 = s.item(tok, "统计d1", tag=ta, done=True)
    d2 = s.item(tok, "统计d2", done=True)
    pdel = s.item(tok, "统计pdel", tag=td)
    s.delete_todo(pdel["id"])
    ddel = s.item(tok, "统计ddel", tag=ta, done=True)
    s.delete_todo(ddel["id"])
    # 有效：p1..p6（6 pending）+ d1,d2（2 done）= 8；已删除：pdel(TD), ddel(TA) 不计入
    expected = s.merge_stats(s0, total=8, pending=6, done=2, tag_deltas={ta: 3, tb: 2, tc: 2})
    s1 = s.get_stats()
    s.eq(
        s1,
        expected,
        "统计应准确计入本次 8 条有效事项（pending 6 / done 2），并排除已删除的 2 条（含其标签 TD 与 TA 的一份额外计数）",
    )
    s.eq(s1["total"], s0["total"] + 8, "total 应在基线基础上 +8")
    s.eq(s1["pending"], s0["pending"] + 6, "pending 应在基线基础上 +6")
    s.eq(s1["done"], s0["done"] + 2, "done 应在基线基础上 +2")
    tags_map = {entry["tag"]: entry["count"] for entry in s1["tags"]}
    base_ta = next((e["count"] for e in s0["tags"] if e["tag"] == ta), 0)
    s.eq(tags_map.get(ta), base_ta + 3, f"标签 {ta} 的 count 应在基线基础上 +3（p1/p2/d1；已删除的 ddel 不计）")
    s.eq(tags_map.get(tb), 2, f"标签 {tb} 的 count 应为 2（p3/p4）")
    s.eq(tags_map.get(tc), 2, f"标签 {tc} 的 count 应为 2（p5/p6）")
    s.check(td not in tags_map, f"已删除事项的标签 {td} 不应出现在 tags 分布中", expected=f"不含 {td}", actual=s1["tags"])
    # 显式验证同 count 时按 tag 升序（tb < tc）
    idx_b = next((i for i, e in enumerate(s1["tags"]) if e["tag"] == tb), -1)
    idx_c = next((i for i, e in enumerate(s1["tags"]) if e["tag"] == tc), -1)
    s.check(idx_b != -1 and idx_c != -1 and idx_b < idx_c, "tb 与 tc count 同为 2 时，应按 tag 升序排列（tb 在 tc 之前）", expected=f"{tb} 排在 {tc} 之前", actual=[e["tag"] for e in s1["tags"]])
    s.eq(len(s1["tags"]), len(tags_map), "tags 中不应有重复标签")
    # 列表/统计一致性：keyword 过滤只返回 8 条有效（不含已删除的 2 条）
    listed, _ = s.get_list(keyword=tok, size=100)
    s.eq(listed["total"], 8, "keyword 过滤后的有效事项 total 应为 8（已删除的 2 条不出现）")
    s.eq(listed["total"], s1["total"] - s0["total"], "列表 total 增量应与统计 total 增量一致")
    # 清理本次有效事项（逐条逻辑删除），统计应精确恢复基线
    for todo in (p1, p2, p3, p4, p5, p6, d1, d2):
        s.delete_todo(todo["id"])
    s2 = s.get_stats()
    s.eq(s2, s0, "删除本次全部有效事项后，stats 应恢复为测试前基线（含 tags 分布）")


# ===========================================================================
# 9. 批量设置状态 PATCH /todos/status
# ===========================================================================
@test(GROUP_G9, "批量状态校验：缺失/非法 status、多余字段 → 422（field 正确）且不修改任何事项")
def t_batch_status_validation(s: Suite) -> None:
    tok = s.token()
    a = s.item(tok, "批量状态校验", tag=f"批{tok}")
    snap = s.ok(s.api.request("GET", f"/todos/{a['id']}"), note="GET 批量状态校验前快照")
    before = s.get_stats()
    cases: list[tuple[dict[str, Any], str, str]] = [
        ({}, "缺失 status", "status"),
        ({"status": "all"}, "all（批量改状态不允许 all）", "status"),
        ({"status": "abc"}, "abc", "status"),
        ({"status": "DONE"}, "大写 DONE", "status"),
        ({"status": "PENDING"}, "大写 PENDING", "status"),
        ({"status": 123}, "数字", "status"),
        ({"status": None}, "null", "status"),
        ({"status": "done", "force": True}, "多余字段 force", "force"),
        ({"status": "done", "updated": 5}, "多余字段 updated", "updated"),
    ]
    for body, label, field in cases:
        resp = s.api.request("PATCH", "/todos/status", body=body)
        s.err(resp, 422, field=field, note=f"PATCH /todos/status 非法请求体（{label}）")
    after = s.ok(s.api.request("GET", f"/todos/{a['id']}"), note="GET 非法批量状态请求后的事项")
    s.eq(after, snap, "非法批量状态请求不应修改任何事项（含 updated_at）")
    s.eq(s.get_stats(), before, "非法批量状态请求不应影响统计")


@test(
    GROUP_G9,
    "批量改状态：updated=全部有效数（含原本已是目标状态者），全部有效项刷新 updated_at；已删除项不计入且保持 404；done→done→pending；空集 updated=0",
    requires_empty=True,
)
def t_batch_status_api(s: Suite) -> None:
    s.reset_all()
    tok = s.token()
    s.item(tok, "批待办0")
    s.item(tok, "批待办1")
    s.item(tok, "批待办2")
    s.item(tok, "批完成0", done=True)
    s.item(tok, "批完成1", done=True)
    dx = s.item(tok, "批已删待办")
    s.delete_todo(dx["id"])
    dy = s.item(tok, "批已删完成", done=True)
    s.delete_todo(dy["id"])
    snapshot, _ = s.collect(keyword=tok)
    s.eq(len(snapshot), 5, "重置并准备数据后应有 5 条有效事项（另有 2 条已逻辑删除）")
    by_id = {t["id"]: t for t in snapshot}
    _sleep()
    resp = s.api.request("PATCH", "/todos/status", body={"status": "done"})
    data = s.ok(resp, note="PATCH /todos/status done")
    s.eq(
        data,
        {"status": "done", "updated": 5},
        "批量设 done 的 updated 应等于当前全部有效事项数 5（含原本已 done 的 2 条；不含已删除的 2 条）",
    )
    after1, _ = s.collect(keyword=tok)
    s.eq(len(after1), 5, "批量改状态后有效事项数量应保持 5 条（已删除不复活、不新增）")
    s.eq({t["id"] for t in after1}, set(by_id), "批量改状态应作用于全部 5 条有效事项")
    for t in after1:
        old = by_id[t["id"]]
        s.eq(t["status"], "done", f"有效事项 {t['id']} 的 status 应被设为 done")
        s.check(
            t["updated_at"] > old["updated_at"],
            f"有效事项 {t['id']} 的 updated_at 应刷新（原本已是 done 的也要刷新，docs §3.5）",
            expected=f"> {old['updated_at']}",
            actual=t["updated_at"],
        )
        for key in ("title", "tag", "created_at", "is_deleted"):
            s.eq(t[key], old[key], f"批量改状态不应改变事项 {t['id']} 的 {key}")
    for tid, label in [(dx["id"], "已删除待办"), (dy["id"], "已删除完成")]:
        s.err(
            s.api.request("GET", f"/todos/{tid}"),
            404,
            msg_exact="待办事项不存在",
            data_null=True,
            note=f"批量改状态后 {label} 仍应 404",
        )
    _sleep()
    resp = s.api.request("PATCH", "/todos/status", body={"status": "done"})
    data = s.ok(resp, note="PATCH /todos/status done（重复）")
    s.eq(data, {"status": "done", "updated": 5}, "已是目标状态时再次批量设 done：updated 仍应为有效总数 5（docs §3.5）")
    after2, _ = s.collect(keyword=tok)
    old2 = {t["id"]: t for t in after1}
    for t in after2:
        s.eq(t["status"], "done", f"重复批量设 done 后事项 {t['id']} 仍应为 done")
        s.check(
            t["updated_at"] > old2[t["id"]]["updated_at"],
            f"重复批量设 done 时有效事项 {t['id']} 的 updated_at 仍应刷新",
            expected=f"> {old2[t['id']]['updated_at']}",
            actual=t["updated_at"],
        )
    _sleep()
    resp = s.api.request("PATCH", "/todos/status", body={"status": "pending"})
    data = s.ok(resp, note="PATCH /todos/status pending")
    s.eq(data, {"status": "pending", "updated": 5}, "批量设 pending 的 updated 应为有效总数 5")
    after3, _ = s.collect(keyword=tok)
    for t in after3:
        s.eq(t["status"], "pending", f"批量设 pending 后有效事项 {t['id']} 应为 pending")
        s.check(
            t["updated_at"] > old2[t["id"]]["updated_at"],
            f"批量设 pending 后有效事项 {t['id']} 的 updated_at 应刷新",
            expected=f"> {old2[t['id']]['updated_at']}",
            actual=t["updated_at"],
        )
    s.eq(s.get_stats(), {"total": 5, "pending": 5, "done": 0, "tags": []}, "批量改状态后统计应与实际一致（total5/pending5/done0）")
    # 空集：全部有效事项被删除后再次批量改状态 → updated=0
    s.reset_all()
    for target in ("done", "pending"):
        data = s.ok(s.api.request("PATCH", "/todos/status", body={"status": target}), note=f"PATCH /todos/status {target}（无有效事项）")
        s.eq(data, {"status": target, "updated": 0}, f"没有有效事项时批量设 {target} 应返回 updated:0，仍为成功响应")
    s.eq(s.get_stats(), {"total": 0, "pending": 0, "done": 0, "tags": []}, "空集批量改状态后统计应保持全 0")
    listed, _ = s.get_list(keyword=tok, size=100)
    s.eq(listed["total"], 0, "空集批量改状态不应让已删除事项复活")


@test(
    GROUP_G9,
    "批量改状态 DB 直查：有效行 status 变更且 updated_at 刷新；已删除行 status/tag/updated_at/is_deleted 等全部字段完全不变",
    requires_empty=True,
    needs_db=True,
)
def t_batch_status_db_invariance(s: Suite) -> None:
    s.reset_all()
    tok = s.token()
    p1 = s.item(tok, "db批待办1", tag=f"P{tok}")
    p2 = s.item(tok, "db批待办2")
    p3 = s.item(tok, "db批待办3")
    d1 = s.item(tok, "db批完成1", tag=f"D{tok}", done=True)
    d2 = s.item(tok, "db批完成2", done=True)
    x = s.item(tok, "db已删待办", tag=f"X{tok}")
    s.delete_todo(x["id"])
    y = s.item(tok, "db已删完成", tag=f"Y{tok}", done=True)
    s.delete_todo(y["id"])
    valid_ids = [p1["id"], p2["id"], p3["id"], d1["id"], d2["id"]]
    deleted_ids = [x["id"], y["id"]]
    snap_all = s.db.rows()
    snap = {tid: dict(snap_all[tid]) for tid in valid_ids + deleted_ids}
    s.eq(len(set(snap.keys())), 7, "本用例创建的 7 行应全部存在于 DB")
    for tid in valid_ids:
        s.eq(snap[tid]["is_deleted"], 0, f"有效行 {tid} 的 DB is_deleted 应为 0")
    for tid in deleted_ids:
        s.eq(snap[tid]["is_deleted"], 1, f"已删除行 {tid} 的 DB is_deleted 应为 1")
    snap_keys = set(snap_all.keys())
    deleted_snap = {tid: snap[tid] for tid in deleted_ids}

    _sleep()
    data = s.ok(s.api.request("PATCH", "/todos/status", body={"status": "done"}), note="PATCH /todos/status done")
    s.eq(data, {"status": "done", "updated": 5}, "批量设 done 的 updated 应为 5（仅有效事项）")
    rows1 = s.db.rows()
    s.eq(set(rows1.keys()), snap_keys, "批量改状态不应增删任何 DB 行")
    for tid in valid_ids:
        row = rows1[tid]
        s.eq(row["status"], "done", f"有效行 {tid} 的 DB status 应变为 done")
        s.eq(row["is_deleted"], 0, f"有效行 {tid} 的 DB is_deleted 应保持 0")
        s.check(row["updated_at"] != snap[tid]["updated_at"], f"有效行 {tid} 的 DB updated_at 应刷新", expected=f"!= {snap[tid]['updated_at']}", actual=row["updated_at"])
        for key in ("id", "title", "tag", "created_at"):
            s.eq(row[key], snap[tid][key], f"有效行 {tid} 的 DB {key} 不应改变")
    for tid in deleted_ids:
        s.eq(rows1[tid], deleted_snap[tid], f"已删除行 {tid} 在批量设 done 后应完全不变（status/tag/updated_at/is_deleted 等所有字段）")
    _sleep()
    data = s.ok(s.api.request("PATCH", "/todos/status", body={"status": "done"}), note="PATCH /todos/status done（重复）")
    s.eq(data, {"status": "done", "updated": 5}, "重复批量设 done 的 updated 仍应为 5")
    rows2 = s.db.rows()
    for tid in valid_ids:
        row = rows2[tid]
        s.eq(row["status"], "done", f"有效行 {tid} 重复设 done 后 DB status 仍应为 done")
        s.check(row["updated_at"] != rows1[tid]["updated_at"], f"重复批量设 done 后有效行 {tid} 的 DB updated_at 应再次刷新", expected=f"!= {rows1[tid]['updated_at']}", actual=row["updated_at"])
        for key in ("id", "title", "tag", "created_at", "is_deleted"):
            s.eq(row[key], rows1[tid][key], f"重复批量设 done 不应改变有效行 {tid} 的 DB {key}")
    for tid in deleted_ids:
        s.eq(rows2[tid], deleted_snap[tid], f"重复批量设 done 不应改动已删除行 {tid} 的任何字段")
    _sleep()
    data = s.ok(s.api.request("PATCH", "/todos/status", body={"status": "pending"}), note="PATCH /todos/status pending")
    s.eq(data, {"status": "pending", "updated": 5}, "批量设 pending 的 updated 应为 5")
    rows3 = s.db.rows()
    for tid in valid_ids:
        row = rows3[tid]
        s.eq(row["status"], "pending", f"有效行 {tid} 的 DB status 应变为 pending")
        s.check(row["updated_at"] != rows2[tid]["updated_at"], f"批量设 pending 后有效行 {tid} 的 DB updated_at 应刷新", expected=f"!= {rows2[tid]['updated_at']}", actual=row["updated_at"])
        for key in ("id", "title", "tag", "created_at", "is_deleted"):
            s.eq(row[key], rows2[tid][key], f"批量设 pending 不应改变有效行 {tid} 的 DB {key}")
    for tid in deleted_ids:
        s.eq(rows3[tid], deleted_snap[tid], f"批量设 pending 不应改动已删除行 {tid} 的任何字段（status/tag/updated_at/is_deleted）")
    s.eq(set(rows3.keys()), snap_keys, "全部批量状态操作后 DB 行集合应保持不变")


# ===========================================================================
# 10. 批量删除 DELETE /todos?status=…
# ===========================================================================
@test(GROUP_G10, "批量删除校验：缺 status、非法 status、多余查询参数 → 422（field 正确）且不删除任何事项")
def t_batch_delete_validation(s: Suite) -> None:
    tok = s.token()
    a = s.item(tok, "批量删除校验", tag=f"验{tok}")
    snap = s.ok(s.api.request("GET", f"/todos/{a['id']}"), note="GET 批量删除校验前快照")
    before = s.get_stats()
    cases: list[tuple[dict[str, Any], str, str]] = [
        ({}, "缺失 status（必须显式传入）", "status"),
        ({"status": "abc"}, "abc", "status"),
        ({"status": "DONE"}, "大写 DONE", "status"),
        ({"status": "all", "extra": "1"}, "多余查询参数 extra", "extra"),
        ({"status": "done", "page": "1"}, "多余查询参数 page", "page"),
        ({"status": "pending", "size": "10"}, "多余查询参数 size", "size"),
        ({"status": "all", "keyword": "x"}, "多余查询参数 keyword", "keyword"),
    ]
    for params, label, field in cases:
        resp = s.api.request("DELETE", "/todos", params=params)
        s.err(resp, 422, field=field, note=f"DELETE /todos 非法参数（{label}）")
    got = s.ok(s.api.request("GET", f"/todos/{a['id']}"), note="GET 非法批量删除请求后的事项")
    s.eq(got, snap, "非法批量删除请求不应删除或修改事项")
    s.eq(s.get_stats(), before, "非法批量删除请求不应影响统计")


@test(
    GROUP_G10,
    "批量删除 done：deleted 只计本次新删的匹配有效项、pending 不受影响、此前已删行不计入；重复删除 deleted=0",
    requires_empty=True,
)
def t_batch_delete_done(s: Suite) -> None:
    s.reset_all()
    tok = s.token()
    pending = [s.item(tok, f"删待办{i}") for i in range(3)]
    done = [s.item(tok, f"删完成{i}", done=True) for i in range(3)]
    pdel = s.item(tok, "此前已删待办")
    s.delete_todo(pdel["id"])
    ddel = s.item(tok, "此前已删完成", done=True)
    s.delete_todo(ddel["id"])
    resp = s.api.request("DELETE", "/todos", params={"status": "done"})
    data = s.ok(resp, note="DELETE /todos?status=done")
    s.eq(
        data,
        {"status": "done", "deleted": 3},
        "批量删除 done：deleted 应只计本次新删除的 3 条已完成有效事项（不含此前已删的 done 行，也不含 pending）",
    )
    for t in done + [ddel]:
        s.err(
            s.api.request("GET", f"/todos/{t['id']}"),
            404,
            msg_exact="待办事项不存在",
            data_null=True,
            note=f"批量删除 done 后事项 {t['id']} 应 404",
        )
    for t in pending:
        got = s.ok(s.api.request("GET", f"/todos/{t['id']}"), note=f"GET 未被误删的待办 {t['id']}")
        s.eq(got, t, f"待办事项 {t['id']} 不应被 status=done 批量删除影响（含 updated_at）")
    page_done, _ = s.get_list(keyword=tok, status="done", size=100)
    s.eq(page_done["total"], 0, "批量删除 done 后 done 列表 total 应为 0")
    s.eq(page_done["items"], [], "批量删除 done 后 done 列表 items 应为空数组")
    page_pending, _ = s.get_list(keyword=tok, status="pending", size=100)
    s.eq(page_pending["total"], 3, "批量删除 done 后 pending 列表应保留 3 条")
    s.eq({t["id"] for t in page_pending["items"]}, {t["id"] for t in pending}, "pending 列表应恰为原来的 3 条待办")
    page_all, _ = s.get_list(keyword=tok, status="all", size=100)
    s.eq(page_all["total"], 3, "批量删除 done 后全部有效事项应只剩 3 条 pending（此前已删的 2 行仍被排除）")
    s.eq({t["id"] for t in page_all["items"]}, {t["id"] for t in pending}, "全部有效事项应恰为 3 条待办")
    s.eq(s.get_stats(), {"total": 3, "pending": 3, "done": 0, "tags": []}, "统计应为 total=3/pending=3/done=0（已删除的 5 行均不计入）")
    data = s.ok(s.api.request("DELETE", "/todos", params={"status": "done"}), note="重复 DELETE /todos?status=done")
    s.eq(data, {"status": "done", "deleted": 0}, "重复批量删除 done 应返回 deleted:0")
    page_after, _ = s.get_list(keyword=tok, size=100)
    s.eq(page_after["total"], 3, "重复批量删除 done 后 pending 的 3 条仍在")
    s.eq({t["id"] for t in page_after["items"]}, {t["id"] for t in pending}, "重复批量删除 done 不应误删 pending")


@test(
    GROUP_G10,
    "批量删除 pending：deleted 只计本次新删的匹配有效项、done 不受影响；重复删除 deleted=0",
    requires_empty=True,
)
def t_batch_delete_pending(s: Suite) -> None:
    s.reset_all()
    tok = s.token()
    pending = [s.item(tok, f"删待办P{i}") for i in range(2)]
    done = [s.item(tok, f"删完成P{i}", done=True) for i in range(3)]
    pdel = s.item(tok, "此前已删待办P")
    s.delete_todo(pdel["id"])
    ddel = s.item(tok, "此前已删完成P", done=True)
    s.delete_todo(ddel["id"])
    resp = s.api.request("DELETE", "/todos", params={"status": "pending"})
    data = s.ok(resp, note="DELETE /todos?status=pending")
    s.eq(
        data,
        {"status": "pending", "deleted": 2},
        "批量删除 pending：deleted 应为 2（不含此前已删的 pending 行，也不含 done）",
    )
    for t in pending + [pdel]:
        s.err(
            s.api.request("GET", f"/todos/{t['id']}"),
            404,
            msg_exact="待办事项不存在",
            data_null=True,
            note=f"批量删除 pending 后事项 {t['id']} 应 404",
        )
    for t in done:
        got = s.ok(s.api.request("GET", f"/todos/{t['id']}"), note=f"GET 未被误删的已完成事项 {t['id']}")
        s.eq(got, t, f"已完成事项 {t['id']} 不应被 status=pending 批量删除影响（含 updated_at）")
    page_pending, _ = s.get_list(keyword=tok, status="pending", size=100)
    s.eq(page_pending["total"], 0, "批量删除 pending 后 pending 列表 total 应为 0")
    page_done, _ = s.get_list(keyword=tok, status="done", size=100)
    s.eq(page_done["total"], 3, "批量删除 pending 后 done 列表应保留 3 条")
    s.eq({t["id"] for t in page_done["items"]}, {t["id"] for t in done}, "done 列表应恰为原来的 3 条已完成事项")
    page_all, _ = s.get_list(keyword=tok, size=100)
    s.eq(page_all["total"], 3, "批量删除 pending 后全部有效事项应只剩 3 条 done")
    s.eq(s.get_stats(), {"total": 3, "pending": 0, "done": 3, "tags": []}, "统计应为 total=3/pending=0/done=3（已删除的 5 行均不计入）")
    data = s.ok(s.api.request("DELETE", "/todos", params={"status": "pending"}), note="重复 DELETE /todos?status=pending")
    s.eq(data, {"status": "pending", "deleted": 0}, "重复批量删除 pending 应返回 deleted:0")
    page_after, _ = s.get_list(keyword=tok, size=100)
    s.eq(page_after["total"], 3, "重复批量删除 pending 后 done 的 3 条仍在")
    s.eq({t["id"] for t in page_after["items"]}, {t["id"] for t in done}, "重复批量删除 pending 不应误删 done")


@test(
    GROUP_G10,
    "批量删除 all：deleted=全部有效数（不含此前已删行）、全部有效项 404、统计归零；重复 all 与空集各状态均 deleted=0",
    requires_empty=True,
)
def t_batch_delete_all(s: Suite) -> None:
    s.reset_all()
    tok = s.token()
    items = [s.item(tok, f"删全部{i}", tag=f"全{i}{tok}" if i == 0 else UNSET, done=(i % 2 == 0)) for i in range(4)]
    x = s.item(tok, "此前已删待办")
    s.delete_todo(x["id"])
    y = s.item(tok, "此前已删完成", done=True)
    s.delete_todo(y["id"])
    # 有效 4 条（pending 2 / done 2；其中一条带标签），此前已删 2 条
    resp = s.api.request("DELETE", "/todos", params={"status": "all"})
    data = s.ok(resp, note="DELETE /todos?status=all")
    s.eq(data, {"status": "all", "deleted": 4}, "批量删除 all：deleted 应为 4 条有效事项（不含此前已删的 2 条）")
    for t in items + [x, y]:
        s.err(
            s.api.request("GET", f"/todos/{t['id']}"),
            404,
            msg_exact="待办事项不存在",
            data_null=True,
            note=f"批量删除 all 后事项 {t['id']} 应 404",
        )
    target_id = items[0]["id"]
    s.err(
        s.api.request("PATCH", f"/todos/{target_id}/status", body={"status": "pending"}),
        404,
        msg_exact="待办事项不存在",
        data_null=True,
        note="批量删除 all 后 PATCH status 已删除事项应 404",
    )
    s.err(
        s.api.request("PATCH", f"/todos/{target_id}/tag", body={"tag": "x"}),
        404,
        msg_exact="待办事项不存在",
        data_null=True,
        note="批量删除 all 后 PATCH tag 已删除事项应 404",
    )
    s.err(
        s.api.request("DELETE", f"/todos/{target_id}"),
        404,
        msg_exact="待办事项不存在",
        data_null=True,
        note="批量删除 all 后再次 DELETE 已删除事项应 404",
    )
    page, _ = s.get_list(keyword=tok, size=100)
    s.eq(page["total"], 0, "批量删除 all 后 keyword 查询 total 应为 0")
    s.eq(page["items"], [], "批量删除 all 后 keyword 查询 items 应为空数组")
    s.eq(s.get_stats(), {"total": 0, "pending": 0, "done": 0, "tags": []}, "批量删除 all 后统计应归零且 tags 为空（含标签的已删事项不计入）")
    data = s.ok(s.api.request("DELETE", "/todos", params={"status": "all"}), note="重复 DELETE /todos?status=all")
    s.eq(data, {"status": "all", "deleted": 0}, "重复批量删除 all 应返回 deleted:0")
    for target in ("done", "pending", "all"):
        data = s.ok(
            s.api.request("DELETE", "/todos", params={"status": target}),
            note=f"DELETE /todos?status={target}（无有效事项）",
        )
        s.eq(data, {"status": target, "deleted": 0}, f"没有有效事项时批量删除 {target} 应返回 deleted:0，仍为成功响应")
    s.eq(s.get_stats(), {"total": 0, "pending": 0, "done": 0, "tags": []}, "重复/空集批量删除后统计仍应全 0")


@test(
    GROUP_G10,
    "批量删除无匹配项：没有已完成事项时 DELETE done → deleted=0，待办不受影响；随后删除 pending 正常",
    requires_empty=True,
)
def t_batch_delete_none_matching(s: Suite) -> None:
    s.reset_all()
    tok = s.token()
    pending = [s.item(tok, f"无匹配P{i}") for i in range(2)]
    data = s.ok(s.api.request("DELETE", "/todos", params={"status": "done"}), note="DELETE /todos?status=done（无匹配）")
    s.eq(data, {"status": "done", "deleted": 0}, "没有已完成事项时批量删除 done 应返回 deleted:0，且不应误删待办")
    page, _ = s.get_list(keyword=tok, size=100)
    s.eq(page["total"], 2, "无匹配的批量删除不应影响 2 条待办")
    s.eq({t["id"] for t in page["items"]}, {t["id"] for t in pending}, "无匹配的批量删除后待办应原样保留")
    data = s.ok(s.api.request("DELETE", "/todos", params={"status": "pending"}), note="DELETE /todos?status=pending")
    s.eq(data, {"status": "pending", "deleted": 2}, "随后批量删除 pending 应返回 deleted:2")
    page, _ = s.get_list(keyword=tok, size=100)
    s.eq(page["total"], 0, "批量删除 pending 后 keyword 查询 total 应为 0")


@test(
    GROUP_G10,
    "批量删除 DB 直查：DB 行全部保留且 is_deleted=1、原 title/status/tag/created_at 保留、updated_at 刷新；不匹配行与已删除行完全不变；重复删除不改动 DB",
    requires_empty=True,
    needs_db=True,
)
def t_batch_delete_db_retention(s: Suite) -> None:
    s.reset_all()
    tok = s.token()
    pa = s.item(tok, "db删除待办A", tag=f"PA{tok}")
    pb = s.item(tok, "db删除待办B", tag=f"PB{tok}")
    dc = s.item(tok, "db删除完成C", tag=f"DC{tok}", done=True)
    dd = s.item(tok, "db删除完成D", done=True)
    pe = s.item(tok, "db先前已删待办E", tag=f"PE{tok}")
    df = s.item(tok, "db先前已删完成F", tag=f"DF{tok}", done=True)
    # 记录 E、F 创建时的 DB 行，再单独删除，验证“已删除行”的基线
    rows_e0 = s.db.rows()
    row_e0, row_f0 = dict(rows_e0[pe["id"]]), dict(rows_e0[df["id"]])
    s.delete_todo(pe["id"])
    s.delete_todo(df["id"])
    rows_snap = s.db.rows()
    row_e1, row_f1 = dict(rows_snap[pe["id"]]), dict(rows_snap[df["id"]])
    s.eq(row_e1["is_deleted"], 1, "单独删除后 E 行 is_deleted 应为 1")
    s.eq(row_f1["is_deleted"], 1, "单独删除后 F 行 is_deleted 应为 1")
    s.check(row_e1["updated_at"] != row_e0["updated_at"], "单独删除 E 后 DB updated_at 应刷新", expected=f"!= {row_e0['updated_at']}", actual=row_e1["updated_at"])
    s.check(row_f1["updated_at"] != row_f0["updated_at"], "单独删除 F 后 DB updated_at 应刷新", expected=f"!= {row_f0['updated_at']}", actual=row_f1["updated_at"])
    for key in ("id", "title", "status", "tag", "created_at"):
        s.eq(row_e1[key], row_e0[key], f"单独删除 E 后 DB {key} 应保留原值")
        s.eq(row_f1[key], row_f0[key], f"单独删除 F 后 DB {key} 应保留原值")
    for tid in (pa["id"], pb["id"], dc["id"], dd["id"]):
        s.eq(rows_snap[tid]["is_deleted"], 0, f"有效行 {tid} 的 is_deleted 应为 0")
    all_ids = set(rows_snap.keys())

    _sleep()
    data = s.ok(s.api.request("DELETE", "/todos", params={"status": "done"}), note="DELETE /todos?status=done")
    s.eq(data, {"status": "done", "deleted": 2}, "批量删除 done：deleted 应为 2（dc、dd）")
    rows1 = s.db.rows()
    s.eq(set(rows1.keys()), all_ids, "逻辑删除不得物理删除任何 DB 行（主键集合不变）")
    for tid in (dc["id"], dd["id"]):
        row = rows1[tid]
        s.eq(row["is_deleted"], 1, f"新删除的完成行 {tid} 的 is_deleted 应为 1")
        s.check(row["updated_at"] != rows_snap[tid]["updated_at"], f"新删除的完成行 {tid} 的 updated_at 应刷新", expected=f"!= {rows_snap[tid]['updated_at']}", actual=row["updated_at"])
        for key in ("id", "title", "status", "tag", "created_at"):
            s.eq(row[key], rows_snap[tid][key], f"逻辑删除后完成行 {tid} 的 {key} 应保留原值（原 status=done/tag 保留）")
    for tid in (pa["id"], pb["id"]):
        s.eq(rows1[tid], rows_snap[tid], f"不匹配 status=done 的待办行 {tid} 应完全不变（含 status/tag/updated_at/is_deleted）")
    for tid in (pe["id"], df["id"]):
        s.eq(rows1[tid], rows_snap[tid], f"此前已删除行 {tid} 不应被批量删除 done 改动任何字段")
    data = s.ok(s.api.request("DELETE", "/todos", params={"status": "done"}), note="重复 DELETE /todos?status=done")
    s.eq(data, {"status": "done", "deleted": 0}, "重复批量删除 done 应返回 deleted:0")
    rows2 = s.db.rows()
    s.eq(rows2, rows1, "重复批量删除 done 不应改动任何 DB 行")

    _sleep()
    data = s.ok(s.api.request("DELETE", "/todos", params={"status": "pending"}), note="DELETE /todos?status=pending")
    s.eq(data, {"status": "pending", "deleted": 2}, "批量删除 pending：deleted 应为 2（pa、pb）")
    rows3 = s.db.rows()
    s.eq(set(rows3.keys()), all_ids, "批量删除 pending 后 DB 行集合仍应不变")
    for tid in (pa["id"], pb["id"]):
        row = rows3[tid]
        s.eq(row["is_deleted"], 1, f"新删除的待办行 {tid} 的 is_deleted 应为 1")
        s.check(row["updated_at"] != rows_snap[tid]["updated_at"], f"新删除的待办行 {tid} 的 updated_at 应刷新", expected=f"!= {rows_snap[tid]['updated_at']}", actual=row["updated_at"])
        for key in ("id", "title", "status", "tag", "created_at"):
            s.eq(row[key], rows_snap[tid][key], f"逻辑删除后待办行 {tid} 的 {key} 应保留原值")
    for tid in (dc["id"], dd["id"], pe["id"], df["id"]):
        s.eq(rows3[tid], rows1[tid], f"已删除行 {tid} 不应被后续批量删除 pending 改动（含 updated_at）")

    # 新建两条有效事项后执行 all：只应新删 2 条，之前 6 条已删行保持不变
    pg = s.item(tok, "db删除全部G", tag=f"PG{tok}", done=True)
    ph = s.item(tok, "db删除全部H", tag=f"PH{tok}")
    rows4 = s.db.rows()
    snap_g, snap_h = dict(rows4[pg["id"]]), dict(rows4[ph["id"]])
    _sleep()
    data = s.ok(s.api.request("DELETE", "/todos", params={"status": "all"}), note="DELETE /todos?status=all")
    s.eq(data, {"status": "all", "deleted": 2}, "批量删除 all：deleted 应为当前 2 条有效事项（不含此前已删的 6 行）")
    rows5 = s.db.rows()
    s.eq(set(rows5.keys()), all_ids | {pg["id"], ph["id"]}, "批量删除 all 后所有 DB 行仍应保留（主键集合只增不减）")
    for tid, before_row in ((pg["id"], snap_g), (ph["id"], snap_h)):
        row = rows5[tid]
        s.eq(row["is_deleted"], 1, f"批量删除 all 后行 {tid} 的 is_deleted 应为 1")
        s.check(row["updated_at"] != before_row["updated_at"], f"批量删除 all 后行 {tid} 的 updated_at 应刷新", expected=f"!= {before_row['updated_at']}", actual=row["updated_at"])
        for key in ("id", "title", "status", "tag", "created_at"):
            s.eq(row[key], before_row[key], f"批量删除 all 后行 {tid} 的 {key} 应保留原值")
    for tid in (pa["id"], pb["id"], dc["id"], dd["id"], pe["id"], df["id"]):
        s.eq(rows5[tid], rows3[tid], f"此前已删除行 {tid} 不应被批量删除 all 改动任何字段")
    s.check(all(row["is_deleted"] == 1 for row in rows5.values()), "全部批量删除完成后 DB 中所有本次涉及的行都应为 is_deleted=1")
    s.eq(rows5[pe["id"]], row_e1, "E 行自单独删除后跨多轮批量删除应始终保持完全不变（tag/status/updated_at/is_deleted）")
    s.eq(rows5[df["id"]], row_f1, "F 行自单独删除后跨多轮批量删除应始终保持完全不变（tag/status/updated_at/is_deleted）")
    data = s.ok(s.api.request("DELETE", "/todos", params={"status": "all"}), note="重复 DELETE /todos?status=all")
    s.eq(data, {"status": "all", "deleted": 0}, "重复批量删除 all 应返回 deleted:0")
    rows6 = s.db.rows()
    s.eq(rows6, rows5, "重复批量删除 all 不应改动任何 DB 行（已删除行 updated_at 保持不变）")


# @@APPEND_TESTS@@


if __name__ == "__main__":
    sys.exit(main())
