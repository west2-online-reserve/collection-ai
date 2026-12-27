#!/usr/bin/env python3
"""TODO List 真实 HTTP 接口测试。

默认行为：
    在临时目录创建全新 SQLite 数据库，启动一个真实的 Uvicorn 进程，
    用 requests 依次验证接口，结束后关闭服务并删除临时数据。

也可以指向一个已经启动、且数据库为空的服务（测试会删除全部数据，不要指向开发库）：
    API_TEST_BASE_URL=http://127.0.0.1:8000 python backend/tests/api_test.py
    如需同时验证“逻辑删除后数据行仍在”，再设置 API_TEST_DB_PATH=数据库文件路径。
"""

from __future__ import annotations

import os
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import requests

BACKEND_DIR = Path(__file__).resolve().parents[1]
API_PREFIX = "/api/v1"
TITLE_LIMIT = 100
DESCRIPTION_LIMIT = 1000
TAG_LIMIT = 20


class ApiClient:
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        # 本地测试不经过系统代理。
        self.session.trust_env = False

    def raw(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json: Any = None,
    ) -> requests.Response:
        return self.session.request(
            method,
            f"{self.base_url}{path}",
            params=params,
            json=json,
            timeout=10,
        )

    def call(
        self,
        method: str,
        path: str,
        expected_status: int = 200,
        *,
        expected_code: int | None = None,
        params: dict[str, Any] | None = None,
        json: Any = None,
    ) -> dict[str, Any]:
        response = self.raw(method, path, params=params, json=json)
        expected_code = expected_status if expected_code is None else expected_code
        assert response.status_code == expected_status, (
            f"{method} {path} 期望 HTTP {expected_status}，实际 {response.status_code}："
            f"{response.text[:300]}"
        )
        content_type = response.headers.get("content-type", "")
        assert content_type.startswith("application/json"), (
            f"{method} {path} 应返回 JSON，实际 Content-Type 为 {content_type!r}"
        )
        payload = response.json()
        assert isinstance(payload, dict), f"{method} {path} 返回的 JSON 不是对象"
        assert set(payload) == {"code", "message", "data"}, (
            f"{method} {path} 响应结构应始终为 code/message/data，实际字段 {set(payload)}"
        )
        assert payload["code"] == expected_code, (
            f"{method} {path} 响应 code 应为 {expected_code}，实际 {payload['code']}"
        )
        assert isinstance(payload["message"], str) and payload["message"], (
            f"{method} {path} message 不应为空"
        )
        return payload

    def create(self, **payload: Any) -> dict[str, Any]:
        return self.call("POST", f"{API_PREFIX}/todos", 201, json=payload)["data"]

    def list(self, expected_status: int = 200, **params: Any) -> dict[str, Any]:
        return self.call(
            "GET", f"{API_PREFIX}/todos", expected_status, params=params
        )["data"]

    def todo(self, todo_id: int, expected_status: int = 200) -> dict[str, Any]:
        return self.call(
            "GET", f"{API_PREFIX}/todos/{todo_id}", expected_status
        )["data"]

    def set_status(self, todo_id: int, completed: Any) -> dict[str, Any]:
        return self.call(
            "PATCH",
            f"{API_PREFIX}/todos/{todo_id}/status",
            json={"completed": completed},
        )["data"]

    def set_all_status(self, completed: Any) -> int:
        payload = self.call(
            "PATCH",
            f"{API_PREFIX}/todos/status",
            json={"completed": completed},
        )
        return payload["data"]["updated_count"]

    def set_tag(self, todo_id: int, tag: Any) -> dict[str, Any]:
        return self.call(
            "PATCH", f"{API_PREFIX}/todos/{todo_id}/tag", json={"tag": tag}
        )["data"]

    def tags(self) -> list[dict[str, Any]]:
        return self.call("GET", f"{API_PREFIX}/tags")["data"]


@dataclass
class TestContext:
    client: ApiClient
    db_path: Path | None
    state: dict[str, Any] = field(default_factory=dict)


TESTS: list[tuple[str, Callable[[TestContext], None]]] = []


def test(name: str) -> Callable[[Callable[[TestContext], None]], Callable[[TestContext], None]]:
    def decorator(func: Callable[[TestContext], None]) -> Callable[[TestContext], None]:
        TESTS.append((name, func))
        return func

    return decorator


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def check_equal(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise AssertionError(f"{label}：期望 {expected!r}，实际 {actual!r}")


def error_fields(payload: dict[str, Any]) -> list[str]:
    data = payload.get("data")
    if not isinstance(data, dict):
        return []
    return [item.get("field", "") for item in data.get("errors", [])]


def assert_iso_utc(value: str, label: str) -> datetime:
    check(isinstance(value, str) and value.endswith("Z"), f"{label} 应为 UTC ISO 时间：{value!r}")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise AssertionError(f"{label} 不是合法的 ISO 时间：{value!r}") from exc
    check(parsed.tzinfo is not None, f"{label} 应带时区信息")
    return parsed


PUBLIC_TODO_FIELDS = {
    "id",
    "title",
    "description",
    "completed",
    "tag",
    "created_at",
    "updated_at",
}


def assert_public_todo(todo: dict[str, Any], label: str) -> None:
    check_equal(set(todo), PUBLIC_TODO_FIELDS, f"{label} 字段")
    check(isinstance(todo["id"], int) and todo["id"] > 0, f"{label} id 应为正整数")
    check(isinstance(todo["title"], str), f"{label} title 应为字符串")
    check(isinstance(todo["description"], str), f"{label} description 应为字符串")
    check(isinstance(todo["completed"], bool), f"{label} completed 应为布尔值")
    check(todo["tag"] is None or isinstance(todo["tag"], str), f"{label} tag 类型")
    created = assert_iso_utc(todo["created_at"], f"{label}.created_at")
    updated = assert_iso_utc(todo["updated_at"], f"{label}.updated_at")
    check(updated >= created, f"{label} updated_at 不应早于 created_at")


# ---------------------------------------------------------------------------
# 测试数据：12 条初始事项，覆盖不同标签、空标签和特殊搜索字符。
# ---------------------------------------------------------------------------
INITIAL_TODOS = [
    {"title": "  复习英语单词  ", "description": "  第三单元单词和课文  ", "tag": " 学习 "},
    {"title": "购买牛奶和面包", "description": "", "tag": "生活"},
    {"title": "提交周报", "description": "周五 18:00 前发送给导师", "tag": "紧急"},
    {"title": "准备数学考试", "description": "复习线性代数 100% 重点", "tag": "学习"},
    {"title": "整理书桌", "description": "清理旧笔记_归档", "tag": "生活"},
    {"title": "预约牙医", "description": "", "tag": "   "},
    {"title": "阅读《FastAPI 实战》", "description": "第 3 章", "tag": "学习"},
    {"title": "给家人打电话", "description": "周末", "tag": "生活"},
    {"title": "修复登录 bug", "description": "排查超时问题", "tag": "紧急"},
    {"title": "晨跑 5 公里", "description": "公园两圈", "tag": "生活"},
    {"title": "背单词 50 个", "description": "使用记忆卡片", "tag": "学习"},
    {"title": "缴水电费", "description": "本月账单", "tag": "紧急"},
]


@test("初始状态、参数校验与统一错误格式")
def test_validation(ctx: TestContext) -> None:
    api = ctx.client
    data = api.list()
    check_equal(data["items"], [], "初始列表 items")
    check_equal(data["total"], 0, "初始列表 total")
    check_equal(data["total_pages"], 0, "初始列表 total_pages")
    check_equal(data["page"], 1, "默认页码")
    check_equal(data["page_size"], 10, "默认每页条数")

    cases: list[tuple[dict[str, Any], str]] = [
        ({}, "title"),
        ({"title": "   "}, "title"),
        ({"title": "长" * (TITLE_LIMIT + 1)}, "title"),
        ({"title": "正常", "description": "长" * (DESCRIPTION_LIMIT + 1)}, "description"),
        ({"title": "正常", "tag": "标" * (TAG_LIMIT + 1)}, "tag"),
        ({"title": "正常", "is_deleted": True}, "is_deleted"),
    ]
    for body, field_name in cases:
        payload = api.call("POST", f"{API_PREFIX}/todos", 422, json=body)
        check(field_name in error_fields(payload), f"422 应指出字段 {field_name}：{payload}")

    # completed 只接受真正的布尔值。
    for bad_value in ("true", 1, None):
        payload = api.call(
            "PATCH",
            f"{API_PREFIX}/todos/status",
            422,
            json={"completed": bad_value},
        )
        check("completed" in error_fields(payload), f"completed={bad_value!r} 应被拒绝")

    # 列表查询参数边界。
    for params in (
        {"page": 0},
        {"page": -1},
        {"page": "abc"},
        {"page_size": 0},
        {"page_size": 101},
        {"status": "done"},
        {"keyword": "长" * 101},
        {"tag": "标" * 21},
    ):
        payload = api.call("GET", f"{API_PREFIX}/todos", 422, params=params)
        check(payload["data"] and payload["data"].get("errors"), f"{params} 应返回字段错误")

    # 批量删除必须明确写出范围，避免误删。
    payload = api.call("DELETE", f"{API_PREFIX}/todos", 422)
    check("status" in error_fields(payload), "DELETE /todos 缺少 status 应返回 422")
    payload = api.call("DELETE", f"{API_PREFIX}/todos", 422, params={"status": "none"})
    check("status" in error_fields(payload), "非法删除范围应返回 422")

    # 不存在的资源、路径与方法也使用统一 JSON 结构。
    payload = api.call("GET", f"{API_PREFIX}/todos/999999", 404)
    check_equal(payload["data"], None, "404 data")
    check_equal(payload["message"], "待办事项不存在", "404 message")
    payload = api.call("GET", f"{API_PREFIX}/no-such-route", 404)
    check_equal(payload["data"], None, "未知路径 data")
    payload = api.call("PUT", f"{API_PREFIX}/todos/1", 405)
    check_equal(payload["data"], None, "405 data")

    # 确认以上失败请求没有写入数据。
    check_equal(api.list()["total"], 0, "校验失败后不应产生数据")


@test("新增事项、去除首尾空白与按 id 查询")
def test_create_and_get(ctx: TestContext) -> None:
    api = ctx.client
    ids: list[int] = []
    for spec in INITIAL_TODOS:
        todo = api.create(**spec)
        assert_public_todo(todo, "新增结果")
        check_equal(todo["completed"], False, "新增默认状态")
        ids.append(todo["id"])

    check_equal(len(set(ids)), len(ids), "新增 id 不应重复")
    ctx.state["ids"] = ids
    ctx.state["initial_created_count"] = len(ids)

    first = api.todo(ids[0])
    check_equal(first["title"], "复习英语单词", "标题应去除首尾空白")
    check_equal(first["description"], "第三单元单词和课文", "描述应去除首尾空白")
    check_equal(first["tag"], "学习", "标签应去除首尾空白")
    check_equal(first["completed"], False, "第一条默认未完成")

    no_tag = api.todo(ids[5])
    check_equal(no_tag["tag"], None, "空白标签应按无标签保存")
    check_equal(no_tag["description"], "", "空描述")

    for index, todo in enumerate(api.list(page_size=100)["items"]):
        assert_public_todo(todo, f"列表第 {index + 1} 条")


@test("分页、稳定排序和超范围页码")
def test_pagination(ctx: TestContext) -> None:
    api = ctx.client
    ids = ctx.state["ids"]
    expected_all = list(reversed(ids))

    page1 = api.list(page=1, page_size=5)
    check_equal(page1["total"], 12, "total")
    check_equal(page1["total_pages"], 3, "total_pages")
    check_equal([item["id"] for item in page1["items"]], expected_all[:5], "第 1 页顺序")
    check_equal(api.list(page=2, page_size=5)["items"][0]["id"], expected_all[5], "第 2 页首条")
    check_equal(len(api.list(page=2, page_size=5)["items"]), 5, "第 2 页条数")
    page3 = api.list(page=3, page_size=5)
    check_equal([item["id"] for item in page3["items"]], expected_all[10:], "第 3 页")
    page4 = api.list(page=4, page_size=5)
    check_equal(page4["items"], [], "超出页码应返回空列表")
    check_equal(page4["total"], 12, "超出页码时 total 不变")
    check_equal(page4["total_pages"], 3, "超出页码时 total_pages 不变")

    # 非常大的页码也不应导致数据库层溢出或 500。
    huge = api.list(page=10**20, page_size=100)
    check_equal(huge["items"], [], "极大页码应返回空列表")

    check_equal(api.list(page_size=100)["total"], 12, "最大 page_size=100 可用")
    check_equal(api.list(page_size=1, page=12)["items"][0]["id"], ids[0], "page_size=1 的最后一页")


@test("关键字、标签筛选与组合查询（含分页）")
def test_filters(ctx: TestContext) -> None:
    api = ctx.client
    ids = ctx.state["ids"]

    pending = api.list(status="pending", page_size=100)
    check_equal(pending["total"], 12, "初始待办总数")
    check_equal(api.list(status="completed")["total"], 0, "初始已完成总数")

    # 标题关键字
    by_title = api.list(keyword="英语")
    check_equal([item["id"] for item in by_title["items"]], [ids[0]], "标题关键字")
    # 描述关键字
    by_desc = api.list(keyword="第三单元")
    check_equal([item["id"] for item in by_desc["items"]], [ids[0]], "描述关键字")
    # 前后空白会被忽略
    by_trimmed = api.list(keyword="  英语  ")
    check_equal([item["id"] for item in by_trimmed["items"]], [ids[0]], "关键字去空白")
    # SQLite LIKE 对 ASCII 不区分大小写
    by_case = api.list(keyword="fastapi")
    check_equal([item["id"] for item in by_case["items"]], [ids[6]], "ASCII 大小写不敏感")

    # 关键字分页：两条标题含“单词”
    keyword_page1 = api.list(keyword="单词", page=1, page_size=1)
    keyword_page2 = api.list(keyword="单词", page=2, page_size=1)
    check_equal(keyword_page1["total"], 2, "关键字分页 total")
    check_equal(keyword_page1["total_pages"], 2, "关键字分页 total_pages")
    check_equal(len(keyword_page1["items"]), 1, "关键字第 1 页条数")
    check_equal(len(keyword_page2["items"]), 1, "关键字第 2 页条数")
    check_equal(
        {keyword_page1["items"][0]["id"], keyword_page2["items"][0]["id"]},
        {ids[0], ids[10]},
        "关键字分页结果",
    )

    # 通配符必须按字面量搜索。
    check_equal(api.list(keyword="1%重")["total"], 0, "% 应被转义，不能当通配符")
    check_equal(api.list(keyword="旧笔_归档")["total"], 0, "_ 应被转义，不能当通配符")
    check_equal([item["id"] for item in api.list(keyword="100%")["items"]], [ids[3]], "字面 %")
    check_equal([item["id"] for item in api.list(keyword="笔记_归档")["items"]], [ids[4]], "字面 _")

    # 标签分页：学习 4 条
    tag_page1 = api.list(tag="学习", page=1, page_size=2)
    tag_page2 = api.list(tag="学习", page=2, page_size=2)
    check_equal(tag_page1["total"], 4, "标签筛选 total")
    check_equal(tag_page1["total_pages"], 2, "标签筛选 total_pages")
    check_equal(
        [item["id"] for item in tag_page1["items"]], [ids[10], ids[6]], "学习标签第 1 页"
    )
    check_equal(
        [item["id"] for item in tag_page2["items"]], [ids[3], ids[0]], "学习标签第 2 页"
    )
    check_equal(api.list(tag=" 学习 ")["total"], 4, "标签筛选应去空白")
    check_equal(api.list(tag="不存在")["total"], 0, "不存在的标签返回空")

    # 组合条件为 AND。
    combined = api.list(status="pending", keyword="单词", tag="学习")
    check_equal([item["id"] for item in combined["items"]], [ids[10], ids[0]], "组合筛选")
    check_equal(api.list(status="completed", keyword="单词", tag="学习")["total"], 0, "组合无结果")
    check_equal(api.list(keyword="单词", tag="生活")["total"], 0, "关键字与标签同时满足")

    # 标签统计只包含使用中的非空标签。
    tag_counts = {item["name"]: item["count"] for item in api.tags()}
    check_equal(tag_counts, {"学习": 4, "生活": 4, "紧急": 3}, "标签统计")
    check(all(item["count"] > 0 for item in api.tags()), "标签计数应大于 0")


@test("单条设置完成 / 待办及幂等")
def test_single_status(ctx: TestContext) -> None:
    api = ctx.client
    ids = ctx.state["ids"]

    updated = api.set_status(ids[0], True)
    check_equal(updated["completed"], True, "单条设为已完成")
    first_updated_at = updated["updated_at"]
    check_equal(api.todo(ids[0])["completed"], True, "按 id 查询应看到新状态")

    repeated = api.set_status(ids[0], True)
    check_equal(repeated["completed"], True, "重复设置仍为已完成")
    check_equal(repeated["updated_at"], first_updated_at, "重复设置同一状态不应改动 updated_at")

    # 再完成一条，随后恢复为待办。
    api.set_status(ids[1], True)
    restored = api.set_status(ids[1], False)
    check_equal(restored["completed"], False, "单条恢复为待办")
    check_equal(api.todo(ids[1])["completed"], False, "恢复后按 id 查询")
    repeated_restore = api.set_status(ids[1], False)
    check_equal(repeated_restore["updated_at"], restored["updated_at"], "重复恢复不应改动时间")

    check_equal(api.list(status="completed", page_size=100)["total"], 1, "已完成总数")
    check_equal(api.list(status="pending", page_size=100)["total"], 11, "待办总数")
    check_equal(
        [item["id"] for item in api.list(status="completed")["items"]], [ids[0]], "已完成列表"
    )

    payload = api.call(
        "PATCH", f"{API_PREFIX}/todos/{ids[0]}/status", 422, json={"is_done": True}
    )
    check(payload["data"]["errors"], "单条状态请求也应校验字段")
    api.call("PATCH", f"{API_PREFIX}/todos/999999/status", 404, json={"completed": True})
    api.call("PATCH", f"{API_PREFIX}/todos/999999/status", 422, json={"completed": "yes"})


@test("批量设置完成 / 待办及幂等")
def test_bulk_status(ctx: TestContext) -> None:
    api = ctx.client
    ids = ctx.state["ids"]

    # 当前 1 条已完成、11 条待办；全部完成后实际改变 11 条。
    check_equal(api.set_all_status(True), 11, "批量完成应只统计实际改变的行")
    check_equal(api.set_all_status(True), 0, "再次批量完成应幂等")
    completed = api.list(status="completed", page_size=100)
    check_equal(completed["total"], 12, "全部完成后已完成总数")
    check(all(item["completed"] is True for item in completed["items"]), "所有事项应已完成")
    check_equal(api.list(status="pending")["total"], 0, "全部完成后没有待办")

    check_equal(api.set_all_status(False), 12, "批量恢复应更新全部 12 条")
    check_equal(api.set_all_status(False), 0, "再次批量恢复应幂等")
    check_equal(api.list(status="pending", page_size=100)["total"], 12, "全部恢复后待办总数")
    check_equal(api.list(status="completed")["total"], 0, "全部恢复后没有已完成")

    # 只传一条状态请求的字段，不允许连带修改其他内容。
    payload = api.call(
        "PATCH",
        f"{API_PREFIX}/todos/status",
        422,
        json={"completed": True, "title": "不应被接受"},
    )
    check(payload["data"]["errors"], "批量状态修改不应接受额外字段")
    check_equal(api.list(status="pending")["total"], 12, "校验失败不应修改状态")


@test("标签的设置、更换、清除与未删除数据统计")
def test_tags(ctx: TestContext) -> None:
    api = ctx.client
    ids = ctx.state["ids"]

    changed = api.set_tag(ids[5], "  灵感  ")
    check_equal(changed["tag"], "灵感", "自定义标签应去除首尾空白")
    check_equal(api.todo(ids[5])["tag"], "灵感", "自定义标签可按 id 查询")
    check_equal([item["id"] for item in api.list(tag="灵感")["items"]], [ids[5]], "按自定义标签筛选")
    check_equal({item["name"]: item["count"] for item in api.tags()}["灵感"], 1, "标签列表包含自定义标签")

    changed = api.set_tag(ids[5], "紧急")
    check_equal(changed["tag"], "紧急", "标签应可更换")
    check_equal(api.list(tag="灵感")["total"], 0, "更换后旧标签不再匹配")
    check_equal(api.list(tag="紧急")["total"], 4, "新标签计数包含更换后的事项")
    counts = {item["name"]: item["count"] for item in api.tags()}
    check_equal(counts.get("紧急"), 4, "标签列表计数同步更新")
    check("灵感" not in counts, "不再使用的标签应从列表移除")

    payload = api.call(
        "PATCH", f"{API_PREFIX}/todos/{ids[5]}/tag", 422, json={"tag": "   "}
    )
    check("tag" in error_fields(payload), "空白字符串不能作为标签")
    payload = api.call(
        "PATCH", f"{API_PREFIX}/todos/{ids[5]}/tag", 422, json={"tag": "标" * 21}
    )
    check("tag" in error_fields(payload), "超长标签应被拒绝")
    payload = api.call("PATCH", f"{API_PREFIX}/todos/{ids[5]}/tag", 422, json={})
    check("tag" in error_fields(payload), "tag 字段必填，清除需显式传 null")
    check_equal(api.todo(ids[5])["tag"], "紧急", "校验失败不应改动标签")

    cleared = api.set_tag(ids[5], None)
    check_equal(cleared["tag"], None, "传 null 应清除标签")
    check_equal(api.todo(ids[5])["tag"], None, "清除后按 id 查询")
    check_equal(api.list(tag="紧急")["total"], 3, "清除后标签计数恢复")
    check_equal({item["name"]: item["count"] for item in api.tags()}.get("紧急"), 3, "标签列表已更新")

    api.call("PATCH", f"{API_PREFIX}/todos/999999/tag", 404, json={"tag": "学习"})


@test("单条逻辑删除：所有查询与修改都看不到已删除数据")
def test_single_logical_delete(ctx: TestContext) -> None:
    api = ctx.client
    ids = ctx.state["ids"]
    deleted_id = ids[2]  # 提交周报 / 紧急

    api.set_status(ids[2], True)
    api.set_status(ids[3], True)

    deleted = api.call("DELETE", f"{API_PREFIX}/todos/{deleted_id}")
    check_equal(deleted["data"], {"deleted_count": 1}, "单条删除返回数量")
    api.call("DELETE", f"{API_PREFIX}/todos/{deleted_id}", 404)

    api.todo(deleted_id, 404)
    api.call(
        "PATCH",
        f"{API_PREFIX}/todos/{deleted_id}/status",
        404,
        json={"completed": False},
    )
    api.call(
        "PATCH", f"{API_PREFIX}/todos/{deleted_id}/tag", 404, json={"tag": "学习"}
    )

    all_items = api.list(page_size=100)
    check_equal(all_items["total"], 11, "删除后列表总数")
    check(deleted_id not in [item["id"] for item in all_items["items"]], "列表不包含已删除事项")
    completed = api.list(status="completed", page_size=100)
    check_equal([item["id"] for item in completed["items"]], [ids[3]], "已完成列表排除已删除")
    check_equal(api.list(status="pending", page_size=100)["total"], 10, "待办列表排除已删除")
    check_equal(api.list(keyword="提交周报")["total"], 0, "关键字搜索排除已删除")
    check_equal(api.list(keyword="导师")["total"], 0, "描述搜索排除已删除")
    check_equal(api.list(tag="紧急")["total"], 2, "标签筛选排除已删除")
    check_equal({item["name"]: item["count"] for item in api.tags()}["紧急"], 2, "标签统计排除已删除")

    # 批量把已完成恢复为待办时，已删除的第三条不能被更新，也不能被计数。
    check_equal(api.set_all_status(False), 1, "批量更新应只影响未删除的第 4 条")
    check_equal(api.todo(ids[3])["completed"], False, "未删除事项已恢复")
    check_equal(api.list(status="pending", page_size=100)["total"], 11, "当前全部未删除事项均为待办")

    # 精确检查数据库里的原始行：它仍然存在，且不参与业务操作。
    if ctx.db_path is not None:
        with closing(sqlite3.connect(ctx.db_path)) as connection:
            row = connection.execute(
                "SELECT title, completed, is_deleted, deleted_at FROM todos WHERE id = ?",
                (deleted_id,),
            ).fetchone()
        check(row is not None, "逻辑删除后数据库行必须仍然存在")
        title, completed_flag, is_deleted, deleted_at = row
        check_equal(title, "提交周报", "已删除行的内容应保留")
        check_equal(completed_flag, 1, "已删除行的状态不应被批量修改")
        check_equal(is_deleted, 1, "已删除行应带删除标记")
        check(deleted_at is not None, "已删除行应有 deleted_at")

    ctx.state["deleted_after_single"] = [deleted_id]


@test("批量逻辑删除：按已完成、待办和全部范围")
def test_bulk_delete(ctx: TestContext) -> None:
    api = ctx.client
    ids = ctx.state["ids"]
    earlier_deleted = ctx.state["deleted_after_single"]

    # 当前 11 条未删除且全部待办。把其中两条设为已完成。
    api.set_status(ids[0], True)
    api.set_status(ids[1], True)

    # 之前单独删除的第 3 条也是 completed=1，但绝不能被算进批量删除数量。
    deleted = api.call("DELETE", f"{API_PREFIX}/todos", params={"status": "completed"})
    check_equal(deleted["data"], {"deleted_count": 2}, "只删除未删除的已完成事项")
    check_equal(api.list(status="completed")["total"], 0, "已完成事项已清空")
    pending = api.list(status="pending", page_size=100)
    check_equal(pending["total"], 9, "批量删除已完成不应影响待办")
    pending_ids = {item["id"] for item in pending["items"]}
    check(ids[0] not in pending_ids and ids[1] not in pending_ids, "已完成事项不可见")
    check(all(item_id not in pending_ids for item_id in earlier_deleted), "此前删除的事项仍不可见")
    api.todo(ids[0], 404)
    api.todo(ids[1], 404)

    # 重复删除同一范围：幂等，返回 0。
    again = api.call("DELETE", f"{API_PREFIX}/todos", params={"status": "completed"})
    check_equal(again["data"], {"deleted_count": 0}, "重复批量删除已完成返回 0")

    # 删除所有待办。
    deleted = api.call("DELETE", f"{API_PREFIX}/todos", params={"status": "pending"})
    check_equal(deleted["data"], {"deleted_count": 9}, "删除全部未删除的待办")
    empty = api.list(page_size=100)
    check_equal(empty["total"], 0, "删除后列表为空")
    check_equal(empty["items"], [], "删除后 items 为空")
    check_equal(api.list(status="pending")["total"], 0, "没有待办")
    check_equal(api.list(status="completed")["total"], 0, "没有已完成")
    check_equal(api.tags(), [], "删除的标签不再出现在标签列表中")
    repeat = api.call("DELETE", f"{API_PREFIX}/todos", params={"status": "pending"})
    check_equal(repeat["data"], {"deleted_count": 0}, "重复批量删除待办返回 0")

    if ctx.db_path is not None:
        with closing(sqlite3.connect(ctx.db_path)) as connection:
            total_rows, active_rows, deleted_rows = connection.execute(
                """
                SELECT COUNT(*),
                       SUM(CASE WHEN is_deleted = 0 THEN 1 ELSE 0 END),
                       SUM(CASE WHEN is_deleted = 1 THEN 1 ELSE 0 END)
                FROM todos
                """
            ).fetchone()
        check_equal(total_rows, 12, "批量逻辑删除后物理行数不变")
        check_equal(active_rows, 0, "批量逻辑删除后没有未删除行")
        check_equal(deleted_rows, 12, "全部 12 行都只有删除标记")


@test("删除全部范围与多轮数据隔离")
def test_delete_all(ctx: TestContext) -> None:
    api = ctx.client

    # 新建 3 条，其中一条设为已完成，验证 all 不受完成状态限制。
    new_ids = [api.create(title=f"新一轮 {index}")["id"] for index in range(1, 4)]
    api.set_status(new_ids[1], True)
    check_equal(api.list(page_size=100)["total"], 3, "新一轮数据总数")

    deleted = api.call("DELETE", f"{API_PREFIX}/todos", params={"status": "all"})
    check_equal(deleted["data"], {"deleted_count": 3}, "删除全部应覆盖新旧状态")
    check_equal(api.list()["total"], 0, "删除全部后列表为空")
    for todo_id in new_ids:
        api.todo(todo_id, 404)
    repeat = api.call("DELETE", f"{API_PREFIX}/todos", params={"status": "all"})
    check_equal(repeat["data"], {"deleted_count": 0}, "重复删除全部返回 0")

    if ctx.db_path is not None:
        with closing(sqlite3.connect(ctx.db_path)) as connection:
            total_rows = connection.execute("SELECT COUNT(*) FROM todos").fetchone()[0]
            active_rows = connection.execute(
                "SELECT COUNT(*) FROM todos WHERE is_deleted = 0"
            ).fetchone()[0]
            latest = connection.execute(
                "SELECT title, completed, is_deleted, deleted_at FROM todos WHERE id = ?",
                (new_ids[1],),
            ).fetchone()
        check_equal(total_rows, 15, "逻辑删除不会减少物理行数")
        check_equal(active_rows, 0, "不应有未删除行")
        check(latest is not None, "新删除的行也必须保留")
        check_equal(latest[0], "新一轮 2", "删除不应清空字段")
        check_equal(latest[1], 1, "已删除行的完成状态保留")
        check_equal(latest[2], 1, "已删除行标记为 1")
        check(latest[3] is not None, "已删除行应记录删除时间")


@test("文档可访问且接口清单完整")
def test_docs(ctx: TestContext) -> None:
    api = ctx.client
    docs = api.raw("GET", "/docs")
    check_equal(docs.status_code, 200, "/docs 状态码")
    openapi_response = api.raw("GET", "/openapi.json")
    check_equal(openapi_response.status_code, 200, "/openapi.json 状态码")
    schema = openapi_response.json()
    paths = schema.get("paths", {})
    expected = {
        ("post", "/api/v1/todos"),
        ("get", "/api/v1/todos"),
        ("delete", "/api/v1/todos"),
        ("patch", "/api/v1/todos/status"),
        ("get", "/api/v1/todos/{todo_id}"),
        ("delete", "/api/v1/todos/{todo_id}"),
        ("patch", "/api/v1/todos/{todo_id}/status"),
        ("patch", "/api/v1/todos/{todo_id}/tag"),
        ("get", "/api/v1/tags"),
    }
    actual = {
        (method, path)
        for path, operations in paths.items()
        for method in operations
        if method in {"get", "post", "put", "patch", "delete"}
    }
    check_equal(actual, expected, "OpenAPI 应包含且只包含约定的业务接口")


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_until_ready(
    base_url: str, process: subprocess.Popen[str], output_path: Path
) -> None:
    session = requests.Session()
    session.trust_env = False
    deadline = time.monotonic() + 25
    last_error = ""
    while time.monotonic() < deadline:
        if process.poll() is not None:
            output = output_path.read_text(encoding="utf-8", errors="replace") if output_path.exists() else ""
            raise RuntimeError(f"测试服务提前退出（退出码 {process.returncode}）：\n{output[-3000:]}")
        try:
            response = session.get(
                f"{base_url}{API_PREFIX}/todos",
                params={"page_size": 1},
                timeout=1.5,
            )
            if response.status_code == 200:
                return
            last_error = f"HTTP {response.status_code}"
        except requests.RequestException as exc:
            last_error = str(exc)
        time.sleep(0.15)
    raise RuntimeError(f"等待测试服务启动超时：{last_error}")


@contextmanager
def api_server():
    external = os.getenv("API_TEST_BASE_URL", "").strip()
    if external:
        raw_db_path = os.getenv("API_TEST_DB_PATH", "").strip()
        db_path = Path(raw_db_path).expanduser().resolve() if raw_db_path else None
        print(f"使用已有服务：{external.rstrip('/')}")
        if db_path is None:
            print("未设置 API_TEST_DB_PATH，将跳过直接检查 SQLite 数据行的步骤。")
        yield external.rstrip("/"), db_path
        return

    port = free_port()
    base_url = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryDirectory(prefix="todo-api-test-", ignore_cleanup_errors=True) as temp_dir:
        temp_path = Path(temp_dir)
        db_path = temp_path / "todos.db"
        log_path = temp_path / "server.log"
        environment = os.environ.copy()
        environment["TODO_DB_PATH"] = str(db_path)
        environment["PYTHONUNBUFFERED"] = "1"

        with log_path.open("w", encoding="utf-8") as log_file:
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
                env=environment,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
            )
            try:
                wait_until_ready(base_url, process, log_path)
                print(f"已启动临时服务：{base_url}")
                print(f"临时数据库：{db_path}")
                yield base_url, db_path
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5)


def main() -> int:
    passed = 0
    failed = 0
    failures: list[tuple[str, str]] = []

    with api_server() as (base_url, db_path):
        context = TestContext(client=ApiClient(base_url), db_path=db_path)
        for name, func in TESTS:
            try:
                func(context)
            except AssertionError as exc:
                failed += 1
                failures.append((name, str(exc) or "断言失败"))
                print(f"[FAIL] {name}")
                print(f"       {exc}")
            except Exception as exc:  # noqa: BLE001 - 测试脚本需要报告所有异常
                failed += 1
                failures.append((name, f"{type(exc).__name__}: {exc}"))
                print(f"[FAIL] {name}")
                print(f"       {type(exc).__name__}: {exc}")
            else:
                passed += 1
                print(f"[PASS] {name}")

    print("-" * 64)
    if failed:
        print(f"测试完成：通过 {passed} 项，失败 {failed} 项")
        for name, reason in failures:
            print(f"  - {name}：{reason}")
        return 1
    print(f"测试完成：{passed} 项全部通过")
    if db_path is None:
        print("提示：未直接检查 SQLite，逻辑删除的物理行保留情况仅通过接口行为间接验证。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
