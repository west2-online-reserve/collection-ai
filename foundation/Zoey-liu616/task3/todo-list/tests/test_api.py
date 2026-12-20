import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app


@pytest.fixture
def api(tmp_path):
    db_path = tmp_path / "test.sqlite3"
    with TestClient(create_app(db_path)) as client:
        yield client, db_path


def add(client, title="读书", **kwargs):
    response = client.post("/api/todos", json={"title": title, **kwargs})
    assert response.status_code == 201, response.text
    return response.json()


def list_todos(client, **params):
    response = client.get("/api/todos", params=params)
    assert response.status_code == 200, response.text
    return response.json()


def test_create_persists_and_gets_by_id(api):
    client, db_path = api
    todo = add(client, " 读书 ", description=" 第一章 ", tags=["学习", "生活", " 学习 "])
    assert todo["title"] == "读书"
    assert todo["description"] == "第一章"
    assert todo["completed"] is False
    assert todo["priority"] == 3
    assert set(todo["tags"]) == {"学习", "生活"}
    with TestClient(create_app(db_path)) as restarted:
        assert restarted.get(f"/api/todos/{todo['id']}").json() == todo
        assert restarted.get("/api/todos/999").status_code == 404


def test_list_statuses_and_pagination(api):
    client, _ = api
    ids = [add(client, f"事项 {index}")["id"] for index in range(5)]
    client.patch(f"/api/todos/{ids[0]}/status", json={"completed": True}).raise_for_status()
    first = list_todos(client, page_size=2)
    assert [item["id"] for item in first["items"]] == ids[-1:-3:-1]
    assert (first["page"], first["page_size"], first["total"], first["total_pages"]) == (1, 2, 5, 3)
    assert [item["id"] for item in list_todos(client, page=2, page_size=2)["items"]] == ids[2:0:-1]
    assert list_todos(client, page=4, page_size=2)["items"] == []
    assert list_todos(client, status="pending")["total"] == 4
    assert list_todos(client, status="completed")["items"][0]["id"] == ids[0]


def test_keyword_and_tag_filters_compose_and_paginate(api):
    client, _ = api
    first = add(client, "Vue 入门", tags=["学习"])
    second = add(client, "复习", description="看 VUE 文档", tags=["学习", "紧急"])
    add(client, "Vue 完成", tags=["生活"])
    percent = add(client, "100%")
    add(client, "100 分")
    params = {"q": "vue", "tag": "学习", "status": "pending", "page_size": 1}
    data = list_todos(client, **params)
    assert data["total_pages"] == 2
    assert data["items"] == [second]
    assert list_todos(client, **params, page=2)["items"] == [first]
    assert list_todos(client, q="vue", page_size=1)["total_pages"] == 3
    assert list_todos(client, tag="学习", page_size=1)["total_pages"] == 2
    assert list_todos(client, q="%")["items"] == [percent]
    assert list_todos(client, tag="学")["total"] == 0


def test_single_status_change_and_tag_replacement(api):
    client, _ = api
    todo = add(client, tags=["旧标签"])
    path = f"/api/todos/{todo['id']}"
    for completed in (True, False):
        updated = client.patch(path + "/status", json={"completed": completed})
        assert updated.status_code == 200
        assert updated.json()["completed"] is completed
    updated = client.put(path + "/tags", json={"tags": ["新标签", "另一个"]})
    assert updated.status_code == 200
    assert set(updated.json()["tags"]) == {"新标签", "另一个"}
    assert list_todos(client, tag="旧标签")["total"] == 0
    assert client.put(path + "/tags", json={"tags": []}).json()["tags"] == []
    assert client.get("/api/tags").json() == []


def test_edit_tags_and_priority_together(api):
    client, _ = api
    todo = add(client, tags=["学习"], priority=1)
    assert todo["priority"] == 1
    path = f"/api/todos/{todo['id']}"
    response = client.put(path + "/settings", json={"tags": ["工作", " 自定义 "], "priority": 5})
    assert response.status_code == 200
    saved = response.json()
    assert saved == {**todo, "priority": 5, "tags": ["工作", "自定义"]}
    assert client.get(path).json() == saved
    assert client.put(path + "/settings", json={"tags": ["丢弃"], "priority": 6}).status_code == 422
    assert client.get(path).json() == saved
    assert client.put(path + "/tags", json={"tags": []}).json()["priority"] == 5
    assert client.patch(path + "/status", json={"completed": True}).json()["priority"] == 5


def test_priority_sorting_applies_before_pagination_and_respects_filters(api):
    client, _ = api
    def add_review(priority, tag="学习"):
        return add(client, "复习", priority=priority, tags=[tag])["id"]

    low = add_review(1)
    high = add_review(5)
    middle = add_review(3)
    newest_high = add_review(5)
    completed = add_review(5)
    client.patch(f"/api/todos/{completed}/status", json={"completed": True}).raise_for_status()
    deleted = add_review(5)
    client.delete(f"/api/todos/{deleted}").raise_for_status()
    add_review(5, tag="生活")
    add(client, "读书", tags=["学习"], priority=5)
    filters = {"status": "pending", "q": "复习", "tag": "学习", "page_size": 2}

    for sort, expected in (
        ("newest", [newest_high, middle, high, low]),
        ("priority_desc", [newest_high, high, middle, low]),
        ("priority_asc", [low, middle, newest_high, high]),
    ):
        first = list_todos(client, **filters, sort=sort)
        second = list_todos(client, **filters, sort=sort, page=2)
        assert first["total"] == 4
        assert first["total_pages"] == 2
        assert [item["id"] for item in first["items"] + second["items"]] == expected


def test_startup_migrates_existing_database_without_resetting_records(tmp_path):
    db_path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(db_path) as db:
        db.executescript("""
            CREATE TABLE todos (
                id INTEGER PRIMARY KEY,
                title TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                completed INTEGER NOT NULL DEFAULT 0 CHECK (completed IN (0, 1)),
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                deleted_at TEXT
            );
            CREATE TABLE tags (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE);
            CREATE TABLE todo_tags (
                todo_id INTEGER NOT NULL REFERENCES todos(id),
                tag_id INTEGER NOT NULL REFERENCES tags(id),
                PRIMARY KEY (todo_id, tag_id)
            );
            INSERT INTO todos (id, title, description, completed, created_at, deleted_at) VALUES
                (10, '旧事项', '旧备注', 1, '2026-12-12T12:00:00Z', NULL),
                (20, '已删除事项', '', 0, '2026-12-12T12:00:00Z', '2026-12-12T12:30:00Z');
            INSERT INTO tags VALUES (1, '学习'), (2, '生活');
            INSERT INTO todo_tags VALUES (10, 1), (20, 2);
        """)

    with TestClient(create_app(db_path)) as client:
        assert client.get("/api/todos/10").json() == {
            "id": 10, "title": "旧事项", "description": "旧备注", "completed": True,
            "created_at": "2026-12-12T12:00:00Z", "priority": 3, "tags": ["学习"],
            "due_at": None, "reminder_at": None, "reminder_enabled": False, "overdue": False,
        }
        assert client.get("/api/todos/20").status_code == 404
        assert client.put("/api/todos/10/settings", json={"tags": ["学习"], "priority": 4}).status_code == 200

    with TestClient(create_app(db_path)) as client:
        assert client.get("/api/todos/10").json()["priority"] == 4
        assert client.get("/api/tags").json() == ["学习"]
        assert add(client)["id"] == 21

    with sqlite3.connect(db_path) as db:
        assert db.execute("SELECT priority, deleted_at FROM todos WHERE id = 20").fetchone() == (
            3, "2026-12-12T12:30:00Z",
        )
        assert db.execute("SELECT todo_id, tag_id FROM todo_tags ORDER BY todo_id").fetchall() == [
            (10, 1), (20, 2),
        ]


def test_bulk_status_spans_pages_and_leaves_deleted_rows_untouched(api):
    client, db_path = api
    ids = [add(client, f"任务 {index}")["id"] for index in range(13)]
    client.delete(f"/api/todos/{ids[0]}").raise_for_status()
    client.patch(f"/api/todos/{ids[1]}/status", json={"completed": True}).raise_for_status()
    client.delete(f"/api/todos/{ids[1]}").raise_for_status()
    assert list_todos(client)["total_pages"] == 2
    for completed in (True, False):
        changed = client.patch("/api/todos/status", json={"completed": completed})
        assert changed.json() == {"affected": 11}
        assert list_todos(client, status="completed" if completed else "pending")["total"] == 11
        assert client.patch("/api/todos/status", json={"completed": completed}).json() == {"affected": 0}

    with sqlite3.connect(db_path) as db:
        assert db.execute("SELECT completed FROM todos WHERE deleted_at IS NOT NULL ORDER BY id").fetchall() == [(0,), (1,)]


def test_single_soft_delete_hides_item_and_preserves_database_rows(api):
    client, db_path = api
    todo = add(client, "隐藏事项", tags=["专用标签"])
    todo_id = todo["id"]
    path = f"/api/todos/{todo_id}"
    assert client.delete(path).json() == {"affected": 1}
    for params in ({}, {"q": "隐藏"}, {"status": "pending"}, {"tag": "专用标签"}):
        assert list_todos(client, **params)["total"] == 0
    assert client.get("/api/tags").json() == []
    assert client.get(path).status_code == 404
    assert client.patch(path + "/status", json={"completed": True}).status_code == 404
    assert client.put(path + "/tags", json={"tags": ["尝试修改"]}).status_code == 404
    assert client.put(path + "/settings", json={"tags": ["尝试修改"], "priority": 5}).status_code == 404
    assert client.put(path, json={"title": "尝试修改"}).status_code == 404
    assert client.delete(path).status_code == 404

    with sqlite3.connect(db_path) as db:
        assert db.execute(
            "SELECT completed, deleted_at IS NOT NULL, priority FROM todos WHERE id = ?", (todo_id,)
        ).fetchone() == (0, 1, 3)
        assert db.execute(
            "SELECT g.name FROM todo_tags tt JOIN tags g ON g.id = tt.tag_id WHERE tt.todo_id = ?",
            (todo_id,),
        ).fetchall() == [("专用标签",)]


@pytest.mark.parametrize(("status", "affected", "remaining"), [
    ("pending", 11, 11), ("completed", 11, 11), ("all", 22, 0),
])
def test_bulk_soft_delete_by_status_spans_pages(api, status, affected, remaining):
    client, db_path = api
    for index in range(22):
        todo = add(client, f"事项 {index}")
        if index % 2 == 0:
            client.patch(f"/api/todos/{todo['id']}/status", json={"completed": True}).raise_for_status()
    response = client.delete("/api/todos", params={"status": status})
    assert response.status_code == 200
    assert response.json() == {"affected": affected}
    assert list_todos(client)["total"] == remaining
    assert list_todos(client, status=status)["total"] == 0
    assert client.delete("/api/todos", params={"status": status}).json() == {"affected": 0}
    with sqlite3.connect(db_path) as db:
        assert db.execute("SELECT count(*), count(deleted_at) FROM todos").fetchone() == (22, affected)


@pytest.mark.parametrize(("method", "path", "payload"), [
    ("POST", "/api/todos", {"title": "  "}),
    ("POST", "/api/todos", {"title": "x" * 121}),
    ("POST", "/api/todos", {"title": "读书", "tags": [""]}),
    ("POST", "/api/todos", {"title": "读书", "tags": [str(i) for i in range(11)]}),
    ("POST", "/api/todos", {"title": "读书", "priority": 0}),
    ("POST", "/api/todos", {"title": "读书", "priority": 6}),
    ("POST", "/api/todos", {"title": "读书", "priority": 2.5}),
    ("POST", "/api/todos", {"title": "读书", "priority": "3"}),
    ("POST", "/api/todos", {"title": "读书", "priority": True}),
    ("POST", "/api/todos", {"title": "读书", "priority": None}),
    ("PATCH", "/api/todos/status", {"completed": "false"}),
    ("GET", "/api/todos?page=0", None),
    ("GET", "/api/todos?page_size=101", None),
    ("GET", "/api/todos?status=unknown", None),
    ("GET", "/api/todos?sort=unknown", None),
    ("GET", "/api/todos/99999999999999999999999", None),
    ("DELETE", "/api/todos", None),
])
def test_invalid_inputs(api, method, path, payload):
    client, _ = api
    assert client.request(method, path, json=payload).status_code == 422
    assert list_todos(client)["total"] == 0


def test_schedule_update_is_optional_timezone_aware_and_independent(api):
    client, _ = api
    todo = add(client, reminder_enabled=True, reminder_at="2020-01-01T09:00:00+08:00")
    assert todo["due_at"] is None
    assert todo["reminder_at"] == "2020-01-01T01:00:00.000Z"
    path = f"/api/todos/{todo['id']}"
    data = {
        "title": "改后的事项", "description": "改后的备注", "tags": ["工作"], "priority": 4,
        "due_at": "2020-01-02T12:30:00+08:00",
        "reminder_enabled": False, "reminder_at": todo["reminder_at"],
    }
    response = client.put(path, json=data)
    assert response.status_code == 200, response.text
    assert response.json() == {
        **todo, **data, "due_at": "2020-01-02T04:30:00.000Z", "overdue": True,
    }
    assert client.put(path + "/tags", json={"tags": []}).json()["due_at"] == "2020-01-02T04:30:00.000Z"
    assert client.patch(path + "/status", json={"completed": True}).json()["overdue"] is False
    cleared = client.put(path, json={"title": "取消截止和提醒"}).json()
    assert (cleared["due_at"], cleared["reminder_at"], cleared["reminder_enabled"]) == (None, None, False)
    assert cleared["completed"] is True


@pytest.mark.parametrize("schedule", [
    {"due_at": "2026-12-12"},
    {"due_at": "2026-12-12T08:00:00"},
    {"due_at": 12345},
    {"due_at": "2026-02-30T08:00:00Z"},
    {"reminder_at": "2026-12-12T08:00:00"},
    {"reminder_enabled": True},
    {"reminder_enabled": "true", "reminder_at": "2026-12-12T08:00:00Z"},
])
def test_invalid_schedule_returns_422(api, schedule):
    client, _ = api
    assert client.post("/api/todos", json={"title": "无效", **schedule}).status_code == 422


def test_schedule_shortcuts_and_due_order_apply_across_pages(api):
    client, _ = api
    now = datetime.now(timezone.utc)
    at = lambda **delta: (now + timedelta(**delta)).isoformat()
    past = add(client, "过去", due_at=at(hours=-1), priority=4)
    near = add(client, "接下来", due_at=at(hours=1), priority=2)
    later = add(client, "几天后", due_at=at(days=3), priority=5)
    far = add(client, "一个月后", due_at=at(days=30))
    none = add(client, "没有截止日期", priority=4)
    done = add(client, "完成", due_at=at(minutes=35), priority=5)
    client.patch(f"/api/todos/{done['id']}/status", json={"completed": True}).raise_for_status()
    deleted = add(client, "删除", due_at=at(minutes=45), priority=5)
    client.delete(f"/api/todos/{deleted['id']}").raise_for_status()

    def ids(**params):
        return [item["id"] for item in list_todos(client, **params)["items"]]

    assert ids(view="today", day_start=at(hours=-2), day_end=at(hours=2), sort="due_asc") == [
        past["id"], near["id"],
    ]
    assert client.get("/api/todos", params={"view": "today", "day_start": at(hours=-2)}).status_code == 422
    assert client.get("/api/todos", params={
        "view": "today", "day_start": at(hours=2), "day_end": at(hours=-2),
    }).status_code == 422
    assert ids(view="upcoming", sort="due_asc") == [near["id"], later["id"]]
    assert ids(view="important", sort="priority_desc") == [later["id"], none["id"], past["id"]]
    assert ids(status="completed") == [done["id"]]
    assert ids(sort="due_asc", page_size=2, page=2) == [near["id"], later["id"]]
    assert ids(sort="due_desc") == [far["id"], later["id"], near["id"], done["id"], past["id"], none["id"]]
    assert ids(sort="oldest") == [past["id"], near["id"], later["id"], far["id"], none["id"], done["id"]]


def test_reminders_are_claimed_once_and_exclude_disabled_completed_and_deleted(api):
    client, _ = api
    due = "2020-01-01T09:00:00Z"
    enabled = {"reminder_at": due, "reminder_enabled": True}
    pending = add(client, "待提醒", **enabled)
    add(client, "已关闭", reminder_at=due)
    add(client, "尚未到点", reminder_at="2099-12-31T23:59:00Z", reminder_enabled=True)
    done = add(client, "已完成", **enabled)
    deleted = add(client, "已删除", **enabled)
    client.patch(f"/api/todos/{done['id']}/status", json={"completed": True}).raise_for_status()
    client.delete(f"/api/todos/{deleted['id']}").raise_for_status()

    def claim():
        response = client.post("/api/reminders/due")
        assert response.status_code == 200
        return response.json()

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = list(pool.map(lambda _: claim(), range(2)))
    assert first + second == [{
        "id": pending["id"], "title": "待提醒", "reminder_at": "2020-01-01T09:00:00.000Z",
    }]
    path = f"/api/todos/{pending['id']}"
    client.put(path, json={"title": "只改名称", **enabled}).raise_for_status()
    assert claim() == []
    client.put(path, json={
        "title": "重新订时", "reminder_at": "2020-01-02T09:00:00Z", "reminder_enabled": True,
    }).raise_for_status()
    assert [item["id"] for item in claim()] == [pending["id"]]
    client.patch("/api/todos/status", json={"completed": True}).raise_for_status()
    assert claim() == []

