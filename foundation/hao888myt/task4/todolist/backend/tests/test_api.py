from fastapi.testclient import TestClient

API = "/api/v1"


def create_task(client: TestClient, title: str, tags: list[str] | None = None) -> dict:
    # 建一条事项并返回响应 data
    payload = {"title": title, "description": "", "tags": tags or []}
    response = client.post(f"{API}/tasks", json=payload)
    assert response.status_code == 201
    return response.json()["data"]


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["data"]["status"] == "up"


def test_create_task_with_tags(client: TestClient) -> None:
    task = create_task(client, "学习 FastAPI", ["学习", "紧急"])
    assert task["status"] == "pending"
    assert [tag["name"] for tag in task["tags"]] == ["学习", "紧急"]


def test_create_task_requires_title(client: TestClient) -> None:
    response = client.post(f"{API}/tasks", json={"title": ""})
    assert response.status_code == 422
    assert response.json()["code"] == 422


def test_list_tasks_pagination(client: TestClient) -> None:
    for index in range(3):
        create_task(client, f"事项 {index}")
    response = client.get(f"{API}/tasks", params={"page": 1, "page_size": 2})
    data = response.json()["data"]
    assert data["total"] == 3
    assert len(data["items"]) == 2
    assert data["total_pages"] == 2


def test_filter_tasks_by_status(client: TestClient) -> None:
    done = create_task(client, "已完成事项")
    create_task(client, "待办事项")
    client.patch(f"{API}/tasks/{done['id']}/status", json={"status": "completed"})
    pending_total = client.get(f"{API}/tasks", params={"status": "pending"}).json()["data"]["total"]
    completed_total = client.get(f"{API}/tasks", params={"status": "completed"}).json()["data"]["total"]
    assert pending_total == 1
    assert completed_total == 1


def test_search_tasks(client: TestClient) -> None:
    create_task(client, "买牛奶")
    create_task(client, "写代码")
    response = client.get(f"{API}/tasks/search", params={"keyword": "牛奶"})
    data = response.json()["data"]
    assert data["total"] == 1
    assert data["items"][0]["title"] == "买牛奶"


def test_get_task_by_id(client: TestClient) -> None:
    task = create_task(client, "按 id 查询")
    response = client.get(f"{API}/tasks/{task['id']}")
    assert response.status_code == 200
    assert response.json()["data"]["id"] == task["id"]


def test_get_missing_task_returns_404(client: TestClient) -> None:
    response = client.get(f"{API}/tasks/999999")
    assert response.status_code == 404
    assert response.json()["code"] == 404


def test_update_task_title(client: TestClient) -> None:
    task = create_task(client, "旧标题")
    response = client.patch(f"{API}/tasks/{task['id']}", json={"title": "新标题"})
    assert response.json()["data"]["title"] == "新标题"


def test_change_single_status(client: TestClient) -> None:
    task = create_task(client, "状态流转")
    completed = client.patch(
        f"{API}/tasks/{task['id']}/status",
        json={"status": "completed"},
    ).json()["data"]
    assert completed["status"] == "completed"
    assert completed["completed_at"] is not None
    pending = client.patch(
        f"{API}/tasks/{task['id']}/status",
        json={"status": "pending"},
    ).json()["data"]
    assert pending["completed_at"] is None


def test_change_all_status(client: TestClient) -> None:
    create_task(client, "事项 A")
    create_task(client, "事项 B")
    affected = client.patch(f"{API}/tasks/status", json={"status": "completed"}).json()["data"]["affected"]
    assert affected == 2
    total = client.get(f"{API}/tasks", params={"status": "completed"}).json()["data"]["total"]
    assert total == 2


def test_replace_tags_and_filter(client: TestClient) -> None:
    task = create_task(client, "换标签", ["生活"])
    updated = client.put(
        f"{API}/tasks/{task['id']}/tags",
        json={"tags": ["学习", "紧急"]},
    ).json()["data"]
    assert [tag["name"] for tag in updated["tags"]] == ["学习", "紧急"]
    tags = client.get(f"{API}/tags").json()["data"]
    tag_id = next(item["id"] for item in tags if item["name"] == "学习")
    filtered = client.get(f"{API}/tags/{tag_id}/tasks").json()["data"]
    assert filtered["total"] == 1


def test_soft_delete_hides_task(client: TestClient) -> None:
    task = create_task(client, "待删除事项")
    response = client.delete(f"{API}/tasks/{task['id']}")
    assert response.status_code == 200
    assert response.json()["data"]["affected"] == 1
    assert client.get(f"{API}/tasks/{task['id']}").status_code == 404
    listed = client.get(f"{API}/tasks", params={"page_size": 100}).json()["data"]
    assert task["id"] not in [item["id"] for item in listed["items"]]
    searched = client.get(f"{API}/tasks/search", params={"keyword": "待删除"}).json()["data"]
    assert searched["total"] == 0


def test_bulk_delete_requires_confirm(client: TestClient) -> None:
    create_task(client, "批量删除")
    response = client.delete(f"{API}/tasks", params={"status": "all"})
    assert response.status_code == 400
    confirmed = client.delete(f"{API}/tasks", params={"status": "all", "confirm": "true"})
    assert confirmed.status_code == 200


def test_bulk_delete_completed_only(client: TestClient) -> None:
    done = create_task(client, "已完成")
    create_task(client, "待办")
    client.patch(f"{API}/tasks/{done['id']}/status", json={"status": "completed"})
    response = client.delete(f"{API}/tasks", params={"status": "completed"})
    assert response.json()["data"]["affected"] == 1
    remaining = client.get(f"{API}/tasks", params={"page_size": 100}).json()["data"]
    assert remaining["total"] == 1
    assert remaining["items"][0]["title"] == "待办"
