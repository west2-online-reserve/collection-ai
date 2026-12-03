# TodoList 接口文档

## 基础信息

- Base URL：`http://127.0.0.1:8000/api/v1`
- 数据格式：`application/json; charset=utf-8`
- Swagger UI：`http://127.0.0.1:8000/docs`
- OpenAPI JSON：`http://127.0.0.1:8000/openapi.json`

## 统一响应

成功与失败都使用同一层信封，前端只需解析一种结构：

```json
{
  "code": 0,
  "message": "ok",
  "data": {}
}
```

| 字段 | 说明 |
| --- | --- |
| code | `0` 表示成功；非 0 表示失败，取值与 HTTP 状态码一致 |
| message | 成功提示或失败原因 |
| data | 业务数据；失败时为 `null` |

分页接口的 `data` 结构：

```json
{
  "items": [],
  "total": 42,
  "page": 1,
  "page_size": 10,
  "total_pages": 5
}
```

## 状态码

| HTTP | 含义 |
| --- | --- |
| 200 | 请求成功 |
| 201 | 创建成功 |
| 400 | 参数或业务规则不合法（如删除全部未确认） |
| 404 | 事项或标签不存在（含已被逻辑删除） |
| 422 | 请求体校验失败（如标题为空） |
| 500 | 服务器内部错误 |

## 数据模型

### 事项 Task

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| id | int | 主键 |
| title | string | 标题，1–200 字符 |
| description | string | 描述，最多 2000 字符，可为空 |
| status | string | `pending`（待办）或 `completed`（已完成） |
| created_at | datetime | 创建时间 |
| updated_at | datetime | 最后更新时间 |
| completed_at | datetime / null | 完成时间，回到待办时清空 |
| tags | array | 标签列表，元素为 `{id, name}` |

### 标签 Tag

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| id | int | 主键 |
| name | string | 名称，唯一，1–50 字符 |
| task_count | int | 关联的未删除事项数量（仅列表接口返回） |

## 接口清单

| 方法 | 路径 | 功能 |
| --- | --- | --- |
| POST | `/tasks` | 新增事项 |
| PATCH | `/tasks/{task_id}` | 修改标题或描述 |
| PATCH | `/tasks/{task_id}/status` | 单条事项切换状态 |
| PATCH | `/tasks/status` | 全部事项切换状态 |
| PUT | `/tasks/{task_id}/tags` | 整体替换事项标签 |
| GET | `/tasks` | 分页查询事项 |
| GET | `/tasks/search` | 关键字检索（分页） |
| GET | `/tasks/{task_id}` | 按 id 查询 |
| GET | `/tags` | 标签列表（含计数） |
| POST | `/tags` | 新建标签 |
| GET | `/tags/{tag_id}/tasks` | 按标签筛选（分页） |
| DELETE | `/tasks/{task_id}` | 逻辑删除单条 |
| DELETE | `/tasks?status=...` | 批量逻辑删除 |
| GET | `/health` | 健康检查 |

> 逻辑删除：以上所有查询、统计、更新接口都只作用于 `is_deleted = 0` 的记录；对已删除的 id 执行查询或修改一律返回 404。

---

## 新增事项

`POST /tasks`

请求体：

```json
{
  "title": "整理接口文档",
  "description": "覆盖全部端点",
  "tags": ["学习", "紧急"]
}
```

- `title` 必填，1–200 字符，首尾空格会被去除
- `description` 可选，默认空字符串
- `tags` 可选，标签不存在时会自动创建；单个事项最多 10 个标签，每个标签名最多 50 字符

响应 `201`：

```json
{
  "code": 0,
  "message": "创建成功",
  "data": {
    "id": 1,
    "title": "整理接口文档",
    "description": "覆盖全部端点",
    "status": "pending",
    "created_at": "2026-11-30T20:19:10",
    "updated_at": "2026-11-30T20:19:10",
    "completed_at": null,
    "tags": [
      { "id": 1, "name": "学习" },
      { "id": 2, "name": "紧急" }
    ]
  }
}
```

## 修改标题或描述

`PATCH /tasks/{task_id}`

请求体（字段均可选，只改传入的字段）：

```json
{
  "title": "整理接口文档 V2",
  "description": "补充示例"
}
```

响应 `200`，`data` 为更新后的事项。

## 单条事项切换状态

`PATCH /tasks/{task_id}/status`

请求体：

```json
{ "status": "completed" }
```

`status` 仅接受 `pending` / `completed`。置为 `completed` 时写入 `completed_at`；改回 `pending` 时清空。

响应 `200`，`data` 为更新后的事项。

## 全部事项切换状态

`PATCH /tasks/status`

请求体：

```json
{ "status": "completed" }
```

把全部未删除且状态不等于目标值的事项批量更新。

响应 `200`：

```json
{ "code": 0, "message": "更新成功", "data": { "affected": 7 } }
```

## 替换事项标签

`PUT /tasks/{task_id}/tags`

请求体：

```json
{ "tags": ["学习", "生活"] }
```

传空数组即清空标签。响应 `200`，`data` 为更新后的事项。

## 分页查询事项

`GET /tasks?status=all&page=1&page_size=10`

| 参数 | 位置 | 必填 | 说明 |
| --- | --- | --- | --- |
| status | query | 否 | `all`（默认）/ `pending` / `completed` |
| keyword | query | 否 | 标题或描述包含该关键字时命中 |
| page | query | 否 | 页码，从 1 开始 |
| page_size | query | 否 | 每页条数，默认 10，最大 100 |

响应 `200`：

```json
{
  "code": 0,
  "message": "ok",
  "data": {
    "items": [
      {
        "id": 2,
        "title": "买牛奶",
        "description": "顺路",
        "status": "pending",
        "created_at": "2026-11-30T20:20:00",
        "updated_at": "2026-11-30T20:20:00",
        "completed_at": null,
        "tags": [{ "id": 3, "name": "生活" }]
      }
    ],
    "total": 1,
    "page": 1,
    "page_size": 10,
    "total_pages": 1
  }
}
```

## 关键字检索

`GET /tasks/search?keyword=牛奶&page=1&page_size=10`

`keyword` 必填，同时对标题与描述做不区分大小写的包含匹配，按创建时间倒序。

响应结构同分页查询。

## 按 id 查询

`GET /tasks/{task_id}`

响应 `200`，`data` 为事项详情；不存在或已逻辑删除时返回 `404`：

```json
{ "code": 404, "message": "事项 99 不存在", "data": null }
```

## 标签列表

`GET /tags`

```json
{
  "code": 0,
  "message": "ok",
  "data": [
    { "id": 1, "name": "学习", "task_count": 3 },
    { "id": 2, "name": "紧急", "task_count": 1 }
  ]
}
```

## 新建标签

`POST /tags`

```json
{ "name": "阅读" }
```

已存在同名标签时直接返回该标签，不报错。

## 按标签筛选

`GET /tags/{tag_id}/tasks?page=1&page_size=10`

只返回未删除且带有该标签的事项，分页结构同上。标签不存在时返回 `404`。

## 逻辑删除单条事项

`DELETE /tasks/{task_id}`

```json
{ "code": 0, "message": "删除成功", "data": { "affected": 1 } }
```

数据库中的行保留，仅把 `is_deleted` 置为 `1`。重复删除同一 id 返回 `404`。

## 批量逻辑删除

| 请求 | 作用 |
| --- | --- |
| `DELETE /tasks?status=completed` | 删除所有已完成事项 |
| `DELETE /tasks?status=pending` | 删除所有待办事项 |
| `DELETE /tasks?status=all&confirm=true` | 删除所有事项 |

`status=all` 必须带 `confirm=true`，否则返回 `400`：

```json
{ "code": 400, "message": "删除全部事项需要 confirm=true 确认", "data": null }
```

空库执行不会报错，返回 `{ "affected": 0 }`。

## 健康检查

`GET /health`

```json
{ "code": 0, "message": "ok", "data": { "status": "up" } }
```
