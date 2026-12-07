# Vibe Todo API 文档

- Base URL：`http://127.0.0.1:8000/api/v1`
- 数据格式：`application/json`（UTF-8 编码）
- 自动文档：[Swagger UI](http://127.0.0.1:8000/docs) · [ReDoc](http://127.0.0.1:8000/redoc) · [OpenAPI JSON](http://127.0.0.1:8000/openapi.json)
- 时间格式：UTC，ISO 8601，例如 `2026-11-30T16:04:54Z`
- 所有路径均相对 Base URL

---

## 1. 统一响应格式

### 成功

```json
{
  "code": 0,
  "message": "ok",
  "data": {}
}
```

- `code`：`0` 表示成功。
- `message`：人类可读的提示。
- `data`：业务数据，可能是对象、数组包装或 `null`。

### 失败

HTTP 状态码同时写入 `code`，且 `data` 为 `null`：

```json
{
  "code": 404,
  "message": "待办事项不存在或已被删除",
  "data": null
}
```

请求参数校验失败（HTTP 422）时额外返回 `errors`：

```json
{
  "code": 422,
  "message": "请求参数校验失败",
  "data": null,
  "errors": [
    {
      "field": "body.title",
      "message": "标题不能为空",
      "type": "value_error"
    }
  ]
}
```

### 状态码

| HTTP | 含义 | 典型场景 |
| --- | --- | --- |
| 200 | 成功 | 查询、修改、删除、批量操作 |
| 201 | 创建成功 | `POST /todos` |
| 404 | 不存在 | ID 不存在 / 已逻辑删除 / 未知接口 |
| 405 | 方法不允许 | 对只读路径使用错误方法 |
| 422 | 参数校验失败 | 空标题、页码小于 1、缺少必填 query |
| 500 | 服务端异常 | 未捕获异常，统一返回 JSON 信封 |

---

## 2. 数据模型

### Todo

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `id` | integer | 自增主键 |
| `title` | string | 标题，1–200 字符，前后空白会被清理 |
| `description` | string \| null | 描述，最多 2000 字符；空字符串会存为 `null` |
| `completed` | boolean | 是否已完成 |
| `tags` | string[] | 标签，最多 8 个，每个最多 20 字符；自动去重 |
| `completed_at` | string \| null | 完成时间；恢复待办后为 `null` |
| `created_at` | string | 创建时间 |
| `updated_at` | string | 最后更新时间 |

已逻辑删除的事项不会出现在任何接口响应中，因此响应模型不暴露 `is_deleted` 和 `deleted_at`。

### 分页对象

```json
{
  "page": 1,
  "page_size": 10,
  "total": 23,
  "total_pages": 3,
  "has_prev": false,
  "has_next": true
}
```

- `page` 从 1 开始。
- `page_size` 范围 `1–100`，默认 `10`。
- `total_pages` 在总数为 0 时为 0。
- 页码超过总页数时返回空 `items`，前端会自动回到最后一页。

---

## 3. 新增待办

### `POST /todos`

创建一条待办，可同时创建/复用标签。

请求体：

| 字段 | 必填 | 类型 | 约束 |
| --- | --- | --- | --- |
| `title` | 是 | string | 1–200 字符，不能全为空白 |
| `description` | 否 | string \| null | 最多 2000 字符 |
| `tags` | 否 | string[] | 最多 8 个，每个最多 20 字符 |

```bash
curl -X POST http://127.0.0.1:8000/api/v1/todos \
  -H "Content-Type: application/json" \
  -d '{
    "title": "读完《人类简史》第三章",
    "description": "重点看认知革命，做三页笔记。",
    "tags": ["学习", "阅读"]
  }'
```

响应 `201 Created`：

```json
{
  "code": 0,
  "message": "创建成功",
  "data": {
    "id": 1,
    "title": "读完《人类简史》第三章",
    "description": "重点看认知革命，做三页笔记。",
    "completed": false,
    "tags": ["学习", "阅读"],
    "completed_at": null,
    "created_at": "2026-11-30T16:04:54Z",
    "updated_at": "2026-11-30T16:04:54Z"
  }
}
```

标签规则：

- 会去掉标签前后的空白和开头的 `#`；
- 同一请求内按大小写不敏感去重；
- 数据库中不存在的标签会自动创建；
- 标签顺序可能按名称排序返回。

---

## 4. 分页查询

### `GET /todos`

支持状态、关键字、标签筛选与排序。

| Query | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `status` | `all` \| `active` \| `completed` | `all` | 全部 / 待办 / 已完成 |
| `q` | string | 无 | 在标题、描述中做不区分大小写的模糊搜索，最多 100 字符 |
| `tag` | string | 无 | 标签名精确匹配，最多 20 字符 |
| `page` | integer | `1` | 页码，最小 1 |
| `page_size` | integer | `10` | 每页条数，1–100 |
| `sort` | `created_at` \| `updated_at` \| `title` | `created_at` | 排序字段 |
| `order` | `asc` \| `desc` | `desc` | 排序方向 |

示例：

```bash
# 全部事项，第 1 页，每页 10 条
curl "http://127.0.0.1:8000/api/v1/todos?status=all&page=1&page_size=10"

# 所有待办
curl "http://127.0.0.1:8000/api/v1/todos?status=active"

# 所有已完成
curl "http://127.0.0.1:8000/api/v1/todos?status=completed"

# 关键字 + 分页
curl "http://127.0.0.1:8000/api/v1/todos?q=牛奶&page=1&page_size=5"

# 标签 + 分页
curl "http://127.0.0.1:8000/api/v1/todos?tag=%E5%AD%A6%E4%B9%A0&page=1&page_size=5"

# 按标题升序
curl "http://127.0.0.1:8000/api/v1/todos?sort=title&order=asc"
```

响应 `200 OK`：

```json
{
  "code": 0,
  "message": "ok",
  "data": {
    "items": [
      {
        "id": 2,
        "title": "买牛奶和咖啡豆",
        "description": "下班路过超市",
        "completed": false,
        "tags": ["生活"],
        "completed_at": null,
        "created_at": "2026-11-30T16:04:55Z",
        "updated_at": "2026-11-30T16:04:55Z"
      }
    ],
    "pagination": {
      "page": 1,
      "page_size": 10,
      "total": 1,
      "total_pages": 1,
      "has_prev": false,
      "has_next": false
    }
  }
}
```

说明：

- 关键字中的 `%`、`_`、反斜杠按普通字符转义，不会被当作 SQL 通配符。
- 所有查询自动排除已逻辑删除的记录。
- `status=completed` 与 `q`、`tag` 可以叠加，属于 AND 关系。

---

## 5. 统计

### `GET /todos/stats`

```bash
curl http://127.0.0.1:8000/api/v1/todos/stats
```

```json
{
  "code": 0,
  "message": "ok",
  "data": {
    "total": 8,
    "active": 6,
    "completed": 2,
    "completion_rate": 25.0
  }
}
```

| 字段 | 说明 |
| --- | --- |
| `total` | 未删除事项总数 |
| `active` | 未删除且未完成 |
| `completed` | 未删除且已完成 |
| `completion_rate` | `completed / total * 100`，保留一位小数；总数为 0 时为 0.0 |

---

## 6. 按 ID 查询

### `GET /todos/{id}`

```bash
curl http://127.0.0.1:8000/api/v1/todos/1
```

```json
{
  "code": 0,
  "message": "ok",
  "data": {
    "id": 1,
    "title": "读完《人类简史》第三章",
    "description": "重点看认知革命，做三页笔记。",
    "completed": false,
    "tags": ["学习", "阅读"],
    "completed_at": null,
    "created_at": "2026-11-30T16:04:54Z",
    "updated_at": "2026-11-30T16:04:54Z"
  }
}
```

不存在或已逻辑删除：

```json
{
  "code": 404,
  "message": "待办事项不存在或已被删除",
  "data": null
}
```

---

## 7. 修改事项

### `PATCH /todos/{id}`

只更新请求体中出现的字段，属于局部更新。

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `title` | string | 可选；1–200 字符，不能为 `null` |
| `description` | string \| null | 可选；最多 2000 字符，传 `null` 可清空 |
| `tags` | string[] | 可选；**整体替换**，传 `[]` 清空；不传则保持不变 |

```bash
curl -X PATCH http://127.0.0.1:8000/api/v1/todos/1 \
  -H "Content-Type: application/json" \
  -d '{
    "title": "读完《人类简史》第四、五章",
    "description": "补充农业革命笔记",
    "tags": ["学习", "阅读", "紧急"]
  }'
```

响应 `200 OK`，`data` 为修改后的事项。

如果传入未知字段（例如 `completed`），因模型禁止额外字段，会得到 422。完成状态请使用下面两个专用接口。

---

## 8. 完成状态

### `PATCH /todos/{id}/completion`

单条事项设为已完成或恢复待办。幂等。

```bash
# 设为已完成
curl -X PATCH http://127.0.0.1:8000/api/v1/todos/1/completion \
  -H "Content-Type: application/json" \
  -d '{"completed": true}'

# 恢复为待办
curl -X PATCH http://127.0.0.1:8000/api/v1/todos/1/completion \
  -H "Content-Type: application/json" \
  -d '{"completed": false}'
```

- `completed=true`：写入 `completed_at`。
- `completed=false`：清空 `completed_at`。
- 返回修改后的完整事项。
- ID 不存在或已删除返回 404。

### `PATCH /todos/completion`

批量状态迁移：

```bash
# 所有待办 → 已完成
curl -X PATCH http://127.0.0.1:8000/api/v1/todos/completion \
  -H "Content-Type: application/json" \
  -d '{"completed": true}'

# 所有已完成 → 待办
curl -X PATCH http://127.0.0.1:8000/api/v1/todos/completion \
  -H "Content-Type: application/json" \
  -d '{"completed": false}'
```

```json
{
  "code": 0,
  "message": "全部待办已设为完成",
  "data": {
    "affected": 6,
    "completed": true,
    "updated_at": "2026-11-30T16:10:00Z"
  }
}
```

`affected` 是实际发生状态变化的条数，不包含已经处于目标状态或已逻辑删除的事项。

---

## 9. 标签

### `PUT /todos/{id}/tags`

用请求中的数组整体替换事项标签，空数组表示清空。响应为更新后的事项。

```bash
curl -X PUT http://127.0.0.1:8000/api/v1/todos/1/tags \
  -H "Content-Type: application/json" \
  -d '{"tags": ["学习", "紧急"]}'
```

### `GET /tags`

返回未被逻辑删除的事项所使用的标签，按使用次数从多到少排序。

```bash
curl http://127.0.0.1:8000/api/v1/tags
```

```json
{
  "code": 0,
  "message": "ok",
  "data": {
    "items": [
      { "name": "生活", "count": 5 },
      { "name": "学习", "count": 3 },
      { "name": "紧急", "count": 2 }
    ],
    "total": 3
  }
}
```

标签没有单独的增删接口：创建/修改事项时自动维护。

---

## 10. 逻辑删除

### `DELETE /todos/{id}`

逻辑删除一条。

```bash
curl -X DELETE http://127.0.0.1:8000/api/v1/todos/1
```

```json
{
  "code": 0,
  "message": "已删除",
  "data": {
    "deleted": 1,
    "scope": "id"
  }
}
```

删除后：

- `GET /todos/1` 返回 404；
- 列表、搜索、标签统计不再包含它；
- 修改、完成状态切换返回 404；
- 物理表行仍在，`is_deleted=true`、`deleted_at` 有值。

### `DELETE /todos?scope=...`

按范围逻辑删除，`scope` 必填：

| scope | 删除范围 |
| --- | --- |
| `completed` | 所有未删除的已完成事项 |
| `active` | 所有未删除的待办事项 |
| `all` | 所有未删除事项 |

```bash
# 删除全部已完成
curl -X DELETE "http://127.0.0.1:8000/api/v1/todos?scope=completed"

# 删除全部待办
curl -X DELETE "http://127.0.0.1:8000/api/v1/todos?scope=active"

# 删除全部
curl -X DELETE "http://127.0.0.1:8000/api/v1/todos?scope=all"
```

```json
{
  "code": 0,
  "message": "已逻辑删除 6 条事项",
  "data": {
    "deleted": 6,
    "scope": "all"
  }
}
```

缺少 `scope` 会返回 422，避免误删全部。

---

## 11. 健康检查

### `GET /health`

```bash
curl http://127.0.0.1:8000/api/v1/health
```

```json
{
  "code": 0,
  "message": "ok",
  "data": {
    "status": "healthy",
    "version": "1.0.0",
    "time": "2026-11-30T16:20:00Z"
  }
}
```

---

## 12. 一次完整的 curl 流程

```bash
BASE="http://127.0.0.1:8000/api/v1"

# 1. 新增
curl -s -X POST "$BASE/todos" \
  -H "Content-Type: application/json" \
  -d '{"title":"买牛奶","description":"下班路过超市","tags":["生活"]}'

# 2. 查看全部（分页）
curl -s "$BASE/todos?status=all&page=1&page_size=10"

# 3. 搜索
curl -s "$BASE/todos?q=牛奶&page=1&page_size=10"

# 4. 按标签筛选
curl -s "$BASE/todos?tag=%E7%94%9F%E6%B4%BB&page=1&page_size=10"

# 5. 完成
curl -s -X PATCH "$BASE/todos/1/completion" \
  -H "Content-Type: application/json" \
  -d '{"completed":true}'

# 6. 改标签
curl -s -X PUT "$BASE/todos/1/tags" \
  -H "Content-Type: application/json" \
  -d '{"tags":["生活","紧急"]}'

# 7. 逻辑删除
curl -s -X DELETE "$BASE/todos/1"

# 8. 删除后查询应得到 404
curl -s "$BASE/todos/1"
```

---

## 13. 实现位置

| 功能 | 文件 |
| --- | --- |
| 路由与参数声明 | `backend/app/routers/todos.py` |
| 响应/请求模型 | `backend/app/schemas.py` |
| 查询、逻辑删除、标签逻辑 | `backend/app/service.py` |
| ORM 表结构 | `backend/app/models.py` |
| 统一异常信封 | `backend/app/main.py` |
| 自动化测试 | `backend/tests/test_api.py` |

更完整的演示数据可以运行：

```powershell
cd backend
.\.venv\Scripts\python.exe scripts\seed_demo.py
```
