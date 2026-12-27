# Vibe Todo 2.0 · API 文档

本文档是手写接口说明；启动服务后还可以使用自动生成的 Swagger / ReDoc：

| 文档 | 地址 |
| --- | --- |
| Swagger UI | <http://127.0.0.1:8000/docs> |
| ReDoc | <http://127.0.0.1:8000/redoc> |
| OpenAPI JSON | <http://127.0.0.1:8000/openapi.json> |

---

## 1. 基本信息

| 项目 | 值 |
| --- | --- |
| Base URL | `http://127.0.0.1:8000/api/v1` |
| 数据格式 | JSON，请求头 `Content-Type: application/json` |
| 字符集 | UTF-8 |
| 认证 | 无（本地工具） |
| 时间格式 | ISO 8601 UTC，例如 `2026-12-26T16:00:00Z` |

所有接口路径都带 `/api/v1` 前缀；前端静态页面和接口文档在根路径。

---

## 2. 统一响应与状态码

### 2.1 成功响应

HTTP 状态码 `200`（创建为 `201`）：

```json
{
  "code": 0,
  "msg": "ok",
  "data": {}
}
```

- `code`：业务码，成功固定为 `0`。
- `msg`：给人看的提示信息。
- `data`：业务数据；批量删除、详情等结构见各接口。

### 2.2 失败响应

HTTP 状态码使用 `404` / `405` / `422` / `500` 等，业务 `code` 等于 HTTP 状态码，并保留同一个信封：

```json
{
  "code": 404,
  "msg": "待办事项不存在或已被删除",
  "data": null
}
```

参数校验失败时额外带 `errors`：

```json
{
  "code": 422,
  "msg": "请求参数校验失败",
  "data": null,
  "errors": [
    {
      "field": "body.title",
      "msg": "String should have at least 1 character",
      "type": "string_too_short"
    }
  ]
}
```

可能的错误：

| HTTP / code | 场景 |
| --- | --- |
| `404` | ID 不存在，或该事项已被逻辑删除；未知的 `/api/...` 路径 |
| `405` | 路径存在但方法不支持 |
| `422` | 查询参数或请求体校验失败；批量删除缺少 `scope` |
| `500` | 服务端未处理异常 |

> 已逻辑删除的数据对 API 来说等同于“不存在”：按 ID 查询、修改、切换完成状态、再次删除都会得到 `404`。

---

## 3. 数据模型

### 3.1 Todo

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `id` | integer | 自增主键 |
| `title` | string | 标题，1–200 字符 |
| `description` | string \| null | 补充描述，最多 2000 字符 |
| `completed` | boolean | 是否已完成 |
| `tags` | string[] | 标签名列表，最多 8 个 |
| `completed_at` | string \| null | 完成时间；恢复待办时清空 |
| `created_at` | string | 创建时间 |
| `updated_at` | string | 最近修改时间 |

> 响应中不暴露 `is_deleted` / `deleted_at`，这是内部逻辑删除字段。表中记录永久保留。

### 3.2 分页对象

`GET /api/v1/todos` 的 `data` 结构：

```json
{
  "items": [],
  "pagination": {
    "page": 1,
    "page_size": 10,
    "total": 0,
    "total_pages": 0,
    "has_prev": false,
    "has_next": false
  }
}
```

| 字段 | 说明 |
| --- | --- |
| `items` | 当前页事项数组 |
| `page` | 当前页码，从 1 开始 |
| `page_size` | 每页条数，1–100 |
| `total` | 符合条件的未删除事项总数 |
| `total_pages` | 总页数；总数为 0 时为 0 |
| `has_prev` / `has_next` | 是否有上一页 / 下一页 |

### 3.3 标签规则

- 创建或修改时自动把标签名写入 `tags` 表。
- 标签名去除首尾空白；开头的 `#` 会被去掉（`#学习` → `学习`）。
- 不区分大小写去重，保留第一次出现的写法。
- 请求里出现空标签、超长标签或超过 8 个标签都会得到 `422`。

---

## 4. 接口详解

### 4.1 健康检查

`GET /api/v1/health`

```json
{
  "code": 0,
  "msg": "ok",
  "data": {
    "status": "healthy",
    "version": "2.0.0",
    "time": "2026-12-26T16:00:00Z"
  }
}
```

---

### 4.2 新增待办

`POST /api/v1/todos`

请求体：

| 字段 | 必填 | 说明 |
| --- | --- | --- |
| `title` | 是 | 标题，1–200 字符 |
| `description` | 否 | 描述，最多 2000 字符 |
| `tags` | 否 | 标签字符串数组，最多 8 个，默认 `[]` |

请求示例：

```http
POST /api/v1/todos HTTP/1.1
Content-Type: application/json

{
  "title": "读完《人类简史》第三章",
  "description": "重点看认知革命那一节，整理三页读书笔记。",
  "tags": ["学习", "#阅读"]
}
```

响应 `201`：

```json
{
  "code": 0,
  "msg": "创建成功",
  "data": {
    "id": 1,
    "title": "读完《人类简史》第三章",
    "description": "重点看认知革命那一节，整理三页读书笔记。",
    "completed": false,
    "tags": ["学习", "阅读"],
    "completed_at": null,
    "created_at": "2026-12-26T16:00:00Z",
    "updated_at": "2026-12-26T16:00:00Z"
  }
}
```

---

### 4.3 分页查询事项

`GET /api/v1/todos`

查询参数：

| 参数 | 类型 | 默认 | 说明 |
| --- | --- | --- | --- |
| `status` | string | `all` | `all`=全部，`active`=待办，`completed`=已完成 |
| `q` | string | — | 标题或描述关键字，最长 100 字符，模糊匹配 |
| `tag` | string | — | 标签名，精确匹配，最长 20 字符 |
| `page` | integer | `1` | 页码，≥ 1 |
| `page_size` | integer | `10` | 每页条数，1–100 |
| `sort` | string | `created_at` | `created_at` / `updated_at` / `title` |
| `order` | string | `desc` | `asc` / `desc` |

参数可以组合，例如“待办 + 关键字 + 标签”。

**查看所有事项（分页）**

```http
GET /api/v1/todos?status=all&page=1&page_size=10
```

**查看所有待办（分页）**

```http
GET /api/v1/todos?status=active&page=1&page_size=10
```

**查看所有已完成（分页）**

```http
GET /api/v1/todos?status=completed&page=1&page_size=10
```

**关键字查询（分页）**

```http
GET /api/v1/todos?q=牛奶&page=1&page_size=10
```

**按标签筛选（分页）**

```http
GET /api/v1/todos?tag=生活&page=1&page_size=10
```

**组合筛选**

```http
GET /api/v1/todos?status=active&q=书&tag=学习&page=1&page_size=5
```

响应 `200`：

```json
{
  "code": 0,
  "msg": "ok",
  "data": {
    "items": [
      {
        "id": 1,
        "title": "读完《人类简史》第三章",
        "description": "重点看认知革命那一节，整理三页读书笔记。",
        "completed": false,
        "tags": ["学习", "阅读"],
        "completed_at": null,
        "created_at": "2026-12-26T16:00:00Z",
        "updated_at": "2026-12-26T16:00:00Z"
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

无匹配数据时返回 `items: []`、`total: 0`、`total_pages: 0`，HTTP 仍为 `200`。

---

### 4.4 按 ID 查询

`GET /api/v1/todos/{id}`

```http
GET /api/v1/todos/1
```

响应 `200`：

```json
{
  "code": 0,
  "msg": "ok",
  "data": {
    "id": 1,
    "title": "读完《人类简史》第三章",
    "description": "重点看认知革命那一节，整理三页读书笔记。",
    "completed": false,
    "tags": ["学习", "阅读"],
    "completed_at": null,
    "created_at": "2026-12-26T16:00:00Z",
    "updated_at": "2026-12-26T16:00:00Z"
  }
}
```

ID 不存在或已被逻辑删除：`404`。

---

### 4.5 修改标题、描述或标签

`PATCH /api/v1/todos/{id}`

只更新请求体中出现的字段；`tags` 传了就整体替换原标签。至少可以只传其中一个字段。

```json
{
  "title": "读完《人类简史》第四、五章",
  "description": "补充农业革命笔记"
}
```

响应 `200`，`data` 是更新后的事项：

```json
{
  "code": 0,
  "msg": "更新成功",
  "data": {
    "id": 1,
    "title": "读完《人类简史》第四、五章",
    "description": "补充农业革命笔记",
    "completed": false,
    "tags": ["学习", "阅读"],
    "completed_at": null,
    "created_at": "2026-12-26T16:00:00Z",
    "updated_at": "2026-12-26T16:10:00Z"
  }
}
```

请求体也可以用 `tags` 同时修改标签：

```json
{
  "title": "读完《人类简史》",
  "tags": ["学习", "紧急"]
}
```

---

### 4.6 替换标签

`PUT /api/v1/todos/{id}/tags`

用请求里的数组**整体替换**原标签：

```json
{
  "tags": ["学习", "紧急"]
}
```

响应 `200`：

```json
{
  "code": 0,
  "msg": "标签已更新",
  "data": {
    "id": 1,
    "title": "读完《人类简史》第三章",
    "description": "重点看认知革命那一节，整理三页读书笔记。",
    "completed": false,
    "tags": ["学习", "紧急"],
    "completed_at": null,
    "created_at": "2026-12-26T16:00:00Z",
    "updated_at": "2026-12-26T16:15:00Z"
  }
}
```

清空标签：

```json
{
  "tags": []
}
```

---

### 4.7 设置单条事项完成状态

`PATCH /api/v1/todos/{id}/completion`

**设为已完成：**

```json
{
  "completed": true
}
```

**恢复为待办：**

```json
{
  "completed": false
}
```

响应 `200`，`data` 为更新后的事项；完成时写入 `completed_at`，恢复时清空。

```json
{
  "code": 0,
  "msg": "已标记为完成",
  "data": {
    "id": 1,
    "title": "读完《人类简史》第三章",
    "description": "重点看认知革命那一节，整理三页读书笔记。",
    "completed": true,
    "tags": ["学习", "阅读"],
    "completed_at": "2026-12-26T16:20:00Z",
    "created_at": "2026-12-26T16:00:00Z",
    "updated_at": "2026-12-26T16:20:00Z"
  }
}
```

---

### 4.8 批量设置全部事项完成状态

`PATCH /api/v1/todos/completion`

- `completed=true`：把所有**未删除的待办**设为已完成。
- `completed=false`：把所有**未删除的已完成**恢复为待办。

请求体：

```json
{
  "completed": true
}
```

响应 `200`：

```json
{
  "code": 0,
  "msg": "全部待办已设为完成",
  "data": {
    "affected": 3,
    "completed": true,
    "updated_at": "2026-12-26T16:25:00Z"
  }
}
```

`affected` 是实际发生状态变化的条数。已逻辑删除的事项不会被修改或计数。

---

### 4.9 逻辑删除单条事项

`DELETE /api/v1/todos/{id}`

响应 `200`：

```json
{
  "code": 0,
  "msg": "已删除",
  "data": {
    "deleted": 1,
    "scope": "id"
  }
}
```

数据库执行的是 `UPDATE todos SET is_deleted = 1, deleted_at = ...`，不会删除物理行。删除后：

- `GET /api/v1/todos/{id}` → `404`
- 列表、搜索、标签筛选都不会返回它
- `PATCH`、完成、再次 `DELETE` 都会得到 `404`

---

### 4.10 按范围批量逻辑删除

`DELETE /api/v1/todos?scope=completed`

`scope` 必填：

| scope | 含义 |
| --- | --- |
| `completed` | 删除所有未删除的已完成事项 |
| `active` | 删除所有未删除的待办事项 |
| `all` | 删除所有未删除事项 |

响应 `200`：

```json
{
  "code": 0,
  "msg": "已逻辑删除 2 条事项",
  "data": {
    "deleted": 2,
    "scope": "completed"
  }
}
```

`deleted` 是实际被标记删除的条数；已经逻辑删除的行不会被重复处理。

---

### 4.11 事项统计

`GET /api/v1/todos/stats`

```json
{
  "code": 0,
  "msg": "ok",
  "data": {
    "total": 5,
    "active": 3,
    "completed": 2,
    "completion_rate": 40.0
  }
}
```

只统计未逻辑删除事项；`completion_rate` 为百分比，保留一位小数。前端仪表盘使用该接口。

---

### 4.12 标签统计

`GET /api/v1/tags`

```json
{
  "code": 0,
  "msg": "ok",
  "data": {
    "items": [
      { "name": "生活", "count": 3 },
      { "name": "学习", "count": 2 }
    ],
    "total": 2
  }
}
```

只统计未逻辑删除事项上的标签，按使用次数从多到少排序。前端筛选栏使用该接口。

---

## 5. 用 curl 快速自测

服务启动后：

```bash
# 新增
curl -X POST http://127.0.0.1:8000/api/v1/todos \
  -H "Content-Type: application/json" \
  -d '{"title":"买牛奶","description":"下班路过超市","tags":["生活"]}'

# 查看待办
curl "http://127.0.0.1:8000/api/v1/todos?status=active&page=1&page_size=10"

# 关键字搜索
curl "http://127.0.0.1:8000/api/v1/todos?q=牛奶"

# 按标签筛选
curl "http://127.0.0.1:8000/api/v1/todos?tag=生活"

# 完成第 1 条
curl -X PATCH http://127.0.0.1:8000/api/v1/todos/1/completion \
  -H "Content-Type: application/json" \
  -d '{"completed":true}'

# 全部恢复待办
curl -X PATCH http://127.0.0.1:8000/api/v1/todos/completion \
  -H "Content-Type: application/json" \
  -d '{"completed":false}'

# 替换标签
curl -X PUT http://127.0.0.1:8000/api/v1/todos/1/tags \
  -H "Content-Type: application/json" \
  -d '{"tags":["学习","紧急"]}'

# 逻辑删除一条
curl -X DELETE http://127.0.0.1:8000/api/v1/todos/1

# 删除所有已完成
curl -X DELETE "http://127.0.0.1:8000/api/v1/todos?scope=completed"
```

> Windows PowerShell 中如果 `curl` 被解析为 `Invoke-WebRequest`，请使用 `curl.exe`，或直接访问 `/docs` 页面调试。

---

## 6. 接口要求对照

| 要求 | 对应接口 |
| --- | --- |
| 添加一条新的待办事项 | `POST /api/v1/todos` |
| 将一条 / 所有待办设为已完成 | `PATCH /api/v1/todos/{id}/completion`、`PATCH /api/v1/todos/completion` |
| 将一条 / 所有已完成恢复为待办 | 同上，`completed=false` |
| 为待办打上 / 修改标签 | `PUT /api/v1/todos/{id}/tags`、`PATCH /api/v1/todos/{id}` |
| 查看所有 / 待办 / 已完成（分页） | `GET /api/v1/todos?status=all\|active\|completed` |
| 关键字查询（分页） | `GET /api/v1/todos?q=...` |
| 按 ID 查询 | `GET /api/v1/todos/{id}` |
| 按标签筛选（分页） | `GET /api/v1/todos?tag=...` |
| 删除一条 / 所有已完成 / 所有待办 / 所有事项 | `DELETE /api/v1/todos/{id}`、`DELETE /api/v1/todos?scope=completed\|active\|all` |
| 逻辑删除且查改操作不受影响 | 所有业务查询和修改统一追加 `is_deleted = false` |
