# TODO List 接口文档

- **Base URL**：`http://127.0.0.1:8000/api/v1`
- **数据格式**：请求与响应均为 UTF-8 JSON；带有请求体时请设置 `Content-Type: application/json`。
- **在线文档**：服务启动后可访问 [Swagger UI](http://127.0.0.1:8000/docs)、[ReDoc](http://127.0.0.1:8000/redoc)，原始描述位于 `/openapi.json`。
- **接口测试**：见 [`backend/tests/api_test.py`](../backend/tests/api_test.py)，它会覆盖本文档列出的全部接口。

## 1. 基本约定

### 1.1 统一响应结构

所有成功响应和错误响应都返回同一种 JSON 外层结构：

```json
{
  "code": 200,
  "message": "success",
  "data": {}
}
```

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `code` | integer | 与 HTTP 状态码一致。成功为 200 或 201，失败为 4xx / 5xx。 |
| `message` | string | 人类可读的结果说明；成功查询为 `success`。 |
| `data` | object / array / null | 业务数据。多数错误为 `null`；422 参数校验失败时为 `{"errors": [...]}`。 |

常见状态码：

| HTTP / code | 含义 |
| --- | --- |
| 200 | 查询、修改、删除成功 |
| 201 | 新增成功 |
| 404 | 事项不存在、已逻辑删除，或接口路径不存在 |
| 405 | 路径存在，但使用了不支持的 HTTP 方法 |
| 422 | 请求参数、请求体或查询参数未通过校验 |
| 500 | 未预期的服务器错误；只返回通用提示，不泄露堆栈 |

错误示例：

```json
{
  "code": 404,
  "message": "待办事项不存在",
  "data": null
}
```

参数校验失败的 `data.errors` 会列出字段名与原因：

```json
{
  "code": 422,
  "message": "请求参数校验失败",
  "data": {
    "errors": [
      {
        "field": "page",
        "message": "Input should be greater than or equal to 1"
      }
    ]
  }
}
```

路径 id 也是被校验的参数；`GET /todos/abc` 或 `GET /todos/0` 会返回 422，而不是 404。

### 1.2 事项对象

未删除的事项对外表示为：

```json
{
  "id": 1,
  "title": "复习英语",
  "description": "第三单元单词和课文",
  "completed": false,
  "tag": "学习",
  "created_at": "2026-12-24T08:00:00.123456Z",
  "updated_at": "2026-12-24T08:00:00.123456Z"
}
```

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `id` | integer | 自增正整数，新增后由服务器分配，不可修改。 |
| `title` | string | 去除首尾空白后 1–100 个字符。 |
| `description` | string | 去除首尾空白后最多 1000 个字符，可为空字符串。 |
| `completed` | boolean | `false` 为待办，`true` 为已完成；新增时默认 `false`。 |
| `tag` | string \| null | 单个标签；去除首尾空白后 1–20 个字符，`null` 表示无标签。标签可由客户端自由定义。 |
| `created_at` | string | 创建时间，UTC ISO 8601，以 `Z` 结尾。 |
| `updated_at` | string | 最近一次实际修改的时间，UTC ISO 8601。 |

数据库中的 `is_deleted` 与 `deleted_at` **不会**出现在任何接口响应里。

### 1.3 筛选与分页

列表、关键字查询、标签筛选共用 `GET /api/v1/todos`，条件可以自由组合（AND 关系）：

| 查询参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `status` | string | `all` | `all`：全部；`pending`：仅待办；`completed`：仅已完成。所有取值都先排除已删除事项。 |
| `keyword` | string | 无 | 在 `title` 和 `description` 中做不区分 ASCII 大小写的子串搜索。`%`、`_`、`\` 按字面量匹配。首尾空白忽略；空字符串等于不筛选。最多 100 个字符。 |
| `tag` | string | 无 | 按标签精确匹配（去首尾空白后比较），不是模糊匹配。最多 20 个字符。 |
| `page` | integer | `1` | 页码，必须 ≥ 1。 |
| `page_size` | integer | `10` | 每页条数，范围 1–100。 |

结果固定按 `created_at DESC, id DESC` 排序，最新创建的事项在前，因此分页顺序稳定。

分页响应始终是以下结构：

```json
{
  "code": 200,
  "message": "success",
  "data": {
    "items": [],
    "total": 42,
    "page": 2,
    "page_size": 10,
    "total_pages": 5
  }
}
```

- `total` 是满足全部筛选条件的未删除事项总数。
- `total_pages = ceil(total / page_size)`；没有数据时为 `0`。
- 页码大于 `total_pages` 时返回空的 `items`，`total` 与 `total_pages` 保持真实值，不报错。前端会自动退回最后一页。

### 1.4 逻辑删除语义

- `DELETE` 接口不会执行物理删除，只把行的 `is_deleted` 改为 1 并记录 `deleted_at`，原内容保留在 SQLite 中。
- 所有查询（列表、按 id、关键字、标签、标签列表）只返回 `is_deleted = 0` 的行。
- 所有修改（单条状态、批量状态、修改标签）和删除（单条、批量）都只作用于 `is_deleted = 0` 的行；已删除行既不会被改动，也不会被计入 `updated_count` / `deleted_count`。
- 对已删除事项执行按 id 的查询、修改或删除都按“不存在”处理，返回 404。
- 已删除数据没有查询或恢复接口。

### 1.5 布尔值与额外字段

- 状态字段 `completed` 只接受 JSON 布尔值 `true` / `false`，不接受 `1`、`0`、`"true"`。
- 请求体不允许未定义字段。例如给修改状态的请求附带 `title` 会返回 422。

## 2. 接口总览

| 方法 | 路径 | 用途 | 成功状态码 |
| --- | --- | --- | --- |
| `POST` | `/api/v1/todos` | 新增一条待办事项 | 201 |
| `GET` | `/api/v1/todos` | 分页查询事项，支持状态、关键字、标签筛选 | 200 |
| `GET` | `/api/v1/todos/{id}` | 按 id 查询一条事项 | 200 |
| `PATCH` | `/api/v1/todos/status` | 批量设置所有未删除事项的完成状态 | 200 |
| `PATCH` | `/api/v1/todos/{id}/status` | 将一条事项设为已完成或待办 | 200 |
| `PATCH` | `/api/v1/todos/{id}/tag` | 设置、修改或清除一条事项的标签 | 200 |
| `GET` | `/api/v1/tags` | 查看未删除事项正在使用的标签及数量 | 200 |
| `DELETE` | `/api/v1/todos/{id}` | 逻辑删除一条事项 | 200 |
| `DELETE` | `/api/v1/todos?status=...` | 按状态范围逻辑删除事项 | 200 |

路径中不含 `complete`、`delete` 等动作词：状态与标签作为事项的子资源用 `PATCH` 修改，批量操作作用于集合 `/todos`，删除使用 `DELETE`。

---

## 3. 新增事项

### `POST /api/v1/todos`

请求体：

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `title` | string | 是 | 1–100 个字符，保存前去除首尾空白；全空白无效。 |
| `description` | string | 否 | 默认 `""`，最多 1000 个字符，保存前去除首尾空白。 |
| `tag` | string \| null | 否 | 最多 20 个字符；首尾空白被去除。`null`、空字符串或空白字符串都保存为“无标签”。 |

请求示例：

```json
{
  "title": "复习英语",
  "description": "第三单元单词和课文",
  "tag": "学习"
}
```

响应 `201 Created`：

```json
{
  "code": 201,
  "message": "待办事项已创建",
  "data": {
    "id": 1,
    "title": "复习英语",
    "description": "第三单元单词和课文",
    "completed": false,
    "tag": "学习",
    "created_at": "2026-12-24T08:00:00.123456Z",
    "updated_at": "2026-12-24T08:00:00.123456Z"
  }
}
```

错误：缺少/空白 `title`、字段超长、`description` 类型错误、出现额外字段时返回 422。

---

## 4. 查询事项

### 4.1 列表、关键字查询、标签筛选（分页）

`GET /api/v1/todos`

所有查询参数均为可选，含义见 [1.3 筛选与分页](#13-筛选与分页)。以下请求分别覆盖需求中的几种查法：

```http
# 所有事项，每页 10 条
GET /api/v1/todos?page=1&page_size=10

# 所有待办
GET /api/v1/todos?status=pending&page=1&page_size=10

# 所有已完成
GET /api/v1/todos?status=completed&page=1&page_size=10

# 按关键字查询（标题或描述包含“单词”）
GET /api/v1/todos?keyword=单词&page=1&page_size=5

# 按标签筛选
GET /api/v1/todos?tag=学习&page=1&page_size=5

# 组合筛选：未完成的“学习”标签中，标题或描述含“单词”
GET /api/v1/todos?status=pending&tag=学习&keyword=单词&page=1&page_size=5
```

响应 `200 OK`：

```json
{
  "code": 200,
  "message": "success",
  "data": {
    "items": [
      {
        "id": 11,
        "title": "背单词 50 个",
        "description": "使用记忆卡片",
        "completed": false,
        "tag": "学习",
        "created_at": "2026-12-24T08:10:00.000000Z",
        "updated_at": "2026-12-24T08:10:00.000000Z"
      }
    ],
    "total": 2,
    "page": 1,
    "page_size": 5,
    "total_pages": 1
  }
}
```

错误：

- `page < 1`、`page_size` 不在 1–100、`status` 不是三个枚举值之一、`keyword` 超过 100 字符、`tag` 超过 20 字符 → 422。
- 不存在的标签或没有匹配的关键字不是错误，返回空 `items` 和 `total: 0`。

### 4.2 按 id 查询

`GET /api/v1/todos/{id}`

| 路径参数 | 类型 | 说明 |
| --- | --- | --- |
| `id` | integer ≥ 1 | 事项 id。 |

成功响应 `200 OK`：`data` 为单个事项对象，`message` 为 `success`。

错误：

- id 非整数或小于 1 → 422。
- 事项不存在、已被逻辑删除 → 404，`message` 为 `待办事项不存在`，`data` 为 `null`。

---

## 5. 修改事项

### 5.1 将一条设为已完成 / 待办

`PATCH /api/v1/todos/{id}/status`

请求体：

```json
{
  "completed": true
}
```

`completed: true` 将事项设为已完成；`false` 恢复为待办。

响应 `200 OK`：

```json
{
  "code": 200,
  "message": "已设为已完成",
  "data": {
    "id": 1,
    "title": "复习英语",
    "description": "第三单元单词和课文",
    "completed": true,
    "tag": "学习",
    "created_at": "2026-12-24T08:00:00.123456Z",
    "updated_at": "2026-12-24T08:00:00.300000Z"
  }
}
```

`message` 在设为待办时为 `已设为待办`。

说明与错误：

- 重复把已经是目标状态的事项设为同一状态是幂等的：返回 200 和当前事项，且不改变 `updated_at`。
- 事项不存在或已删除 → 404。
- `completed` 缺失、不是 JSON 布尔值，或带额外字段 → 422。

### 5.2 将全部待办设为已完成 / 全部已完成设为待办

`PATCH /api/v1/todos/status`

请求体与单条相同：

```json
{
  "completed": true
}
```

- `completed: true`：把所有未删除的待办事项设为已完成；已完成的未删除事项保持不变。
- `completed: false`：把所有未删除的已完成事项恢复为待办；待办保持不变。
- **作用于全部未删除事项，不受任何筛选、分页影响。**
- 已逻辑删除的数据不会被修改，也不会被计数。
- 只统计状态实际发生变化的行；没有可更新的事项或重复调用时返回 0，不报错。

响应 `200 OK`：

```json
{
  "code": 200,
  "message": "success",
  "data": {
    "updated_count": 11
  }
}
```

错误：`completed` 类型错误或存在额外字段 → 422。

### 5.3 设置、修改或清除标签

`PATCH /api/v1/todos/{id}/tag`

请求体必须包含 `tag` 字段：

```json
{
  "tag": "紧急"
}
```

| 值 | 行为 |
| --- | --- |
| 非空字符串 | 去除首尾空白后保存为标签；长度须为 1–20 个字符。已存在标签时直接替换。 |
| `null` | 清除标签，保存为无标签。 |

响应 `200 OK`：

```json
{
  "code": 200,
  "message": "标签已更新",
  "data": {
    "id": 6,
    "title": "预约牙医",
    "description": "",
    "completed": false,
    "tag": "紧急",
    "created_at": "2026-12-24T08:00:00.000000Z",
    "updated_at": "2026-12-24T08:00:00.500000Z"
  }
}
```

清除成功时 `data.tag` 为 `null`，`message` 为 `标签已清除`。

错误：

- `tag` 字段缺失、值为空白字符串（如 `""` 或 `"   "`）、超过 20 个字符、类型错误，或存在额外字段 → 422。要清除标签必须显式传 `null`。
- 事项不存在或已删除 → 404。

---

## 6. 查看标签

### `GET /api/v1/tags`

返回当前未删除事项中正在使用的非空标签及对应事项数量，供前端构建标签筛选项。没有标签的事项不计入。按数量倒序、名称正序排列。

响应 `200 OK`：

```json
{
  "code": 200,
  "message": "success",
  "data": [
    { "name": "学习", "count": 4 },
    { "name": "生活", "count": 4 },
    { "name": "紧急", "count": 3 }
  ]
}
```

没有事项使用标签时返回 `"data": []`。此接口没有请求参数和业务错误。

---

## 7. 删除事项

所有删除均为逻辑删除，响应均返回实际被标记的未删除行数。

### 7.1 删除一条

`DELETE /api/v1/todos/{id}`

成功响应 `200 OK`：

```json
{
  "code": 200,
  "message": "待办事项已删除",
  "data": {
    "deleted_count": 1
  }
}
```

错误：

- 事项不存在或之前已被删除 → 404，`message` 为 `待办事项不存在`。
- id 非整数或小于 1 → 422。

### 7.2 按范围批量删除

`DELETE /api/v1/todos?status=...`

`status` 是**必填**查询参数，避免调用方漏传时误删全部：

| `status` | 删除范围 |
| --- | --- |
| `completed` | 所有未删除且已完成的事项 |
| `pending` | 所有未删除且待办的事项 |
| `all` | 所有未删除事项（待办与已完成都包含） |

规则：

- 已经逻辑删除的数据不参与操作，也不会被重复计数。
- 操作范围不受列表当前筛选、分页影响。
- 没有匹配行或重复调用时返回 `deleted_count: 0`，不报错；单条删除已删除的 id 才返回 404。

示例：`DELETE /api/v1/todos?status=completed`

```json
{
  "code": 200,
  "message": "待办事项已删除",
  "data": {
    "deleted_count": 2
  }
}
```

错误：

- 缺少 `status`、`status` 不是 `all` / `pending` / `completed` → 422。

---

## 8. 常见操作的请求示例

以下示例假设服务运行在 `http://127.0.0.1:8000`。PowerShell 中请使用 `Invoke-RestMethod`，或在 Git Bash / Linux / macOS 中使用 `curl`。

```bash
# 新增
curl -X POST http://127.0.0.1:8000/api/v1/todos \
  -H "Content-Type: application/json" \
  -d '{"title":"复习英语","description":"第三单元","tag":"学习"}'

# 查询待办事项第 1 页
curl "http://127.0.0.1:8000/api/v1/todos?status=pending&page=1&page_size=10"

# 关键字 + 分页
curl --get "http://127.0.0.1:8000/api/v1/todos" \
  --data-urlencode "keyword=单词" \
  --data-urlencode "page=1" \
  --data-urlencode "page_size=5"

# 把 id 为 1 的事项设为已完成
curl -X PATCH http://127.0.0.1:8000/api/v1/todos/1/status \
  -H "Content-Type: application/json" \
  -d '{"completed":true}'

# 把所有已完成事项恢复为待办
curl -X PATCH http://127.0.0.1:8000/api/v1/todos/status \
  -H "Content-Type: application/json" \
  -d '{"completed":false}'

# 修改标签；清除标签请把请求体换成 {"tag":null}
curl -X PATCH http://127.0.0.1:8000/api/v1/todos/1/tag \
  -H "Content-Type: application/json" \
  -d '{"tag":"紧急"}'

# 删除一条 / 删除全部已完成 / 删除全部待办 / 删除全部
curl -X DELETE http://127.0.0.1:8000/api/v1/todos/1
curl -X DELETE "http://127.0.0.1:8000/api/v1/todos?status=completed"
curl -X DELETE "http://127.0.0.1:8000/api/v1/todos?status=pending"
curl -X DELETE "http://127.0.0.1:8000/api/v1/todos?status=all"
```

## 9. 需求与接口对照

| 需求 | 接口 |
| --- | --- |
| 添加一条新的待办事项 | `POST /todos` |
| 将一条 / 所有待办事项设置为已完成 | `PATCH /todos/{id}/status`（`completed: true`） / `PATCH /todos/status`（`completed: true`） |
| 将一条 / 所有已完成事项设置为待办 | `PATCH /todos/{id}/status`（`completed: false`） / `PATCH /todos/status`（`completed: false`） |
| 为事项打上 / 修改标签 | `PATCH /todos/{id}/tag`；标签统计见 `GET /tags` |
| 查看所有已完成 / 待办 / 所有事项（分页） | `GET /todos?status=completed\|pending\|all&page=…&page_size=…` |
| 输入关键字查询事项（分页） | `GET /todos?keyword=…&page=…&page_size=…` |
| 通过 id 查询事项 | `GET /todos/{id}` |
| 根据标签筛选事项（分页） | `GET /todos?tag=…&page=…&page_size=…` |
| 删除一条 | `DELETE /todos/{id}` |
| 删除所有已完成 / 所有待办 / 所有事项 | `DELETE /todos?status=completed\|pending\|all` |
| 逻辑删除且查询、修改不可见 | 所有接口统一过滤 `is_deleted = 0`；数据库行保留，详见 1.4 |
