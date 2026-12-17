# TODO List API 接口文档

- 基础地址：`http://127.0.0.1:8000/api/v1`
- 数据格式：请求体与响应体均为 JSON（`Content-Type: application/json`）
- 在线文档：后端启动后访问 `http://127.0.0.1:8000/docs`（Swagger UI）或 `/redoc`
- 机器可读规范：[`openapi.json`](openapi.json)

## 1. 通用约定

### 1.1 统一响应格式

所有接口（包括出错时）都返回同一结构：

```json
{
  "code": 0,
  "message": "success",
  "data": {}
}
```

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| code | int | `0` 表示成功；失败时与 HTTP 状态码相同，如 `404`、`422` |
| message | string | 提示信息，失败时为具体原因 |
| data | object / array / null | 业务数据 |

### 1.2 HTTP 状态码

| 状态码 | 场景 |
| --- | --- |
| 200 | 查询、修改、删除成功 |
| 201 | 新增成功 |
| 404 | 事项不存在或已被（逻辑）删除；接口路径不存在 |
| 422 | 参数校验失败（如标题为空、id 不是正整数、page 越界），`data` 中给出逐项错误 |

### 1.3 分页

分页接口统一使用查询参数 `page`（从 1 开始，默认 1）和 `size`（1～100，默认 10），返回：

```json
{
  "items": [ /* Todo 对象数组 */ ],
  "total": 12,
  "page": 1,
  "size": 10,
  "pages": 2
}
```

排序规则：待办在前、已完成在后；同一状态内按 id 倒序（新建的在前）。页码超出范围时 `items` 为空数组。

### 1.4 Todo 对象

```json
{
  "id": 1,
  "title": "复习 FastAPI 路由",
  "description": "看官方文档",
  "is_completed": false,
  "tags": ["学习", "紧急"],
  "created_at": "2026-12-17T18:42:23.522094",
  "updated_at": "2026-12-17T18:42:23.522095",
  "completed_at": null
}
```

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| id | int | 主键 |
| title | string | 标题，1～200 字符（首尾空格会被去除） |
| description | string | 描述，最多 2000 字符，默认空串 |
| is_completed | bool | 是否已完成 |
| tags | string[] | 标签名列表，按名称排序 |
| created_at / updated_at | datetime | 创建 / 最后修改时间（服务器本地时间） |
| completed_at | datetime \| null | 完成时间，待办状态下为 `null` |

### 1.5 逻辑删除

所有删除接口只把 `is_deleted` 置为 `true` 并记录 `deleted_at`，不会物理删除数据。已删除的事项：

- 不会出现在任何查询结果（列表、搜索、标签筛选、标签统计）中；
- 通过 id 查询、修改、打标签、再次删除都返回 `404`；
- 不受批量修改（全部完成 / 全部设为待办）和批量删除影响。

## 2. 接口总览

| 功能 | 方法 | 路径 |
| --- | --- | --- |
| 添加一条待办 | POST | `/todos` |
| 分页查看所有事项 | GET | `/todos` |
| 分页查看所有已完成 | GET | `/todos/completed` |
| 分页查看所有待办 | GET | `/todos/pending` |
| 关键字分页查询 | GET | `/todos/search?keyword=` |
| 通过 id 查询 | GET | `/todos/{id}` |
| 查看所有在用标签 | GET | `/tags` |
| 根据标签分页筛选 | GET | `/tags/{tag_name}/todos` |
| 通过 id 修改标题/描述 | PATCH | `/todos/{id}` |
| 将一条设为已完成 | PATCH | `/todos/{id}/mark-completed` |
| 将一条设为待办 | PATCH | `/todos/{id}/mark-pending` |
| 将所有待办设为已完成 | PATCH | `/todos/mark-all-completed` |
| 将所有已完成设为待办 | PATCH | `/todos/mark-all-pending` |
| 为一条打上/修改标签 | PUT | `/todos/{id}/tags` |
| 删除一条 | DELETE | `/todos/{id}` |
| 删除所有已完成 | DELETE | `/todos/completed` |
| 删除所有待办 | DELETE | `/todos/pending` |
| 删除所有事项 | DELETE | `/todos` |

路径设计思路：`/todos` 是资源集合，`/todos/{id}` 是单个资源；`/todos/completed`、`/todos/pending` 表示按状态划分的子集合，因此同一路径上 `GET` 是查看、`DELETE` 是删除；状态切换属于对资源的部分修改，用 `PATCH` 加动作后缀（`mark-completed` 等）让路径直接表达功能；标签整体替换是幂等操作，用 `PUT`。

---

## 3. 增

### 3.1 添加一条待办事项

`POST /todos`

请求体：

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| title | string | 是 | 1～200 字符，不能全是空格 |
| description | string | 否 | 最多 2000 字符 |
| tags | string[] | 否 | 最多 10 个，每个 1～30 字符；自动去重，不存在的标签自动创建 |

```bash
curl -X POST http://127.0.0.1:8000/api/v1/todos \
  -H 'Content-Type: application/json' \
  -d '{"title": "复习 FastAPI 路由", "description": "看官方文档", "tags": ["学习", "紧急"]}'
```

响应 `201`：

```json
{
  "code": 0,
  "message": "创建成功",
  "data": {
    "id": 1, "title": "复习 FastAPI 路由", "description": "看官方文档",
    "is_completed": false, "tags": ["学习", "紧急"],
    "created_at": "2026-12-17T18:42:23.522094", "updated_at": "2026-12-17T18:42:23.522095",
    "completed_at": null
  }
}
```

校验失败示例 `422`：

```json
{
  "code": 422,
  "message": "参数校验失败：body.title String should have at least 1 character",
  "data": [{"type": "string_too_short", "loc": ["body", "title"], "msg": "String should have at least 1 character", "input": "  "}]
}
```

---

## 4. 查

### 4.1 分页查看所有 / 已完成 / 待办事项

| 路径 | 范围 |
| --- | --- |
| `GET /todos` | 所有事项 |
| `GET /todos/completed` | 所有已完成 |
| `GET /todos/pending` | 所有待办 |

查询参数：`page`、`size`（见 1.3）。

```bash
curl 'http://127.0.0.1:8000/api/v1/todos/pending?page=1&size=10'
```

响应 `200`：`data` 为分页对象。

```json
{
  "code": 0,
  "message": "success",
  "data": {
    "items": [{"id": 2, "title": "买菜", "description": "", "is_completed": false, "tags": ["生活"], "created_at": "...", "updated_at": "...", "completed_at": null}],
    "total": 1, "page": 1, "size": 10, "pages": 1
  }
}
```

### 4.2 输入关键字查询事项

`GET /todos/search`

| 参数 | 必填 | 说明 |
| --- | --- | --- |
| keyword | 是 | 1～100 字符，在标题和描述中做包含匹配，英文不区分大小写；`%`、`_` 按普通字符处理 |
| status | 否 | `all`（默认）/ `completed` / `pending` |
| page, size | 否 | 分页 |

```bash
curl -G 'http://127.0.0.1:8000/api/v1/todos/search' --data-urlencode 'keyword=FastAPI' -d page=1 -d size=10
```

响应同 4.1。`keyword` 缺失或全为空白返回 `422`。

### 4.3 通过 id 查询事项

`GET /todos/{id}`

```bash
curl http://127.0.0.1:8000/api/v1/todos/1
```

响应 `200`：`data` 为 Todo 对象。不存在或已删除：

```json
{"code": 404, "message": "待办事项 1 不存在", "data": null}
```

### 4.4 根据标签筛选事项

`GET /tags/{tag_name}/todos`

| 参数 | 位置 | 说明 |
| --- | --- | --- |
| tag_name | 路径 | 标签名，中文需 URL 编码 |
| status | 查询 | `all`（默认）/ `completed` / `pending` |
| page, size | 查询 | 分页 |

```bash
# %E5%AD%A6%E4%B9%A0 即“学习”
curl 'http://127.0.0.1:8000/api/v1/tags/%E5%AD%A6%E4%B9%A0/todos?status=pending&page=1&size=10'
```

响应同 4.1。标签不存在时返回空分页（`total` 为 0），不报错。

### 4.5 查看所有在用标签

`GET /tags`

只统计关联了未删除事项的标签，按数量倒序：

```json
{
  "code": 0,
  "message": "success",
  "data": [{"name": "学习", "count": 3}, {"name": "紧急", "count": 1}]
}
```

---

## 5. 改

### 5.1 将一条事项设置为已完成 / 待办

| 路径 | 作用 |
| --- | --- |
| `PATCH /todos/{id}/mark-completed` | 设为已完成，记录 `completed_at` |
| `PATCH /todos/{id}/mark-pending` | 设为待办，`completed_at` 置空 |

无请求体，幂等（重复调用不会改变 `completed_at`）。

```bash
curl -X PATCH http://127.0.0.1:8000/api/v1/todos/1/mark-completed
```

响应 `200`：`data` 为修改后的 Todo 对象；不存在或已删除返回 `404`。

### 5.2 将所有待办设为已完成 / 所有已完成设为待办

| 路径 | 作用 |
| --- | --- |
| `PATCH /todos/mark-all-completed` | 所有未删除的待办 → 已完成 |
| `PATCH /todos/mark-all-pending` | 所有未删除的已完成 → 待办 |

```bash
curl -X PATCH http://127.0.0.1:8000/api/v1/todos/mark-all-completed
```

响应 `200`，`affected` 为实际被修改的条数：

```json
{"code": 0, "message": "已全部设为已完成", "data": {"affected": 3}}
```

### 5.3 为事项打上 / 修改标签

`PUT /todos/{id}/tags`

用请求中的列表**整体替换**该事项的标签：首次传入即“打上”，再次传入即“修改”，传 `[]` 表示清空。

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| tags | string[] | 是 | 最多 10 个，每个 1～30 字符，自动去重 |

```bash
curl -X PUT http://127.0.0.1:8000/api/v1/todos/1/tags \
  -H 'Content-Type: application/json' \
  -d '{"tags": ["生活", "紧急"]}'
```

响应 `200`：`data` 为修改后的 Todo 对象。

### 5.4 修改标题 / 描述（补充接口）

`PATCH /todos/{id}`，只修改传入的字段，`title` 与 `description` 至少提供一个。

```bash
curl -X PATCH http://127.0.0.1:8000/api/v1/todos/1 \
  -H 'Content-Type: application/json' \
  -d '{"title": "复习 FastAPI 依赖注入"}'
```

---

## 6. 删（逻辑删除）

| 路径 | 作用 | 响应 data |
| --- | --- | --- |
| `DELETE /todos/{id}` | 删除一条 | `null` |
| `DELETE /todos/completed` | 删除所有已完成 | `{"affected": n}` |
| `DELETE /todos/pending` | 删除所有待办 | `{"affected": n}` |
| `DELETE /todos` | 删除所有事项 | `{"affected": n}` |

```bash
curl -X DELETE http://127.0.0.1:8000/api/v1/todos/1
# {"code":0,"message":"删除成功","data":null}

curl -X DELETE http://127.0.0.1:8000/api/v1/todos/completed
# {"code":0,"message":"已删除所有已完成事项","data":{"affected":2}}
```

删除不存在或已删除的单条事项返回 `404`。

## 7. 数据表结构

```text
todos                                 tags
+--------------+--------------+      +------------+-------------+
| id           | INTEGER PK   |      | id         | INTEGER PK  |
| title        | VARCHAR(200) |      | name       | VARCHAR(30) | UNIQUE
| description  | TEXT         |      | created_at | DATETIME    |
| is_completed | BOOLEAN      |      +------------+-------------+
| is_deleted   | BOOLEAN      |  ← 逻辑删除标记         ▲
| created_at   | DATETIME     |                         │
| updated_at   | DATETIME     |      todo_tags（多对多关联）
| completed_at | DATETIME     |      +---------+---------------+
| deleted_at   | DATETIME     |      | todo_id | FK → todos.id |
+--------------+--------------+      | tag_id  | FK → tags.id  |
  索引：(is_deleted, is_completed)    +---------+---------------+
                                       联合主键 (todo_id, tag_id)
```

标签单独建表并通过关联表多对多关联，好处是：一条事项可有多个标签；按标签筛选走关联查询而不是字符串模糊匹配，结果准确；标签名唯一，便于统计。
