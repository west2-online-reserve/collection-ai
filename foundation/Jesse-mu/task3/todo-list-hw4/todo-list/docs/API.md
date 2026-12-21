# 接口文档 · TODO LIST API

- 基础地址：`http://127.0.0.1:8000`
- 在线文档：`/docs`（Swagger）、`/redoc`（ReDoc）
- 所有接口返回 JSON。

## 统一返回格式

成功：

```json
{
  "code": 0,
  "message": "success",
  "data": {}
}
```

失败时 `code` 等于 HTTP 状态码，例如：

```json
{
  "code": 404,
  "message": "事项 99 不存在或已被删除",
  "data": null
}
```

| HTTP 状态码 | 含义 |
| --- | --- |
| 200 | 成功 |
| 201 | 创建成功 |
| 404 | 事项不存在或已被逻辑删除；路径不存在 |
| 422 | 请求参数不合法（`data` 中为具体校验错误） |

## 数据对象 Todo

```json
{
  "id": 1,
  "title": "学习 FastAPI",
  "description": "完成后端",
  "tags": ["学习", "紧急"],
  "state": "todo",
  "created_at": "2026-12-15T14:39:11",
  "updated_at": "2026-12-15T14:39:11"
}
```

`state`：`todo` = 待办，`done` = 已完成。时间是 UTC。

## 分页对象

```json
{
  "items": [],
  "total": 0,
  "page": 1,
  "page_size": 10,
  "total_pages": 0
}
```

---

## 增

### 添加一条新的待办事项

`POST /api/todos` → 201

请求体：

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| title | string | 是 | 1–120 字，不能全为空白 |
| description | string | 否 | 最多 1000 字 |
| tags | string[] | 否 | 最多 10 个，每个最多 30 字，自动去重 |

```json
{ "title": "学习 FastAPI", "description": "完成后端", "tags": ["学习", "紧急"] }
```

返回 `data` 为新建的 Todo。

## 改

### 将一条待办事项设置为已完成

`PATCH /api/todos/{id}/complete` → `data` 为更新后的 Todo。

### 将所有待办事项设置为已完成

`PATCH /api/todos/complete` → `data`: `{ "affected": 3 }`

### 将一条已完成事项设置为待办

`PATCH /api/todos/{id}/reopen`

### 将所有已完成事项设置为待办

`PATCH /api/todos/reopen` → `data`: `{ "affected": 2 }`

### 为一条事项打上 / 修改标签

`PUT /api/todos/{id}/tags`

```json
{ "tags": ["生活", "采购"] }
```

整体覆盖该事项的标签；传 `[]` 表示清空标签。

### 修改一条事项的标题 / 描述

`PATCH /api/todos/{id}`

```json
{ "title": "新标题", "description": "新描述" }
```

两个字段都可选，只修改传入的字段。

## 查

### 列表查询（分页）

`GET /api/todos`

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| state | 不传 | `todo` 只看待办，`done` 只看已完成，不传看全部 |
| keyword | 不传 | 在标题或描述中模糊匹配（`%`、`_` 按普通字符处理） |
| tag | 不传 | 标签精确匹配 |
| page | 1 | 页码，≥ 1 |
| page_size | 10 | 每页数量，1–100 |

示例：

- 所有事项：`GET /api/todos?page=1&page_size=10`
- 所有待办：`GET /api/todos?state=todo&page=1&page_size=10`
- 所有已完成：`GET /api/todos?state=done&page=1&page_size=10`
- 关键字：`GET /api/todos?keyword=作业&page=1&page_size=10`
- 标签：`GET /api/todos?tag=学习&page=1&page_size=10`
- 组合：`GET /api/todos?state=todo&keyword=AI&tag=学习&page=1&page_size=5`

返回 `data` 为分页对象，按创建时间倒序。

### 通过 id 查询事项

`GET /api/todos/{id}` → `data` 为 Todo；不存在或已删除返回 404。

## 删（逻辑删除）

### 删除一条

`DELETE /api/todos/{id}` → `data` 为被删除的 Todo。

### 删除所有已完成 / 所有待办 / 所有事项

| 请求 | 说明 |
| --- | --- |
| `DELETE /api/todos?state=done` | 逻辑删除所有已完成 |
| `DELETE /api/todos?state=todo` | 逻辑删除所有待办 |
| `DELETE /api/todos` | 逻辑删除所有事项 |

返回 `data`: `{ "affected": 2 }`

删除只修改 `is_deleted` 标记。以上所有查、改接口都不会返回或修改已逻辑删除的数据；对已删除的 id 再做查询、修改、删除会返回 404。

## 其他

`GET /api/health` → `data`: `{ "status": "ok" }`
