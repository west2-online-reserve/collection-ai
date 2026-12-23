# 待办事项 API

API 根路径为 `/api/todos`。请求体使用 `Content-Type: application/json`。单条操作使用正整数 `todo_id`，事项状态取值为 `pending`（待办）和 `completed`（已完成）。

## 端点

| 方法 | 路径 | 输入 | 成功响应 |
| --- | --- | --- | --- |
| POST | `/api/todos` | `{"title":"复习 Vue","tags":["学习","紧急"]}`，标签可省略 | 201，事项对象，初始状态为 `pending` |
| GET | `/api/todos` | 可组合使用下方的筛选和分页参数 | 200，分页对象 |
| GET | `/api/todos/{todo_id}` | 事项 ID | 200，事项对象 |
| PATCH | `/api/todos/{todo_id}` | `{"status":"completed"}` 或 `{"status":"pending"}` | 200，更新后的事项对象 |
| PATCH | `/api/todos` | 同上。将所有处于另一状态的事项切换到目标状态 | 200，`{"affected":2}` |
| PUT | `/api/todos/{todo_id}/tags` | `{"tags":["学习","生活"]}`，完整替换标签，传空数组清空 | 200，更新后的事项对象 |
| DELETE | `/api/todos/{todo_id}` | 事项 ID | 200，`{"affected":1}` |
| DELETE | `/api/todos?status=completed` | `completed` 删除所有已完成，`pending` 删除所有待办，省略 `status` 删除所有事项 | 200，`{"affected":2}` |

`title` 去掉首尾空白后须为 1–200 个字符。每个事项最多提交 20 个标签，单个标签去掉首尾空白后须为 1–32 个字符。标签去重后按输入顺序保存。批量接口返回实际改变的记录数，重复执行相同操作时可以返回 `{"affected":0}`。

## 列表参数

| 参数 | 默认值 | 行为 |
| --- | --- | --- |
| `status` | 全部状态 | 选择 `pending` 或 `completed` |
| `keyword` | 无 | 对标题做子串查询，ASCII 字母忽略大小写，最长 200 个字符 |
| `tag` | 无 | 精确匹配其中一个标签，区分大小写，最长 32 个字符 |
| `page` | 1 | 从 1 开始，最大 1,000,000 |
| `page_size` | 10 | 范围为 1–100 |

筛选条件同时生效。结果按 ID 降序排列。超出末页时 `items` 为空，`total` 仍表示筛选后的总数。空结果的 `total_pages` 为 0。

## JSON 响应示例

```json
{
  "items": [
    {"id": 1, "title": "复习 Vue", "status": "pending", "tags": ["学习", "紧急"]}
  ],
  "total": 1,
  "page": 1,
  "page_size": 10,
  "total_pages": 1
}
```

单条查询、创建和更新直接返回 `items` 中的事项对象。删除只写入 `is_deleted` 标记。单条请求访问不存在或已删除的 ID 时，返回 HTTP 404 和 `{"detail":"事项不存在"}`。参数或请求体校验失败时，返回 HTTP 422，`detail` 数组包含字段位置及校验信息。
