# TodoList API

[返回部署说明](../README.md) · [机器可读定义](openapi.json) · [HTTP 验收结果](TESTS.md)

开发地址为 `http://127.0.0.1:8001`。前端从 5174 端口访问相同路径，Vite 转发 /api。无鉴权。写入请求体采用 application/json，返回 JSON。以下示例使用新数据库中的第一条记录，实际调用请使用创建响应中的 id。

## 路由与响应

| 方法及路径 | 输入 | 成功结果 |
| --- | --- | --- |
| GET /api/health | 无 | 200，`{"status":"ok","project":"foundation3_practice"}` |
| POST /api/todos | `{"title":"复习 Vue","tags":["学习"]}` | 201，单条事项，默认未完成 |
| GET /api/todos | 下表的查询参数 | 200，分页对象 |
| GET /api/todos/{todo_id} | 路径中的正整数 | 200，单条事项 |
| PATCH /api/todos/{todo_id} | `{"completed":true}` 或 `{"tags":["紧急","学习"]}`，可同时传入 | 200，更新后的事项 |
| PATCH /api/todos | `{"completed":false}` 恢复全部，true 完成全部 | 200，`{"affected":2}`，仅计状态有变化的记录 |
| DELETE /api/todos/{todo_id} | 路径中的正整数 | 200，`{"affected":1}` |
| DELETE /api/todos | 必填查询参数 scope，取 completed、pending 或 all | 200，`{"affected":2}`，计本次标记的条数 |

### 参数约束

title 去除首尾空白后为 1 至 200 字符。tags 默认为空数组，最多 20 项，每项去除首尾空白后为 1 至 30 字符，不含中英文逗号，按首次出现顺序去重。PATCH 中省略 tags 时保留原值，传 [] 清空。completed 请使用 JSON 布尔值。当前不支持修改标题。单条路径 ID 和列表 id 范围为 1 至 9223372036854775807。

| 列表参数 | 类型和默认值 | 行为 |
| --- | --- | --- |
| page | 整数，默认 1 | 1 至 10 亿，超出末页返回空 items |
| page_size | 整数，默认 10 | 1 至 100 |
| completed | 可选布尔 | true 已完成，false 待办，省略则全部 |
| keyword | 可选字符串 | 标题子串，SQLite lower 对 ASCII 字母忽略大小写，% 按普通字符匹配 |
| tag | 可选字符串 | 完整匹配一个标签，区分大小写 |
| id | 可选整数 | 精确匹配，未命中返回空列表 |

过滤条件同时生效，按 ID 降序。total 为筛选命中数，all 和 done 为所有未删除事项数及其中已完成数，均不受分页影响。批量更新和删除作用于全库未删除行，不读取列表筛选。

### 组合查询示例

```http
GET /api/todos?completed=false&keyword=Vue&page=1&page_size=5
```

```json
{
  "items": [{"id":1,"title":"复习 Vue","completed":false,"tags":["学习"]}],
  "total":1, "page":1, "page_size":5, "all":1, "done":0
}
```

单条事项响应与 items 中的对象同形。更多例子可查看 [HTTP 验收脚本](../backend/acceptance.py)。

### 错误与逻辑删除

- 404 返回 `{"detail":"事项不存在"}`。不存在或已删除的 ID 在单条查询、更新、再次删除时均如此。列表不展示这些行。
- 422 用于参数或请求体验证失败。空白标题、page=0、缺失 scope 等返回 detail 错误数组，包含 loc、msg 和 type。空更新对象返回 `{"detail":"请指定状态或标签"}`。
- 删除只写入 deleted_at。列表、详情和计数均读取 active_todos 视图，写操作显式限制 deleted_at IS NULL。重复批量操作没有匹配行时 affected 为 0。
- 示例中的批量删除会影响当前数据库。建议使用临时库运行验收脚本。
