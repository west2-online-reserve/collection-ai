# 与 AI 的对话记录（Foundation 3 · 作业 4）

> 作业要求：提交时附带与 AI 的对话链接，或导出完整的对话 Markdown 文件。
> 本文件是本次开发过程的记录。**它不是平台导出的完整对话**；如果提交需要完整记录，请从所用 AI 平台导出完整对话或分享链接，与本文件一起提交。

## 用户请求

> foundation3.md 完成作业4

（消息来自用户电脑。）

## AI 的查找过程

1. 在 AI 自己的电脑上没有找到 `foundation3.md`。
2. 在用户电脑 `C:\Users\ljx26\Documents\ChatGPT\codex\learn-ai\docs\work-2026\foundation\` 找到 `foundation3.md`，确认“作业 4 - Vibe Coding”的要求。
3. 在同一文件夹找到对比材料 `Memo-Codex5.5`，其中 README 给出了统一返回格式：

   ```json
   { "code": 0, "message": "success", "data": {} }
   ```

   作业中“返回的接口格式请和上面所说的类似”按这个格式实现。

## 作业 4 的要求（摘要）

- 用 FastAPI 实现 TODO LIST 的增删改查，并编写接口文档。
- 增：添加一条新的待办事项。
- 改：将一条 / 所有待办设为已完成；将一条 / 所有已完成设为待办；为待办事项打上 / 修改标签。
- 查：分页查看所有已完成 / 所有待办 / 所有事项；关键字查询（分页）；按 id 查询；按标签筛选（分页）。
- 删：删除一条 / 所有已完成 / 所有待办 / 所有事项，必须是逻辑删除；查、改不能影响或返回已删除的数据。
- 前端使用 Vue 3。
- 其他：代码只放在当前文件夹；“一条”都通过 id 操作；路径能看出功能；尽量符合 RESTful；返回 JSON；README 说明部署；附对话记录；提供能跑通的 API 测试脚本。
- 完成后回答 6 个反思问题并写成文档。

## 实现方案

- 后端：FastAPI + SQLModel + SQLite，数据库文件在项目内的 `data/todo.db`。
- 数据表 `todos`：id、title、description、tags（JSON 数组，支持多个标签）、state（todo/done）、is_deleted、created_at、updated_at。
- 删除只把 `is_deleted` 改为真；所有查询、修改、批量操作都过滤 `is_deleted = 0`。
- 接口：
  - `POST /api/todos`
  - `PATCH /api/todos/{id}/complete`、`PATCH /api/todos/complete`
  - `PATCH /api/todos/{id}/reopen`、`PATCH /api/todos/reopen`
  - `PUT /api/todos/{id}/tags`、`PATCH /api/todos/{id}`
  - `GET /api/todos`（state、keyword、tag、page、page_size）、`GET /api/todos/{id}`
  - `DELETE /api/todos/{id}`、`DELETE /api/todos?state=done|todo`、`DELETE /api/todos`
- 统一返回 `{"code", "message", "data"}`，错误也用这个格式，code 等于 HTTP 状态码。
- 前端：Vue 3（本地 `frontend/vendor/vue.global.prod.js`），由 FastAPI 直接托管，不需要 Node.js。
- 测试：`tests/api_test.py`，用 requests 发送真实 HTTP 请求。

## 开发中遇到的问题与修复

1. 标签筛选第一次运行时报错：`sqlalchemy.exc.ArgumentError: Column expression, FROM clause, or other columns clause element expected, got ... _FunctionGenerator`，接口返回 500。
2. 改用 `table_valued` 后又报 `TypeError: NamedFromClause.table_valued() takes 1 positional argument but 2 were given`。
3. 最终改为 `exists(select(literal_column("1")).select_from(text("json_each(todos.tags)")).where(literal_column("json_each.value") == tag))`，测试全部通过。
4. 按 README 做部署验证时，数据库没有生成在 `data/`，查明是之前测试设置的 `TODO_DB_PATH` 环境变量仍在生效；清除后重新验证，数据库正常生成在 `data/todo.db`。

## 验证结果

- `python tests/api_test.py`：`All API tests passed. (108 checks)`。
- 直接查询 SQLite：删除后的记录仍在表中，只是 `is_deleted = 1`，确认是逻辑删除。
- 关键字中的 `%`、`_` 按普通字符匹配。
- 用无头 Chrome 打开前端页面，列表、标签、状态、分页、按钮都正常显示。
- 在新目录中按 README 的 Linux 步骤部署成功，测试通过。
