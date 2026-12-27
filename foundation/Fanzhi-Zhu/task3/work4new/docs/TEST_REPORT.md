# API 测试报告

## 1. 测试结论

- 测试脚本：[backend/tests/test_api.py](../backend/tests/test_api.py)
- 运行命令：`backend\.venv\Scripts\python.exe backend\tests\test_api.py`
- 测试环境：Windows 11，Python 3.12.3，venv 位于项目内 `backend/.venv`
- 测试日期：2026-12-27
- 结果：**PASSED，62/62 条断言通过**

测试脚本会自行启动一个独立的 Uvicorn 进程（随机端口），数据库固定为
`backend/tests/.runtime/api-test.db`，不会触碰开发数据库
`backend/data/todo.db`。测试结束后自动停止服务并保留 `server.log`。

## 2. 覆盖分组

| 分组 | 断言数 | 覆盖点 |
| --- | ---: | --- |
| 系统 | 4 | 健康检查、版本号、Vue 页面可访问、OpenAPI 核心路由存在 |
| 新增 | 7 | 创建返回 id、默认待办、标签规范化与去重、`completed_at` 为空、模型校验 |
| 查询 | 15 | 分页、上一页/下一页标记、状态筛选、关键字搜索、标签筛选、标签统计、按 ID 查询 |
| 修改 | 17 | 单条完成/恢复、批量完成/恢复、标题/描述修改、标签整体替换/清空、完成率统计 |
| 删除 | 15 | 单条逻辑删除、按范围批量删除、删除后不可查/搜/改、SQLite 物理行与 `is_deleted` 验证 |
| 边界 | 4 | 不存在 ID 的 404、非法分页 422、缺少 scope 的 422、未知接口统一 404 信封 |

## 3. 关键验证结果

### 3.1 统一 JSON 信封

测试客户端对每个响应都检查：

- HTTP 状态码符合预期；
- 成功时 `code == 0`，失败时 `code == HTTP 状态码`；
- 响应体包含字符串 `msg` 和 `data` 字段。

### 3.2 逻辑删除

删除后通过直接读取 SQLite 验证：

- 物理行仍然存在，没有被 `DELETE FROM`；
- `is_deleted = 1`；
- `deleted_at IS NOT NULL`；
- 删除后的数据无法被按 ID 查询、关键字搜索、修改或切换完成状态。

### 3.3 前端与文档

- `GET /` 返回 Vue 3 页面，包含 `Vibe Todo 2.0` 和本地 `vue.global.prod.js` 引用。
- `GET /openapi.json` 包含 `/api/v1/todos` 与 `/api/v1/todos/{todo_id}/completion` 等核心路径。

## 4. 运行输出摘要

```text
Test server: http://127.0.0.1:<随机端口>/api/v1
  (database: backend/tests/.runtime/api-test.db)

── 系统 ────────────────────────────────────────
  ✓ [01] 健康检查返回 healthy
  ✓ [02] 健康检查包含版本号
  ✓ [03] 根路径返回 Vue 3 前端页面
  ✓ [04] OpenAPI 文档包含核心接口
...
── 结果 ────────────────────────────────────────
PASSED: 62/62 assertions passed 🎉
Server stopped.
```

## 5. 复现方式

```powershell
cd backend
.venv\Scripts\python.exe tests\test_api.py
```

退出码 `0` 表示全部通过；若失败会打印失败断言及详细响应，退出码非 `0`。
