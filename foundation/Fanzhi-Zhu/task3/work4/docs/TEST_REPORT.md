# 测试报告

- 测试时间：2026-12-01（Asia/Shanghai）
- 测试环境：Windows · Python 3.12.14
- 后端依赖：FastAPI 0.115.6 / SQLAlchemy 2.0.36 / Pydantic 2.10.4 / Uvicorn 0.34.0
- 数据库：SQLite（测试专用文件 `backend/tests/.runtime/api-test.db`）
- 测试脚本：[backend/tests/test_api.py](../backend/tests/test_api.py)

---

## 1. 如何复现

```powershell
cd backend
.\.venv\Scripts\python.exe tests\test_api.py
```

Linux / macOS：

```bash
cd backend
.venv/bin/python tests/test_api.py
```

脚本会自己启动一个独立 uvicorn（随机空闲端口）和一次性测试数据库，结束后自动关闭，不会读写开发数据库。

最近一次运行结果：

```text
PASSED: 60/60 assertions passed 🎉
Server stopped.
```

---

## 2. 覆盖范围

| 分组 | 检查数 | 覆盖内容 |
| --- | ---: | --- |
| 系统 | 2 | 健康检查、版本号 |
| 新增 | 7 | 创建、默认状态、标签规范化去重、`completed_at` 为空、ID 唯一、统计、空标题 422 |
| 查询 | 15 | 按 ID、全部分页、页码/页大小、待办/已完成筛选、关键字（标题+描述）、无结果、标签筛选、标签统计 |
| 修改 | 17 | 单条完成/恢复、`completed_at` 写入/清空、批量完成/恢复、影响条数、PATCH 标题/描述、标签保留、PUT 整体替换、清空标签、统计同步 |
| 删除 | 15 | 单条逻辑删除、删除后 404/列表不可见/不可搜索/不可修改、物理行保留、批量删已完成/待办/全部、累计物理行数 |
| 边界 | 4 | 不存在 ID、非法页码、缺少 `scope`、未知接口，均返回统一 JSON 信封 |

---

## 3. 关键断言与证据

### 3.1 分页

- 创建 3 条事项，`page=1&page_size=2`：
  - `total=3`
  - `total_pages=2`
  - 第 1 页返回 2 条，`has_next=true`
  - 第 2 页返回 1 条，`has_next=false`

### 3.2 状态筛选

- 全部待办：`status=active` → `total=3`
- 全部完成：`status=completed` → `total=0`
- 完成 1 条后：已完成列表 `total=1`，统计 `active=2, completed=1, completion_rate=33.3`
- 批量完成后：已完成列表 `total=3`，统计完成率 `100.0`
- 批量恢复后：待办列表 `total=3`

### 3.3 搜索与标签

- `q=牛奶` 命中描述字段，返回 1 条。
- 不存在的关键字返回 0 条。
- `tag=生活` 返回 2 条，且每条都含该标签。
- `GET /tags` 返回 `生活=2`、`学习=1`。
- 创建时提交 `["学习", " 阅读 ", "#学习"]`，保存为 `["学习", "阅读"]`，验证 trim / 去 `#` / 大小写不敏感去重。

### 3.4 逻辑删除（直接查数据库）

删除 `gamma` 后，通过 SQLite 物理表检查：

```sql
SELECT is_deleted, deleted_at FROM todos WHERE id = :id;
-- 结果：is_deleted=1, deleted_at 非空

SELECT COUNT(*) FROM todos;
-- 结果：3，说明没有发生物理 DELETE
```

再删除全部已完成、全部待办，并新建/删除 D、E 后：

```sql
SELECT COUNT(*) FROM todos;
-- 结果：5，累计 5 条记录仍物理存在
```

同时：

- `GET /todos/{deleted_id}` → 404
- 关键字搜索已删除标题 → 0 条
- `PATCH /todos/{deleted_id}` → 404
- `PATCH /todos/{deleted_id}/completion` → 404
- 标签统计与 `/todos/stats` 均不包含已删除数据

### 3.5 统一错误格式

```json
{
  "code": 404,
  "message": "待办事项不存在或已被删除",
  "data": null
}
```

非法页码：

```json
{
  "code": 422,
  "message": "请求参数校验失败",
  "data": null,
  "errors": [
    {
      "field": "query.page",
      "message": "Input should be greater than or equal to 1",
      "type": "greater_than_equal"
    }
  ]
}
```

未知 API 路径 `/api/v1/not-a-real-endpoint` 也返回统一 404 信封，而不是 HTML。

---

## 4. 前端验收记录

除 API 测试外，开发期使用真实浏览器与 DOM 测试对前端做了以下验收：

| 项目 | 结果 |
| --- | --- |
| Vue 应用挂载、`v-cloak` 移除 | 通过 |
| 首屏 6 条分页卡片、统计 8 条 | 通过 |
| 标签筛选 chips 渲染 | 通过 |
| 已完成筛选显示 2 条 | 通过 |
| 关键字“牛奶”只显示 1 条 | 通过 |
| 输入标签并回车添加 | 通过 |
| 表单创建事项并刷新列表 | 通过 |
| 点击圆点切换完成状态 | 通过 |
| 编辑弹窗修改标题并保存 | 通过 |
| 删除确认弹窗执行逻辑删除 | 通过 |
| 删除后统计恢复为 8 | 通过 |
| 浏览器 console error | 0 |
| 1440 / 390 视口横向溢出 | 无 |
| 手机编辑弹窗、删除确认弹窗位置 | 视口内正常 |

截图：

- [桌面首页](screenshots/home.png)
- [完整桌面页](screenshots/home-full.png)
- [手机首页](screenshots/mobile.png)
- [手机编辑弹窗](screenshots/mobile-edit.png)
- [手机删除确认](screenshots/mobile-confirm.png)

---

## 5. 已知未自动化项

本次作业明确要求的是 API 测试脚本，故交付的自动化测试聚焦后端真实 HTTP 流程。前端的创建/编辑/删除/筛选由开发期 DOM 与真实浏览器验收覆盖，截图保存在 `docs/screenshots/`；若后续需要 CI 级前端 E2E，可把开发期的 Playwright 脚本纳入正式测试目录。
