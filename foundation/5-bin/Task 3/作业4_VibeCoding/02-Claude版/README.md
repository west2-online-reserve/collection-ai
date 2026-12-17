# 作业 4（Claude 版）：一条提示词完成 TODO List

这是作业 4 的第二次尝试，执行 AI 换成了 Claude。同样只发一条提示词：题目原文加四条硬约束，技术方案、接口和数据表全部交给 AI 自己设计。第一次用 DeepSeek Harness 完成的版本见 [01-DeepSeek版](../01-DeepSeek版/README.md)，两次的对比写在 [思考文档](../思考文档.md#补充用-claude-重做一次) 末尾。

| 文件 | 内容 |
| --- | --- |
| [todo-app/](todo-app/) | Claude 生成的完整项目。部署方法见 [todo-app/README.md](todo-app/README.md)，接口文档见 [todo-app/docs/API.md](todo-app/docs/API.md) |
| [AI对话记录.md](AI对话记录.md) | 完整对话，由 Claude Code 本地会话文件转换而来 |
| [images/frontend.jpg](images/frontend.jpg) | 前端截图 |

## 过程

| 项 | 内容 |
| --- | --- |
| AI | Claude 桌面应用中的 Claude Code（Agent），模型 `claude-opus-5-5` |
| 提示词 | 1 条：题目原文，加上四条硬约束：只在当前目录内读写，不读取目录外的文件；依赖装在项目内；不调用 Codex 等外部 Agent；不调用 skill，其他工具按需使用 |
| 用时 | 2026-12-17 18:38–18:50，约 12 分钟 |
| 产出 | FastAPI + SQLAlchemy + SQLite 后端，Vue 3 + Vite 前端，README，`docs/API.md` 与 `openapi.json`，`tests/api_test.py` 与 `tests/api.http` |
| 约束遵守 | 依赖都装在项目内，没有读取需求验收清单等目录外文件，没有调用外部 Agent 或 skill。AI 主动说明了一处越界：冒烟测试的临时数据库建在了会话临时目录，事后已删除 |

## 设计要点

- 接口统一以 `/api/v1` 为前缀，按状态用语义路径区分。例如 `GET /todos/completed` 查看已完成，`DELETE /todos/completed` 删除已完成；修改状态用 `PATCH /todos/{id}/mark-completed`、`PATCH /todos/mark-all-pending`，修改标签用 `PUT /todos/{id}/tags`。
- 标签是多对多关系，由 `todos`、`tags`、`todo_tags` 三张表实现，一条事项可以有多个标签。
- 所有查询和修改都在数据访问层（`crud.py`）统一加上“未删除”条件。

## 复验结果

| 检查 | 结果 |
| --- | --- |
| `tests/api_test.py` | 13/13 组通过 |
| 逻辑删除（`curl` + `sqlite3`，使用独立临时库） | 删除后，按 id 查询、标为完成、改标签都返回 404；批量标为完成影响 0 条；搜索和按标签筛选都查不到；数据库中记录仍在，`is_deleted = 1`；`/tags` 不再列出只被已删除事项使用的标签 |
| 分页与参数校验 | 共 5 条、每页 2 条时三页依次为 2、2、1 条，`pages = 3`；全空格标题、`size=0` 返回 422（提示信息是 Pydantic 的英文原文） |
| 前端 | 勾选完成、切换“已完成”筛选、修改每页条数，均正常 |
| 从零部署 | 在干净副本中按 README 依次执行 `venv`、`pip install`、`npm install`、`build`（共约 16 秒），用生产模式单进程启动后首页和 `/docs` 返回 200；测试 13/13 通过 |
