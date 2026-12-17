# 作业 4（DeepSeek 版）：一条提示词完成 TODO List

这是作业 4 的第一次尝试，执行 AI 是 DeepSeek Harness。提示词只发了一条：题目原文，加上“文件和依赖只放在当前目录内、不做全局安装”的硬约束，并说明接口、数据表和返回格式交给 AI 自己设计。两次尝试的对比见 [思考文档](../思考文档.md)。

| 文件 | 内容 |
| --- | --- |
| [todo-app/](todo-app/) | AI 生成的完整项目：后端、前端、接口文档和测试脚本。部署方法见 [todo-app/README.md](todo-app/README.md) |
| [AI对话记录.md](AI对话记录.md) | 与 AI 的完整对话，由 DeepSeek Harness 本地会话文件转换而来 |
| [images/](images/) | 前端走查截图，包括桌面端和手机宽度 |

## 过程

| 项 | 内容 |
| --- | --- |
| AI | DeepSeek Harness 桌面应用（0.2.2-rc.1），模型 `DeepSeek-V4.1-Flash 1214` |
| 权限 | `workspace-write`（只能写工作区），审批策略 `ask` |
| 用时 | 2026-12-16 23:35 到 12-17 00:39，约 1 小时，共 250 步；开启团队模式，分出 5 个子代理 |
| 产出 | FastAPI + SQLAlchemy + SQLite 后端，Vue 3 + Vite 前端（“拾光清单”），README，`docs/API.md`，`scripts/api_test.py`，浏览器端到端测试和 11 张截图 |
| 偏差 | AI 自己读取了上级目录里的 [需求验收清单](../需求验收清单.md)，所以接口设计和清单基本一致 |

## 快速运行

在 `todo-app/` 目录下执行：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r backend/requirements.txt
cd frontend && npm ci && npm run build && cd ..
.venv/bin/python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

浏览器打开 <http://127.0.0.1:8000/> 是前端页面，打开 <http://127.0.0.1:8000/docs> 是接口文档。接口测试会自己启动一个隔离的服务：

```bash
.venv/bin/python scripts/api_test.py
```

## 复验结果

- 接口测试：51/51 通过。
- 逻辑删除：用 `curl` 调用接口，用 `sqlite3` 直接查库。删除后查询和修改都返回 404，批量操作不受影响，数据库里的记录仍在，`is_deleted = 1`。
- 分页与参数校验：每页条数和 `total` 都正确，非法参数返回 422。
- 前端：增删改查、筛选、搜索、分页都正常，手机宽度下布局正常。
- 从零部署：在干净的副本中按 README 安装、构建、启动，测试全部通过。

详细记录见 [思考文档](../思考文档.md) 的问题 5。
