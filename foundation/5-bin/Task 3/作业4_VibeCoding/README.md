# 作业 4：Vibe Coding — TODO List

用 DeepSeek Harness（Agent）根据一条提示词完成 FastAPI + Vue 3 的 TODO List，再独立复验并回答题目中的思考问题。

| 文件 | 内容 |
| --- | --- |
| [todo-app/](todo-app/) | AI 生成的完整项目：后端、前端、接口文档、测试脚本；部署方法见 [todo-app/README.md](todo-app/README.md) |
| [AI对话记录.md](AI对话记录.md) | 与 AI 的完整对话（由 DeepSeek Harness 本地会话文件转换） |
| [思考文档.md](思考文档.md) | 6 个思考问题的回答，以及与 Memo Codex 5.5 的对比 |
| [需求验收清单.md](需求验收清单.md) | 自己写的验收标准 |
| [images/](images/) | 前端走查截图（桌面端、手机宽度） |

用 Claude 重做的版本见 [../作业4_Claude/](../作业4_Claude/README.md)。

## 快速运行

在 `todo-app/` 目录下执行：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r backend/requirements.txt
cd frontend && npm ci && npm run build && cd ..
.venv/bin/python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

打开 <http://127.0.0.1:8000/> 访问前端，打开 <http://127.0.0.1:8000/docs> 查看接口文档。在另一个终端运行接口测试：

```bash
.venv/bin/python scripts/api_test.py
```

## 复验结果

- 接口测试：51/51 通过。
- 逻辑删除：用 `curl` 调用接口、用 `sqlite3` 直接查库，删除后查询和修改都返回 404，批量操作不受影响，数据库记录保留且 `is_deleted = 1`。
- 分页与参数校验：分页条数和 `total` 正确，非法参数返回 422。
- 前端：增删改查、筛选、搜索、分页、手机宽度布局均正常。
- 从零部署：在干净副本中按 README 安装、构建、启动并跑通测试。

详细记录见 [思考文档.md](思考文档.md) 问题 5。
