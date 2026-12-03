# TodoList · 待办事项管理系统

基于 **FastAPI + Vue 3** 的待办事项管理系统。后端提供 RESTful 接口，数据存放在本地 SQLite；前端是单页应用，支持新增、编辑、状态切换、标签管理、分页、关键字检索与批量操作。

所有删除操作均为**逻辑删除**：只把 `is_deleted` 置为 `1`，不执行 `DELETE`，且被删除的数据不会再出现在任何查询与修改结果中。

## 功能一览

- 新增待办事项，可同时指定多个标签
- 单条 / 全部事项在「待办 ↔ 已完成」之间切换
- 为事项打标签、整体替换标签，并按标签筛选
- 全部 / 待办 / 已完成列表分页查看
- 关键字检索标题与描述（分页）
- 按 id 查询单条事项
- 逻辑删除单条、所有已完成、所有待办、所有事项
- 前端页面覆盖以上全部操作

## 技术栈

| 层 | 选型 |
| --- | --- |
| 后端框架 | FastAPI 0.165 |
| ORM | SQLAlchemy 2.1（同步 Session） |
| 校验 | Pydantic 2.14 + pydantic-settings |
| 数据库 | SQLite（单文件，零外部服务） |
| 前端 | Vue 3（组合式 API）+ Vite 6 + axios |
| 测试 | pytest + requests 端到端脚本 |

## 目录结构

```text
foundation/hao888myt/task4/todolist/
├── backend/                 后端服务
│   ├── app/
│   │   ├── main.py          应用装配：路由、CORS、异常、建表
│   │   ├── core/            配置、数据库、统一响应、业务异常
│   │   ├── models/          ORM 模型（事项、标签、关联表）
│   │   ├── schemas/         Pydantic 请求与响应结构
│   │   ├── repositories/    数据访问层
│   │   ├── services/        业务逻辑层
│   │   └── api/             依赖注入与路由
│   ├── data/todolist.db     SQLite 数据文件（首次启动自动生成）
│   ├── scripts/api_test.py  端到端接口测试脚本
│   ├── tests/               pytest 用例
│   └── requirements.txt
├── frontend/                Vue 3 前端
│   ├── src/api/             接口封装与 axios 实例
│   ├── src/components/      表单、事项、标签筛选、分页组件
│   ├── src/composables/     列表状态与查询逻辑
│   └── vite.config.js       开发代理 /api → 127.0.0.1:8000
├── docs/API.md              接口文档
└── docs/AI_CONVERSATION.md  与 AI 的完整对话记录
```

## 环境要求

- Python 3.12 及以上（开发环境为 3.14）
- Node.js 18 及以上（开发环境为 24）
- 不需要 MySQL、Redis 等外部服务

## 部署步骤

以下命令都在 `foundation/hao888myt/task4/todolist` 目录下执行。

### 1. 后端

```bash
cd backend

# 创建独立虚拟环境（不会影响系统 Python）
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

# 安装依赖；国内网络较慢时可加镜像参数
pip install -r requirements.txt
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 启动服务（首次启动会自动建表并生成 data/todolist.db）
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

启动后：

- 接口地址：<http://127.0.0.1:8000/api/v1>
- 交互式文档（Swagger UI）：<http://127.0.0.1:8000/docs>
- 健康检查：<http://127.0.0.1:8000/health>

### 2. 前端

另开一个终端：

```bash
cd frontend
npm install --registry=https://registry.npmmirror.com
npm run dev
```

访问 <http://localhost:5173>。开发服务器已配置代理，`/api` 请求会转发到 `127.0.0.1:8000`，因此前端不需要单独配置跨域地址。

生产构建：

```bash
npm run build
# 产物在 frontend/dist，可交给 nginx 等静态服务器
```

## 数据库说明

- 数据文件：`backend/data/todolist.db`（可用环境变量 `TODOLIST_DATABASE_PATH` 指定其它路径）
- 三张表：`tasks`（事项）、`tags`（标签）、`task_tags`（多对多关联）
- `tasks.is_deleted` 为逻辑删除标记；所有查询、统计、修改、删除都带 `is_deleted = 0` 过滤
- 重置数据：停止服务后删除 `backend/data/todolist.db`，再次启动会自动重建

## 测试

### 端到端接口测试（需要后端已启动）

```bash
cd backend
python scripts/api_test.py
# 自定义地址
python scripts/api_test.py --base-url http://127.0.0.1:8000
```

脚本逐条打印 `[PASS]` / `[FAIL]`，覆盖增删改查、分页、检索、标签筛选与逻辑删除断言，全部通过时退出码为 `0`。

> 脚本开始时会先清空现有事项（仍为逻辑删除），以保证计数断言稳定，请不要对着正式数据运行。

### 单元测试（不需要启动服务）

```bash
cd backend
python -m pytest tests -q
```

## 环境隔离

本项目所有依赖与数据都收在 `foundation/hao888myt/task4/todolist` 内：

- 后端虚拟环境 `backend/.venv`
- 前端依赖 `frontend/node_modules`
- 数据库 `backend/data/todolist.db`
- 未修改系统 Python、全局 npm 包或仓库根目录的依赖配置

`.gitignore` 已忽略 `.venv/`、`node_modules/`、`.cache/`、`*.db` 等生成物。

## 常见问题

| 现象 | 处理 |
| --- | --- |
| 端口 8000 被占用 | 换端口启动：`uvicorn app.main:app --port 8001`，并同步修改 `frontend/vite.config.js` 里的代理目标 |
| 前端页面能开但请求 404 | 确认后端已在 8000 端口启动，代理目标与后端端口一致 |
| `pip install` 超时 | 加 `-i https://pypi.tuna.tsinghua.edu.cn/simple` |
| 想从零开始 | 删除 `backend/data/todolist.db` 后重启后端 |

## 接口文档

完整的接口清单、请求体与响应示例见 [docs/API.md](docs/API.md)，或在服务启动后访问 `/docs`。
