# TODO List

基于 **FastAPI + SQLAlchemy + SQLite** 的待办事项后端，配合 **Vue 3 + Vite** 前端。支持待办的增删改查、完成状态切换、标签管理、关键字搜索与分页，所有删除均为**逻辑删除**。

- 接口文档：[docs/API.md](docs/API.md)（启动后也可访问 Swagger UI：`/docs`）
- 接口测试：[tests/api_test.py](tests/api_test.py)（requests 自动化脚本）、[tests/api.http](tests/api.http)（手动调试）

## 功能

| 类别 | 功能 |
| --- | --- |
| 增 | 添加一条待办（可同时带描述和标签） |
| 改 | 一条 / 所有待办设为已完成；一条 / 所有已完成设为待办；为事项打上或修改标签；修改标题描述 |
| 查 | 分页查看所有 / 已完成 / 待办；关键字分页搜索；按 id 查询；按标签分页筛选 |
| 删 | 删除一条 / 所有已完成 / 所有待办 / 所有事项（逻辑删除，已删除数据不会被查到或改到） |

## 技术栈

| 部分 | 选型 |
| --- | --- |
| 后端 | Python 3.10+（开发使用 3.13）、FastAPI、SQLAlchemy 2、Pydantic 2、Uvicorn |
| 数据库 | SQLite（可通过环境变量换成其他 SQLAlchemy 支持的数据库） |
| 前端 | Vue 3（组合式 API）、Vite，无 UI 库依赖 |
| 测试 | requests |

## 目录结构

```text
todo-app/
├── backend/
│   └── app/
│       ├── main.py          # 应用入口：中间件、统一异常处理、路由注册、托管前端
│       ├── config.py        # 配置（支持环境变量覆盖）
│       ├── database.py      # 引擎、会话、建表
│       ├── models.py        # 数据表：todos / tags / todo_tags
│       ├── schemas.py       # 请求与响应模型
│       ├── crud.py          # 数据访问层（统一过滤逻辑删除）
│       └── routers/
│           ├── todos.py     # /api/v1/todos 相关接口
│           ├── tags.py      # /api/v1/tags 相关接口
│           └── common.py    # 分页参数、统一成功响应
├── frontend/
│   ├── src/
│   │   ├── App.vue          # 主页面：筛选、批量操作、分页
│   │   ├── api.js           # 接口封装
│   │   ├── tags.js          # 预设标签与配色
│   │   └── components/      # TodoForm / TodoItem / TagInput / PaginationBar / ConfirmDialog
│   ├── vite.config.js       # 开发服务器与 /api 代理
│   └── package.json
├── tests/
│   ├── api_test.py          # 自动化接口测试
│   └── api.http             # 手动调试请求
├── docs/
│   ├── API.md               # 接口文档
│   └── openapi.json         # OpenAPI 规范（由代码导出）
├── requirements.txt
└── README.md
```

## 部署

以下命令都在 `todo-app/` 目录下执行。依赖只安装在项目内（`.venv/` 和 `frontend/node_modules/`），不需要全局安装。

### 0. 环境要求

- Python ≥ 3.10
- Node.js 20.19+ 或 22.12+（Vite 8 的要求），npm

### 1. 安装依赖

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

```bash
npm --prefix frontend install
```

> Windows 下把 `.venv/bin/` 换成 `.venv\Scripts\`。

### 2. 开发模式（前后端分别启动，支持热更新）

终端 1，启动后端（默认 `http://127.0.0.1:8000`）：

```bash
cd backend && ../.venv/bin/uvicorn app.main:app --reload --port 8000
```

终端 2，启动前端（`http://localhost:5173`）：

```bash
npm --prefix frontend run dev
```

浏览器打开 `http://localhost:5173`。前端请求 `/api/*` 会由 Vite 代理到后端，所以不需要处理跨域。

首次启动时后端会自动在 `backend/todo.db` 建表，无需手动初始化数据库。

### 3. 生产模式（单进程部署）

先构建前端，产物输出到 `frontend/dist/`：

```bash
npm --prefix frontend run build
```

后端启动时如果发现 `frontend/dist/` 存在，会自动托管前端页面，因此只需运行一个进程：

```bash
cd backend && ../.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

浏览器访问 `http://服务器IP:8000` 即可使用前端，接口仍在 `/api/v1/*` 下。

说明：

- SQLite 不适合多进程并发写入，使用 SQLite 时保持 `--workers 1`；如需多 worker，把 `TODO_DATABASE_URL` 换成 MySQL / PostgreSQL（需额外安装对应驱动）。
- 长期运行可交给 systemd、supervisor 或 Docker 管理进程，并在前面加 Nginx 做反向代理与 HTTPS。

### 4. 配置项（环境变量）

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `TODO_DATABASE_URL` | `sqlite:///backend/todo.db`（绝对路径） | SQLAlchemy 数据库连接串 |
| `TODO_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | 允许跨域的前端地址，逗号分隔（前后端不同源部署时需要） |
| `TODO_FRONTEND_DIST` | `frontend/dist` | 后端托管的前端构建目录 |
| `TODO_BACKEND_URL` | `http://127.0.0.1:8000` | **前端开发服务器**的代理目标，后端改端口时设置 |

例如本机 8000 端口被占用时：

```bash
cd backend && ../.venv/bin/uvicorn app.main:app --reload --port 8010
```

```bash
TODO_BACKEND_URL=http://127.0.0.1:8010 npm --prefix frontend run dev
```

## 测试

### 自动化接口测试

```bash
.venv/bin/python tests/api_test.py
```

脚本会用一个临时 SQLite 库自动启动后端，依次测试全部接口，结束后关闭进程并删除临时库，**不会影响开发数据**。覆盖内容包括：

- 每个接口的正常返回与统一响应格式；
- 分页（翻页不重不漏、越界页、非法参数）；
- 关键字搜索（标题与描述、大小写、`%`/`_` 转义、状态过滤）；
- 标签打上、修改、清空、筛选与统计；
- 逻辑删除：已删除数据查不到、改不到、批量操作不受影响，并直接查询数据库确认记录仍在且 `is_deleted = 1`；
- 参数校验与 404。

预期输出结尾：

```text
共 13 组用例，通过 13，失败 0
```

也可以对已启动的服务测试（会逻辑删除该服务中的全部数据，需加 `--yes` 确认）：

```bash
.venv/bin/python tests/api_test.py --base-url http://127.0.0.1:8000 --yes
```

### 手动调试

用 VS Code 的 REST Client 插件或 IntelliJ IDEA 的 HTTP Client 打开 [tests/api.http](tests/api.http)，逐条发送请求；或访问 `http://127.0.0.1:8000/docs` 在 Swagger UI 中调试。

## 设计说明

- **逻辑删除**：`todos.is_deleted` 标记删除，`crud.py` 中所有查询和修改都从“未删除”条件出发，按 id 访问已删除事项统一返回 404。
- **标签**：独立的 `tags` 表 + `todo_tags` 关联表实现多对多；`PUT /todos/{id}/tags` 整体替换标签，同时覆盖“打上”和“修改”。
- **路由顺序**：`/todos/completed`、`/todos/search` 等静态路径声明在 `/todos/{todo_id}` 之前，避免被当成 id 匹配。
- **统一响应**：成功与失败都返回 `{code, message, data}`，同时保留正确的 HTTP 状态码（201 / 404 / 422）。
