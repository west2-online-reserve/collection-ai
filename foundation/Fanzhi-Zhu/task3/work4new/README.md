# Vibe Todo 2.0 · FastAPI + Vue 3 待办清单

一个**前后端一体、可直接运行、只依赖本目录**的 TODO LIST：

- 后端：**FastAPI + SQLAlchemy 2 + SQLite**
- 前端：**Vue 3**（本地引入官方 production 构建，无需 Node.js、无需构建）
- 接口：RESTful JSON API，路径、HTTP 方法、状态码清晰
- 删除：**逻辑删除**，只写 `is_deleted` / `deleted_at`，数据行永久保留
- 响应：统一 `{"code": 0, "msg": "ok", "data": ...}` 信封
- 文档：自动 Swagger / ReDoc + 手写 [docs/API.md](docs/API.md)
- 过程记录：[docs/AI_CONVERSATION.md](docs/AI_CONVERSATION.md)（完整对话与执行过程导出）
- 测试：[backend/tests/test_api.py](backend/tests/test_api.py)，实测 **62/62** 断言通过

---

## 1. 功能清单

| 作业要求 | 本项目实现 |
| --- | --- |
| 新增一条待办 | `POST /api/v1/todos`，可同时带标题、描述、标签 |
| 一条待办设为已完成 | `PATCH /api/v1/todos/{id}/completion`，`completed=true` |
| 所有待办设为已完成 | `PATCH /api/v1/todos/completion`，`completed=true` |
| 一条已完成恢复为待办 | `PATCH /api/v1/todos/{id}/completion`，`completed=false` |
| 所有已完成恢复为待办 | `PATCH /api/v1/todos/completion`，`completed=false` |
| 打上 / 修改标签 | `PUT /api/v1/todos/{id}/tags` 整体替换；也可用 `PATCH /api/v1/todos/{id}` 一起修改 |
| 查看全部 / 待办 / 已完成（分页） | `GET /api/v1/todos?status=all\|active\|completed&page=&page_size=` |
| 关键字查询（分页） | `GET /api/v1/todos?q=关键字&page=&page_size=` |
| 按 id 查询 | `GET /api/v1/todos/{id}` |
| 按标签筛选（分页） | `GET /api/v1/todos?tag=学习&page=&page_size=` |
| 删除一条 | `DELETE /api/v1/todos/{id}` |
| 删除全部已完成 / 待办 / 全部 | `DELETE /api/v1/todos?scope=completed\|active\|all` |
| 逻辑删除 | 删除只改 `is_deleted` / `deleted_at`；查、改、统计、标签统计全部自动过滤已删除数据 |
| Vue 3 前端 | [frontend/index.html](frontend/index.html)，本地静态资源，支持筛选、搜索、分页、标签、批量操作 |
| 接口文档 | 自动 `/docs`、`/redoc`、`/openapi.json`；手写 [docs/API.md](docs/API.md) |
| README | 本文件 |
| 可用性测试 | [backend/tests/test_api.py](backend/tests/test_api.py)，自带独立测试服务器与临时数据库 |

> 说明：待办事项的数据结构包含 `title`（标题，必填）和 `description`（补充描述，可选），比单一文本字段更适合真实使用；API 文档中所有示例均按此结构书写。

---

## 2. 技术栈与约束

| 项目 | 选择 |
| --- | --- |
| Python | 推荐 3.12；`requirements.txt` 中版本已在 3.12 验证 |
| Web 框架 | FastAPI 0.115.6 |
| ASGI 服务器 | Uvicorn 0.34.0 |
| ORM | SQLAlchemy 2.0.36 |
| 数据校验 | Pydantic 2.10.4 |
| 数据库 | SQLite（`backend/data/todo.db`） |
| 测试 | requests 2.32.3 + 自启动 Uvicorn |
| 前端 | Vue 3.5.13 官方构建，本地文件引入 |

数据约束：

- 标题：1–200 字符，去除首尾空白，不能为空。
- 描述：最多 2000 字符，可为空。
- 标签：最多 8 个；单个标签最多 20 字符；支持 `#学习` 写法，会自动去掉 `#`；不区分大小写去重。
- 分页：`page >= 1`，`page_size` 取值 1–100，默认 `page=1`、`page_size=10`。

---

## 3. 目录结构

```text
vibe-todo2.0/
├─ backend/
│  ├─ app/
│  │  ├─ main.py            # FastAPI 应用、异常信封、静态前端挂载
│  │  ├─ config.py          # 路径、数据库、CORS 配置
│  │  ├─ database.py        # SQLAlchemy engine + Session
│  │  ├─ models.py          # Todo、Tag、todo_tags 关联表
│  │  ├─ schemas.py         # 请求 / 响应 Pydantic 模型
│  │  ├─ service.py         # 业务逻辑（统一过滤逻辑删除）
│  │  └─ routers/
│  │     ├─ todos.py        # 待办事项接口
│  │     ├─ tags.py         # 标签统计接口
│  │     └─ health.py       # 健康检查
│  ├─ scripts/
│  │  └─ seed_demo.py       # 可选：通过 API 写入 8 条演示数据
│  ├─ tests/
│  │  └─ test_api.py        # 一键端到端 API 测试
│  ├─ data/                 # 运行时生成 todo.db（已 gitignore）
│  ├─ requirements.txt
│  ├─ run.py                # python run.py 启动入口
│  └─ .venv/                # 本项目自己的虚拟环境（已 gitignore）
├─ frontend/
│  ├─ index.html
│  └─ assets/
│     ├─ api.js             # fetch API 客户端
│     ├─ app.js             # 根应用、状态与交互
│     ├─ components.js      # Vue 组件
│     ├─ utils.js           # 标签配色 / 日期格式化
│     ├─ styles.css         # 响应式视觉系统
│     ├─ vue.global.prod.js # Vue 3 官方构建（MIT）
│     └─ VUE-LICENSE.txt
├─ docs/
│  ├─ API.md                # 手写接口文档
│  ├─ TEST_REPORT.md        # 实际测试结果
│  └─ AI_CONVERSATION.md    # 完整对话与执行过程
├─ scripts/
│  ├─ start.cmd             # Windows 双击启动
│  ├─ start.ps1
│  └─ start.sh              # Linux / macOS 启动
├─ .gitignore
└─ README.md
```

---

## 4. 部署与启动

### 4.1 环境要求

- Python 3.10+，**推荐 3.12**。
- 首次安装依赖需要能访问 PyPI；若离线，请提前准备对应 wheel。

### 4.2 Windows（PowerShell / CMD）

在项目根目录执行：

```powershell
cd "C:\Users\narcissus\Desktop\1\deep seek\vibe-todo2.0"

# 1) 在项目内创建虚拟环境
py -3.12 -m venv backend\.venv

# 2) 依赖只装进 backend\.venv，不影响全局 Python
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt

# 3) 启动
cd backend
.venv\Scripts\python.exe run.py
```

也可以直接双击 `scripts\start.cmd`，脚本会自动创建项目内虚拟环境、安装依赖并启动。

如果直接从 PowerShell 运行脚本被 “未数字签名” 的策略拦截，可用：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start.ps1
```

### 4.3 Linux / macOS

```bash
cd vibe-todo2.0

python3.12 -m venv backend/.venv
backend/.venv/bin/python -m pip install -r backend/requirements.txt

cd backend
.venv/bin/python run.py
```

或：

```bash
bash scripts/start.sh
```

> 仓库当前目录内已经生成好 `backend/.venv`，在本机可以直接启动；如果换机器或删除过 `.venv`，按上面步骤重建即可。

### 4.4 访问地址

启动后默认监听 `127.0.0.1:8000`：

| 地址 | 用途 |
| --- | --- |
| <http://127.0.0.1:8000/> | Vue 3 前端页面 |
| <http://127.0.0.1:8000/docs> | Swagger UI（可在线调试） |
| <http://127.0.0.1:8000/redoc> | ReDoc |
| <http://127.0.0.1:8000/openapi.json> | OpenAPI 描述文件 |
| <http://127.0.0.1:8000/api/v1/health> | 健康检查 |

首次启动会自动创建 `backend/data/todo.db`，初始为空。前端首页会通过 `/api/v1/todos`、`/api/v1/todos/stats`、`/api/v1/tags` 加载数据。

### 4.5 可选：写入演示数据

先启动服务，再另开一个终端：

```powershell
# Windows
backend\.venv\Scripts\python.exe backend\scripts\seed_demo.py
```

```bash
# Linux / macOS
backend/.venv/bin/python backend/scripts/seed_demo.py
```

脚本通过公开 API 创建 8 条带标签的演示待办；默认请求 `http://127.0.0.1:8000/api/v1`，可用 `--api` 指定地址。

### 4.6 环境变量

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `TODO_HOST` | `127.0.0.1` | 监听地址 |
| `TODO_PORT` | `8000` | 监听端口 |
| `TODO_RELOAD` | `0` | 设为 `1` 开启 Uvicorn 热重载（仅开发） |
| `TODO_DATABASE_URL` | `sqlite:///backend/data/todo.db` | 数据库连接串；测试脚本用它指向临时库 |
| `TODO_CORS_ORIGINS` | 本地 5173 / 4173 | 逗号分隔的额外跨域来源 |

---

## 5. 接口设计

完整请求/响应示例见 **[docs/API.md](docs/API.md)**，运行后也可查看 `/docs`。

### 5.1 统一响应格式

成功：

```json
{
  "code": 0,
  "msg": "ok",
  "data": {}
}
```

失败（`code` 等于 HTTP 状态码）：

```json
{
  "code": 422,
  "msg": "请求参数校验失败",
  "data": null,
  "errors": [
    { "field": "body.title", "msg": "标题不能为空", "type": "value_error" }
  ]
}
```

约定：

- 成功时 HTTP 状态码为 `200`，创建为 `201`；业务 `code` 为 `0`。
- 失败时 HTTP 状态码为 `404` / `422` / `405` / `500` 等，`code` 与 HTTP 状态码保持一致。
- 所有接口（包括未知 `/api/...` 路径）都返回 JSON，不返回 FastAPI 默认的 `{"detail": ...}`。

### 5.2 接口总览

| 功能 | 方法 | 路径 |
| --- | --- | --- |
| 新增待办 | `POST` | `/api/v1/todos` |
| 分页查询 / 状态筛选 / 关键字 / 标签 | `GET` | `/api/v1/todos` |
| 按 ID 查询 | `GET` | `/api/v1/todos/{id}` |
| 修改标题、描述或标签 | `PATCH` | `/api/v1/todos/{id}` |
| 替换一条事项的标签 | `PUT` | `/api/v1/todos/{id}/tags` |
| 设置一条事项完成状态 | `PATCH` | `/api/v1/todos/{id}/completion` |
| 设置全部事项完成状态 | `PATCH` | `/api/v1/todos/completion` |
| 逻辑删除一条 | `DELETE` | `/api/v1/todos/{id}` |
| 按范围逻辑删除 | `DELETE` | `/api/v1/todos?scope=completed\|active\|all` |
| 事项统计（前端仪表盘） | `GET` | `/api/v1/todos/stats` |
| 标签统计 | `GET` | `/api/v1/tags` |
| 健康检查 | `GET` | `/api/v1/health` |

路径采用“资源名 + 子资源/动作”的方式：单条事项一定通过 `{id}` 操作；批量操作只出现在集合路径上，且必须用 `scope` 明确范围，避免误删。

查询参数：

- `status`：`all`（默认）/ `active` / `completed`
- `q`：标题或描述的关键字，模糊匹配
- `tag`：标签名，精确匹配
- `page`：页码，默认 `1`
- `page_size`：每页条数，默认 `10`，最大 `100`
- `sort`：`created_at` / `updated_at` / `title`，默认 `created_at`
- `order`：`asc` / `desc`，默认 `desc`

分页返回结构：

```json
{
  "items": [],
  "pagination": {
    "page": 1,
    "page_size": 10,
    "total": 0,
    "total_pages": 0,
    "has_prev": false,
    "has_next": false
  }
}
```

---

## 6. 逻辑删除是怎么实现的

`todos` 表有两个字段：

- `is_deleted`：布尔值，默认 `False`
- `deleted_at`：逻辑删除时间，默认 `None`

删除接口只执行：

```text
UPDATE todos SET is_deleted = true, deleted_at = now, updated_at = now WHERE ...
```

从不执行物理 `DELETE FROM todos`。同时：

- 列表、搜索、标签筛选、按 ID 查询：都带 `is_deleted = false`。
- 单条改内容、改标签、切换完成状态：先找“未删除”的记录，找不到就返回 `404`。
- 批量完成 / 批量恢复：只更新未删除记录。
- 批量删除：只更新未删除记录，已删除行不会被重复计数。
- 统计接口与标签统计：只统计未删除记录。
- 收到已删除 ID 的 GET / PATCH / DELETE 请求：均返回 `404`。

测试脚本会直接读取 SQLite 表，确认删除后行还在、`is_deleted=1`、`deleted_at` 已写入。

---

## 7. 数据表设计

```text
todos
├─ id            INTEGER PK
├─ title         VARCHAR(200) NOT NULL
├─ description   TEXT NULL
├─ completed     BOOLEAN NOT NULL DEFAULT 0
├─ completed_at  DATETIME NULL
├─ is_deleted    BOOLEAN NOT NULL DEFAULT 0
├─ deleted_at    DATETIME NULL
├─ created_at    DATETIME NOT NULL
└─ updated_at    DATETIME NOT NULL

tags
├─ id            INTEGER PK
├─ name          VARCHAR(20) NOT NULL UNIQUE
└─ created_at    DATETIME NOT NULL

todo_tags（多对多关联）
├─ todo_id       FK → todos.id
└─ tag_id        FK → tags.id
```

所有时间在数据库中以 UTC 存储，API 以 ISO 8601（带 `Z`）返回。

---

## 8. Vue 3 前端

前端是**单页应用**，由 FastAPI 直接托管，不依赖 Node.js / npm：

- 新增事项：标题、补充描述、标签（快捷标签：学习 / 生活 / 紧急）。
- 列表：分页、按「全部 / 待办 / 已完成」筛选、关键字搜索、标签筛选。
- 单条：勾选完成、编辑标题和描述、替换标签、逻辑删除。
- 批量：全部完成、全部恢复待办、删除全部已完成 / 待办 / 全部（有二次确认）。
- 仪表盘：待办数、已完成数、完成率、全部数量。
- 所有删除操作在界面上都会提示“数据库仍保留记录”。

前端 API 客户端位于 [frontend/assets/api.js](frontend/assets/api.js)，使用原生 `fetch`，统一处理后端 `code` / `msg` / `data`。Vue 官方构建和样式均在项目内，页面可离线加载（不请求 CDN）。

---

## 9. API 测试脚本

测试脚本：**[backend/tests/test_api.py](backend/tests/test_api.py)**

它会在一个空闲端口启动**独立的 Uvicorn 进程**，使用 `backend/tests/.runtime/api-test.db` 这个临时数据库，不会碰开发数据库；测试结束后自动停掉服务。

### 运行

```powershell
cd backend
.venv\Scripts\python.exe tests\test_api.py
```

```bash
cd backend
.venv/bin/python tests/test_api.py
```

当前实测结果：`PASSED: 62/62 assertions passed`，详情见 [docs/TEST_REPORT.md](docs/TEST_REPORT.md)。

### 覆盖内容

- 健康检查、根路径 Vue 页面、OpenAPI 核心接口存在性
- 新增事项、默认待办、标签规范化与去重、字段校验
- 分页、状态筛选、关键字搜索、标签筛选、标签统计、按 ID 查询
- 单条完成 / 恢复、批量完成 / 恢复
- 修改标题、描述；整体替换 / 清空标签
- 单条逻辑删除、按范围删除已完成 / 待办 / 全部
- 已删除数据不可查、不可搜、不可改、不可切换完成状态
- 直接查询 SQLite，验证物理行保留、`is_deleted=1`、`deleted_at` 写入
- 统一 404 / 422 JSON 信封、缺少 `scope` 的参数校验

---

## 10. 本目录隔离性说明

项目运行时产生的所有内容都在 `vibe-todo2.0/` 内：

| 内容 | 位置 |
| --- | --- |
| Python 虚拟环境 | `backend/.venv/` |
| pip 缓存 | `backend/.pip-cache/`（start 脚本设置） |
| SQLite 数据库 | `backend/data/todo.db` |
| 测试临时数据库 / 日志 | `backend/tests/.runtime/` |
| 前端静态文件 | `frontend/` |
| 文档 | `docs/` |

安装依赖只写入项目内 `.venv`，不执行全局 `pip install`；启动脚本通过 `PIP_CACHE_DIR` 把 pip 缓存也放在项目内。删除整个 `vibe-todo2.0/` 即可清理本项目，不会影响系统 Python 或其他项目。

---

## 11. 常见问题

**端口 8000 被占用？**

```powershell
$env:TODO_PORT = "8001"
.venv\Scripts\python.exe run.py
```

**想用别的数据库文件？**

```powershell
$env:TODO_DATABASE_URL = "sqlite:///C:/path/to/todo.db"
.venv\Scripts\python.exe run.py
```

**修改前端后为什么页面没变？**

前端文件是静态文件，直接覆盖 `frontend/` 下对应文件后刷新浏览器即可；后端使用 `--reload` 时只热重载 Python 代码，不负责前端打包。

**测试会清空我的数据吗？**

不会。测试使用独立临时库 `backend/tests/.runtime/api-test.db`，每次运行前只清理这个测试库。

---

## 12. 对话与执行过程记录

本次作业的完整对话、需求拆解、执行时间线、关键命令和验证结果已导出到：

**[docs/AI_CONVERSATION.md](docs/AI_CONVERSATION.md)**

该文件用于提交作业时展示“人提出需求 → AI 拆解 → AI 实现 → 运行验证 → 修复问题 → 交付”的过程，不包含模型不可见的内部推理链。
