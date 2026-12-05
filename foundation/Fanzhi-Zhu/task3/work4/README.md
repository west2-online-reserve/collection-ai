# Vibe Todo · 待办作战室

> 作业 4 · Vibe Coding  
> 一份由 AI 编写、人类审查的 TODO LIST：FastAPI + Vue 3 + SQLite，支持标签、分页、关键字搜索与**逻辑删除**。

![Vibe Todo 桌面端首页](docs/screenshots/home.png)

---

## 1. 项目简介

这是一个前后端一体的待办清单：

- 后端：**FastAPI + SQLAlchemy 2 + SQLite**
- 前端：**Vue 3**（官方 production 构建本地引入，无需 Node.js 构建）
- 接口：RESTful JSON API，Swagger / ReDoc 自动生成
- 数据：删除只写 `is_deleted` / `deleted_at`，**永远不做物理 DELETE**
- 隔离：虚拟环境、数据库、依赖、日志全部位于本项目目录内

打开页面后可以新增事项、勾选完成、修改内容和标签、按状态/关键字/标签筛选、分页浏览，以及按范围批量完成或逻辑删除。

> 首屏截图由 `backend/scripts/seed_demo.py` 写入的 8 条演示数据生成；首次启动时数据库为空，可按下方命令写入演示数据。  
> 手机端与编辑弹窗截图见 [docs/screenshots](docs/screenshots/)。

---

## 2. 作业要求对照表

| 作业要求 | 实现方式 |
| --- | --- |
| 新增一条待办 | `POST /api/v1/todos`；前端左侧「记下一件事」表单 |
| 一条 / 所有待办设为已完成 | `PATCH /api/v1/todos/{id}/completion`、`PATCH /api/v1/todos/completion` |
| 一条 / 所有已完成恢复为待办 | 同一组接口，传 `completed: false` |
| 打上 / 修改标签 | 创建、`PATCH /todos/{id}` 或 `PUT /todos/{id}/tags`；前端添加/编辑弹窗 |
| 查看全部 / 待办 / 已完成（分页） | `GET /api/v1/todos?status=all\|active\|completed&page=&page_size=` |
| 关键字查询（分页） | `GET /api/v1/todos?q=关键字` |
| 按 id 查询 | `GET /api/v1/todos/{id}` |
| 按标签筛选（分页） | `GET /api/v1/todos?tag=学习` |
| 删除一条 | `DELETE /api/v1/todos/{id}` |
| 删除所有已完成 / 待办 / 全部 | `DELETE /api/v1/todos?scope=completed\|active\|all` |
| 逻辑删除 | 所有查询、修改、完成状态切换、统计均过滤 `is_deleted=true` |
| Vue 3 前端 | `frontend/`，响应式页面、筛选、分页、弹窗、Toast |
| 接口文档 | 自动 `/docs`、`/redoc`；手写 [docs/API.md](docs/API.md) |
| README | 本文件 |
| API 测试脚本 | [backend/tests/test_api.py](backend/tests/test_api.py)，实测 **60/60** 断言通过 |
| 完整对话记录 | [docs/AI_CONVERSATION.md](docs/AI_CONVERSATION.md) |
| AI 形式、幻觉与可维护性反思 | [简版 Word（推荐提交）](docs/AI使用与可维护性反思_简版.docx) · [详细版](docs/AI使用与可维护性反思.docx) |
| 只影响当前文件夹 | `backend/.venv`、`backend/data/todo.db`、`backend/tests/.runtime` 全部在项目内 |

---

## 3. 目录结构

```text
vibe-todo/
├─ backend/
│  ├─ app/
│  │  ├─ main.py          # FastAPI 应用、异常信封、静态前端挂载
│  │  ├─ config.py        # 路径 / 数据库 / CORS 配置
│  │  ├─ database.py      # SQLAlchemy engine + session
│  │  ├─ models.py        # Todo、Tag、todo_tags 关联表
│  │  ├─ schemas.py       # Pydantic 请求/响应模型
│  │  ├─ service.py       # 业务逻辑（统一过滤逻辑删除）
│  │  └─ routers/         # todos / tags / health 路由
│  ├─ scripts/seed_demo.py
│  ├─ tests/test_api.py   # 一键端到端 API 测试（自带测试服务器）
│  ├─ requirements.txt
│  ├─ run.py
│  └─ data/               # 运行时生成 todo.db（已 gitignore）
├─ frontend/
│  ├─ index.html          # Vue 3 页面模板
│  └─ assets/
│     ├─ api.js           # fetch API 客户端
│     ├─ app.js           # 根应用、状态与交互
│     ├─ components.js    # 10 个 Vue 组件
│     ├─ utils.js         # 标签配色 / 日期格式化
│     ├─ styles.css       # 完整响应式视觉系统
│     └─ vue.global.prod.js  # Vue 3.5.13 官方构建（MIT）
├─ scripts/
│  ├─ start.cmd           # Windows 双击启动
│  ├─ start.ps1           # Windows 一键启动
│  └─ start.sh            # Linux / macOS 一键启动
├─ docs/
│  ├─ API.md              # 详细接口文档
│  ├─ TEST_REPORT.md      # 测试记录
│  ├─ AI_CONVERSATION.md  # AI 协作完整记录
│  ├─ AI使用与可维护性反思_简版.docx  # 简版 Word（推荐）
│  ├─ AI使用与可维护性反思.docx       # 详细版 Word
│  ├─ AI_USE_REFLECTION.md             # 详细版 Markdown 源文
│  └─ screenshots/
├─ .gitignore
├─ LICENSE
└─ README.md
```

---

## 4. 部署与启动

### 环境要求

- Python **3.10+**（本项目在 Python 3.12.14 上实测）
- 不需要安装 Node.js / npm
- 浏览器：Chrome / Edge / Firefox 等现代浏览器

> 如果 `python -m pip --version` 报错，说明当前 Python 安装不完整。请安装
> [python.org](https://www.python.org/downloads/) 的 Python 3.12（安装时勾选
> “Add Python to PATH”），再重新运行启动脚本。

所有 Python 依赖会安装到 `backend/.venv`，pip 缓存指向 `backend/.pip-cache/`，不会修改全局 Python；SQLite 文件写入 `backend/data/todo.db`；测试数据库写入 `backend/tests/.runtime/`。

### 方式 A：Windows 一键启动（推荐）

在项目根目录双击 `scripts\start.cmd`，或在 PowerShell 中执行：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start.ps1
```

脚本会自动完成：

1. 在 `backend/.venv` 创建独立虚拟环境；
2. 安装 `backend/requirements.txt`；
3. 启动 FastAPI，并同时提供前端静态页面。

启动后打开：

- Web UI：<http://127.0.0.1:8000/>
- Swagger：<http://127.0.0.1:8000/docs>
- ReDoc：<http://127.0.0.1:8000/redoc>
- 健康检查：<http://127.0.0.1:8000/api/v1/health>

> Swagger / ReDoc 的页面资源由 FastAPI 默认模板从 CDN 加载；完全离线时请直接阅读项目内的
> [docs/API.md](docs/API.md)，它包含全部接口、参数与示例。

### 方式 B：Linux / macOS 一键启动

```bash
bash scripts/start.sh
```

### 方式 C：手动启动

Windows：

```powershell
cd backend
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run.py
```

Linux / macOS：

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py
```

也可以直接使用 uvicorn：

```bash
cd backend
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 可选：写入演示数据

服务启动后，另开一个终端：

```powershell
cd backend
.\.venv\Scripts\python.exe scripts\seed_demo.py
```

脚本会通过公开 API 创建 8 条演示事项（含标签和已完成状态）。

---

## 5. 前端说明

前端没有构建步骤：Vue 3 的官方浏览器构建 `vue.global.prod.js` 已放在 `frontend/assets/`，由 FastAPI 直接托管。这样做的原因：

- 不依赖外网 CDN，离线可用；
- 不需要 Node.js / npm，部署只需 Python；
- 所有前端源码都是可读的 HTML / CSS / JavaScript，方便审查；
- 没有全局安装，也没有额外构建缓存。

页面能力包括：

- 新增事项，输入标题、描述、最多 8 个标签；
- 单击圆形勾选框完成 / 恢复一条；
- 点击标题打开编辑弹窗，修改标题、描述和标签；
- 全部完成 / 全部恢复 / 清空已完成 / 清空待办 / 清空全部（带确认）；
- 全部 / 待办 / 已完成三个状态页签；
- 300ms 防抖搜索，按标签筛选，分页；
- 加载骨架、空状态、错误重试、操作 Toast；
- 桌面双栏、平板单栏、手机端自适应。

![手机端首页](docs/screenshots/mobile.png)

![手机端编辑弹窗](docs/screenshots/mobile-edit.png)

---

## 6. API 一览

Base URL：`http://127.0.0.1:8000/api/v1`

| 方法 | 路径 | 功能 |
| --- | --- | --- |
| POST | `/todos` | 新增事项 |
| GET | `/todos` | 分页 + 状态 / 关键字 / 标签筛选 |
| GET | `/todos/stats` | 总数、待办数、完成数、完成率 |
| GET | `/todos/{id}` | 按 ID 查询 |
| PATCH | `/todos/{id}` | 修改标题 / 描述 / 标签 |
| PATCH | `/todos/{id}/completion` | 单条完成 / 恢复 |
| PATCH | `/todos/completion` | 批量完成 / 批量恢复 |
| PUT | `/todos/{id}/tags` | 整体替换标签 |
| DELETE | `/todos/{id}` | 逻辑删除单条 |
| DELETE | `/todos?scope=...` | 按范围逻辑删除 |
| GET | `/tags` | 标签与使用次数 |
| GET | `/health` | 健康检查 |

统一响应信封：

```json
{
  "code": 0,
  "message": "ok",
  "data": {}
}
```

分页 `data`：

```json
{
  "items": [],
  "pagination": {
    "page": 1,
    "page_size": 10,
    "total": 42,
    "total_pages": 5,
    "has_prev": false,
    "has_next": true
  }
}
```

完整字段、参数、错误码与 curl 示例见 **[docs/API.md](docs/API.md)**。

---

## 7. 逻辑删除设计

数据表 `todos` 有三个关键字段：

| 字段 | 作用 |
| --- | --- |
| `is_deleted` | `true` 表示已逻辑删除；默认 `false` |
| `deleted_at` | 删除时间；未删除时为 `NULL` |
| `completed_at` | 完成时间；恢复待办时清空 |

删除接口只执行：

```sql
UPDATE todos
SET is_deleted = 1, deleted_at = :now, updated_at = :now
WHERE ...
```

不会执行 `DELETE FROM todos`。`service.py` 中所有读取和写入查询都先加上：

```python
Todo.is_deleted.is_(False)
```

因此：

- 已删除数据不会出现在列表、搜索、标签筛选、统计中；
- 已删除数据不能按 ID 查询、修改、切换完成状态或再次删除；
- 已完成 / 待办 / 全部三种批量删除都只写标记；
- 原记录、标题、描述、标签、完成状态仍保留在物理表中。

测试脚本会在删除后直接查询 SQLite 物理表，断言行仍存在且 `is_deleted=1`，见 [docs/TEST_REPORT.md](docs/TEST_REPORT.md)。

---

## 8. 测试

### API 端到端测试（已跑通）

```powershell
cd backend
.\.venv\Scripts\python.exe tests\test_api.py
```

Linux / macOS：

```bash
cd backend
.venv/bin/python tests/test_api.py
```

脚本会：

1. 在 `backend/tests/.runtime/` 创建一次性 SQLite 数据库；
2. 自动寻找空闲端口并启动独立 uvicorn；
3. 通过真实 HTTP 请求覆盖新增、分页、搜索、标签、单条/批量状态切换、修改、逻辑删除、404/422 等；
4. 直接读取测试数据库，确认删除只是打标记；
5. 关闭服务器并输出结果。

实测结果：**60/60 assertions passed**。完整记录见 [docs/TEST_REPORT.md](docs/TEST_REPORT.md)。

### 前端验收

- 用真实浏览器在 1440px 与 390px 视口下检查：无横向溢出、无 console error；
- 通过 DOM 级验收覆盖：筛选、搜索、新增、打标签、完成、编辑弹窗、删除确认、统计恢复；
- 截图：[桌面](docs/screenshots/home.png) · [手机](docs/screenshots/mobile.png) · [编辑弹窗](docs/screenshots/mobile-edit.png) · [删除确认](docs/screenshots/mobile-confirm.png)。

---

## 9. 配置项

所有配置都通过环境变量传入，均有项目内默认值：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `TODO_DATABASE_URL` | `sqlite:///backend/data/todo.db` | SQLAlchemy 数据库 URL |
| `TODO_HOST` | `127.0.0.1` | 监听地址 |
| `TODO_PORT` | `8000` | 监听端口 |
| `TODO_RELOAD` | `0` | `1` 开启热重载（开发用） |
| `TODO_CORS_ORIGINS` | 本地 5173 / 4173 | 逗号分隔的前端跨域来源 |
| `TODO_API_URL` | `http://127.0.0.1:8765/api/v1` | 测试脚本外部服务地址 |

示例：

```powershell
$env:TODO_PORT = "9000"
# 相对 backend 工作目录，仍然落在项目内部
$env:TODO_DATABASE_URL = "sqlite:///./data/demo.db"
python run.py
```

---

## 10. 设计取舍与边界

- **单用户本地应用**：作业未要求登录/鉴权，因此没有用户表与权限系统。
- **SQLite**：零配置、单文件、适合本地作业；并发写入能力有限，不适合多用户生产。
- **标签不是独立可删除资源**：标签在创建/修改事项时自动产生，通过 `GET /tags` 读取统计；未被可见事项使用的标签不会展示。作业只要求给事项打标签/改标签。
- **批量完成只做目标状态迁移**：批量完成只更新当前待办；批量恢复只更新当前已完成，因此 `affected` 是“实际变化条数”。
- **不做物理删除**：即使调用“清空全部”，数据库行仍在；这是作业明确要求，也意味着长期使用需要另外的归档/清理策略。
- **无恢复接口**：作业没有要求“回收站/恢复”，但数据仍在表中，后续可扩展 `PATCH /todos/{id}/restore`。
- **无 Node 构建**：为了减少环境依赖，前端使用 Vue 官方浏览器构建；若后续工程化，可平滑迁移到 Vite + SFC。

---

## 11. 交付文档索引

- [接口文档 docs/API.md](docs/API.md)
- [测试报告 docs/TEST_REPORT.md](docs/TEST_REPORT.md)
- [AI 协作对话记录 docs/AI_CONVERSATION.md](docs/AI_CONVERSATION.md)
- [AI 使用与可维护性反思（简版，推荐提交）](docs/AI使用与可维护性反思_简版.docx)
- [AI 使用与可维护性反思（详细版）](docs/AI使用与可维护性反思.docx)
- [详细版 Markdown 源文](docs/AI_USE_REFLECTION.md)
- [Swagger UI](http://127.0.0.1:8000/docs)（服务启动后）
- [ReDoc](http://127.0.0.1:8000/redoc)（服务启动后）

---

## 12. License

MIT。Vue.js 运行时使用 MIT License，见 [frontend/assets/VUE-LICENSE.txt](frontend/assets/VUE-LICENSE.txt)。
