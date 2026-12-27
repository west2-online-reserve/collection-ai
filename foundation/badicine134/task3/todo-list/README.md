# TODO List · FastAPI + Vue 3

一个可直接在本机运行的待办清单：后端使用 FastAPI 与 SQLite 提供 RESTful API，前端使用 Vue 3 与 Vite，所有删除操作均为逻辑删除。项目自带接口文档、真实 HTTP 接口测试脚本和完整的 AI 对话记录。

![界面预览](docs/screenshot.png)

## 功能

- 新增待办事项，包含标题、可选描述和单个标签。
- 查看全部 / 待办 / 已完成事项，分页展示。
- 按关键字搜索标题或描述（分页），按标签筛选（分页），条件可以组合。
- 通过 id 查看一条事项（API）。
- 将一条待办设为已完成 / 恢复为待办；将**全部**待办设为已完成 / 全部已完成恢复为待办。
- 为事项设置、更换或清除标签；标签可从「学习 / 生活 / 紧急」中选择，也可自定义。
- 删除一条、删除全部已完成、删除全部待办、删除全部事项。删除只写入删除标记，数据行始终保留。
- 所有查询、修改和删除都会忽略已逻辑删除的数据。
- 前端包含加载、空状态、错误提示、确认弹窗、响应式布局和防重复提交。

## 技术栈

| 部分 | 选型 | 说明 |
| --- | --- | --- |
| 后端 | Python、FastAPI、Uvicorn | 自动生成 OpenAPI，Pydantic 负责参数校验 |
| 数据层 | Python 标准库 `sqlite3` | 不需要安装数据库服务；SQL 直接写在数据访问层，逻辑删除一目了然 |
| 前端 | Vue 3（Composition API）、Vite、原生 CSS | 不依赖 UI 组件库或状态管理库，依赖少、启动快 |
| 测试 | `requests` | 启动真实 Uvicorn 进程，通过 HTTP 验证全部接口 |
| 文档 | Markdown、Swagger UI、ReDoc | 手写文档与自动生成文档互相补充 |

## 目录结构

```text
task3/todo-list/
├─ backend/
│  ├─ app/
│  │  ├─ main.py            # 应用装配、异常处理、托管前端构建产物
│  │  ├─ config.py          # 数据库路径与前端目录
│  │  ├─ database.py        # SQLite 连接、建表、索引、事务
│  │  ├─ schemas.py         # 请求校验与响应模型
│  │  ├─ repository.py      # 参数化 SQL 与逻辑删除
│  │  ├─ responses.py       # 统一响应与业务异常
│  │  └─ routes/todos.py    # REST 路由
│  ├─ tests/api_test.py     # 可直接运行的接口测试脚本
│  ├─ requirements.txt
│  └─ requirements-dev.txt
├─ frontend/
│  ├─ src/                  # App.vue、API 封装与组件
│  ├─ index.html
│  ├─ package.json
│  ├─ package-lock.json
│  └─ vite.config.js
├─ docs/
│  ├─ api.md                # 手写接口文档
│  ├─ screenshot.png
│  └─ ai-conversation.md    # 本次 AI 协作对话导出
├─ .gitignore
└─ README.md
```

运行后会生成但不纳入版本控制的目录：`.venv/`、`backend/data/`、`frontend/node_modules/`、`frontend/dist/`。

## 环境要求

- **Python 3.11+**（本项目在 Python 3.14.7 与 3.15.3 下验证；代码使用现代类型标注）。
- **Node.js 20.19+ 或 22.12+**（Vite 7 的要求；本项目在 Node.js 26.15.1、npm 11.21.3 下验证）。
- 现代浏览器（Chrome / Edge / Firefox / Safari 等，前端使用原生 `<dialog>`）。
- 不需要安装 SQLite、Redis、Docker 或任何全局 npm / pip 包。

> 下文以 `task3/todo-list/` 为工作目录。Windows 使用 `.venv\Scripts\python.exe`，Linux / macOS 使用 `.venv/bin/python`，其余命令相同。

## 快速开始

### 1. 准备后端

在项目根目录创建**项目内**虚拟环境并安装依赖。

Windows PowerShell：

```powershell
cd task3\todo-list
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

Linux / macOS：

```bash
cd task3/todo-list
python3 -m venv .venv
.venv/bin/python -m pip install -r backend/requirements.txt
```

> 如果 `.venv` 已经存在，而中途更换过系统 Python 版本，请先重建虚拟环境再安装依赖：`python -m venv --clear .venv`（或删除 `.venv` 后重新创建）。只在旧环境上重复执行 `python -m venv .venv` 会保留旧 Python 版本的原生扩展，启动时可能出现 `ImportError`。

启动开发服务器（`--reload` 会在改代码后自动重启）：

```powershell
# Windows
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
```

```bash
# Linux / macOS
.venv/bin/python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
```

看到 `Uvicorn running on http://127.0.0.1:8000` 即成功。此时：

- API 根地址：<http://127.0.0.1:8000/api/v1>
- Swagger 文档：<http://127.0.0.1:8000/docs>
- ReDoc 文档：<http://127.0.0.1:8000/redoc>

首次启动会自动创建 `backend/data/todos.db` 并建表，无需手动执行 SQL。

### 2. 启动前端开发服务器

另开一个终端，在项目根目录执行：

```bash
cd frontend
npm install
npm run dev
```

打开 <http://127.0.0.1:5173>。Vite 会把浏览器发往 `/api` 的请求代理到 `http://127.0.0.1:8000`，因此开发时同源、不需要开启 CORS。

> 如果修改了后端端口，请同步修改 `frontend/vite.config.js` 中的 `backend` 地址，或重新把后端启动在 8000 端口。

### 3. 生产构建（FastAPI 同时托管前端）

不启动 Vite，仅用后端提供页面与 API：

```bash
cd frontend
npm install
npm run build
cd ..
```

然后正常启动后端即可（不需要 `--reload`）：

```powershell
# Windows
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

```bash
# Linux / macOS
.venv/bin/python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

此时访问 <http://127.0.0.1:8000/> 就是待办清单页面，`/api/v1/*` 与 `/docs` 仍正常工作。构建产物位于 `frontend/dist/`。如果后端已经在运行，需要重启一次才能发现新构建的页面。

### 部署说明

这个项目按**单机部署**设计：一个 Uvicorn 进程同时提供 API、文档和构建后的静态前端，数据保存在本机的一个 SQLite 文件里，不依赖任何外部服务。适合本地运行、课程演示或内网使用。

- 默认只监听 `127.0.0.1`，仅本机可访问。若需要让局域网访问，可把 `--host` 改为 `0.0.0.0`；项目没有登录和权限控制，请只在可信网络中使用。
- 修改端口时，同时保证前端使用的方式仍然成立：生产构建与 API 同源，改 Uvicorn 端口即可；开发模式下还需同步 `vite.config.js` 的代理目标。
- 如需放到公网，建议放在反向代理（Nginx / Caddy）之后并增加 HTTPS、认证与访问限制，这些不在本作业范围内。
- 数据备份只需要复制 `backend/data/todos.db` 文件（或你通过 `TODO_DB_PATH` 指定的文件）。

## 接口文档

- 完整的手写接口文档：[docs/api.md](docs/api.md)，包含每个接口的用途、参数、请求与响应示例、错误码、分页规则、逻辑删除语义，以及和需求的逐项对照。
- 运行时在线文档：<http://127.0.0.1:8000/docs>、<http://127.0.0.1:8000/redoc>，可以在页面上直接发起请求调试。

接口速览（统一前缀 `/api/v1`）：

| 方法 | 路径 | 功能 |
| --- | --- | --- |
| `POST` | `/todos` | 新增一条事项 |
| `GET` | `/todos` | 分页查询；支持 `status`、`keyword`、`tag` 组合筛选 |
| `GET` | `/todos/{id}` | 按 id 查询 |
| `PATCH` | `/todos/{id}/status` | 一条设为已完成 / 待办 |
| `PATCH` | `/todos/status` | 全部待办设为已完成 / 全部已完成设为待办 |
| `PATCH` | `/todos/{id}/tag` | 设置、修改或清除标签 |
| `GET` | `/tags` | 查看使用中的标签及数量（供前端筛选） |
| `DELETE` | `/todos/{id}` | 逻辑删除一条 |
| `DELETE` | `/todos?status=all\|completed\|pending` | 按范围逻辑删除；`status` 必填 |

所有接口返回统一 JSON：

```json
{ "code": 200, "message": "success", "data": {} }
```

失败时同样使用该结构并使用对应的 HTTP 状态码，例如 `404` 时 `{"code":404,"message":"待办事项不存在","data":null}`。

## 运行 API 测试

测试脚本会验证接口本身，**不会**写入开发数据库。它会在临时目录创建全新 SQLite 文件，选一个空闲端口启动真实的 Uvicorn 进程，用 `requests` 依次测试接口，最后关闭进程并清理临时文件；任何断言失败都会以非零退出码结束。

先安装开发依赖（在普通依赖基础上增加 `requests`）：

```powershell
# Windows，在项目根目录
.\.venv\Scripts\python.exe -m pip install -r backend\requirements-dev.txt
.\.venv\Scripts\python.exe backend\tests\api_test.py
```

```bash
# Linux / macOS，在项目根目录
.venv/bin/python -m pip install -r backend/requirements-dev.txt
.venv/bin/python backend/tests/api_test.py
```

成功时末尾输出：

```text
[PASS] 初始状态、参数校验与统一错误格式
[PASS] 新增事项、去除首尾空白与按 id 查询
[PASS] 分页、稳定排序和超范围页码
[PASS] 关键字、标签筛选与组合查询（含分页）
[PASS] 单条设置完成 / 待办及幂等
[PASS] 批量设置完成 / 待办及幂等
[PASS] 标签的设置、更换、清除与未删除数据统计
[PASS] 单条逻辑删除：所有查询与修改都看不到已删除数据
[PASS] 批量逻辑删除：按已完成、待办和全部范围
[PASS] 删除全部范围与多轮数据隔离
[PASS] 文档可访问且接口清单完整
----------------------------------------------------------------
测试完成：11 项全部通过
```

覆盖内容：

- 新增、去除首尾空白、默认值、额外字段与类型校验、统一错误格式、404 / 405 / 422。
- 分页总数与总页数、排序稳定性、超范围页码、极大页码。
- 关键字搜索标题与描述、通配符 `%` / `_` 转义、标签精确筛选、组合条件、关键字与标签的分页。
- 单条与批量状态修改、幂等、批量只统计实际改变的行。
- 自定义标签、更换、清除、空白与超长校验、标签计数。
- 单条删除后，列表、搜索、标签统计、按 id 查询、状态修改、再次删除均不可见；批量状态不会改动已删除行。
- 删除全部已完成 / 待办 / 全部，确认不会误伤其他状态或已删除数据。
- 直接读取临时 SQLite 文件，核对物理行数没有减少、内容仍保留、`is_deleted` 与 `deleted_at` 已写入。
- OpenAPI 文档可访问且包含约定的全部业务接口。

也可以让脚本指向一个**已经启动且数据库为空**的测试服务（测试过程会删除数据，切勿指向开发库）：

```bash
API_TEST_BASE_URL=http://127.0.0.1:8000 .venv/bin/python backend/tests/api_test.py
```

PowerShell 使用 `$env:API_TEST_BASE_URL = "http://127.0.0.1:8000"` 后再执行脚本。如需同时做“物理行仍保留”的数据库检查，再设置 `API_TEST_DB_PATH` 指向该测试服务的 SQLite 文件；不设置时会跳过直接读取数据库的步骤。

## 数据库与配置

- 默认数据库文件：`backend/data/todos.db`。第一次启动时自动创建，表结构在 `backend/app/database.py`。
- 可通过环境变量 `TODO_DB_PATH` 指定其他位置（相对路径按启动目录解析，推荐使用绝对路径）：

  ```powershell
  # PowerShell
  $env:TODO_DB_PATH = "D:\todo-data\todos.db"
  .\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --port 8000
  ```

  ```bash
  # Linux / macOS
  TODO_DB_PATH=/tmp/todos.db .venv/bin/python -m uvicorn app.main:app --app-dir backend --port 8000
  ```

- **重置数据**：停止后端，删除 `backend/data/todos.db`（或 `TODO_DB_PATH` 指向的文件），再次启动即自动建空表。注意这会连逻辑删除保留的行一起物理移除，是手工重置开发环境的操作，不是系统提供的接口。
- 表 `todos` 的关键字段：`title`、`description`、`completed`、`tag`、`is_deleted`、`created_at`、`updated_at`、`deleted_at`。所有业务 SQL 都带有 `is_deleted = 0` 条件，`backend/app/repository.py` 中没有物理 `DELETE FROM` 语句，删除一律是 `UPDATE ... SET is_deleted = 1`。
- 时间统一用 UTC ISO 8601 保存和返回，前端按浏览器本地时区显示。

## 设计说明

- **为什么不用 ORM**：只有一张表，使用标准库 `sqlite3` 可以少装依赖、避免 Python 3.14 下第三方数据库驱动的兼容问题，并且能让“每条业务 SQL 都过滤已删除数据”“没有硬删除”这两点可以直接审查。
- **为什么把状态和标签设计成子资源**：完成状态与标签都是事项的组成部分，用 `PATCH /todos/{id}/status`、`PATCH /todos/{id}/tag` 表达部分更新；批量操作作用在集合 `/todos` 上，`DELETE /todos?status=...` 用筛选范围表达“删除所有已完成 / 待办 / 全部”，路径中不出现动词。
- **为什么批量删除必须带 `status`**：`DELETE /todos` 的破坏性较大，强制显式写出 `status=all` 可以避免漏传参数造成误删；前端的所有删除都会经过确认弹窗，并说明作用范围不受当前筛选影响。
- **为什么多做 `GET /tags`**：标签可以由用户自定义，前端需要知道当前有哪些标签才能提供可靠的筛选下拉框和标签建议。
- **分页与筛选合并为一个列表接口**：所有“查列表”的需求共享同一套分页结构、排序和已删除过滤，避免多个相似接口产生行为差异。

## 常见问题

**PowerShell 无法运行 `Activate.ps1`？**  
本文命令都直接使用 `.venv\Scripts\python.exe`，不需要激活虚拟环境；如果仍想激活但被执行策略拦截，可只对当前进程临时放行，或继续使用直接路径。

**`python` / `python3` 命令不存在？**  
请先安装 Python 3.11+ 并确保它在 `PATH` 中；Windows 也可以尝试 `py -3 -m venv .venv`。

**`npm install` 很慢或失败？**  
确认 Node.js 版本满足要求并能访问 npm registry；依赖只安装在 `frontend/node_modules/`，不会影响全局环境。`npm run build` 失败时先确认 `npm install` 已完成。

**前端页面能打开，但提示“无法连接服务器”？**  
开发模式需要同时启动后端（默认 8000 端口），并确认 `frontend/vite.config.js` 里的代理目标一致。生产模式则由同一个 FastAPI 进程提供页面和 API，不需要 Vite。

**浏览器显示“事项加载失败，请求失败（HTTP 500）”，终端出现 `[vite] http proxy error` / `ECONNREFUSED 127.0.0.1:8000`？**  
这通常不是 FastAPI 返回了 500，而是 Vite 代理连不上 8000 端口上的后端：后端没有启动、已经退出，或启动时崩溃了。先查看后端终端的输出，并直接访问 <http://127.0.0.1:8000/api/v1/todos> 确认是否返回 JSON。后端正常运行后刷新前端即可；如果后端启动时报 `pydantic_core` 导入错误，见下一条。

**后端启动报 `ImportError: cannot import name 'ArgsKwargs' from 'pydantic_core._pydantic_core'`？**  
通常是虚拟环境最初用一个 Python 版本创建并安装了原生扩展，之后又用另一个 Python 版本重复执行了 `python -m venv .venv`：解释器换成了新版本，`site-packages` 里却还是旧版本的原生扩展。停止后端，重建虚拟环境并重新安装依赖即可：

```powershell
# PowerShell / cmd，在项目根目录
python -m venv --clear .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

```bash
# Linux / macOS
python3 -m venv --clear .venv
.venv/bin/python -m pip install -r backend/requirements.txt
```

**访问 `/` 还是看到 JSON 而不是页面？**  
说明还没有执行 `npm run build`，或者后端是在构建之前启动的。完成构建后重启后端即可。开发时也可以直接访问 Vite 的 <http://127.0.0.1:5173>。

**测试脚本报 `ModuleNotFoundError: No module named 'requests'`？**  
请安装开发依赖：`pip install -r backend/requirements-dev.txt`。只安装 `requirements.txt` 时应用可以运行，但测试脚本还缺 `requests`。

**为什么删除后数据库里还能查到记录？**  
这是需求要求的逻辑删除：记录仍然存在，只是 `is_deleted = 1` 且写入了 `deleted_at`。所有接口都只处理 `is_deleted = 0` 的行，所以它们在界面和 API 中不可见。测试脚本最后一步会直接检查这些物理行仍然存在。

## AI 协作记录

本次作业的完整对话（需求梳理、方案确认、实现、测试与修正过程）已导出到 [docs/ai-conversation.md](docs/ai-conversation.md)，用于审查 AI 的参与过程。接口文档见 [docs/api.md](docs/api.md)。
