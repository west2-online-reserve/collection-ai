# 拾光清单 · TODO List

> 把今天，一件一件做好。

一个「温暖手账感」的全栈待办清单：**FastAPI + SQLite** 负责严谨的数据与逻辑删除，**Vue 3 + Vite** 负责顺手、好看的交互；接口文档、自动化测试与从零部署说明一并交付。

所有数据都保存在本机项目目录内的 SQLite 文件中，不需要外部数据库、不需要云服务、不需要全局安装任何依赖。

![拾光清单桌面端界面](docs/screenshots/desktop.png)

<p align="center"><sub>桌面端 · 默认「全部事项」视图（截图为演示数据）</sub></p>

## 目录

- [功能一览](#功能一览)
- [界面预览](#界面预览)
- [技术栈](#技术栈)
- [项目结构](#项目结构)
- [快速开始（从零部署）](#快速开始从零部署)
- [开发模式](#开发模式)
- [环境变量](#环境变量)
- [接口文档](#接口文档)
- [数据库与逻辑删除](#数据库与逻辑删除)
- [自动化测试](#自动化测试)
- [验收对照](#验收对照)
- [设计说明](#设计说明)
- [常见问题](#常见问题)
- [已知边界](#已知边界)

## 功能一览

### 增 · 改 · 查 · 删

- **增**：添加一条待办，支持预设标签（学习 / 生活 / 紧急 / 工作）与自定义标签，也可以不带标签。
- **改**：
  - 单条待办一键勾选完成 / 取消完成；支持「全部标为已完成」「全部恢复为待办」。
  - 为待办打上、修改或清除标签（自由文本，最长 30 字符）。
- **查**：
  - 全部 / 待办 / 已完成列表，带总数与分页。
  - 关键字搜索（按标题子串，支持中文与 ASCII 大小写不敏感），带分页。
  - 按标签精确筛选，带分页。
  - 状态、关键字、标签可任意组合筛选；支持每页 6 / 10 / 20 条。
  - 按 id 查询单条；侧栏提供总数、待办、已完成与标签分布统计。
- **删**：
  - 删除单条、清除全部已完成、删除全部待办、清空全部事项。
  - **全部为逻辑删除**：只把 `is_deleted` 置为 `1`，数据库行仍然保留；任何查询、统计、单条改删都不会命中已删除数据，批量操作也不会触碰它们。

### 体验与工程

- **「拾光清单」界面**：温暖纸张底色 + 深森林绿主视觉 + 陶土橙点缀 + 宋体大标题；进度环、标签色彩、骨架屏、toast、确认弹窗、空态；桌面 / 平板 / 手机响应式布局。
- **真实可用**：所有交互直连 FastAPI；删除有确认弹窗，失败展示后端中文错误，请求具备防抖与竞态保护，分页越界自动回退。
- **完整接口文档**：FastAPI 自动生成 Swagger UI（`/docs`）、ReDoc（`/redoc`）与 OpenAPI JSON；另附中文 [docs/API.md](docs/API.md)。
- **可复现测试**：一条命令跑完的 requests 接口测试（自启隔离服务与临时库）+ 真实浏览器端到端测试（`e2e/`）。
- **干净部署**：Python 依赖只装进项目内 `.venv/`，前端依赖只装进 `frontend/node_modules/`，数据库文件只在 `backend/data/`，无需全局安装或修改系统配置。

## 界面预览

| 桌面端 | 手机端 |
| --- | --- |
| ![桌面端](docs/screenshots/desktop.png) | ![手机端](docs/screenshots/mobile.png) |

| 清单区与分页（桌面端） | 关键字搜索与组合筛选 |
| --- | --- |
| ![清单区与分页](docs/screenshots/desktop-list.png) | ![关键字搜索](docs/screenshots/search.png) |
| 标签编辑弹窗 | 手机端清单区与分页 |
| ![标签编辑弹窗](docs/screenshots/tag-dialog.png) | ![手机端清单区](docs/screenshots/mobile-list.png) |

> 以上 6 张由 `e2e/ui_test.mjs` 在真实 Chrome 中运行当前生产构建后自动拍摄（演示数据由测试脚本通过 API 准备，不写入主库）。`docs/screenshots/` 还包含完整长页 `desktop-full.png`、`mobile-full.png`，手机端标签弹窗 `mobile-tag-dialog.png`，以及平板 768×1024 的 `tablet.png`、`tablet-full.png`。

## 技术栈

| 层 | 选型 | 说明 |
| --- | --- | --- |
| 后端 | Python 3.13 · FastAPI 0.168.1 · Uvicorn 0.58.0 · Pydantic 2.14.4 | 类型化接口、自动 OpenAPI 文档、统一异常处理 |
| 数据层 | SQLAlchemy 2.1.10 · SQLite | 项目内单文件数据库；事务提交；参数化查询与 LIKE 转义；CHECK 约束与索引 |
| 前端 | Vue 3.5.47（`<script setup>`）· Vite 7.3.8 · 原生 CSS · lucide-vue-next 1.0.0 | 无重型 UI 框架，完全本地资源，无外网字体 / CDN 依赖 |
| 测试 | Python `requests` 2.34.2（接口测试）· Playwright Core 1.66.0 + 本机 Chrome（E2E） | 均在项目内本地安装，不下载浏览器、不污染主库 |

> 完整版本锁定见 `backend/requirements.txt`、`frontend/package-lock.json`、`e2e/package-lock.json`；实测环境为 macOS（Apple Silicon）、Python 3.13.15、Node.js 22.23.3、npm 10.9.9。

## 项目结构

```text
todo-app/
├── backend/                    # FastAPI 后端
│   ├── app/                    # 应用代码（配置、数据库、模型、Schema、路由、异常处理）
│   ├── tests/
│   │   └── self_test.py        # 附加的后端深度自测（4212 项断言，可选）
│   ├── requirements.txt        # 锁定的 Python 依赖
│   └── data/                   # SQLite 数据文件（启动时自动创建；不随仓库提交）
├── frontend/                   # Vue 3 + Vite 前端
│   ├── src/                    # 组件、API 客户端、样式与工具
│   ├── index.html
│   ├── package.json / package-lock.json
│   ├── vite.config.js
│   └── dist/                   # 构建产物（npm run build 生成，由 FastAPI 在 / 托管）
├── scripts/
│   └── api_test.py             # 一条命令自包含运行的 requests 接口测试
├── e2e/
│   ├── ui_test.mjs             # 真实 Chrome 端到端验收脚本
│   └── package.json / package-lock.json  # 本地 playwright-core 依赖
├── docs/
│   ├── API.md                  # 中文接口文档（与 /docs 保持一致）
│   └── screenshots/            # README 使用的真实界面截图
├── .venv/                      # 项目内 Python 虚拟环境（部署时创建）
├── .gitignore
└── README.md
```

> 后端完整文件列表与实现说明见下方[设计说明](#设计说明)；运行数据、虚拟环境、依赖目录与构建产物均已写入 `.gitignore`，按本文步骤可随时从零重建。

## 快速开始（从零部署）

### 0. 前置条件

- Python **3.11+**（开发与验证使用 3.13.15），自带 `venv` 与 `pip`
- Node.js **22.12+**（验证使用 22.23.3；Vite 7 要求）与 npm（验证使用 10.9.9）
- 无需安装 SQLite、无需 Docker、无需全局 npm / pip 包、无需修改任何系统配置

以下命令均在本项目根目录 `todo-app/` 执行。

### 1. 创建项目内 Python 虚拟环境并安装后端依赖

```bash
python3 -m venv .venv
PIP_CACHE_DIR="$PWD/.cache/pip" .venv/bin/python -m pip install -r backend/requirements.txt
```

- 虚拟环境位于 `./.venv/`，所有 Python 包只装在这里；`PIP_CACHE_DIR` 把下载缓存也留在项目内的 `.cache/pip/`（已忽略，可随时删除），不写用户目录。
- 若下载缓慢，可临时指定 PyPI 镜像，例如 `PIP_CACHE_DIR="$PWD/.cache/pip" .venv/bin/python -m pip install -r backend/requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple`（仅作用于本次安装，不修改全局配置）。
- 在 Windows PowerShell 中请把 `PIP_CACHE_DIR="$PWD/.cache/pip"` 前缀改为 `$env:PIP_CACHE_DIR="$PWD\.cache\pip";` 后再执行；下文命令以 macOS / Linux 为准。

### 2. 安装前端依赖并构建

```bash
cd frontend
npm_config_cache="$PWD/.tmp/npm-cache" npm ci --no-audit --no-fund
npm run build
cd ..
```

- 依赖只安装到 `frontend/node_modules/`；`npm_config_cache` 把 npm 缓存也留在项目内的 `frontend/.tmp/`（已忽略）；`npm ci` 会严格按 `package-lock.json` 安装。
- 构建产物输出到 `frontend/dist/`。后端中间件会按请求检测该目录并把前端页面托管到 `/`，因此**生产部署只需启动一个后端进程**。
- 若 `npm ci` 因 npm 版本差异报锁文件问题，可用 `npm install` 代替（仍只写入 `frontend/node_modules/`）。

### 3. 启动服务

```bash
.venv/bin/python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

看到 `Uvicorn running on http://127.0.0.1:8000` 即启动成功：

| 地址 | 内容 |
| --- | --- |
| <http://127.0.0.1:8000/> | 「拾光清单」前端页面 |
| <http://127.0.0.1:8000/docs> | Swagger UI（可在线调试全部接口） |
| <http://127.0.0.1:8000/redoc> | ReDoc（适合阅读的接口文档） |
| <http://127.0.0.1:8000/openapi.json> | OpenAPI 机器可读描述 |
| <http://127.0.0.1:8000/health> | 健康检查 |

首次启动会自动创建 `backend/data/todo.db` 与 `todos` 表；初始为空，直接在前端添加第一条待办即可。

> 需要让同一局域网的其他设备访问时，可将 `--host 127.0.0.1` 改为 `--host 0.0.0.0`。本项目面向本地单用户使用，未实现账号与鉴权，请勿直接暴露到公网。

### 4. 验证部署

```bash
# 接口自动化测试：自动启动隔离的测试服务与临时数据库，不污染正式数据
.venv/bin/python scripts/api_test.py

# 可选：真实浏览器端到端验收（需本机已安装 Google Chrome；不会下载浏览器）
cd e2e
npm_config_cache="$PWD/.tmp/npm-cache" npm ci --no-audit --no-fund
node ui_test.mjs
cd ..
```

接口测试应输出全部 PASS 并以退出码 0 结束；E2E 测试会自启独立测试服务并生成截图。

### 从零重装（可选）

如果需要验证「删除依赖后仍可部署」：先停止正在运行的服务，然后在 `todo-app/` 内执行：

```bash
rm -rf .venv frontend/node_modules frontend/dist .cache frontend/.tmp
# 如需同时清空本地待办数据：rm -f backend/data/*.db backend/data/*.db-*
# 然后重新执行上面的第 1、2、3 步；首次启动会自动重建空库
```

> 上面的主命令只删除依赖、构建产物与安装缓存，**不会删除待办数据**；如确实要重置数据，再执行注释里的删库命令（不要删除 `backend/data/.gitignore`）。E2E 的依赖与临时目录独立在 `e2e/`，如需一并重装可额外 `rm -rf e2e/node_modules e2e/.tmp`。

## 开发模式

前后端分离热更新（两个终端，均在 `todo-app/` 根目录执行）：

```bash
# 终端 A：后端（--reload 热重载）
.venv/bin/python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload

# 终端 B：Vite 开发服务器
cd frontend
VITE_API_PROXY_TARGET=http://127.0.0.1:8000 npm run dev -- --host 127.0.0.1 --port 5173
```

打开 <http://127.0.0.1:5173/>。Vite 会把 `/todos`、`/health` 请求代理到后端（默认即 `http://127.0.0.1:8000`，可通过 `VITE_API_PROXY_TARGET` 更改），因此开发时无需处理跨域。

- 修改 `backend/` 下代码由 Uvicorn 自动重载；修改 `frontend/src/` 由 Vite HMR 即时更新。
- 后端也内置了 CORS 白名单（默认允许 `localhost` / `127.0.0.1` 的 `5173`、`4173` 端口），方便你在 `frontend/` 中使用 `VITE_API_BASE_URL=http://127.0.0.1:8000` 直连后端；可通过 `TODO_CORS_ORIGINS` 自定义。
- 若只改了前端并希望用单端口方式预览，重新执行 `npm run build` 后刷新浏览器即可——后端按请求检测 `frontend/dist/index.html`，无需重启。

## 环境变量

| 变量 | 作用域 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `TODO_DB_PATH` | 后端 | `backend/data/todo.db` | SQLite 文件路径；相对路径按启动时工作目录解析，建议传绝对路径。目录不存在时自动创建。测试脚本用它在项目内创建临时库。 |
| `TODO_CORS_ORIGINS` | 后端 | `http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173` | 允许跨域的前端来源，逗号分隔；设为 `*` 时允许任意来源（仅建议本地开发使用）。 |
| `TODO_FRONTEND_DIST` | 后端 | `frontend/dist` | 可选：覆盖前端构建目录（仅特殊部署 / 自测使用），一般无需设置。 |
| `VITE_API_PROXY_TARGET` | 前端（dev / preview） | `http://127.0.0.1:8000` | Vite 代理 `/todos`、`/health` 的目标后端地址。 |
| `VITE_API_BASE_URL` | 前端（构建时） | 空（同源相对路径） | 前端请求的 API 基础地址。默认同源（生产由 FastAPI 托管、开发走 Vite 代理）；仅在前端与后端分开部署时设置，例如 `http://127.0.0.1:8000`（记得把该来源加入 `TODO_CORS_ORIGINS`，并在 `frontend/` 下重新构建）。 |

> 通常无需设置任何环境变量：生产单端口和 Vite 开发代理两种模式都开箱即用。

## 接口文档

- **交互式文档（推荐）**：启动后端后访问 <http://127.0.0.1:8000/docs>，可查看全部接口、数据模型、参数说明并直接 Try it out；同时提供 `/redoc` 与 `/openapi.json`。
- **中文接口文档**：[docs/API.md](docs/API.md)——包含统一响应格式、错误结构、数据模型、每个接口的字段 / 示例 / 校验规则、逻辑删除行为矩阵与筛选速查。
- 接口契约由 FastAPI 的 Pydantic 模型、路由声明与 OpenAPI 元数据生成，`docs/API.md` 与实现保持一致；如两者出现偏差，以实际 `/openapi.json` 与运行行为为准并欢迎指正。

### 接口总览

| # | 功能 | 方法与路径 | 关键参数 |
| --- | --- | --- | --- |
| 1 | 添加一条待办 | `POST /todos` | JSON：`title`，可选 `tag` |
| 2 | 查看全部 / 已完成 / 待办（分页） | `GET /todos` | `status=all\|done\|pending`、`page`、`size` |
| 3 | 关键字查询（分页） | `GET /todos` | `keyword`、`page`、`size`，可与状态/标签组合 |
| 4 | 按标签筛选（分页） | `GET /todos` | `tag`、`page`、`size`，可与状态/关键字组合 |
| 5 | 通过 id 查询 | `GET /todos/{id}` | — |
| 6 | 单条设为已完成 / 待办 | `PATCH /todos/{id}/status` | JSON：`status=done\|pending` |
| 7 | 全部设为已完成 / 待办 | `PATCH /todos/status` | JSON：`status=done\|pending` |
| 8 | 打上 / 修改 / 清除标签 | `PATCH /todos/{id}/tag` | JSON：`tag`（`null` 或空串清除） |
| 9 | 删除一条（逻辑删除） | `DELETE /todos/{id}` | — |
| 10 | 删除全部已完成 / 待办 / 全部（逻辑删除） | `DELETE /todos` | 必填 `status=done\|pending\|all` |
| 辅助 | 概览统计 | `GET /todos/stats` | 总数、待办数、已完成数、标签分布 |
| 辅助 | 健康检查 | `GET /health` | 部署探活 / 测试等待就绪 |

**统一响应**：所有成功响应均为 HTTP `200` + `{"code": 200, "msg": "success", "data": ...}`（包括创建与删除，以严格遵循作业约定的统一格式）；错误保持 HTTP 状态码与 `code` 一致，并返回中文 `msg`。分页 `data` 为 `{items, total, page, size}`。详见 [docs/API.md](docs/API.md)。

## 数据库与逻辑删除

### 表结构 `todos`

| 列 | 类型 | 约束 / 默认 | 说明 |
| --- | --- | --- | --- |
| `id` | INTEGER | PRIMARY KEY AUTOINCREMENT | 自增主键 |
| `title` | VARCHAR(200) | NOT NULL | 待办内容，已去首尾空白 |
| `status` | VARCHAR(10) | NOT NULL，默认 `pending` | `pending` 待办 / `done` 已完成（另有 CHECK 约束） |
| `tag` | VARCHAR(30) | NULL | 单个标签，可为空 |
| `is_deleted` | INTEGER | NOT NULL，默认 `0`，CHECK `IN (0,1)` | 逻辑删除标记：`0` 正常，`1` 已删除 |
| `created_at` | VARCHAR(32) | NOT NULL | UTC ISO 8601，精确到毫秒，如 `2026-12-16T15:40:00.123Z` |
| `updated_at` | VARCHAR(32) | NOT NULL | 最近更新时间，同上 |

索引：`status`、`is_deleted`、`tag`、`created_at`，以及贴合列表查询的复合索引 `(is_deleted, created_at)`；数据库层另有 `ck_todos_status` 与 `ck_todos_is_deleted` 两个 CHECK 约束（`id` 使用 SQLite `AUTOINCREMENT`，数据库会自带内部表 `sqlite_sequence`）。完整定义见 `backend/app/models.py`。

### 逻辑删除规则

- `DELETE /todos/{id}` 与 `DELETE /todos?status=…` **从不执行 SQL `DELETE`**，只执行 `UPDATE todos SET is_deleted = 1, updated_at = … WHERE is_deleted = 0 …`。
- 所有读接口（列表、分页、搜索、标签筛选、按 id、概览统计）都带 `is_deleted = 0` 条件；已删除行不会出现在任何返回或计数中。
- 对已删除 id 执行查询、改状态、改标签、删除均返回 `404 待办事项不存在`，且数据库行不变。
- 批量改状态与批量删除只筛选 `is_deleted = 0` 的行；已删除行的 `status`、`tag`、`updated_at`、`is_deleted` 都不会被改动（测试脚本对此有逐字段断言）。
- 删除后，数据的 `title`、`status`、`tag`、`created_at` 仍原样保留在数据库，可用于审计或未来扩展恢复功能（当前未提供恢复接口 / 回收站 UI）。

### 直接查看数据库（可选）

```bash
.venv/bin/python - <<'PY'
import sqlite3
con = sqlite3.connect("backend/data/todo.db")
con.row_factory = sqlite3.Row
for row in con.execute("SELECT id, title, status, tag, is_deleted, updated_at FROM todos ORDER BY id"):
    print(dict(row))
PY
```

> 也可以使用任意 SQLite GUI 打开 `backend/data/todo.db` 查看。若设置了 `TODO_DB_PATH`，请替换路径。

## 自动化测试

### 1. 接口测试脚本（作业要求）

```bash
.venv/bin/python scripts/api_test.py
```

特性：

- **一条命令、自包含**：脚本会在项目内创建临时 SQLite 文件、挑选空闲本地端口、启动独立的 Uvicorn 测试服务，轮询 `/health` 就绪后执行全部用例，结束后关闭服务并清理临时文件；**不会连接或污染** `backend/data/todo.db`。
- **全面断言**：覆盖全部 10 个必需接口及统计 / 健康检查 / OpenAPI，包含统一响应结构、参数校验 422、分页边界、组合筛选、`%` / `_` 关键字字面量、标签与状态流转、批量操作计数，以及通过 SQLite 直查验证逻辑删除（行保留、`is_deleted=1`、已删除行在批量改状态 / 批量删除后各字段不变）。
- **清晰输出**：逐项 `PASS/FAIL`、失败时打印请求 / 期望 / 实际，退出码在全部通过时为 `0`，有失败时为非 `0`。
- **支持测试已运行实例**：`--base-url` 等参数见下。

```bash
# 测试一个已经运行的实例（此模式不自动起停服务，不会清空你的数据；脚本会自行创建并清理测试数据）
.venv/bin/python scripts/api_test.py --base-url http://127.0.0.1:8000

# 如该实例的数据库路径已知，可额外传入，启用逻辑删除的数据库直查断言
.venv/bin/python scripts/api_test.py --base-url http://127.0.0.1:8000 --db-path backend/data/todo.db

# 查看全部参数
.venv/bin/python scripts/api_test.py --help
```

> `--base-url` 模式会向目标实例写入测试事项并清理本次创建的数据，请勿指向存有重要数据的实例。为保护已有数据，目标实例初始非空时，依赖「空库」的全量批量 / 空态用例会被明确标为 SKIP（退出码仍为 0）；要跑满全部 51 项，请使用默认隔离模式或空实例。默认的自包含模式使用独立临时库，最安全，也是验收推荐方式。

### 2. 后端深度自测（可选，维护者向）

```bash
.venv/bin/python backend/tests/self_test.py
```

`backend/tests/self_test.py` 是后端实现阶段保留的附加自测脚本（1476 行，4212 项断言），除业务接口外，还覆盖：

- 静态托管中间件的细节：真实 / 临时 `dist`、`/assets/*`、API 优先、未知路径 404、错误方法 405，以及运行期间前端构建出现后自动生效；
- CORS 默认白名单与 `TODO_CORS_ORIGINS` 覆盖；`TODO_DB_PATH` 相对路径（含空格与多级自动建目录）；
- 500 兜底统一信封与服务端堆栈日志；默认配置与非法 `TODO_DB_PATH` 报错；数据库 CHECK 约束 / 索引。

脚本在 `backend/data/` 下使用独立临时库并自启测试实例，结束后清理（失败时保留诊断日志）；不影响主库。验收要求的单命令接口测试仍是上一节的 `scripts/api_test.py`，本脚本是额外保障。

### 3. 端到端浏览器测试（额外质量保障）

```bash
cd e2e
npm_config_cache="$PWD/.tmp/npm-cache" npm ci --no-audit --no-fund
node ui_test.mjs
```

- 使用 `playwright-core` 驱动本机已安装的 Google Chrome（headless），**不下载浏览器**，不写入项目外目录。
- 脚本自启隔离后端与临时数据库，在真实浏览器中验证：空态、添加、完成 / 取消、标签弹窗与清除、搜索、组合筛选、分页与越界回退、删除确认、批量操作、刷新后持久化、移动端布局、无外部请求 / 控制台错误、`/docs` 可加载，并生成 `docs/screenshots/` 下的界面截图。
- 脚本还包含 Vite 开发模式代理的冒烟验证（独立端口，不占用 8000 / 5173），并支持 `E2E_SKIP_DEV=1`、`E2E_HEADED=1`、`E2E_KEEP=1`、`CHROME_PATH=...` 等环境变量（详见脚本顶部注释）。若本机没有 Chrome，可跳过此额外测试，不影响接口测试与部署。

### 4. 手工冒烟示例

```bash
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/todos -H 'Content-Type: application/json' -d '{"title":"买牛奶","tag":"生活"}'
curl -s 'http://127.0.0.1:8000/todos?status=pending&page=1&size=10'
```

## 验收对照

| 验收项 | 实现与验证 |
| --- | --- |
| 10 个接口均可在 `/docs` 看到并调用成功 | FastAPI 路由 + 完整 OpenAPI 元数据；`/docs` 真实可访问，接口测试覆盖全部路径与方法；E2E 加载 `/docs` 检查核心接口。 |
| 所有删除为逻辑删除，记录仍在且 `is_deleted = 1` | 后端只做 `UPDATE is_deleted=1`；`scripts/api_test.py` 用 SQLite 直查断言行保留、字段保留、标记为 1。 |
| 已删除数据查询不到；改状态 / 标签、按 id 查返回 404 | 所有查询、单条与批量操作均带 `is_deleted=0`；接口测试与 E2E 验证删除后 404 与界面消失。 |
| 批量修改、批量删除不影响已删除数据 | 批量 SQL 仅匹配 `is_deleted=0`；测试逐字段比较已删除行操作前后的 `status`、`tag`、`updated_at`、`is_deleted`。 |
| 分页正确，`total` 与真实条数一致，末页条数正确 | 列表查询与 `COUNT(*)` 使用同一组筛选条件；测试覆盖多页、末页、超界页、每页条数边界；E2E 验证页码回退。 |
| 参数错误返回 4xx 与明确提示 | 自定义校验 / HTTP 异常处理器统一输出 `{code,msg,data}`；测试覆盖空标题、非法 status、分页越界、超长标签 / 标题、多余字段、非法 id 等。 |
| 前端可完成添加、勾选、改标签、按状态 / 标签筛选、搜索、分页、删除 | Vue 3 前端完整实现，另支持批量操作与响应式布局；`e2e/ui_test.mjs` 真实浏览器全流程验收。 |
| API 测试脚本一条命令跑完，全部通过 | `.venv/bin/python scripts/api_test.py` 自包含运行；实测结果见下方「验证记录」。 |
| 删除 `.venv` 和 `node_modules` 后按 README 可从零部署成功 | 已在最终交付前按 README 命令从零重装、构建、启动并跑通接口测试与 E2E；记录见下。 |

### 验证记录

验证环境：macOS（Apple Silicon / arm64）、Python 3.13.15、Node.js 22.23.3、npm 10.9.9、本机 Google Chrome 159（headless）。验证时间：2026-12-16 23:35 – 2026-12-17 00:37（Asia/Shanghai）。以下记录均为最终代码上的实际运行结果。

#### 从零部署实测（最终冻结代码，2026-12-17 00:33–00:37）

先停止服务并删除 `.venv`、`frontend/node_modules`、`frontend/dist`、`.cache`、`frontend/.tmp`、`e2e/node_modules`、`e2e/.tmp`、`.tmp` 及临时数据库（`backend/data/` 仅留 `.gitignore`），再严格按本文「快速开始」执行：

| 步骤 | 实际命令 | 结果 |
| --- | --- | --- |
| 1. 后端依赖 | `python3 -m venv .venv`；`PIP_CACHE_DIR="$PWD/.cache/pip" .venv/bin/python -m pip install -r backend/requirements.txt` | 成功；`pip check` 无冲突；全部依赖仅位于 `.venv/`（安装缓存写入项目内 `.cache/`） |
| 2. 前端依赖与构建 | `cd frontend`；`npm_config_cache="$PWD/.tmp/npm-cache" npm ci --no-audit --no-fund`；`npm run build` | 成功；产物 `dist/index.html` 1,518 B、`assets/index-DlHgX3Lk.js` 163,402 B、`assets/index-BTEMtJkM.css` 66,249 B（与开发最终构建一致） |
| 3. 启动与页面/文档 | `.venv/bin/python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000` | `GET /health` → `{"code":200,"msg":"success","data":{"status":"ok"}}`；`GET /` → 200 HTML（标题「拾光清单 · 把今天想做的事，一件件拾起」，引用 2 个同源 `/assets/*`，均 200 且大小一致）；`/docs`、`/redoc`、`/openapi.json`、`/todos` 均 200；首次启动自动创建空的 `backend/data/todo.db`（stats 0/0/0） |
| 4. 接口自动化 | `.venv/bin/python scripts/api_test.py` | **51 / 51 通过**，0 失败 0 跳过，退出码 0，耗时 1.52 s；`GET /` 分支识别为「前端 HTML」 |
| 5. 后端深度自测 | `.venv/bin/python backend/tests/self_test.py` | **4212 项断言全部通过**，退出码 0（覆盖静态托管、CORS、500 兜底、`TODO_DB_PATH`、CHECK/索引等） |
| 6. 真实浏览器 E2E | `cd e2e`；`npm_config_cache="$PWD/.tmp/npm-cache" npm ci --no-audit --no-fund`；`node ui_test.mjs` | **52 PASS / 0 FAIL**，退出码 0，约 57 s；11 张成品截图由该次构建重新生成（00:36）；应用页面 168 次请求中 console.error=0、pageerror=0、失败请求=0、4xx/5xx=0、外部域请求=0；`/docs` 展示 10 个 opblock 并实际调用 `GET /health` 成功；Vite 开发代理冒烟通过 |

从零重装后，主实例仍使用 `backend/data/todo.db` 空库；接口测试与 E2E 均使用各自独立的临时数据库并通过后清理，未污染主实例。

#### 最终冻结构建

- 前端：最终构建时间 2026-12-17 00:35:15（第二次从零重装后重建；内容与 00:12:09 冻结版一致）。`index.html` sha256 `8884d902…`；JS `index-DlHgX3Lk.js` sha256 `5cec692b…`；CSS `index-BTEMtJkM.css` sha256 `dcd2d6c5…`。
- 后端：`backend/app/` 最终修改于 2026-12-17 00:28:52（L5/L6 并发加固，见下），此后未再改动；最终 E2E 与从零重装均运行同一份最终代码。
- 截图：`docs/screenshots/` 共 11 张（桌面 1440×1000 / 1440×1861、手机 390×844 / 390×2689、平板 768×1024 / 768×2652 及弹窗、搜索态），均由最终构建在真实 Chrome 中拍摄（00:36）。

#### 独立审查与边界加固

- 独立 reviewer 在开发阶段用隔离实例与真实 Chrome 做了对抗式审查（其临时探针不随交付保留），确认核心验收通过，并提出并复现了以下边界问题；均已在冻结前修复并由 lead / 后端 / 前端分别复验：
  - OpenAPI 示例的 `null` 被 FastAPI 剥除（如「清除标签」示例变成 `{}`）→ 生成后回填原始示例；`clear_tag_null` 恢复为 `{"tag": null}`，404/405/500 示例保留 `"data": null`（29 项独立边界探针验证）。
  - 极端 `page`（`9223372036854775807`、`10^100`）与超 int64 的 `id` 导致 500 → 大页码返回 200 空页并回显，超大 id 统一 404。
  - 含孤立代理项的合法 JSON（如 `{"title":"\ud800"}`）导致 500 → 统一 422 中文提示；合法中文、emoji 不受影响。
  - 无法解码的请求体（GBK 字节、非法 UTF-8 字节）返回英文 400 → 中文 400 信封；重复查询参数被后者覆盖（`DELETE ?status=done&status=all` 有误删风险）→ 统一 422 且不删除；被拒绝的 CORS 预检由纯文本 400 → JSON 信封。
  - 前端：中文输入法候选态按 Enter 会提前保存未上屏拼音 → 为标签弹窗、添加表单、搜索框补充 composition 守卫（并回归普通 Enter）；非 ASCII 大小写可见性与后端不一致 → 改用 ASCII-only 折叠；超长搜索关键字误导为连接错误 → 上限 100 字 + 分类错误提示；390px 批量说明中「全部事项」可能被拆行 → 不可断行修正。
  - 并发极窄窗口：单条 PATCH 可能在并发 DELETE 提交后改写已删除行；批量操作可能与并发 POST 交错导致 `updated_at < created_at` → 单条 status / tag 改为 `is_deleted = 0` 条件更新（rowcount≠1 → 404），批量 `updated_at` 使用 `CASE` 保证不早于 `created_at`。独立 reviewer 针对新实现做进程内确定性交错复验 **13/13** 通过（并发删除后 PATCH 返回 404 且已删行不被改写；并发新增行 `updated_at == created_at`、无倒挂）。
- 修复后复核：`scripts/api_test.py` 仍 **51/51**；`backend/tests/self_test.py` **4212 断言**；lead 的 29 项后端边界探针 **29/29**；前端定向验证 **23/23**；独立 reviewer 后端边界/回归 **67/67**、前端真实 Chrome 定向 **17/17**；最终官方 E2E **52 PASS / 0 FAIL**（最终代码 + 从零重装后）。
- 独立 reviewer 最终结论：**可交付**，无 Critical / High / Medium 阻塞问题；审查中发现的真实边界问题均已修复并复验，残余仅不影响验收的体验/文档级小项（如统计请求单独失败时标签区的空态措辞、Swagger 资源需联网加载等）。

## 设计说明

### 后端

- **分层清晰**：`app/config.py` 管理路径、CORS 与环境变量；`app/database.py` 负责引擎 / 会话 / 建表；`app/models.py` 定义 ORM 模型、CHECK 约束与索引；`app/schemas.py` 定义请求 / 响应 / 分页 / 统计模型及中文校验；`app/utils.py` 生成单调递增的 UTC 毫秒时间戳、检测孤立代理项与 SQLite 整数边界；`app/routers/todos.py` 负责全部待办业务接口；`app/routers/system.py` 负责 `/health` 与根路径简介；`app/errors.py` 统一错误处理；`app/openapi.py` 维护 OpenAPI 描述、示例回填与错误响应模型；`app/frontend.py` 是前端静态托管中间件；`app/cors.py` 统一 CORS 预检错误信封；`app/main.py` 组装应用、CORS、中间件与生命周期。业务逻辑直接复用 SQLAlchemy 表达式，没有额外的 `crud.py` 层。
- **统一错误信封**：注册 `RequestValidationError`、`StarletteHTTPException`、通用 `Exception` 处理器；Pydantic 校验错误映射为中文提示与 `data.errors` 字段明细；未知路由 / 方法和未捕获异常也保持统一 JSON，不会泄漏堆栈。
- **路由顺序**：`/todos/stats`、`/todos/status` 等静态路径先于 `/todos/{todo_id}` 动态路径注册，避免被 `int` 解析截获；`DELETE /todos` 的 `status` 设计为必填，防止误清空。
- **查询安全**：全部使用 SQLAlchemy 表达式参数化；关键字通过 `icontains(..., autoescape=True)` 实现，`%`、`_` 按字面量匹配；排序 `created_at DESC, id DESC` 保证分页稳定。
- **失败安全**：数据库写入失败回滚；全局异常处理记录日志并返回 500 通用错误；建表同时创建 CHECK 约束与索引；SQLite 允许跨线程使用（Uvicorn 线程池）；`updated_at` 使用单调递增的毫秒时间戳，保证同毫秒连续操作也能观察到更新时间变化。
- **输入边界与错误一致性**：无法解码的请求体（GBK 字节、非法 UTF-8 字节）返回中文 400 信封；孤立代理项返回 422 且不落库；超大 `page` 返回 200 空页、超 int64 的 `id` 按不存在返回 404（不触发 SQLite 溢出）；`GET /todos` 与 `DELETE /todos` 拒绝同名重复查询参数；被拒绝的 CORS 预检也返回 JSON 信封。OpenAPI 的请求 / 响应示例在生成后回填，保留 `null` 与 `data: null`，Swagger 中「清除标签」示例可直接执行。完整约定见 [docs/API.md §1.5](docs/API.md)。
- **成功统一 200**：为严格符合作业的统一响应格式，创建 / 删除成功也返回 HTTP 200 与 `code: 200`；创建结果在 `data` 返回。错误则使用与 `code` 相同的 4xx / 5xx HTTP 状态码。
- **静态托管**：由 `app/frontend.py` 中间件按请求（GET / HEAD）检测 `frontend/dist/index.html`：存在时用 `StaticFiles(html=True)` 托管 `/` 与 `/assets/...` 等真实文件；`/todos...`、`/health`、`/docs`、`/redoc`、`/openapi.json` 永远优先交给后端路由；不存在时 `/` 返回 API 简介 JSON。相比直接 `mount("/")`，它保留未知路径 404 与错误方法 405 的统一信封语义，且运行期间构建完成后刷新页面即可生效、无需重启。

### 前端

- **组件化**：API 客户端与常量独立；待办列表、条目、添加表单、标签编辑弹窗、确认弹窗、分页、侧栏、toast 等拆分组件；筛选 / 加载状态集中在组合式函数中管理。
- **竞态与一致性**：关键字输入 300ms 防抖；每次列表请求带递增序号，只采纳最新响应；筛选条件变化重置到第 1 页；增删改后同时刷新列表与统计，并在当前页为空且不是第 1 页时自动回退到有效页。
- **交互安全**：删除类操作全部走自定义确认弹窗，显示将删除的数量；提交 / 切换 / 保存期间禁用对应控件避免重复请求；所有错误展示后端返回的中文 `msg`，并提供重试或 toast。
- **输入与键盘健壮性**：中文 / 日文输入法组合输入期间按 Enter 不会误提交（标签弹窗、添加表单、搜索框均检查 `isComposing` / `keyCode === 229` 并跟踪 composition 状态）；搜索关键字上限 100 字并做输入截断；列表错误按「校验类 / 连接类 / 其他」给出不同提示；新事项可见性使用与后端 SQLite 一致的 ASCII-only 大小写折叠。
- **视觉系统**：以设计 token（CSS 自定义属性）统一色彩、圆角、阴影、间距与动效；中文衬线标题与无衬线正文搭配；标签按名称映射稳定色彩（预设标签专属配色，自定义标签哈希取色）；移动端重新排布而非简单缩放；提供 `prefers-reduced-motion` 降级。
- **可访问性**：表单 label、按钮可读名称与 `aria-label`、`aria-current` / `aria-pressed`、弹窗 `role="dialog"` + `aria-modal` + 标题关联、Escape 关闭、焦点进入与归还、toast `aria-live`、可见 `:focus-visible` 样式、骨架屏与加载文案。
- **零外部运行时资源**：图标来自本地 npm 包并随构建打包；字体使用系统字体栈；无远程图片、字体或脚本；生产构建后的页面不发起任何外部域请求。

## 常见问题

**Q：启动后访问 `/` 看到的是 JSON 而不是页面？**  
A：说明 `frontend/dist/index.html` 尚未构建。执行 `cd frontend && npm_config_cache="$PWD/.tmp/npm-cache" npm ci --no-audit --no-fund && npm run build`，然后刷新页面即可（后端按请求自动托管最新构建，无需重启）。开发时也可直接访问 Vite 的 `http://127.0.0.1:5173/`。

**Q：`/docs` 打开是空白或样式丢失？**  
A：Swagger UI / ReDoc 的静态资源由 FastAPI 默认从 jsDelivr CDN 加载，需要浏览器可访问外网。核心前端、API 与 `docs/API.md` 不依赖外网。如果处于离线环境：可查看 `/openapi.json` 或本仓库的 [docs/API.md](docs/API.md) 进行接口调试；也可在联网环境预先加载一次。

**Q：端口被占用怎么办？**  
A：把启动命令里的 `--port 8000` 改成其他端口（如 `8001`）。使用 Vite 开发模式时，同步设置 `VITE_API_PROXY_TARGET=http://127.0.0.1:8001`。

**Q：如何重置所有数据？**  
A：停止服务，删除 `backend/data/todo.db`（及同目录 `-wal` / `-shm` 文件，如有）后重新启动，会自动建空库。若自定义了 `TODO_DB_PATH`，删除对应文件。

**Q：数据库文件在哪里？为什么在仓库里看不到？**  
A：默认位于 `backend/data/todo.db`，随首次启动自动创建，已被 `.gitignore` 忽略；所有数据只在项目目录内。也可以设置 `TODO_DB_PATH` 放到项目内其他位置（硬约束要求仍在项目内）。

**Q：为什么标签只能选一个？**  
A：按验收清单的数据模型，`tag` 为单个可空字段；需要多个分类时可以用更具体的自定义标签，或通过关键字搜索组合。若未来需要多标签，可将字段拆为关联表，接口保持 `tags` 数组扩展即可。

**Q：测试脚本会在我的正式数据库里删东西吗？**  
A：默认不会——脚本自启隔离服务并使用临时数据库，结束后清理。仅当显式传入 `--base-url` 时才会向该实例写入并清理测试数据，请勿指向有重要数据的实例。

**Q：为什么没有登录 / 多用户？**  
A：需求未包含账号体系；本项目定位为本地个人待办，所有数据保存在本机。若部署为多人服务，需要补充鉴权、用户维度的数据隔离与 PostgreSQL 等并发更好的数据库。

## 已知边界

- 本项目为本地单用户应用，未实现认证、权限、限流与多租户；请勿直接暴露公网。
- 数据存储使用 SQLite 单文件；适合个人与小规模使用，高并发写入或大规模部署建议迁移到 PostgreSQL / MySQL（SQLAlchemy 模型可平滑迁移）。SQLite 默认单进程效果最佳，请勿让多个 Uvicorn worker 同时写同一文件。
- 每个事项只有一个标签（与验收数据模型一致）；暂不支持编辑标题、恢复已删除数据、回收站或到期时间 / 优先级等扩展字段。
- `/docs` 与 `/redoc` 依赖 CDN 静态资源（见常见问题）；前端页面、API 与中文接口文档完全离线可用。
- 浏览器端到端测试依赖本机 Google Chrome 路径（macOS 默认路径）；其他系统可按 `e2e/ui_test.mjs` 顶部说明调整 `CHROME_PATH` 环境变量。该测试是额外质量保障，不是运行应用的必需依赖。
- 接口测试与 E2E 均以本地实际运行结果为准；若调整接口契约，请同步更新 `docs/API.md`、测试与前端。
