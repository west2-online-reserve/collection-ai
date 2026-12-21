# TODO LIST（Foundation 3 · 作业 4 Vibe Coding）

使用 **FastAPI + SQLite** 实现的 TODO LIST 后端 API，配合 **Vue 3** 前端页面。支持增删改查、分页、关键字搜索、标签筛选，删除全部为**逻辑删除**。

所有依赖、虚拟环境和数据库都只放在本项目文件夹内（`.venv/`、`data/todo.db`），不会影响系统全局环境。前端使用的 Vue 3 已放在 `frontend/vendor/`，运行时不需要联网，也不需要 Node.js。

## 功能

| 分类 | 功能 |
| --- | --- |
| 增 | 添加一条新的待办事项（标题、描述、多个标签） |
| 改 | 按 id 将一条待办设为已完成；将所有待办设为已完成 |
| 改 | 按 id 将一条已完成设为待办；将所有已完成设为待办 |
| 改 | 按 id 打上 / 修改标签（支持多个标签）；按 id 修改标题 / 描述 |
| 查 | 分页查看所有 / 所有待办 / 所有已完成事项 |
| 查 | 关键字查询（标题或描述，分页） |
| 查 | 通过 id 查询 |
| 查 | 按标签筛选（分页） |
| 删 | 按 id 删除一条；删除所有已完成 / 所有待办 / 所有事项（逻辑删除） |
| 前端 | Vue 3 页面，覆盖以上全部操作 |

逻辑删除：删除只把 `todos.is_deleted` 置为 `1`，不会执行 `DELETE`。所有查询、修改、批量操作都带 `is_deleted = 0` 条件，已删除的数据不会被返回，也不能再被修改。

## 目录结构

```text
todo-list/
├─ backend/
│  └─ app/
│     ├─ main.py        # FastAPI 路由、统一返回格式、异常处理、前端静态文件
│     ├─ services.py    # 业务逻辑（增删改查、分页、筛选、逻辑删除）
│     ├─ models.py      # 数据表模型
│     ├─ schemas.py     # 请求 / 响应模型与校验
│     └─ database.py    # SQLite 连接与建表
├─ frontend/
│  ├─ index.html        # Vue 3 页面
│  ├─ app.js            # 页面逻辑与 API 调用
│  ├─ styles.css
│  └─ vendor/vue.global.prod.js   # Vue 3.5.13（本地文件）
├─ tests/api_test.py    # requests API 测试脚本
├─ docs/
│  ├─ API.md                  # 接口文档
│  ├─ assignment-report.md    # 作业反思文档（6 个问题）
│  └─ ai-conversation.md      # 与 AI 的对话记录
├─ data/                # 运行后生成 todo.db
├─ requirements.txt
└─ README.md
```

## 部署与运行

需要 Python 3.10 及以上。先进入本项目根目录（包含 `backend`、`frontend` 的目录）。

### Windows（PowerShell）

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn backend.app.main:app --reload
```

如果 PowerShell 提示禁止运行脚本，先执行 `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`，再重新激活。

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn backend.app.main:app --reload
```

启动后在浏览器打开：

- 前端页面：<http://127.0.0.1:8000/>
- Swagger 接口文档：<http://127.0.0.1:8000/docs>
- ReDoc 接口文档：<http://127.0.0.1:8000/redoc>

数据库会在首次启动时自动创建于 `data/todo.db`。如需放到别处，可设置环境变量 `TODO_DB_PATH`。

## API 测试

保持服务运行，另开一个终端，进入项目目录并激活虚拟环境，然后执行：

```powershell
python tests/api_test.py
```

也可以指定服务地址：`python tests/api_test.py http://127.0.0.1:9000`

全部通过时最后一行输出：

```text
All API tests passed. (108 checks)
```

> 测试脚本开头和结尾会调用“删除所有事项”（逻辑删除），请不要在存有重要数据的数据库上运行。

## 接口一览

所有接口返回统一 JSON：

```json
{ "code": 0, "message": "success", "data": {} }
```

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/todos` | 添加一条新的待办事项 |
| PATCH | `/api/todos/{id}/complete` | 将一条事项设置为已完成 |
| PATCH | `/api/todos/complete` | 将所有待办事项设置为已完成 |
| PATCH | `/api/todos/{id}/reopen` | 将一条事项设置为待办 |
| PATCH | `/api/todos/reopen` | 将所有已完成事项设置为待办 |
| PUT | `/api/todos/{id}/tags` | 为一条事项打上 / 修改标签 |
| PATCH | `/api/todos/{id}` | 修改一条事项的标题 / 描述 |
| GET | `/api/todos?page=1&page_size=10` | 查看所有事项（分页） |
| GET | `/api/todos?state=todo` | 查看所有待办（分页） |
| GET | `/api/todos?state=done` | 查看所有已完成（分页） |
| GET | `/api/todos?keyword=xx` | 关键字查询（分页） |
| GET | `/api/todos?tag=学习` | 按标签筛选（分页） |
| GET | `/api/todos/{id}` | 通过 id 查询 |
| DELETE | `/api/todos/{id}` | 逻辑删除一条 |
| DELETE | `/api/todos?state=done` | 逻辑删除所有已完成 |
| DELETE | `/api/todos?state=todo` | 逻辑删除所有待办 |
| DELETE | `/api/todos` | 逻辑删除所有事项 |

详细参数和示例见 [docs/API.md](docs/API.md)。

## 数据表

表 `todos`：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| id | INTEGER | 主键 |
| title | TEXT | 标题 |
| description | TEXT | 描述 |
| tags | JSON | 标签数组，如 `["学习", "紧急"]` |
| state | TEXT | `todo`（待办）或 `done`（已完成） |
| is_deleted | BOOLEAN | 逻辑删除标记 |
| created_at / updated_at | DATETIME | 创建 / 更新时间（UTC） |
