# AI TODO —— 一个由"文科生 + AI 军队"完成的 TODO 系统

> 我没写一行代码，只用提示词指挥 AI 完成了 FastAPI 后端 + Vue3 前端 + 测试脚本。
> 所有产物只落在本项目文件夹内，不污染系统环境。

## 技术栈

| 层 | 技术 |
|---|---|
| 后端 | FastAPI + SQLAlchemy + SQLite |
| 前端 | Vue3 + Vite + Element Plus + axios |
| 测试 | Python requests |
| 隔离 | Python venv（`.venv/`）+ 前端 `node_modules/` 均在项目内 |

## 目录结构
```bash
todo-ai/
├── .venv/ # Python 虚拟环境（隔离，不污染系统）
├── backend/
│ ├── init.py # 空文件，必须存在
│ ├── database.py # SQLite 连接
│ ├── models.py # ORM 模型
│ ├── schemas.py # Pydantic 模型
│ ├── main.py # FastAPI 入口（14 个接口）
│ └── todo.db # 数据文件（首次启动自动生成）
├── frontend/ # Vue3 前端（Vite）
│ ├── src/App.vue
│ ├── src/main.js
│ └── package.json
├── tests/
│ └── test_api.py # API 测试脚本
├── docs/
│ └── API.md # 接口文档
├── requirements.txt
├── .gitignore
├── CONVERSATION.md # 与 AI 的完整对话导出
└── README.md

text
```

## 功能概览

- **增**：添加待办事项
- **改**：单条/全部设为已完成；单条/全部恢复为待办；修改标签
- **查**：分页查全部/已完成/待办；关键字搜索（分页）；按 ID 查；按标签筛选（分页）
- **删**：逻辑删除单条/所有已完成/所有待办/所有（**只改 `is_deleted` 标记，不物理删除**）
- 所有查、改、删操作均过滤 `is_deleted == True` 的数据

## 环境要求

- Python 3.10+
- Node.js 18+ 与 npm

检查：

```bash
python --version    # 需 3.10+
```
```bash
node --version      # 需 18+
```
```bash
npm --version
```
## 部署步骤
1. 建项目目录并创建虚拟环境

```bash
mkdir todo-ai
cd todo-ai
python -m venv .venv
```
激活虚拟环境：

Windows PowerShell：
```bash
.venv\Scripts\Activate.ps1
```

若报"禁止运行脚本"，先执行一次：Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

Mac / Linux：source
```bash
.venv/bin/activate
```
激活成功后命令行前会出现 (.venv)。后续所有 pip 命令都必须在此状态下执行。

2. 安装后端依赖
```bash
pip install fastapi==0.115.0 uvicorn==0.30.6 sqlalchemy==2.0.35 pydantic==2.9.2 requests==2.32.3
pip freeze > requirements.txt
```
3. 准备后端代码
确保 backend/ 下包含 5 个文件，其中 __init__.py 必须是空文件：

Windows: 
```bash
type nul > backend\__init__.py
```
Mac/Linux: 
```bash
touch backend/__init__.py
```

4. 启动后端
```bash
uvicorn backend.main:app --reload --port 8000
```
预期输出：
```
text
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
INFO:     Application startup complete.
验证：浏览器打开 http://127.0.0.1:8000/docs ，能看到 Swagger 页面列出 14 个接口即成功。
```
**保持该终端运行**

5. 运行 API 测试脚本
新开一个终端，进入 todo-ai/，激活虚拟环境后：

```bash
python tests/test_api.py
```
预期输出结尾：

text
🎉 全部 API 测试通过！

6. 创建前端项目

在 todo-ai/ 目录下：

```bash
npm create vite@latest frontend -- --template vue
cd frontend
npm install
npm install element-plus axios
```
7. 替换前端文件
用项目提供的 App.vue 覆盖 frontend/src/App.vue

修改 frontend/src/main.js：

```js
import { createApp } from 'vue'
import ElementPlus from 'element-plus'
import 'element-plus/dist/index.css'
import App from './App.vue'


createApp(App).use(ElementPlus).mount('#app')
```
8. 启动前端并联调
在 frontend/ 目录下：

```bash
npm run dev
```
预期输出：
```
text
VITE v5.x  ready in xxx ms
➜  Local:   http://localhost:5173/
```
浏览器打开 http://localhost:5173 ，验证：

输入"测试事项" + 标签"学习" → 点添加 → 列表出现

点"完成" → 状态变 ✅已完成

点"删除" → 消失

切换"全部/待办/已完成" tab、关键字搜索、按标签筛选、翻页

前后端需同时运行：第 4 步的后端终端与第 8 步的前端终端都保持开启。

接口文档

在线 Swagger：http://127.0.0.1:8000/docs

静态文档：docs/API.md

接口一览
```
方法	路径	功能	参数
POST	/api/v1/todos	新增待办	body: {title, tags}
GET	/api/v1/todos	分页查（全部/已完成/待办）	status=all|done|pending&page&size
GET	/api/v1/todos/{id}	按 ID 查	—
GET	/api/v1/todos/search	关键字查（分页）	keyword&page&size
GET	/api/v1/todos/by-tag	按标签查（分页）	tag&page&size
PATCH	/api/v1/todos/{id}/done	单条设为已完成	—
PATCH	/api/v1/todos/done	全部设为已完成	—
PATCH	/api/v1/todos/{id}/pending	单条设为待办	—
PATCH	/api/v1/todos/pending	全部已完成设为待办	—
PUT	/api/v1/todos/{id}/tags	修改标签	tags=学习,紧急
DELETE	/api/v1/todos/{id}	逻辑删除单条	—
DELETE	/api/v1/todos/done	逻辑删除所有已完成	—
DELETE	/api/v1/todos/pending	逻辑删除所有待办	—
DELETE	/api/v1/todos	逻辑删除所有	—
```
统一返回格式
```
json
{ "code": 0, "message": "ok", "data": { ... } }
分页 data 结构：

json
{ "total": 10, "page": 1, "size": 10, "items": [ ... ] }
```
排错速查表

|现象	|原因|	解决|
|------|------|------|
|ModuleNotFoundError: backend	|未在 todo-ai/ 目录启动，或缺 __init__.py	|cd todo-ai 后启动；补建空 backend/__init__.py|
|uvicorn: command not found	|未激活 venv|	重新激活 .venv|
|check_same_thread 报错	|SQLite 并发	|确认 database.py 含 connect_args={"check_same_thread": False}|
|/todos/done 返回 404 或走错接口	|路由顺序错	|确认 main.py 中静态路径（/done、/search、/by-tag）写在 {tid} 之前|
|前端请求 CORS 报错|	后端未开 CORS 或端口不符|	确认后端 allow_origins 含 http://localhost:5173|
|测试脚本连不上	|后端未启动	|先执行第 4 步，看到 Application startup complete|
|npm create vite 卡住|	网络|	配置镜像源：npm config set registry https://registry.npmmirror.com|
|PowerShell 禁止脚本|	执行策略限制|	Set-ExecutionPolicy -Scope CurrentUser RemoteSigned|

提交前打包
.gitignore 内容：

text
.venv/
node_modules/
__pycache__/
*.pyc
backend/todo.db
提交物清单：
```
README.md（本文件）

docs/API.md

CONVERSATION.md（与 AI 的对话导出）

截图留证：Swagger 页面、前端页面、测试脚本 PASS 输出
```
设计说明
```
逻辑删除：DELETE 只把 is_deleted 置为 True，数据仍在表中；所有查/改/删均加 is_deleted == False 过滤条件。

路由顺序：FastAPI 按注册顺序匹配，故静态子路径（/done、/pending、/search、/by-tag）声明在动态路径 /{tid} 之前，避免被 {tid} 吞掉。

RESTful 表达：资源 /todos，动作通过子资源（/done、/pending、/tags）与 HTTP 方法（POST/GET/PATCH/PUT/DELETE）表达。

环境隔离：后端依赖装在 .venv/，前端依赖装在 frontend/node_modules/，数据库文件在 backend/todo.db，全部位于项目目录内，不修改系统环境。
```
快速开始（TL;DR）
```bash
# 后端
python -m venv .venv && source .venv/bin/activate   # Windows 用 .venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn backend.main:app --reload --port 8000
```

# 另开终端：测试
```bash
python tests/test_api.py
```

# 前端
```bash
cd frontend && npm install && npm run dev
text
```
---

对话链接 https://chat.deepseek.com/share/a10fqrhp58x66e6ge6