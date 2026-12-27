# 待办清单

FastAPI 提供 JSON API，SQLite 持久化事项，Vue 3 提供中文操作页面。默认数据库为当前项目的 `data/todos.sqlite3`，首次启动时会自动创建。

## 本地部署

需要 Python 3.12，以及 Node.js 22.12 或更新版本的 22.x。

在项目根目录运行以下命令。安装依赖需要访问 PyPI 和 npm。虚拟环境、依赖、缓存、构建产物和数据库均放在项目目录内。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --cache-dir .pip-cache -r requirements.txt
npm --prefix frontend --cache ./.npm-cache ci
npm --prefix frontend run build
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Windows PowerShell 使用同样的命令，将 `source .venv/bin/activate` 换成 `& .\.venv\Scripts\Activate.ps1`。也可以跳过激活，直接用 `& .\.venv\Scripts\python.exe` 执行安装与启动命令。

- 待办页面位于 [http://127.0.0.1:8000/](http://127.0.0.1:8000/)。
- [Swagger UI](http://127.0.0.1:8000/docs) 可交互调试接口，页面资源由 FastAPI 默认的 CDN 加载。
- [OpenAPI JSON](http://127.0.0.1:8000/openapi.json) 和本仓库的 [API 文档](API.md) 可单独查看。

构建后的前端与 API 使用同一个服务。开发前端时，可以在另一个终端运行 `npm --prefix frontend run dev`，然后打开 [http://localhost:5173](http://localhost:5173)。Vite 会将 API 请求转发到本机 8000 端口。

页面左侧按状态切换，列表上方可组合关键词和标签筛选，也可通过 ID 定位单条事项。批量操作按所选动作指定的状态处理全部匹配事项。

## 运行 API 测试

安装 Python 依赖后，在根目录运行以下命令。脚本会启动独立的本地服务，以随机端口通过 HTTP 调用接口，并在项目目录创建临时 SQLite 数据库，测试结束后自动清理。

```bash
python -m tests.api_smoke
```

## 作业提交

提交代码时附上本次 AI 对话的分享链接，或通过对话界面导出完整 Markdown 并随作业提交。
