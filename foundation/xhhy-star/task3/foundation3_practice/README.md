# TodoList · Foundation 3

这是我用 FastAPI 和 Vue 3 做的待办清单，主要在自己的电脑上用。事项存在 SQLite 里，可以加标签、按关键词或 ID 查找，也能一次把全部事项标为完成或恢复成待办。左边的常用网址存在浏览器的 localStorage 里，换个浏览器就看不到原来的设置了。

## 项目文件

| 材料 | 入口 |
| --- | --- |
| 完整源码 | [后端](backend/main.py) · [清单](frontend/src/App.vue) · [常用入口](frontend/src/Shortcuts.vue) · [代理](frontend/vite.config.js) |
| API 测试结果 | [18 项验收报告](docs/TESTS.md) · [HTTP 脚本](backend/acceptance.py) · [回归测试](backend/test_main.py) |
| 独立部署 | 本页以下步骤 |
| API 接口文档 | [中文说明](docs/API.md) · [OpenAPI 文件](docs/openapi.json) |
| AI 对话记录 | [本次开发会话](docs/AI_CONVERSATION.md) |
| 六问反思 | [Vibe Coding 学习反思](docs/REFLECTION.md) |

## 怎么跑起来

我在 Windows 上开了两个 PowerShell 窗口，一个跑后端，一个跑前端。两个窗口都先从仓库根目录执行 `cd foundation/xhhy-star/task3/foundation3_practice`。若使用源码压缩包，解压后进入同时包含 backend 和 frontend 的目录。测试时用的版本是 Python 3.13.9、Node.js 24.21.0、npm 11.19.0、uv 0.13.9。首次安装需要访问 Python 和 npm 的包源。依赖装在项目内，压缩包不包含虚拟环境、node_modules、个人数据库或构建产物。

**终端一 · 后端**

```powershell
cd backend
uv venv --python 3.13
uv pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8001
```

没有 uv 时，在 backend 中用以下两行替代上面的两行 uv 命令，然后执行相同的 uvicorn 命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

**终端二 · 前端**

```powershell
cd frontend
npm.cmd ci
npm.cmd run dev
```

打开 [清单](http://127.0.0.1:5174/) 和 [交互接口文档](http://127.0.0.1:8001/docs)。访问 [代理健康检查](http://127.0.0.1:5174/api/health) 应返回 `{"status":"ok","project":"foundation3_practice"}`。添加“准备答辩”，标签填“学习，紧急”，刷新后应能看到该条记录。再次启动时，在 backend 目录执行 uvicorn 那行，在 frontend 目录执行 npm.cmd run dev。各按 Ctrl+C 可停止服务。

## 怎么跑测试

安装后在项目根目录另开 PowerShell，执行以下命令。测试自动创建临时数据库，HTTP 脚本会启动独立的本机随机端口，无须先启动开发服务。不要使用 Python 的 -O 选项。

```powershell
cd backend
.\.venv\Scripts\python.exe -X utf8 acceptance.py
.\.venv\Scripts\python.exe -X utf8 -m unittest -v
cd ../frontend
npm.cmd run build
```

检查 PASS 01 至 PASS 18、PASS invalid inputs、6 tests 和 OK，以及 dist 构建完成。dist 是前端资源，独立托管时需另行设置 /api 反向代理。

## 数据与使用边界

- 后端首次启动会创建 backend/todos.sqlite3。可在启动前设置环境变量 TODO_DB 指定其他可写文件。关闭服务后可复制数据库备份。
- 勾选或取消勾选可切换状态。多个标签用中英文逗号分隔，保存空标签可清除。点击已有标签直接筛选。顶部统计整个清单，底部统计筛选结果。批量操作经确认后覆盖所有分页，忽略当前筛选条件。
- 逻辑删除会保留数据库行。应用不提供恢复已删除事项的功能。“恢复为待办”只改变未删除事项的完成状态。
- 常用入口支持 HTTP 和 HTTPS 网址。窄屏下默认折叠。更换浏览器、设备或站点地址不会同步入口。
- 服务只监听本机，不包含登录或多人隔离。手机布局可用浏览器窄屏模拟，手机无法用电脑的 127.0.0.1 访问。不要直接对公网开放。

## 常见问题

如果 5174 被占用，Vite 会退出，可修改 frontend/vite.config.js 的 port 后重启。若更换后端端口，须同步修改同一文件中的 proxy 目标。添加无响应时先访问代理健康检查，确认前后端均已启动，再查看页面错误提示和浏览器网络面板中 POST /api/todos 的状态码。
