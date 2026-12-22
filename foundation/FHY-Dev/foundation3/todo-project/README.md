# TODO LIST 项目部署说明

一个基于 **FastAPI + SQLite + Vue3** 的待办事项管理系统，支持增删改查、分页、关键字搜索、标签筛选、批量操作以及逻辑删除，并提供 Swagger 接口文档。

---

## 一、项目结构

```text
D:\todo-project\
├── backend\
│   ├── main.py          # FastAPI 后端代码
│   ├── todo.db          # SQLite 数据库（首次启动自动生成）
│   └── venv\            # Python 虚拟环境
└── frontend\
    ├── todo.html        # Vue3 前端页面（免构建，直接浏览器打开）
    └── src\ ...         # 原始 Vue3 + Vite 源码（可选）
```

---

## 二、环境要求

| 软件 | 版本 | 说明 |
| --- | --- | --- |
| Python | 3.9 及以上 | 运行 FastAPI 后端 |
| 浏览器 | Chrome / Edge 等现代浏览器 | 打开前端页面与 Swagger 文档 |
| 网络 | 需要联网 | 前端通过 CDN 加载 Vue3 |

> 说明：由于 Windows 11「智能应用控制」会拦截 `uvicorn.exe` 和前端 `rollup` 原生模块，本项目采用：
>
> - `python -m uvicorn` 启动后端，绕过 `.exe` 拦截；
> - 单文件 `todo.html` 加载 Vue3，绕过 `npm run dev` 的 `rollup` 拦截。

---

## 三、部署步骤

### 1. 进入后端目录并激活虚拟环境

打开 PowerShell，执行：

```powershell
cd D:\todo-project\backend
.\venv\Scripts\Activate.ps1
```

如果提示脚本被禁止运行，先执行一次：

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

激活成功后命令行前会出现 `(venv)`。

### 2. 安装后端依赖（虚拟环境内执行一次即可）

```powershell
pip install fastapi "uvicorn[standard]" sqlalchemy pydantic
```

如网络较慢，可使用国内镜像：

```powershell
pip install fastapi "uvicorn[standard]" sqlalchemy pydantic -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 3. 启动后端

```powershell
python -m uvicorn main:app --reload --port 8000
```

看到以下输出表示启动成功：

```text
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
INFO:     Application startup complete.
```

> 保持该终端窗口运行，不要关闭。

首次启动会在 `backend` 目录下自动生成 `todo.db` 数据库文件。

### 4. 验证后端接口文档

浏览器打开：

```text
http://127.0.0.1:8000/docs
```

能看到 Swagger 接口文档页面即表示后端部署成功。

也可访问 ReDoc：

```text
http://127.0.0.1:8000/redoc
```

### 5. 打开前端页面

进入 `D:\todo-project\frontend`，双击 `todo.html`。

浏览器地址栏形如：

```text
file:///D:/todo-project/frontend/todo.html
```

页面出现 TODO LIST 界面即部署完成。

---

## 四、使用方式

只要后端终端保持运行，前端页面即可执行以下操作：

1. 输入标题、描述、标签（标签用逗号分隔，如 `学习,紧急`），点击「添加」；
2. 状态切换下拉框查看：全部 / 待办 / 已完成；
3. 关键字搜索、标签筛选；
4. 单条「设完成 / 设待办」；
5. 「改标签」；
6. 单条删除；
7. 批量操作：全部设完成、全部设待办、删已完成、删待办、删全部；
8. 分页上一页 / 下一页。

---

## 五、接口文档与路径说明

基础地址：

```text
http://127.0.0.1:8000
```

统一返回格式：

```json
{
  "code": 0,
  "message": "success",
  "data": {}
}
```

分页返回结构：

```json
{
  "items": [],
  "total": 0,
  "page": 1,
  "page_size": 10,
  "pages": 0
}
```

### 接口列表

| 方法 | 路径 | 功能 |
| --- | --- | --- |
| POST | `/api/todos` | 添加一条新的待办事项 |
| GET | `/api/todos?status=all\|completed\|pending&page=1&page_size=10` | 查看所有/已完成/待办事项（分页） |
| GET | `/api/todos/search?keyword=学习&page=1&page_size=10` | 输入关键字查询事项（分页） |
| GET | `/api/todos/tag/{tag}?page=1&page_size=10` | 根据标签筛选相关事项（分页） |
| GET | `/api/todos/{id}` | 通过 id 查询事项 |
| PATCH | `/api/todos/{id}/complete` | 将一条待办设置为已完成 |
| PATCH | `/api/todos/complete-all` | 将所有待办设置为已完成 |
| PATCH | `/api/todos/{id}/pending` | 将一条已完成设置为待办 |
| PATCH | `/api/todos/pending-all` | 将所有已完成设置为待办 |
| PUT | `/api/todos/{id}/tags` | 为待办事项打上/修改标签 |
| DELETE | `/api/todos/{id}` | 逻辑删除一条事项 |
| DELETE | `/api/todos/completed` | 逻辑删除所有已完成事项 |
| DELETE | `/api/todos/pending` | 逻辑删除所有待办事项 |
| DELETE | `/api/todos` | 逻辑删除所有事项 |

### 新增请求示例

```json
{
  "title": "写接口文档",
  "description": "完成 TODO API 文档",
  "tags": ["学习", "紧急"]
}
```

### 修改标签请求示例

```json
{
  "tags": ["生活", "紧急"]
}
```

---

## 六、设计说明

- **逻辑删除**：删除操作只将 `is_deleted` 置为 `True`，不执行物理删除；
- **查询过滤**：所有查询和修改操作均过滤 `is_deleted == False`，已删除数据不会返回，也不会被修改；
- **标签存储**：标签以 `,标签1,标签2,` 形式存储在 `tags` 字段中，便于按标签筛选；
- **CORS 配置**：`allow_origins=["*"]`，允许本地 `file://` 页面访问后端接口。

---

## 七、常见问题排查

| 现象 | 原因 | 解决 |
| --- | --- | --- |
| `uvicorn.exe` 被应用程序控制策略阻止 | Windows 智能应用控制拦截未签名 exe | 改用 `python -m uvicorn main:app --reload --port 8000` |
| `Could not import module "main"` | 当前目录没有 `main.py` 或文件名错误 | 确认 `main.py` 位于 `D:\todo-project\backend`，且变量名为 `app` |
| 前端页面空白或报错 | 未联网导致 Vue3 CDN 加载失败 | 保持联网；或下载 `vue.global.prod.js` 到 `frontend` 并改为本地引用 |
| 页面提示请求失败 / CORS | 后端未启动或端口不是 8000 | 确认后端窗口运行中；若改端口需同步修改 `todo.html` 中 `http://127.0.0.1:8000` |
| 端口 8000 被占用 | 其他程序占用 | 换端口启动，例如 `--port 8001`，同时修改 `todo.html` 中的接口地址 |
| 需要重置数据 | `todo.db` 有脏数据 | 停止后端，删除 `backend\todo.db`，重新启动后端自动重建 |

---

## 八、每次启动步骤（日常使用）

1. 打开 PowerShell：

    ```powershell
    cd D:\todo-project\backend
    .\venv\Scripts\Activate.ps1
    python -m uvicorn main:app --reload --port 8000
    ```

2. 双击 `D:\todo-project\frontend\todo.html`。

3. 使用完毕后，在后端终端按 `Ctrl + C` 停止服务。

---

## 九、可选：使用原始 Vite 前端（仅当系统未拦截时）

如果希望使用 `frontend` 下的 Vite + Vue3 源码：

```powershell
cd D:\todo-project\frontend
npm install
npm run dev
```

访问 `http://localhost:5173/`。

若出现 `An Application Control policy has blocked this file`（`rollup.win32-x64-msvc.node`），说明被 Windows 智能应用控制拦截，建议继续使用免构建的 `todo.html`。
