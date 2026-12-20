# 待办清单

西二在线 Foundation 3 作业 4。使用 Vue 3、Vite、FastAPI 和 Python 标准库 `sqlite3` 实现。

## 在 Windows 上运行

以下命令在本项目根目录中的 PowerShell 运行。需要 Python 3.10+ 和 Node.js 22。Python 包、前端依赖、npm 缓存和数据库均保存在项目目录内。

### 1. 安装后端依赖

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip --disable-pip-version-check --no-cache-dir install -r requirements-dev.txt
```

如果只部署应用，可以把 `requirements-dev.txt` 换成 `requirements.txt`。

### 2. 构建前端

如果当前环境已有本项目下载的便携 Node.js，以下命令会使用它。否则使用电脑上已有的 Node.js 和 npm。

如果 Windows x64 上没有 Node.js，可先运行下面的命令，把工具下载并解压到项目内。已有 Node.js 和 npm 时直接开始构建。

```powershell
New-Item -ItemType Directory -Force .tools | Out-Null
Invoke-WebRequest -UseBasicParsing https://registry.npmjs.org/node-win-x64/-/node-win-x64-22.16.0.tgz -OutFile .tools/node.tgz
tar.exe -xzf .tools/node.tgz -C .tools
Move-Item -LiteralPath .tools/package -Destination .tools/node
Invoke-WebRequest -UseBasicParsing https://registry.npmjs.org/npm/-/npm-10.9.2.tgz -OutFile .tools/npm.tgz
tar.exe -xzf .tools/npm.tgz -C .tools
Move-Item -LiteralPath .tools/package -Destination .tools/npm
```

```powershell
$env:npm_config_cache = Join-Path $PWD '.npm-cache'
$npmCommand = 'npm.cmd'
$npmArgs = @()
if (Test-Path .tools\node\bin\node.exe) {
    $env:Path = (Resolve-Path .tools\node\bin).Path + ';' + $env:Path
    $npmCommand = 'node.exe'
    $npmArgs = @('..\.tools\npm\bin\npm-cli.js')
}
Push-Location frontend
try {
    & $npmCommand @npmArgs ci --cache ..\.npm-cache --no-audit --no-fund
    if ($LASTEXITCODE -ne 0) { throw '前端依赖安装失败' }
    & $npmCommand @npmArgs run build
    if ($LASTEXITCODE -ne 0) { throw '前端构建失败' }
} finally {
    Pop-Location
}
```

### 3. 启动应用

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

浏览器打开 [待办清单](http://127.0.0.1:8000)。FastAPI 同时提供构建好的页面和 JSON API。[交互式 API 文档](http://127.0.0.1:8000/docs)

首次启动会创建 `data/todos.sqlite3`。重启后保留数据。如需指定项目内的其他数据库位置，可在启动前设置 `$env:TODO_DB_PATH = 'data/demo.sqlite3'`。

从旧版本更新时，重新构建前端并重启后端。FastAPI 在启动时为现有数据库补齐缺少的字段。原事项、标签关系、重要程度和逻辑删除标记都保留。旧事项默认无截止时间和提醒。更早版本中缺少的重要程度使用 3（一般）。

开发 Vue 时，可保留后端服务并在另一个 PowerShell 窗口进入 `frontend` 运行 `npm.cmd run dev`。如使用便携版，先按构建步骤设置变量，再用 `& $npmCommand @npmArgs run dev`。开发页面默认在 [127.0.0.1:5173](http://127.0.0.1:5173)，Vite 会把 `/api` 请求转发到后端。

## 页面使用

- 点「新增事项」或每行的「编辑」打开弹窗。可以设置分类标签、重要程度、截止日期和提醒。截止日期可留空，只选日期时默认当天 23:59。提醒独立设置，开启时必须选择日期和时间。
- 「今日待办」显示本地日历当天到期的未完成事项。「即将到期」显示从现在起 7 天以内到期的未完成事项。「重要事项」显示重要程度为 4 或 5 的未完成事项。
- 事项超过截止时间且仍未完成时会以红色标记逾期。列表可按截止时间、重要程度或创建时间排序。无截止时间的事项排在有截止时间的事项之后。
- 首页列表隐藏 ID。点事项名称可打开详情查看 ID，展开「高级查询」可按 ID 查找。
- 批量操作仍适用于所有匹配状态的事项，覆盖所有分页，且不受关键词和标签筛选影响。

## 提醒如何送达

在页面点击「启用浏览器通知」并授权后，支持网页通知的浏览器会显示通知。未授权、拒绝授权或浏览器无法发出网页通知时，使用页面内提醒。移动端浏览器对网页通知的支持有所不同。[浏览器通知兼容性](https://developer.mozilla.org/en-US/docs/Web/API/Notification/Notification)

**关闭应用页面或浏览器后，提醒不会在后台准时送达。** 应用页面运行时约每 5 秒向后端检查一次，系统休眠或浏览器暂停页面时可能延迟。重新打开页面后，仍未完成、未删除、已到时间且尚未领取的提醒可以补显示。后端为每个提醒时间登记一次领取，防止多标签页重复显示。浏览器在领取后显示前退出时，该次提示可能错过。未授权通知的后台标签页会等到页面可见后再检查。

## 运行 API 测试

在根目录运行以下命令。测试通过 FastAPI TestClient 发起请求并使用独立 SQLite 文件，无需启动服务器。pytest 每次会重建项目内专用测试目录 `.test-tmp`。

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

如果 Windows 清理旧的 `.test-tmp` 时提示 `WinError 5`，可在项目根目录为本轮测试指定新的临时目录，运行同一套用例。

```powershell
.\.venv\Scripts\python.exe -m pytest -v --basetemp=".test-tmp-$([guid]::NewGuid())"
```

## 代码和文档

- `backend/main.py` 定义 API，`backend/database.py` 创建和连接 SQLite 数据库，`backend/models.py` 定义 JSON 数据格式。
- `frontend/src/App.vue` 包含页面和交互，`frontend/src/api.js` 封装 API 请求。
- [API 接口文档](docs/API.md)
- [开发日志与错误记录](docs/development-log.md)
- [最终验收报告](docs/acceptance.md) · [API 复测输出](docs/acceptance-tests.txt)
- [六题反思](docs/reflection.md)

## 作业提交材料

[查看 Todo List 开发对话](https://chatgpt.com/s/cx_6b27cd3dbf188191ae779a026f99d4d0) · [六题反思](docs/reflection.md)

这段对话从正式编码前开始，第一条消息概括了已确定的架构、数据表和功能要求。后续记录包括多标签管理、日期与提醒、界面调整和测试反馈。此前讨论需求和架构的会话被锁定，原始讨论未包含在此链接中。测试结果另见[验收报告](docs/acceptance.md)。

[官方作业要求](https://github.com/west2-online/learn-AI/blob/main/docs/work-2026/foundation/foundation3.md#作业-4---vibe-coding)

