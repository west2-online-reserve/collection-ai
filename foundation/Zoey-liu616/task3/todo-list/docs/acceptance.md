# Foundation 3 作业 4 最终验收

2026-12-14，Windows。按 [官方作业 4 原文](https://github.com/west2-online/learn-AI/blob/main/docs/work-2026/foundation/foundation3.md#作业-4---vibe-coding) 核对。功能验收通过。后续已附正式开发对话，早期架构讨论原文未收录。

## 逐项核对

下表中的函数位于 [backend/main.py](../backend/main.py)，测试行号对应 [tests/test_api.py](../tests/test_api.py)。点击查看 [pytest 输出](acceptance-tests.txt) 和 [Chrome 检查记录](acceptance-browser.log)。

| 官方要求 | 实现位置 | 结果和证据 |
| --- | --- | --- |
| FastAPI 操作数据库，新增一条事项 | create_todo、[SQLite 表结构](../backend/database.py)、[请求模型](../backend/models.py) | 通过，测试 30，浏览器弹窗新增后可查询 |
| 单条完成、恢复待办 | change_status，路径带 todo_id | 通过，测试 74，页面勾选后再取消 |
| 所有待办完成、所有已完成恢复 | change_all_statuses | 通过，测试 183，浏览器跨页完成 8 条、恢复 9 条 |
| 添加、修改不同标签 | replace_tags、update_tags、replace_todo、[标签选择器](../frontend/src/TagPicker.vue) | 通过，测试 74、90，页面编辑新增自定义标签后能筛选 |
| 全部、待办、已完成分页 | list_todos、active_filter | 通过，测试 43，核对状态、总数、页数、越界页，浏览器切到第 2 页 |
| 关键词分页 | list_todos 的 q | 通过，测试 56，名称及备注匹配、百分号字面匹配，单页 1 条时共 3 页 |
| 按 ID 查询 | get_todo、find_todo | 通过，测试 30、200，页面高级查询能读回编辑结果 |
| 标签分页 | list_todos 的 tag 与 EXISTS 子查询 | 通过，测试 56，精确匹配共 2 页，与关键词和状态组合后核对第 2 页 |
| 删除一条 | delete_todo | 通过，测试 200，浏览器确认删除后列表刷新 |
| 删除所有已完成、所有待办、全部 | delete_todos 的 status | 通过，测试 226–244，三组各用 22 条记录，分别删除 11、11、22 条，重复操作影响 0 条 |
| 逻辑删除，查询和修改排除已删除数据 | todos.deleted_at、active_filter、find_todo、各写入条件及 list_tags | 通过，测试 183、200、229、339，核对原行及标签关系、单条读写 404、批量跳过、提醒排除。浏览器验收后 SQLite 共 10 行，其中 10 行有删除标记，API 总数为 0 |
| Vue 3 与后端交互 | [App.vue](../frontend/src/App.vue) 的 refresh、saveTodo、toggle、applyBulkAction 等及 [api.js](../frontend/src/api.js) | 通过，生产构建由 FastAPI 提供，Chrome 记录 39 个检查点，含搜索叠加标签和三种批量删除 |
| 单条操作通过 ID、路径语义清楚、RESTful、JSON、接口文档 | [API.md](API.md)、/docs | 通过，逐项比较运行中 /openapi.json 的 12 组方法、路径及成功码，并核对模型、查询参数和异常处理。已统一 todo_id，补充默认值和 422 字符串错误 |
| 项目目录隔离、README 部署 | [README](../README.md)、[忽略规则](../.gitignore) | 本次运行通过，见下方环境和范围 |
| 可运行的 API 自动化测试 | pytest.ini、tests/test_api.py | 39 项全部通过，1 条 Starlette 引用 AnyIO 旧别名的弃用警告 |
| 仅使用 AI 和提示词完成，附对话链接或完整 Markdown | [开发对话](https://chatgpt.com/s/cx_6b27cd3dbf188191ae779a026f99d4d0) · [开发日志](development-log.md) | 从正式编码前开始，首条消息概括此前架构讨论 |
| 六题反思文档 | [反思](reflection.md) | 已补入本人确认的工具使用与部署经历，比较结论待本人核对 |

## 复现及异常记录

1. 复用项目已有的 Python 3.12.10 虚拟环境和便携 Node。按 README 运行 pip 安装开发依赖，均已满足。执行 npm ci 安装 34 个包，npm run build 使用 Vite 6.3.6 转换 16 个模块，517 ms 构建成功。未在空白电脑重新下载工具链。
2. 设置 `$env:TODO_DB_PATH = 'data/acceptance-1214.sqlite3'`，按 README 使用 Uvicorn 启动 127.0.0.1:8000，首页可交互，/docs 返回 200。首次 Chrome 调试连接在 Page.enable 中断，获准后用项目内独立浏览器配置复测成功。通知授权分支用模拟对象验证。浏览器检查与 pytest 分开统计。验收结束后停止服务。
3. 首次 `python -m pytest -v` 清理旧 .test-tmp 时遇到 WinError 5，39 项在准备阶段报错。加 `--basetemp=.tools/acceptance-pytest` 后 39 项通过（2.49 秒）。按 README 新增的 GUID 临时目录命令再次执行，39 项通过（2.51 秒）。两次均有上述 1 条警告。
4. 用 git ls-files 检查本目录候选文件，用 git check-ignore 验证虚拟环境、工具、缓存、测试目录、数据库、node_modules、dist、环境变量文件、私钥和临时文件。docs 下保留开发及测试日志。常见凭据模式扫描未命中。Git 仓库还包含其他作业，提交时应只选择 todo-list 内的文件。
