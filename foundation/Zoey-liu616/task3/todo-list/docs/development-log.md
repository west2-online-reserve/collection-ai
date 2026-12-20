# 开发日志

## 2026-12-12

- 检查项目目录时，目录内已有 Python 3.12.10 可用，`node` 与 `npm.cmd` 未出现在 PATH。联网安装 Python 依赖遇到 `WinError 10013`，下载 Node.js 遇到远程连接失败。取得联网许可后，把 Python 依赖装入 `.venv`，把 Node.js 22.16.0 和 npm 10.9.2 解压到 `.tools`。
- 完成 SQLite 三表结构。使用事务保存事项和标签，使用参数绑定传递用户输入，给查询和写操作加上未删除条件。批量状态更新和删除由数据库一次执行，并返回实际受影响的条数。
- 完成 Vue 页面。筛选条件可组合，按 ID 查询和点击标题共用详情接口。批量操作执行前提示覆盖所有分页。
- 首次尝试 `npm ci` 时尚无锁文件，返回 `EUSAGE`。从根目录安装时 npm 查找了根目录的 `package.json`，返回 `ENOENT`。改为进入 `frontend` 运行 `npm install`，遇到下载权限错误 `EACCES`，经联网许可重试。
- API 测试第一次使用 `--basetemp=.test-tmp/pytest`，由于父目录不存在，19 项在准备阶段报错。把临时目录改为根目录下的 `.test-tmp`。第二次运行把 PowerShell 的 UTF-16 日志识别为 doctest，导致收集报错。用 `pytest.ini` 将测试搜索限制在 `tests`，把日志存成 UTF-8。见 [首次输出](test-first-run.log) 和 [收集错误](test-collection-error.log)。
- 重新运行 `python -m pytest -v`，19 项通过。输出中保留了 Starlette TestClient 关于 AnyIO 别名弃用的一条警告。[原始结果](test-results.txt)
- npm 下载完成，生成了 `frontend/package-lock.json`。下载尚未完成时启动过一次构建，esbuild 返回 `spawn EBUSY`。等安装结束后，按 README 重新执行 `npm ci` 和 `npm run build`，均成功。[构建输出](frontend-build.log)
- 用无界面 Chrome 访问 Uvicorn 提供的构建页面，数据库设为项目内的 `data/ui-smoke.sqlite3`。最初的浏览器脚本在搜索请求结束前就选标签，标签筛选步骤超时。为下拉框显式绑定选项值，并让脚本等待搜索结果确实更新、批量按钮启用后再点击。复测通过 10 步，包括新增、跨页、ID 查询、标签修改、单条完成、搜索、标签筛选、跨页批量完成、单条删除和跨页批量删除。[失败输出](browser-smoke-first-run.log) · [通过输出](browser-smoke.log)

## 重要程度与标签交互更新（2026-12-12）

- 在启动事务中检查 `todos` 是否有 `priority` 列。旧库通过 `ALTER TABLE` 补列，默认 3。使用原数据库的只读备份执行两次启动迁移，逐行比较确认 3 条事项、3 个标签和 3 条关联完整保留，数据库完整性和外键检查均通过。
- 列表支持重要程度升序和降序，同等级按 ID 降序，排序后再分页。新增设置接口在同一事务内保存标签和重要程度，旧标签接口继续可用。
- 新增表单和编辑弹窗复用分类选择器与重要程度滑动条。列表行显示五段指示条并提供编辑入口。按 ID 查询移入默认折叠的「高级查询」。
- 执行 `python -m pytest -v`，29 项通过，含旧库迁移、非法重要程度、跨页排序及软删除回归测试。仍有一条 TestClient 的 AnyIO 弃用警告。[测试输出](priority-test-results.txt)
- 执行 `npm run build`，生产构建成功。[构建输出](priority-frontend-build.log)
- 以 390 像素宽的无界面 Chrome 验收。首次脚本用元素布局矩形判断折叠内容是否可见，造成误报。改用浏览器的可见性 API 后，12 项浏览器检查全部通过，覆盖五档颜色和文字、五段指示条、自定义和多选标签、双向排序、直接编辑及按 ID 查询。页面无横向溢出。[首次输出](priority-browser-first-run.log) · [复测输出](priority-browser-smoke.log)

## 截止时间、提醒和首页筛选（2026-12-12）

- 在已有启动迁移中补齐截止时间和提醒字段。对正式数据库的只读副本连续迁移两次，逐行比对确认 4 条事项、3 个标签和 3 条关系完整保留，SQLite 完整性与外键检查通过。
- 使用带时区的日期时间输入，数据库统一保存 UTC。今日筛选由页面提供本地日期边界，截止时间和提醒时间独立保存。逾期标签随页面时钟更新。
- 到期提醒接口在同一写事务内检查并登记领取，排除已完成、已删除和已关闭提醒的事项。页面每 5 秒检查一次，在浏览器通知不可用时展示应用内提示。
- 新增和编辑复用同一个弹窗及现有分类、重要程度组件。详情和高级查询保留 ID，首页列表隐藏 ID。
- 执行 `python -m pytest -v`，39 项通过，仍有一条已有的 TestClient 弃用警告。执行 `npm run build`，生产构建通过。[API 测试输出](schedule-test-results.txt) · [构建输出](schedule-frontend-build.log)
- 用独立测试数据库在 390 像素宽的无界面 Chrome 完成 21 项检查。应用内提醒在浏览器里实际显示并可关闭。通知授权分支通过模拟浏览器通知对象验证，未观察操作系统通知横幅。[浏览器检查输出](schedule-browser-smoke.log)

