# 拾光清单 · 接口文档

> 版本：v1.0.0  
> 基础地址（本地）：`http://127.0.0.1:8000`  
> 数据格式：`application/json`（响应内容始终为 UTF-8；请求体须为合法 JSON，推荐使用 UTF-8 编码；响应头不带 charset 参数）  
> 在线调试：启动后端后访问 [`/docs`](http://127.0.0.1:8000/docs)（Swagger UI）或 [`/redoc`](http://127.0.0.1:8000/redoc)（ReDoc）；机器可读的 OpenAPI 描述位于 `/openapi.json`。

本文档与 FastAPI 自动生成的 OpenAPI 文档保持一致。建议先用 Swagger UI 直观试用，再参考本文档了解字段语义、错误格式与逻辑删除约定。

---

## 1. 约定

### 1.1 统一响应格式

所有接口（包括错误）都返回统一的 JSON 信封：

```json
{
  "code": 200,
  "msg": "success",
  "data": {}
}
```

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `code` | integer | 业务状态码，与 HTTP 状态码保持一致 |
| `msg` | string | 成功时固定为 `success`；失败时为可直接展示的中文错误提示 |
| `data` | object / array / null | 业务数据；错误时通常为 `null`，参数校验错误时为错误明细 |

- **成功**：HTTP `200`，`code` 为 `200`，`msg` 为 `success`。创建成功同样返回 HTTP `200` 与 `code: 200`，以严格遵循本项目的统一响应格式；创建结果在 `data` 中返回。
- **失败**：HTTP 与 `code` 使用对应的 4xx / 5xx 状态码，`msg` 说明原因。常见状态码：

| HTTP / code | 场景 | `msg` 示例 |
| --- | --- | --- |
| `400` | 请求体含无法解码的非法字节（非法 UTF-8 字节、GBK 字节等）；或被拒绝的 CORS 预检请求 | `请求体必须是 UTF-8 编码的 JSON` / `跨域预检请求被拒绝：不允许的来源` |
| `404` | 事项不存在，或已被逻辑删除 | `待办事项不存在` |
| `422` | 查询参数、路径参数或请求体校验失败（含重复查询参数、非法 Unicode 文本等） | `参数校验失败：待办内容不能为空` |
| `405` | 请求方法不被允许 | `请求方法不被允许` |
| `500` | 未预期的服务端错误 | `服务器内部错误，请稍后重试` |

- 时间字段均为 **UTC ISO 8601** 字符串，精确到毫秒，以 `Z` 结尾，例如 `2026-12-16T15:40:00.123Z`。
- 请求体使用 JSON；未声明的多余字段会被拒绝（HTTP `422`），避免拼写错误被静默忽略。

### 1.2 错误响应示例

**资源不存在（404）**

```json
{
  "code": 404,
  "msg": "待办事项不存在",
  "data": null
}
```

**参数校验失败（422）**

```json
{
  "code": 422,
  "msg": "参数校验失败：待办内容不能为空",
  "data": {
    "errors": [
      {
        "field": "title",
        "message": "待办内容不能为空",
        "type": "value_error"
      }
    ]
  }
}
```

`data.errors` 为数组，每项包含出错字段 `field`、中文说明 `message` 与错误类型 `type`。`field` 去掉 `body` / `query` / `path` 前缀，直接使用字段名或查询参数名。

**请求体编码 / 解析错误（400）**

```json
{
  "code": 400,
  "msg": "请求体必须是 UTF-8 编码的 JSON",
  "data": null
}
```

### 1.3 数据模型：Todo

```json
{
  "id": 12,
  "title": "整理本周读书笔记",
  "status": "pending",
  "tag": "学习",
  "is_deleted": 0,
  "created_at": "2026-12-16T15:40:00.123Z",
  "updated_at": "2026-12-16T15:40:00.123Z"
}
```

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `id` | integer | 主键，自增，从 1 开始 |
| `title` | string | 待办内容，去首尾空白后长度 1–200 |
| `status` | string | `pending`（待办）或 `done`（已完成），新建默认为 `pending` |
| `tag` | string \| null | 单个标签；去首尾空白后最长 30 个字符；无标签为 `null` |
| `is_deleted` | integer | 逻辑删除标记：`0` 正常，`1` 已删除。所有查询只返回 `0` 的记录，因此 API 返回的 `Todo` 中该字段恒为 `0` |
| `created_at` | string | 创建时间（UTC ISO 8601） |
| `updated_at` | string | 最近更新时间（UTC ISO 8601） |

**逻辑删除约定**

- 删除接口只把 `is_deleted` 置为 `1` 并刷新 `updated_at`，数据库行、标题、状态、标签等原始数据仍然保留。
- 按 id 查询、单条修改状态、单条修改标签、单条删除，对已删除记录一律返回 `404 待办事项不存在`。
- 列表、关键字搜索、标签筛选、分页统计、概览统计都只包含 `is_deleted = 0` 的记录。
- 批量修改状态、批量删除只作用于 `is_deleted = 0` 的记录，不会改动已删除记录的任何字段。
- 数据库中的逻辑删除字段是 `todos.is_deleted`（SQLite 中以整数 `0/1` 存储）。

### 1.4 分页约定

分页接口的 `data` 固定为：

```json
{
  "items": [],
  "total": 0,
  "page": 1,
  "size": 10
}
```

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `items` | Todo[] | 当前页数据 |
| `total` | integer | 满足筛选条件的有效事项总数（不含已删除） |
| `page` | integer | 当前页码，从 1 开始 |
| `size` | integer | 每页条数，1–100，默认 10 |

- `page` 必须 ≥ 1；`size` 必须为 1–100 的整数。
- 页码超过最后一页时仍返回 `200`，`items` 为 `[]`，`total` 为真实总数；支持任意大的正整数 `page`（如 `9223372036854775807` 或 `10^100`），同样返回空页并原样回显 `page`，不会出现 500。
- 列表默认按 `created_at` 倒序、`id` 倒序排列（最新创建的在前）。

### 1.5 输入边界与健壮性约定

- **编码**：请使用 UTF-8 编码的 JSON 请求体。包含无法解码的非法字节（如非法 UTF-8 字节、GBK 字节 + `charset=gbk`）会返回 `400` 与中文信封 `请求体必须是 UTF-8 编码的 JSON`（不再是英文解析错误）。解析器会按 JSON 编码规则自动识别带 BOM 的 UTF-16 / UTF-32 JSON；`Content-Type` 中的 `charset` 参数不做强制校验（UTF-8 字节即使声明 `charset=gbk` 也能正常解析）。非法 JSON 语法返回 `422` / `400` 的统一信封。
- **文本合法性**：`title`、`tag`、查询参数 `keyword` / `tag` 等文本不得包含无法编码为 UTF-8 的孤立 UTF-16 代理项（U+D800–U+DFFF，例如 JSON 转义 `"\ud800"`）；包含时返回 `422` 中文提示（如 `待办内容不能包含无效的 Unicode 字符`）。正常中文、emoji（如 `😀`、`灵感✨`）与合法代理对不受影响。
- **极端整数**：分页参数 `page` 可为任意大正整数，超出数据范围返回 `200` 空页（如上）；`id` 为正整数，任意超出 SQLite 64 位整数范围的正整数按「不存在」处理，查询 / 修改 / 删除均返回 `404 待办事项不存在`；非正整数或非整数字面量返回 `422`。
- **重复查询参数**：`GET /todos` 与 `DELETE /todos` 的查询参数不可同名重复（如 `?status=abc&status=done`、`?status=done&status=all`、`?page=1&page=2`），否则返回 `422` 与 `参数校验失败：查询参数 status 不能重复`，不会按最后一个值静默生效，也不会误删数据。
- **CORS 预检**：允许的来源预检返回 `200` + CORS 响应头；被拒绝的来源预检返回 `400` 的统一 JSON 信封（`msg` 如 `跨域预检请求被拒绝：不允许的来源`），不再是纯文本。
- **响应 `Content-Type`**：`application/json`（无 `charset` 参数）；JSON 内容始终为 UTF-8。

---

## 2. 接口总览

| # | 功能 | 方法与路径 | 说明 |
| --- | --- | --- | --- |
| 1 | 添加一条待办 | `POST /todos` | 新建，默认 `pending`，可带标签 |
| 2 | 查看事项列表 | `GET /todos` | 支持状态、关键字、标签组合筛选，分页 |
| 3 | 概览统计（辅助） | `GET /todos/stats` | 有效事项的数量与标签分布，前端侧栏使用 |
| 4 | 通过 id 查询 | `GET /todos/{id}` | 已删除或不存在返回 404 |
| 5 | 批量设置状态 | `PATCH /todos/status` | 全部有效事项设为 `done` 或 `pending` |
| 6 | 单条设置状态 | `PATCH /todos/{id}/status` | 设为 `done` 或 `pending` |
| 7 | 设置 / 修改 / 清除标签 | `PATCH /todos/{id}/tag` | `tag: null` 或空字符串清除标签 |
| 8 | 删除一条 | `DELETE /todos/{id}` | 逻辑删除 |
| 9 | 批量删除 | `DELETE /todos?status=…` | 删除全部已完成 / 全部待办 / 全部有效事项，逻辑删除 |
| 10 | 健康检查（辅助） | `GET /health` | 部署探活 |

> 提示：FastAPI 的静态路由（`/todos/stats`、`/todos/status`）在实现中先于动态路由 `/todos/{id}` 注册，因此路径不会冲突。

---

## 3. 接口详情

### 3.1 添加一条待办

`POST /todos`

**请求体**

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `title` | string | 是 | 待办内容，去首尾空白后 1–200 字符，不可全为空白 |
| `tag` | string \| null | 否 | 标签，去首尾空白后最长 30 字符；省略、`null`、空串均表示无标签 |

```json
{
  "title": "整理本周读书笔记",
  "tag": "学习"
}
```

**成功响应 `200`**

```json
{
  "code": 200,
  "msg": "success",
  "data": {
    "id": 12,
    "title": "整理本周读书笔记",
    "status": "pending",
    "tag": "学习",
    "is_deleted": 0,
    "created_at": "2026-12-16T15:40:00.123Z",
    "updated_at": "2026-12-16T15:40:00.123Z"
  }
}
```

**校验要点**

- 缺少 `title`、`title` 为空白或全空格、超过 200 字符 → `422`。
- `tag` 超过 30 字符或不是字符串/`null` → `422`。
- `title` 或 `tag` 含孤立代理项（如 `"\ud800"`）→ `422` 中文提示；合法中文与 emoji 正常。详见 1.5。
- 请求体须为合法 JSON；含无法解码的非法字节（如 GBK 字节、非法 UTF-8）→ `400` 中文信封（`请求体必须是 UTF-8 编码的 JSON`）。
- 不允许在创建时指定 `status`、`is_deleted` 等字段 → `422`；新事项始终为 `pending`、未删除。
- 标题和标签两端的空白会被去除；允许不同事项使用相同标题。

```bash
curl -X POST http://127.0.0.1:8000/todos \
  -H 'Content-Type: application/json' \
  -d '{"title":"整理本周读书笔记","tag":"学习"}'
```

---

### 3.2 查看事项列表（全部 / 已完成 / 待办；关键字；标签；分页）

`GET /todos`

所有筛选条件可任意组合，多个条件之间为 **AND** 关系。

**查询参数**

| 参数 | 类型 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `status` | string | `all` | `all` 全部有效事项、`pending` 待办、`done` 已完成；其他值 → `422` |
| `keyword` | string | 无 | 标题关键字，子串匹配，不区分 ASCII 大小写；首尾空白被忽略，空串视为未传；最长 100 字符。`%`、`_` 按普通字符匹配 |
| `tag` | string | 无 | 按标签精确筛选（去首尾空白后完全相等）；空串视为未传；最长 30 字符 |
| `page` | integer | `1` | 页码，≥ 1 |
| `size` | integer | `10` | 每页条数，1–100 |

- 关键字只匹配 `title`，不匹配标签；标签请使用 `tag` 参数精确筛选。
- `keyword` 与 `tag` 同时传入时需同时满足；`status` 也同时生效。
- 已逻辑删除的事项永远不会出现在 `items` 或 `total` 中。
- 排序：`created_at DESC, id DESC`。
- 响应中会回显实际使用的 `page`、`size`（即请求值）。

**请求示例**

```http
GET /todos?status=pending&keyword=读书&tag=学习&page=1&size=10
```

**成功响应 `200`**

```json
{
  "code": 200,
  "msg": "success",
  "data": {
    "items": [
      {
        "id": 12,
        "title": "整理本周读书笔记",
        "status": "pending",
        "tag": "学习",
        "is_deleted": 0,
        "created_at": "2026-12-16T15:40:00.123Z",
        "updated_at": "2026-12-16T15:40:00.123Z"
      }
    ],
    "total": 1,
    "page": 1,
    "size": 10
  }
}
```

**筛选速查**

| 需求 | 请求 |
| --- | --- |
| 所有事项 | `GET /todos` 或 `GET /todos?status=all` |
| 所有已完成 | `GET /todos?status=done` |
| 所有待办 | `GET /todos?status=pending` |
| 关键字查询 | `GET /todos?keyword=读书&page=1&size=10` |
| 按标签筛选 | `GET /todos?tag=学习&page=1&size=10` |
| 组合筛选 | `GET /todos?status=pending&keyword=读书&tag=学习&page=1&size=10` |

**参数错误示例**

- `status=abc` → `422`，提示 `status 只能是 all、pending 或 done`。
- `page=0` / `size=0` / `size=101` / `page=abc` → `422`。
- 同名查询参数重复（如 `?status=abc&status=done`、`?page=1&page=2`）→ `422`，提示 `查询参数 status 不能重复`；不会以后一个值覆盖前一个值。
- 不存在的页码不是错误，返回空 `items`。

---

### 3.3 概览统计（辅助接口）

`GET /todos/stats`

返回全部有效事项的数量、按状态的数量，以及标签分布，供前端侧栏与进度环使用。统计始终基于全部有效事项，不受列表当前筛选条件影响；已删除数据不计入。

**成功响应 `200`**

```json
{
  "code": 200,
  "msg": "success",
  "data": {
    "total": 8,
    "pending": 5,
    "done": 3,
    "tags": [
      { "tag": "学习", "count": 4 },
      { "tag": "生活", "count": 2 },
      { "tag": "紧急", "count": 2 }
    ]
  }
}
```

- `tags` 只包含标签非空的有效事项；按 `count` 降序、`tag` 升序排列；没有带标签的事项时为 `[]`。
- 无标签事项计入 `total`、`pending`、`done`，但不出现在 `tags` 中。

---

### 3.4 通过 id 查询事项

`GET /todos/{id}`

**路径参数**

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `id` | integer | 事项 id，必须为正整数 |

**成功响应 `200`**：`data` 为单个 `Todo`（结构见 1.3）。

**失败响应**

- 记录不存在或已被逻辑删除 → `404`，`msg: 待办事项不存在`。
- `id` 不是正整数（如 `abc`、`0`、`-1`）→ `422`，提示 `参数校验失败：事项 id 必须是正整数` 或类型错误说明。
- 超出 SQLite 64 位整数范围的正整数 id（如 `9223372036854775808`、100 位数字）按不存在处理 → `404 待办事项不存在`，不会 500。

```http
GET /todos/12
```

---

### 3.5 批量设置状态（全部设为已完成 / 全部设为待办）

`PATCH /todos/status`

把 **全部有效（未删除）事项** 的状态统一设为指定值。用于「全部标记为已完成」或「全部恢复为待办」。

**请求体**

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `status` | string | 是 | 只能是 `done` 或 `pending` |

```json
{ "status": "done" }
```

**成功响应 `200`**

```json
{
  "code": 200,
  "msg": "success",
  "data": {
    "status": "done",
    "updated": 5
  }
}
```

- `updated`：本次被更新的有效事项数量。符合条件的全部有效事项都会被写入目标状态与新的 `updated_at`（包含原本已是目标状态的事项），因此它等于当前有效事项总数。
- 不影响已逻辑删除的事项；它们的 `status`、`updated_at`、`is_deleted` 等字段保持原样。
- `status` 缺失、为 `pending`/`done` 以外的值，或出现多余字段 → `422`。
- 没有任何有效事项时返回 `updated: 0`，仍是成功响应。

**对应关系**

| 需求 | 请求体 |
| --- | --- |
| 所有待办事项设为已完成 | `{"status":"done"}` |
| 所有已完成事项设为待办 | `{"status":"pending"}` |

---

### 3.6 单条设置状态（已完成 / 待办）

`PATCH /todos/{id}/status`

**路径参数**：`id`，正整数。

**请求体**：`{ "status": "done" }` 或 `{ "status": "pending" }`，字段规则同 3.5。

**成功响应 `200`**：`data` 为更新后的完整 `Todo`（`status` 为目标值，`updated_at` 已刷新）。

**失败响应**

- 不存在或已逻辑删除 → `404 待办事项不存在`。
- `status` 非法 / 缺失 / 多余字段 → `422`。
- `id` 非正整数 → `422`。
- 超出 64 位范围的正整数 `id` → `404`（同 3.4）。

```http
PATCH /todos/12/status
Content-Type: application/json

{"status":"done"}
```

> 该操作幂等：对已完成事项再次设为 `done` 仍返回成功，状态保持 `done`，`updated_at` 会刷新。

---

### 3.7 为事项打上 / 修改 / 清除标签

`PATCH /todos/{id}/tag`

**路径参数**：`id`，正整数。

**请求体**

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `tag` | string \| null | 是（可为 `null`） | 新标签；去首尾空白后最长 30 字符；`null`、空串或纯空白表示清除标签 |

```json
{ "tag": "紧急" }
```

**成功响应 `200`**：`data` 为更新后的完整 `Todo`。

- 示例：给待办打上标签 `{"tag":"学习"}`；修改为 `{"tag":"紧急"}`；清除标签 `{"tag":null}` 或 `{"tag":""}`。
- 标签为自由文本，不限制在预设列表内；前端会提供 学习 / 生活 / 紧急 / 工作 快捷选项，也支持自定义。
- 也允许给已完成的有效事项修改标签。
- 缺少 `tag` 字段、`tag` 非字符串且非 `null`、超过 30 字符、多余字段 → `422`。
- `tag` 含孤立代理项（如 `"\udfff"`）→ `422 参数校验失败：标签不能包含无效的 Unicode 字符`。
- 不存在或已逻辑删除 → `404 待办事项不存在`。

```http
PATCH /todos/12/tag
Content-Type: application/json

{"tag":"紧急"}
```

---

### 3.8 删除一条事项（逻辑删除）

`DELETE /todos/{id}`

**路径参数**：`id`，正整数。

**成功响应 `200`**

```json
{
  "code": 200,
  "msg": "success",
  "data": {
    "id": 12,
    "deleted": 1
  }
}
```

- 仅把该记录的 `is_deleted` 置为 `1`、刷新 `updated_at`；数据库行仍然存在，原始 `title`、`status`、`tag`、`created_at` 保留。
- 删除后：`GET /todos/{id}` → `404`；`GET /todos` 及其筛选/分页/统计中不再出现；对其 `PATCH .../status`、`PATCH .../tag`、再次 `DELETE` → `404`。
- 不存在或已被逻辑删除 → `404 待办事项不存在`。
- `id` 非正整数 → `422`。

---

### 3.9 批量删除（所有已完成 / 所有待办 / 所有事项，逻辑删除）

`DELETE /todos?status=done|pending|all`

**查询参数**

| 参数 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `status` | string | 是 | `done` 删除全部已完成；`pending` 删除全部待办；`all` 删除全部有效事项。必须显式传入，避免误删 |

**成功响应 `200`**

```json
{
  "code": 200,
  "msg": "success",
  "data": {
    "status": "done",
    "deleted": 3
  }
}
```

- `deleted`：本次被置为已删除的有效事项数量；只统计本次从未删除变为已删除的记录。
- 只对 `is_deleted = 0` 且状态匹配（`all` 时全部有效）的事项执行逻辑删除；已删除记录完全不受影响（`is_deleted` 与 `updated_at` 均不变）。
- 没有符合条件的有效事项时返回 `deleted: 0`，仍是成功响应。
- 缺少 `status`、值为 `all`/`done`/`pending` 之外的值、多余查询参数 → `422`。
- 同名查询参数重复（如 `?status=done&status=all`）→ `422 参数校验失败：查询参数 status 不能重复`，不会执行任何删除。详见 1.5。
- 成功后这些事项的数据库行仍然保留，`is_deleted = 1`。

**请求示例**

```http
DELETE /todos?status=done
DELETE /todos?status=pending
DELETE /todos?status=all
```

---

### 3.10 健康检查（辅助接口）

`GET /health`

```json
{
  "code": 200,
  "msg": "success",
  "data": { "status": "ok" }
}
```

用于部署探活与测试脚本等待服务就绪。该接口会检查数据库可访问性。

---

## 4. 逻辑删除行为矩阵

| 操作 \ 记录状态 | 有效（`is_deleted=0`） | 已逻辑删除（`is_deleted=1`） |
| --- | --- | --- |
| `GET /todos`、`GET /todos/stats` | 返回 / 统计 | 不返回 / 不统计 |
| `GET /todos/{id}` | 返回记录 | `404` |
| `PATCH /todos/{id}/status` | 更新并返回 | `404`，数据库不变 |
| `PATCH /todos/{id}/tag` | 更新并返回 | `404`，数据库不变 |
| `PATCH /todos/status` | 全部更新 | 不变 |
| `DELETE /todos/{id}` | 置 `is_deleted=1`，返回 1 | `404`，不变 |
| `DELETE /todos?status=…` | 匹配的全部置 `is_deleted=1` | 不变，不计入 `deleted` |

---

## 5. 快速自测

部署完成后，在项目根目录执行：

```bash
.venv/bin/python scripts/api_test.py
```

脚本会在项目内使用独立的临时 SQLite 数据库自动启动一个测试服务，覆盖全部接口、分页、组合筛选、参数校验、逻辑删除及批量操作不影响已删除记录等场景，结束后自动清理。加 `--base-url` 可改为测试已运行的实例（详见 README）。

也可以打开 <http://127.0.0.1:8000/docs>，在 Swagger UI 中逐项调用。
