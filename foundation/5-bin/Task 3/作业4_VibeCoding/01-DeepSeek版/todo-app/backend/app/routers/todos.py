"""待办事项路由：全部 10 个业务接口（含概览统计）。

路由注册顺序遵循 docs/API.md：静态路径 ``/todos/stats``、``/todos/status`` 先于
动态路径 ``/todos/{id}``，避免 ``stats`` 被当作 id 解析。
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Path, Query, Request
from pydantic import BeforeValidator
from sqlalchemy import case, func, select, update
from sqlalchemy.orm import Session

from ..database import get_db
from ..errors import ApiException, todo_not_found
from ..models import Todo
from ..openapi import (
    BATCH_DELETE_VALUE,
    BATCH_STATUS_VALUE,
    DELETE_ONE_VALUE,
    STATS_VALUE,
    TODO_DONE_VALUE,
    TODO_LIST_VALUE,
    TODO_SUCCESS_VALUE,
    TODO_TAGGED_VALUE,
    error_responses,
    operation_examples,
    validation_examples,
)
from ..schemas import (
    BatchDeleteData,
    BatchDeleteResponse,
    BulkDeleteQuery,
    BatchStatusData,
    BatchStatusResponse,
    DeleteOneData,
    DeleteResponse,
    StatsData,
    StatsResponse,
    StatusUpdate,
    TagCount,
    TagUpdate,
    TodoCreate,
    TodoListData,
    TodoListQuery,
    TodoListResponse,
    TodoOut,
    TodoResponse,
    parse_path_id,
)
from ..utils import SQLITE_INT_MAX, next_timestamp, sanitize_text, utc_now_iso

router = APIRouter(prefix="/todos", tags=["待办事项"])

# 路径参数 id：必须是正整数字面量（拒绝 abc / 1.0 / 0 / -1），并在 OpenAPI 中保持 integer 类型
TodoId = Annotated[
    int,
    Path(ge=1, description="事项 id，必须为正整数（≥ 1）", examples=[12]),
    # 注意：BeforeValidator 必须放在 Path 之后，否则 OpenAPI 约束会退化为非标准的 "ge" 字段
    BeforeValidator(parse_path_id),
]


def _get_active_todo(db: Session, todo_id: int) -> Todo:
    """按 id 读取未删除事项；不存在或已逻辑删除统一抛 404。

    超出 SQLite int64 的正整数 id 不会命中任何行（也不可能存在），直接 404，
    不把越界整数绑定给 SQLite，避免 OverflowError → 500。
    """
    if todo_id > SQLITE_INT_MAX:
        raise todo_not_found()
    todo = db.scalar(select(Todo).where(Todo.id == todo_id, Todo.is_deleted == 0))
    if todo is None:
        raise todo_not_found()
    return todo


def reject_duplicate_query_params(request: Request) -> None:
    """拒绝同名重复的查询参数（GET /todos、DELETE /todos）。

    ``?status=done&status=all`` 这类请求在默认解析下只会取最后一个值，批量删除时可能误删；
    这里在进入业务处理前统一返回 422。错误格式与其它参数校验一致：
    ``{"code": 422, "msg": "参数校验失败：查询参数 status 不能重复", "data": {"errors": [...]}}``。
    """
    counts: dict[str, int] = {}
    for key, _value in request.query_params.multi_items():
        counts[key] = counts.get(key, 0) + 1

    errors: list[dict[str, str]] = []
    for key, count in counts.items():
        if count <= 1:
            continue
        safe_key = sanitize_text(key)
        errors.append(
            {
                "field": safe_key,
                "message": f"查询参数 {safe_key} 不能重复",
                "type": "value_error",
            }
        )
    if errors:
        msg = "参数校验失败：" + "；".join(item["message"] for item in errors)
        raise ApiException(422, msg, {"errors": errors})


# ---------------------------------------------------------------------------
# 静态路径优先注册：/todos/stats（GET）、/todos/status（PATCH）
# ---------------------------------------------------------------------------


@router.get(
    "/stats",
    response_model=StatsResponse,
    response_description="概览统计数据",
    summary="概览统计（辅助接口）",
    description=(
        "返回全部**有效**事项的总数、按状态的数量以及标签分布，供前端侧栏与进度环使用。\n\n"
        "- 统计始终基于全部有效事项（`is_deleted = 0`），不受列表筛选条件影响；已删除数据不计入。\n"
        "- `tags` 只包含标签非空的有效事项，按 `count` 降序、`tag` 升序排列；没有带标签的事项时为 `[]`。\n"
        "- 无标签事项计入 `total`、`pending`、`done`，但不出现在 `tags` 中。"
    ),
    operation_id="get_todo_stats",
    responses=error_responses(405, 500),
    openapi_extra=operation_examples("get_todo_stats", STATS_VALUE, success_summary="概览统计成功"),
)
def get_todo_stats(db: Session = Depends(get_db)) -> StatsResponse:
    active = Todo.is_deleted == 0

    total = db.scalar(select(func.count(Todo.id)).where(active)) or 0
    pending = db.scalar(select(func.count(Todo.id)).where(active, Todo.status == "pending")) or 0
    done = db.scalar(select(func.count(Todo.id)).where(active, Todo.status == "done")) or 0

    tag_rows = db.execute(
        select(Todo.tag, func.count(Todo.id))
        .where(active, Todo.tag.is_not(None), Todo.tag != "")
        .group_by(Todo.tag)
        .order_by(func.count(Todo.id).desc(), Todo.tag.asc())
    ).all()
    tags = [TagCount(tag=str(row[0]), count=int(row[1])) for row in tag_rows]

    return StatsResponse(
        data=StatsData(total=int(total), pending=int(pending), done=int(done), tags=tags)
    )


@router.patch(
    "/status",
    response_model=BatchStatusResponse,
    response_description="批量设置状态的结果（目标状态与本次更新数量）",
    summary="批量设置状态（全部设为已完成 / 全部设为待办）",
    description=(
        "把**全部有效（未删除）事项**的状态统一设为指定值，用于「全部标记为已完成」或「全部恢复为待办」。\n\n"
        "- 请求体只允许 `status` 字段，且只能是 `done` 或 `pending`；缺失、非法值或多余字段返回 `422`。\n"
        "- 请求体必须是 UTF-8 编码的 JSON，否则返回 `400`（`msg: 请求体必须是 UTF-8 编码的 JSON`）。\n"
        "- `updated` 等于当前有效事项总数：符合条件的全部有效事项都会被写入目标状态与新的 `updated_at`"
        "（包含原本已是目标状态的事项）；没有有效事项时返回 `updated: 0` 且仍为成功响应。\n"
        "- **不会改动已逻辑删除的事项**：其 `status`、`tag`、`updated_at`、`is_deleted` 等字段保持原样。"
    ),
    operation_id="batch_update_todo_status",
    responses=error_responses(400, 405, 422, 500),
    openapi_extra=operation_examples(
        "batch_update_todo_status",
        BATCH_STATUS_VALUE,
        success_summary="全部有效事项已设为目标状态",
        bad_request=True,
        validation_examples=validation_examples("invalid_status_body", "missing_status_body", "extra_field"),
        request_examples={
            "all_done": {"summary": "全部设为已完成", "value": {"status": "done"}},
            "all_pending": {"summary": "全部恢复为待办", "value": {"status": "pending"}},
        },
    ),
)
def batch_update_todo_status(
    payload: StatusUpdate,
    db: Session = Depends(get_db),
) -> BatchStatusResponse:
    target = payload.status
    active = Todo.is_deleted == 0

    # 取有效事项的旧 updated_at，计算一个严格大于所有旧值的新时间戳
    previous = db.scalars(select(Todo.updated_at).where(active)).all()
    new_ts = next_timestamp(utc_now_iso(), previous)

    result = db.execute(
        update(Todo)
        .where(active)
        # 极端并发交错下，批量开始后才插入的新行 created_at 可能晚于预先算出的 new_ts；
        # 用 GREATEST 语义保证 updated_at 永不早于 created_at（正常行仍写入 new_ts）。
        .values(
            status=target,
            updated_at=case((Todo.created_at > new_ts, Todo.created_at), else_=new_ts),
        )
        .execution_options(synchronize_session=False)
    )
    updated = int(result.rowcount or 0)
    db.commit()

    return BatchStatusResponse(data=BatchStatusData(status=target, updated=updated))


# ---------------------------------------------------------------------------
# 集合路径：/todos（GET 列表、POST 创建、DELETE 批量删除）
# ---------------------------------------------------------------------------


@router.get(
    "",
    response_model=TodoListResponse,
    response_description="分页后的待办列表与总数",
    summary="查看事项列表（全部 / 已完成 / 待办；关键字；标签；分页）",
    description=(
        "查看未删除的待办事项，支持状态、标题关键字、标签筛选与分页；所有筛选条件可任意组合，多个条件之间为 **AND** 关系。\n\n"
        "- `status`：`all`（默认，全部有效事项）/ `pending`（待办）/ `done`（已完成）；其他值返回 `422`。\n"
        "- `keyword`：标题关键字，子串匹配、**不区分 ASCII 大小写**，只匹配 `title` 不匹配标签；首尾空白被忽略，"
        "空串视为未传；最长 100 个字符；`%`、`_` 按普通字符匹配。\n"
        "- `tag`：按标签**精确**筛选（去首尾空白后完全相等）；空串视为未传；最长 30 个字符。\n"
        "- `page`：页码，必须为整数且 ≥ 1，默认 1；超过最后一页仍返回 `200`，`items` 为 `[]`，`total` 为真实总数"
        "（极端超大页码如 `10^100` 同理，不会 500）。\n"
        "- `size`：每页条数，必须为 1–100 的整数，默认 10。\n"
        "- 已逻辑删除的事项永远不会出现在 `items` 或 `total` 中；排序为 `created_at DESC, id DESC`（稳定排序）。\n"
        "- 响应回显实际使用的 `page`、`size`；未声明的查询参数返回 `422`。\n"
        "- 同名查询参数只能出现一次（如 `?status=abc&status=done`、`?page=1&page=2`），重复时返回 `422`"
        "（`msg` 形如 `参数校验失败：查询参数 status 不能重复`），不会按最后一个值静默生效。"
    ),
    operation_id="list_todos",
    dependencies=[Depends(reject_duplicate_query_params)],
    responses=error_responses(405, 422, 500),
    openapi_extra=operation_examples(
        "list_todos",
        TODO_LIST_VALUE,
        success_summary="分页列表",
        validation_examples=validation_examples(
            "invalid_status_query", "invalid_page", "invalid_size", "extra_query", "duplicate_status_query"
        ),
    ),
)
def list_todos(
    query: Annotated[TodoListQuery, Query()],
    db: Session = Depends(get_db),
) -> TodoListResponse:
    conditions: list[Any] = [Todo.is_deleted == 0]
    if query.status != "all":
        conditions.append(Todo.status == query.status)
    if query.keyword:
        # icontains(autoescape=True)：ASCII 不区分大小写，且 % / _ / 转义符均按字面量匹配
        conditions.append(Todo.title.icontains(query.keyword, autoescape=True))
    if query.tag is not None:
        conditions.append(Todo.tag == query.tag)

    total = int(db.scalar(select(func.count(Todo.id)).where(*conditions)) or 0)
    offset = (query.page - 1) * query.size
    rows: list[Todo] = []
    # 仅当偏移量落在有效数据范围内才查询：既避免无意义查询，也避免超大 page 计算出的 offset
    # 超出 SQLite int64 绑定范围（OverflowError → 500）；offset < total 同时保证其一定在安全范围内。
    # 对于 page=9223372036854775807 / 10^100 等极端页码：items=[]、total 真实、page/size 原样回显。
    if offset < total:
        rows = list(
            db.scalars(
                select(Todo)
                .where(*conditions)
                .order_by(Todo.created_at.desc(), Todo.id.desc())
                .limit(query.size)
                .offset(offset)
            ).all()
        )

    data = TodoListData(
        items=[TodoOut.model_validate(row) for row in rows],
        total=total,
        page=query.page,
        size=query.size,
    )
    return TodoListResponse(data=data)


@router.post(
    "",
    response_model=TodoResponse,
    response_description="创建成功，返回新建的待办事项（HTTP 200，code 200）",
    summary="添加一条待办",
    description=(
        "新建一条待办事项，新事项始终为 `pending`、未删除（`is_deleted = 0`），`created_at` 与 `updated_at` 相同。\n\n"
        "- `title`：必填字符串，去首尾空白后长度 1–200 个字符，不可全为空白；两端空白会被自动去除。\n"
        "- `tag`：可选字符串或 `null`；去首尾空白后最长 30 个字符；省略、`null`、空串或纯空白均归一为 `null`。\n"
        "- 不允许传入 `status`、`is_deleted`、`id` 等未声明字段（含拼写错误字段），否则返回 `422`。\n"
        "- 请求体必须是 UTF-8 编码的 JSON，非法字节 / 非 UTF-8 编码（如 `charset=gbk`）返回 `400`；`title`、`tag` "
        "不得包含无效 Unicode（孤立代理项 `U+D800–U+DFFF`），否则返回 `422`。\n"
        "- 允许不同事项使用相同标题；创建成功返回 HTTP `200`（`code: 200`），新记录在 `data` 中返回。"
    ),
    operation_id="create_todo",
    responses=error_responses(400, 405, 422, 500),
    openapi_extra=operation_examples(
        "create_todo",
        TODO_SUCCESS_VALUE,
        success_summary="创建成功（HTTP 200）",
        bad_request=True,
        validation_examples=validation_examples(
            "empty_title", "title_too_long", "invalid_tag", "invalid_unicode_title", "extra_status_field"
        ),
        request_examples={
            "with_tag": {"summary": "带标签的新待办", "value": {"title": "整理本周读书笔记", "tag": "学习"}},
            "without_tag": {"summary": "不带标签的新待办", "value": {"title": "给绿植浇水"}},
            "blank_tag": {"summary": "空标签归一为 null", "value": {"title": "预约牙医", "tag": "   "}},
        },
    ),
)
def create_todo(
    payload: TodoCreate,
    db: Session = Depends(get_db),
) -> TodoResponse:
    now = utc_now_iso()
    todo = Todo(
        title=payload.title,
        status="pending",
        tag=payload.tag,
        is_deleted=0,
        created_at=now,
        updated_at=now,
    )
    db.add(todo)
    db.commit()
    db.refresh(todo)
    return TodoResponse(data=TodoOut.model_validate(todo))


@router.delete(
    "",
    response_model=BatchDeleteResponse,
    response_description="批量逻辑删除的结果（删除范围与本次删除数量）",
    summary="批量删除（全部已完成 / 全部待办 / 全部有效事项，逻辑删除）",
    description=(
        "按状态批量**逻辑删除**事项：`status=done` 删除全部已完成、`status=pending` 删除全部待办、`status=all` 删除全部有效事项。\n\n"
        "- `status` 查询参数**必填**，必须显式传入以避免误删；缺失、取值为 `all`/`done`/`pending` 之外的值、"
        "或出现多余查询参数均返回 `422`。\n"
        "- 同名查询参数重复（如 `?status=done&status=all`）返回 `422`（`msg` 形如 `参数校验失败：查询参数 status 不能重复`），"
        "**不会执行任何删除**，避免按最后一个值误删。\n"
        "- 只把 `is_deleted = 0` 且状态匹配（`all` 时为全部有效）的事项置为 `is_deleted = 1` 并刷新 `updated_at`；"
        "数据库行与 `title`、`status`、`tag`、`created_at` 等原始数据保留。\n"
        "- **已删除记录完全不受影响**：`is_deleted`、`updated_at` 等字段不变，也不计入 `deleted`。\n"
        "- `deleted` 为本次从未删除变为已删除的有效事项数量；没有符合条件的有效事项时返回 `deleted: 0`，仍是成功响应。"
    ),
    operation_id="batch_delete_todos",
    dependencies=[Depends(reject_duplicate_query_params)],
    responses=error_responses(405, 422, 500),
    openapi_extra=operation_examples(
        "batch_delete_todos",
        BATCH_DELETE_VALUE,
        success_summary="批量逻辑删除成功",
        validation_examples=validation_examples(
            "missing_status_query", "invalid_status_query", "extra_query", "duplicate_status_query"
        ),
    ),
)
def batch_delete_todos(
    query: Annotated[BulkDeleteQuery, Query()],
    db: Session = Depends(get_db),
) -> BatchDeleteResponse:
    target = query.status
    conditions: list[Any] = [Todo.is_deleted == 0]
    if target != "all":
        conditions.append(Todo.status == target)

    previous = db.scalars(select(Todo.updated_at).where(*conditions)).all()
    new_ts = next_timestamp(utc_now_iso(), previous)

    result = db.execute(
        update(Todo)
        .where(*conditions)
        .values(
            is_deleted=1,
            updated_at=case((Todo.created_at > new_ts, Todo.created_at), else_=new_ts),
        )
        .execution_options(synchronize_session=False)
    )
    deleted = int(result.rowcount or 0)
    db.commit()

    return BatchDeleteResponse(data=BatchDeleteData(status=target, deleted=deleted))


# ---------------------------------------------------------------------------
# 动态路径：/todos/{id} 及其子资源（必须在静态路径之后注册）
# ---------------------------------------------------------------------------


@router.get(
    "/{id}",
    response_model=TodoResponse,
    response_description="单个待办事项",
    summary="通过 id 查询事项",
    description=(
        "按 id 查询单条未删除的待办事项。\n\n"
        "- 记录不存在或已被逻辑删除 → `404`，`msg: 待办事项不存在`。\n"
        "- 超出 SQLite int64 的正整数 id（如 `9223372036854775808`、`10^100`）同样返回 `404 待办事项不存在`，不会 500。\n"
        "- `id` 不是正整数（如 `abc`、`1.0`、`0`、`-1`）→ `422`，提示 `参数校验失败：事项 id 必须是正整数`。"
    ),
    operation_id="get_todo",
    responses=error_responses(404, 405, 422, 500),
    openapi_extra=operation_examples(
        "get_todo",
        TODO_SUCCESS_VALUE,
        success_summary="查询成功",
        not_found=True,
        validation_examples=validation_examples("invalid_id"),
    ),
)
def get_todo(id: TodoId, db: Session = Depends(get_db)) -> TodoResponse:
    todo = _get_active_todo(db, id)
    return TodoResponse(data=TodoOut.model_validate(todo))


@router.patch(
    "/{id}/status",
    response_model=TodoResponse,
    response_description="更新后的完整待办事项（status 为目标值，updated_at 已刷新）",
    summary="单条设置状态（已完成 / 待办）",
    description=(
        "把指定有效事项的状态设为 `done`（已完成）或 `pending`（待办），返回更新后的完整 `Todo`。\n\n"
        "- 请求体只允许 `status` 字段，且只能是 `done` / `pending`；缺失、非法值或多余字段返回 `422`。\n"
        "- 请求体必须是 UTF-8 编码的 JSON，否则返回 `400`（`msg: 请求体必须是 UTF-8 编码的 JSON`）。\n"
        "- 操作**幂等**：对已完成事项再次设为 `done` 仍返回成功，状态保持 `done`，`updated_at` 会刷新。\n"
        "- 不存在、已逻辑删除或 id 超出 SQLite int64 范围 → `404 待办事项不存在`；`id` 非正整数 → `422`。"
    ),
    operation_id="update_todo_status",
    responses=error_responses(400, 404, 405, 422, 500),
    openapi_extra=operation_examples(
        "update_todo_status",
        TODO_DONE_VALUE,
        success_summary="状态更新成功",
        not_found=True,
        bad_request=True,
        validation_examples=validation_examples(
            "invalid_status_body", "missing_status_body", "invalid_id", "extra_field"
        ),
        request_examples={
            "mark_done": {"summary": "设为已完成", "value": {"status": "done"}},
            "mark_pending": {"summary": "设为待办", "value": {"status": "pending"}},
        },
    ),
)
def update_todo_status(
    id: TodoId,
    payload: StatusUpdate,
    db: Session = Depends(get_db),
) -> TodoResponse:
    todo = _get_active_todo(db, id)
    new_ts = next_timestamp(utc_now_iso(), [todo.updated_at])
    # 带 is_deleted = 0 条件的原子更新：若并发 DELETE 已提交，rowcount=0 → 404，
    # 不会在「读到有效行」之后又改写一条已删除的记录。
    result = db.execute(
        update(Todo)
        .where(Todo.id == id, Todo.is_deleted == 0)
        .values(status=payload.status, updated_at=new_ts)
        .execution_options(synchronize_session=False)
    )
    if result.rowcount != 1:
        db.rollback()
        raise todo_not_found()
    db.commit()
    todo.status = payload.status
    todo.updated_at = new_ts
    return TodoResponse(data=TodoOut.model_validate(todo))


@router.patch(
    "/{id}/tag",
    response_model=TodoResponse,
    response_description="更新后的完整待办事项（tag 为归一后的新标签或 null）",
    summary="设置 / 修改 / 清除标签",
    description=(
        "为指定有效事项打上、修改或清除标签，返回更新后的完整 `Todo`；也允许给已完成的有效事项修改标签。\n\n"
        "- `tag` 字段**必填但可为 `null`**：传 `{\"tag\": \"紧急\"}` 设置/修改；传 `{\"tag\": null}`、`{\"tag\": \"\"}` "
        "或纯空白表示清除标签（归一为 `null`）。\n"
        "- 去首尾空白后最长 30 个字符；标签为自由文本，不限制在预设列表内。\n"
        "- 缺少 `tag` 字段、非字符串且非 `null`、超过 30 个字符、含无效 Unicode（孤立代理项）、或出现多余字段 → `422`。\n"
        "- 请求体必须是 UTF-8 编码的 JSON，否则返回 `400`（`msg: 请求体必须是 UTF-8 编码的 JSON`）。\n"
        "- 不存在、已逻辑删除或 id 超出 SQLite int64 范围 → `404 待办事项不存在`；`id` 非正整数 → `422`。"
    ),
    operation_id="update_todo_tag",
    responses=error_responses(400, 404, 405, 422, 500),
    openapi_extra=operation_examples(
        "update_todo_tag",
        TODO_TAGGED_VALUE,
        success_summary="标签更新成功",
        not_found=True,
        bad_request=True,
        validation_examples=validation_examples(
            "missing_tag_body", "invalid_unicode_tag", "invalid_id", "extra_field"
        ),
        request_examples={
            "set_tag": {"summary": "设置 / 修改标签", "value": {"tag": "紧急"}},
            "clear_tag_null": {"summary": "用 null 清除标签", "value": {"tag": None}},
            "clear_tag_empty": {"summary": "用空串清除标签", "value": {"tag": ""}},
        },
    ),
)
def update_todo_tag(
    id: TodoId,
    payload: TagUpdate,
    db: Session = Depends(get_db),
) -> TodoResponse:
    todo = _get_active_todo(db, id)
    new_ts = next_timestamp(utc_now_iso(), [todo.updated_at])
    # 与单条状态更新同理：用 is_deleted = 0 的条件更新封住「读后被并发删除」的窗口。
    result = db.execute(
        update(Todo)
        .where(Todo.id == id, Todo.is_deleted == 0)
        .values(tag=payload.tag, updated_at=new_ts)  # payload.tag 已归一：空串/纯空白 → None
        .execution_options(synchronize_session=False)
    )
    if result.rowcount != 1:
        db.rollback()
        raise todo_not_found()
    db.commit()
    todo.tag = payload.tag
    todo.updated_at = new_ts
    return TodoResponse(data=TodoOut.model_validate(todo))


@router.delete(
    "/{id}",
    response_model=DeleteResponse,
    response_description="逻辑删除成功：返回被删除事项的 id 与 deleted=1",
    summary="删除一条事项（逻辑删除）",
    description=(
        "对指定有效事项执行**逻辑删除**：只把 `is_deleted` 置为 `1`、刷新 `updated_at`；"
        "数据库行仍保留，原始 `title`、`status`、`tag`、`created_at` 不变。\n\n"
        "- 成功返回 `{\"id\": 12, \"deleted\": 1}`，HTTP `200`。\n"
        "- 删除后：`GET /todos/{id}` → `404`；列表、筛选、分页、统计中不再出现；对其 `PATCH .../status`、"
        "`PATCH .../tag`、再次 `DELETE` → `404 待办事项不存在`。\n"
        "- 不存在、已被逻辑删除或 id 超出 SQLite int64 范围 → `404 待办事项不存在`；`id` 非正整数 → `422`。"
    ),
    operation_id="delete_todo",
    responses=error_responses(404, 405, 422, 500),
    openapi_extra=operation_examples(
        "delete_todo",
        DELETE_ONE_VALUE,
        success_summary="逻辑删除成功",
        not_found=True,
        validation_examples=validation_examples("invalid_id"),
    ),
)
def delete_todo(id: TodoId, db: Session = Depends(get_db)) -> DeleteResponse:
    todo = _get_active_todo(db, id)
    new_ts = next_timestamp(utc_now_iso(), [todo.updated_at])
    # 带 is_deleted = 0 条件的原子更新：并发重复删除时只有一个请求能成功
    result = db.execute(
        update(Todo)
        .where(Todo.id == id, Todo.is_deleted == 0)
        .values(is_deleted=1, updated_at=new_ts)
        .execution_options(synchronize_session=False)
    )
    if result.rowcount != 1:
        db.rollback()
        raise todo_not_found()
    db.commit()
    return DeleteResponse(data=DeleteOneData(id=id, deleted=1))
