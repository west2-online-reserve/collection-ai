"""通用工具：UTC 毫秒时间戳、updated_at 单调刷新、孤立代理项检测与 SQLite 整数边界。"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timedelta, timezone

_TS_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"

#: SQLite INTEGER 可表示的最大值（有符号 64 位）。超出该值的正整数 id 直接按 404 处理，
#: 避免把超出 int64 的参数绑定给 SQLite 时抛 OverflowError → 500。
SQLITE_INT_MAX = 2**63 - 1


def has_lone_surrogate(text: str) -> bool:
    """判断字符串是否含未配对的 UTF-16 代理项（U+D800–U+DFFF）。

    合法 JSON 可以用 ``\\ud800`` 这样的转义表示孤立代理项，Python 的 json 解析器会原样保留；
    这类字符串无法编码为 UTF-8，写入 SQLite 会抛 UnicodeEncodeError（500）。
    合法的代理对（如 ``\\ud83d\\ude00`` → 😀）会被解码为单个非 BMP 字符，不受影响。
    """
    return any(0xD800 <= ord(char) <= 0xDFFF for char in text)


def sanitize_text(text: str) -> str:
    """把孤立代理项替换为 U+FFFD，避免错误信息 / JSON 响应编码失败（仅用于非业务数据的展示文本）。"""
    if not has_lone_surrogate(text):
        return text
    return "".join("\ufffd" if 0xD800 <= ord(char) <= 0xDFFF else char for char in text)


def format_timestamp(moment: datetime) -> str:
    """格式化为 UTC ISO8601 毫秒字符串，以 Z 结尾。"""
    utc_moment = moment.astimezone(timezone.utc)
    return utc_moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{utc_moment.microsecond // 1000:03d}Z"


def utc_now_iso() -> str:
    """当前 UTC 时间（毫秒精度）。"""
    return format_timestamp(datetime.now(timezone.utc))


def add_milliseconds(timestamp: str, milliseconds: int = 1) -> str:
    """给 ISO8601 毫秒时间戳加上若干毫秒。"""
    moment = datetime.strptime(timestamp, _TS_FORMAT).replace(tzinfo=timezone.utc)
    return format_timestamp(moment + timedelta(milliseconds=milliseconds))


def next_timestamp(now: str, previous_values: Iterable[str | None] = ()) -> str:
    """生成严格大于所有旧值的时间戳，用于刷新 ``updated_at``。

    「更新」语义要求 ``updated_at`` 真的发生变化；但同一毫秒内的连续写入
    会让 ``now`` 与旧值相等。这里在必要时把新时间在旧值基础上 +1ms，
    保证每次修改（含幂等操作）都能观察到新的 ``updated_at``，且时间仍单调递增。
    """
    previous = max((value for value in previous_values if value), default=None)
    if previous is not None and previous >= now:
        return add_milliseconds(previous, 1)
    return now
