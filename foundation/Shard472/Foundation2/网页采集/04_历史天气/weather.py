"""历史天气实战 | F5 跑离线自测，只在临时目录写虚构数据。改三个 pass 和一道笔记题。
依赖 requests。完成后显式传 --live --output 新目录 才会发一次 GET，禁用跳转，不自动重试。
先存 response.json，再生成 hourly.csv、daily.csv。--replay 原始JSON路径 --output 新目录 可离线重做。
"""
import argparse
import ast
import csv
import inspect
import json
import tempfile
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from typing import TypedDict
from unittest.mock import patch

import requests

URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY = ["temperature_2m", "relative_humidity_2m", "apparent_temperature",
          "precipitation", "weather_code", "cloud_cover", "wind_speed_10m",
          "wind_direction_10m", "shortwave_radiation_instant", "is_day"]
DAILY = ["temperature_2m_mean", "temperature_2m_max", "temperature_2m_min",
         "precipitation_sum", "sunshine_duration"]
Cell = str | int | float | None
# 每列一个列表。time 是时间字符串，其他列是数值或 None。
Block = dict[str, list[Cell]]
Params = dict[str, str | float]


class Weather(TypedDict):
    hourly: Block
    daily: Block


# 动手 1 | 3 项。由 download 调用，返回七个查询参数，不联网。
# latitude=26.05942，longitude=119.198，start_date 和 end_date 覆盖 2024 全年，日期格式 YYYY-MM-DD。
# timezone 使用 Asia/Shanghai。hourly 和 daily 分别把上面的两个列表转成逗号分隔的字符串。
# 示例：",".join(["red", "blue"]) 得到 "red,blue" (str)，不要拼空格。
# 用途：构造历史天气请求参数，返回一个字典。
def build_params() -> Params:
    return {
        "latitude": 26.05942,
        "longitude": 119.198,
        "start_date":"2024-01-01",
        "end_date":"2024-12-31",
        "timezone":"Asia/Shanghai",
        "hourly":",".join(HOURLY),
        "daily":",".join(DAILY),
    }


# 动手 2 | 3 项。由 main 调用。URL 是接口地址，参数调用动手 1 获取。
# 只调一次 requests.get，传 params、timeout=60、allow_redirects=False。不要在里面循环。
# 先检查 response.raise_for_status()，再 return 解析结果。这里的接口只返回 JSON。
# 示例：响应正文 '{"hourly": {}, "daily": {}}' → 含两个键的字典。错误状态交给上层。
# 用途：通过一次 GET 同时获取小时和每日数据，返回解析后的字典。
def download() -> Weather:
    response = requests.get(
        URL,
        params = build_params(),
        timeout = 60,
        allow_redirects = False
    )
    response.raise_for_status()
    return response.json()


# 动手 3 | 3 项。由 export 调用两次。block 是 data["hourly"] 或 data["daily"]。
# fields 只含变量名，不含 time。返回 list[dict]，每行包含 time 和所有指定列。
# 输入 {"time":["08","09"],"rain":[0,None]}, ["rain"] → 第1轮 i=0 → {"time":"08","rain":0}
# 最终 [{"time":"08","rain":0},{"time":"09","rain":None}]。不丢零值，不过滤 None。
# 外层按时间下标循环，每轮新建一个字典。内层按列名取同一位置的值。无需改列名。
# 例：prices = {"苹果":[6,7]}，name="苹果"，prices[name][1] 得到 7。
# 用途：将一组按列存储的数据转成按时间排列的 CSV 行。
def make_rows(block: Block, fields: list[str]) -> list[dict[str, Cell]]:
    rows = []
    for i in range(len(block["time"])):
        row = {"time": block["time"][i]}

        for field in fields:
            row[field] = block[field][i]

        rows.append(row)
    return rows

# 笔记题 | export 调用两次 make_rows，为什么仍然只请求一次？
# 如果已经拿到数据，导出时报错，你会用哪个文件和选项重做，避免重复请求？
# 我的回答：
# 使用之前保存的 response.json 文件，通过 --replay 指定文件路径，程序会直接读取本地 JSON 数据并重新导出 CSV，跳过 download()，因此不会再次发送网络请求。


# -------------------- 下方已经写好 --------------------
# 用途：检查列长和时间轴，分别写两张新表，返回各表的行数与缺失值个数。
def export(data: Weather, folder: Path, annual: bool = True) -> dict[str, tuple[int, int]]:
    stats = {}
    for key, fields in (("hourly", HOURLY), ("daily", DAILY)):
        block = data[key]
        times = block["time"]
        if not times or any(len(block[name]) != len(times) for name in fields):
            raise ValueError(f"{key} 缺列或长度不一致")
        if annual:
            hours = 1 if key == "hourly" else 24
            fmt = "%Y-%m-%dT%H:%M" if hours == 1 else "%Y-%m-%d"
            expected = [(datetime(2024, 1, 1) + timedelta(hours=i)).strftime(fmt)
                        for i in range(0, 8784, hours)]
            if times != expected:
                raise ValueError(f"{key} 时间轴不符合 2024 全年要求")
        rows = make_rows(block, fields)
        if len(rows) != len(times):
            raise ValueError("导出行数与时间轴不符")
        names = ["time"] + fields
        header = ["cloud_cover_total" if n == "cloud_cover" else n for n in names]
        with (folder / f"{key}.csv").open("x", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            for row in rows:
                writer.writerow([row[n] for n in names])
        stats[key] = len(rows), sum(v is None for row in rows for v in row.values())
    return stats


# 用途：生成虚构的两小时和一天数据，供离线联测使用。
def sample() -> Weather:
    hourly: Block = {"time": ["08", "09"]}
    daily: Block = {"time": ["今天"]}
    for i, field in enumerate(HOURLY):
        hourly[field] = [i, i + 10]
    for i, field in enumerate(DAILY):
        daily[field] = [i + 20]
    return {"hourly": hourly, "daily": daily}


# 用途：提供自测的独立参数基准。
def expected_params() -> Params:
    return dict(latitude=26.05942, longitude=119.198, timezone="Asia/Shanghai",
                start_date="2024-01-01", end_date="2024-12-31",
                hourly=",".join(HOURLY), daily=",".join(DAILY))


# 用途：创建完全离线的 HTTP 响应。
def fake(status: int, payload: dict) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(payload).encode()
    return response


# 用途：检查是否还有只含 pass 的函数，返回题号。
def pending() -> list[int]:
    todo = []
    for i, fn in enumerate((build_params, download, make_rows), 1):
        node = ast.parse(inspect.getsource(fn)).body[0]
        if isinstance(node, ast.FunctionDef) and len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
            todo.append(i)
    return todo


# 用途：独立运行一个测试点，返回学生结果或模拟请求记录。
def run_case(k: int, i: int, arg: tuple) -> object:
    if k == 1:
        result = build_params()
        assert set(result) == set(expected_params()), "检查七个键名"
        return tuple(result[name] for name in arg)
    if k == 2:
        with patch.dict(globals(), build_params=expected_params), patch.object(
                requests, "get", return_value=fake(arg[0], {"hourly": {}, "daily": {}})) as get:
            try:
                value = download()
            except requests.HTTPError as exc:
                if i == 2 and get.call_count == 1:
                    return exc.response.status_code
                raise
            if i == 1:
                args, kwargs = get.call_args
                return (get.call_count, (args[0] if args else kwargs.get("url")) == URL,
                        kwargs.get("params") == expected_params(), kwargs.get("timeout"),
                        kwargs.get("allow_redirects"))
            return value
    return make_rows(*arg)


# 用途：模拟一次网络请求，逐格核对两张 CSV 的表头、顺序和内容。
def integration() -> None:
    data = sample()
    with tempfile.TemporaryDirectory() as tmp, patch.object(
            requests, "get", return_value=fake(200, data)) as get:
        folder = Path(tmp)
        stats = export(download(), folder, annual=False)
        assert get.call_count == 1
        for key, fields in (("hourly", HOURLY), ("daily", DAILY)):
            with (folder / f"{key}.csv").open(encoding="utf-8-sig", newline="") as file:
                table = list(csv.reader(file))
            names = ["time"] + fields
            expected = [["cloud_cover_total" if n == "cloud_cover" else n for n in names]]
            expected.extend([str(data[key][n][i]) for n in names] for i in range(len(data[key]["time"])))
            assert table == expected, f"{key} 读回不符：{table}"
        print("离线联测通过，模拟请求 1 次，行数与缺失数", stats)


# 用途：汇总三个动手的独立得分、待完成题和失败项，全通过后联测。
def check() -> None:
    params = expected_params()
    groups = [
        [(keys, tuple(params[k] for k in keys)) for keys in [
            ("latitude", "longitude", "timezone"), ("start_date", "end_date"), ("hourly", "daily")]],
        [((200, "解析"), {"hourly": {}, "daily": {}}),
         ((200, "次数、地址、参数、超时、跳转"), (1, True, True, 60, False)), ((404, "抛出异常"), 404)],
        [(({"time": [], "x": []}, ["x"]), []),
         (({"time": ["甲", "乙"], "x": [0, None]}, ["x"]),
          [{"time": "甲", "x": 0}, {"time": "乙", "x": None}]),
         (({"time": ["A", "B"], "x": [1, 2], "y": [3, 4]}, ["x", "y"]),
          [{"time": "A", "x": 1, "y": 3}, {"time": "B", "x": 2, "y": 4}])]]
    todo = pending()
    scores = []
    failed = []
    for k, group in enumerate(groups, 1):
        score = 0
        if k in todo:
            print(f"动手 {k} 待完成")
        else:
            for i, (arg, expected) in enumerate(group):
                label = f"{k}.{i+1}"
                print(f"\n{label} 输入 {arg}\n预期 {expected!r} ({type(expected).__name__})", flush=True)
                try:
                    value = run_case(k, i, arg)
                    print(f"实际 {value!r} ({type(value).__name__})")
                    if value == expected and type(value) == type(expected):
                        score += 1
                        print("通过")
                        continue
                except Exception:
                    traceback.print_exc()
                failed.append(label)
                print("未通过")
        scores.append(score)
        print(f"动手 {k} 已通过 {score}/3")
    print("\n成绩汇总")
    for k, score in enumerate(scores, 1):
        print(f"动手 {k} {score}/3")
    print(f"测试已通过 {sum(scores)}/9，待完成 {todo}，失败项 {failed}")
    if sum(scores) == 9:
        try:
            integration()
        except Exception:
            traceback.print_exc()
            print("联测未通过")


# 用途：默认阻止 requests 联网并运行自测，显式联网或重放时写入新目录。
def main() -> None:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--replay", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.live and not args.replay:
        with patch.object(requests.Session, "send", side_effect=RuntimeError("离线测试禁止联网")):
            check()
        return
    if pending() or not args.output:
        print("请完成动手并指定 --output 新目录")
        return
    args.output.mkdir(parents=True, exist_ok=False)
    if args.live:
        data = download()
        (args.output / "response.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
    else:
        data = json.loads(args.replay.read_text(encoding="utf8"))
    print("每张表的行数、缺失值数", export(data, args.output))


if __name__ == "__main__":
    main()
