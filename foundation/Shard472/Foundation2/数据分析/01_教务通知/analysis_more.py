"""附件统计、发文日期与带附件通知占比。直接运行执行离线自测，供 analysis_full.ipynb 导入。"""
import ast
import inspect
import json
import traceback

import pandas as pd


# 动手 1 | 3 项。由报告调用，把每条通知拆成每个附件一行。保留原顺序，不修改 df。
# 输入：甲的 attachments 为 '[{"count":0},{"count":6}]'，乙为 '[]'。
# 中间：json.loads 后得到列表，甲有两项，乙没有。输出两行 甲 0、甲 6。
# 返回 DataFrame，列固定为 publisher、downloads。没有附件的通知不产生行，空表保留列名。
# 约定：跳过 count 为 None 或缺少 count 的附件；保留 0。只处理有效 JSON 数组。
# 异题示例：for order in orders.itertuples(index=False): 里面用 order.items_json 取该列。
# 收集字典后 pd.DataFrame(rows, columns=["store","price"]) 即使 rows 为空也有列名。
# 用途：展开附件列表，返回每个有已知下载次数的附件及其发布方。
def attachment_rows(df: pd.DataFrame) -> pd.DataFrame:
    records = []

    for row in df.itertuples(index=False):
        attachments = json.loads(row.attachments)

        for attachment in attachments:
            count = attachment.get("count")

            if count is None:
                continue

            records.append({
                "publisher": row.publisher,
                "downloads": count
            })
    result = pd.DataFrame(
    records,
    columns=["publisher", "downloads"]
    )
    return result


# 动手 2 | 3 项。输入为动手 1 的结果，已是一行一个附件。独立测试会直接提供这张表。
# 甲 0、乙 3、甲 5 → 甲 2 5 2.5，乙 1 3 3.0。按发布方首次出现的顺序，均值不取整。
# 返回 DataFrame，列依次为 publisher、files、total、average。只列有已知下载次数的发布方。
# 异题示例：sales.groupby("store", sort=False, as_index=False).agg(
#     orders=("price","size"), revenue=("price","sum"), mean_price=("price","mean"))
# 用途：按发布方统计有效附件数、总下载次数和每个附件的平均下载次数。
def download_stats(files: pd.DataFrame) -> pd.DataFrame:
    result = files.groupby(
        "publisher",
        sort = False,
        as_index = False
    ).agg(
        files = ("downloads","size"),
        total = ("downloads","sum"),
        average = ("downloads","mean")
    )
    return result


# 动手 3 | 3 项。输入 df 非空，date 是 YYYY-MM-DD。日期可能乱序、重复、跨月或跨年。
# 输入 03-01、02-28、03-01（2024 年）→ 02-28 为 1，02-29 为 0，03-01 为 2。
# 返回 DataFrame，date 为 pandas 日期类型，count 为整数。日期从最早到最晚，一天一行。
# 提示：pd.to_datetime(logs["day"]) 得到一列日期。value_counts() 得到索引为日期的计数。
# calendar = pd.date_range(days.min(), days.max(), freq="D") 创建连续日期。
# counts.reindex(calendar, fill_value=0) 按新索引排列并补零，记住接住返回值。
# 最后复用上一课的 rename_axis 和 reset_index，把日期索引变成 date 列。
# 用途：统计样本覆盖期间每天的通知数，按日期升序补齐没有发文的日子。
def daily_counts(df: pd.DataFrame) -> pd.DataFrame:
    days = pd.to_datetime(df["date"])
    counts = days.value_counts()
    calendar = pd.date_range(
    start=days.min(),
    end=days.max(),
    freq="D"
    )
    counts = counts.reindex(
    calendar,
    fill_value=0
    )
    result = counts.rename_axis("date").reset_index(name="count")
    return result


# 动手 4 | 3 项。自主探索示例：各发布方的通知中，有多大比例带附件？可在报告里另加自己的问题。
# 输入甲有两条通知，分别带 3 个和 0 个附件，乙有 1 条通知带 0 个 → 甲 0.5、乙 0.0。
# count 为 null 也代表附件存在。按发布方首次出现顺序，保留从未发过附件的部门。
# 输出 DataFrame，列依次为 publisher、share。每条通知只投一票。不要修改原表。
# 异题示例：flags = orders["items_json"].map(json.loads).map(bool)
# flags.groupby(orders["store"], sort=False).mean() 对各组计算 True 的比例，结果是 Series。
# 最后用 reset_index(name="share") 把发布方索引恢复成普通列。
# 用途：返回各发布方带附件通知数占该发布方全部通知数的比例。
def attachment_share(df: pd.DataFrame) -> pd.DataFrame:
    items = df["attachments"].map(json.loads)
    flags = items.map(bool)
    result = flags.groupby(
        df["publisher"],
        sort = False
    ).mean()
    result = result.reset_index(name="share")
    return result


# 以下为离线自测，不用修改。
# 用途：生成一张虚构的通知表，参数每项是发布方和该通知的附件下载次数列表。
def notices(*items: tuple[str, list[int | None]]) -> pd.DataFrame:
    rows = []
    for pub, values in items:
        rows.append({"publisher": pub, "attachments": json.dumps([{"count": n} for n in values])})
    return pd.DataFrame(rows, columns=["publisher", "attachments"])


# 用途：按组构建虚构的预期结果，第三组把日期字符串转成日期列。
def frame(k: int, rows: list[tuple]) -> pd.DataFrame:
    headers = ["publisher downloads", "publisher files total average", "date count", "publisher share"]
    result = pd.DataFrame(rows, columns=headers[k-1].split())
    if k == 3:
        result["date"] = pd.to_datetime(result["date"])
    return result


# 用途：生成各题的独立测试，覆盖空列表、零值、未知次数、跨年、闰年和重复通知日期。
def examples() -> list[list[tuple[pd.DataFrame, list[tuple]]]]:
    return [
        [(notices(("乙", [0, 6]), ("甲", [])), [("乙",0),("乙",6)]),
         (notices(("甲", [None]), ("乙",[7]), ("甲",[4])), [("乙",7),("甲",4)]),
         (notices(("甲", [])), [])],
        [(frame(1,[("甲",0),("乙",3),("甲",5)]), [("甲",2,5,2.5),("乙",1,3,3.0)]),
         (frame(1,[("甲",1),("甲",0),("甲",0)]), [("甲",3,1,1/3)]),
         (frame(1,[]), [])],
        [(pd.DataFrame({"date":["2024-02-29"]}), [("2024-02-29",1)]),
         (pd.DataFrame({"date":["2024-03-01","2024-02-28","2024-03-01"]}),
          [("2024-02-28",1),("2024-02-29",0),("2024-03-01",2)]),
         (pd.DataFrame({"date":["2025-01-01","2024-12-30"]}),
          [("2024-12-30",1),("2024-12-31",0),("2025-01-01",1)])],
        [(notices(("乙",[1,2,3]),("乙",[]),("甲",[])), [("乙",.5),("甲",0.)]),
         (notices(("乙",[None]),("甲",[0]),("乙",[]),("乙",[])), [("乙",1/3),("甲",1.)]),
         (pd.DataFrame({"publisher":["甲","乙"],"attachments":["[ ]","[]"]}), [("甲",0.),("乙",0.)])]
    ]


# 用途：验证表格的顺序、字段、精度和日期类型，忽略行标签。
def compare(k: int, actual: pd.DataFrame, expected: pd.DataFrame) -> None:
    assert isinstance(actual, pd.DataFrame), "需要返回 DataFrame"
    if k == 3:
        assert pd.api.types.is_datetime64_any_dtype(actual["date"]), "date 应为日期类型"
        assert pd.api.types.is_integer_dtype(actual["count"]), "count 应为整数"
    pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected, check_dtype=False,
                                  rtol=1e-10, atol=1e-12)


# 用途：找出还没有作答的函数编号，供自测和报告共同调用。
def pending() -> list[int]:
    todo = []
    for i, fn in enumerate((attachment_rows, download_stats, daily_counts, attachment_share), 1):
        node = ast.parse(inspect.getsource(fn)).body[0]
        if isinstance(node, ast.FunctionDef) and len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
            todo.append(i)
    return todo


# 用途：用同一张含多附件的通知表检查四个函数是否能连用。
def integration() -> None:
    data = notices(("南",[0,4]),("北",[]),("南",[5]),("北",[7]))
    data["date"] = ["2024-08-31","2024-09-02","2024-09-02","2024-09-02"]
    files = attachment_rows(data)
    compare(1, files, frame(1,[("南",0),("南",4),("南",5),("北",7)]))
    compare(2, download_stats(files), frame(2,[("南",3,9,3.),("北",1,7,7.)]))
    compare(3, daily_counts(data), frame(3,[("2024-08-31",1),("2024-09-01",0),("2024-09-02",3)]))
    compare(4, attachment_share(data), frame(4,[("南",1.),("北",.5)]))
    print("离线联测通过，4 条通知、4 个附件、16 次下载、3 个自然日")


# 用途：依次执行各项测试，显示输入、预期、实际和得分，全部通过后联测。
def check() -> None:
    todo = pending()
    scores, failed = [], []
    functions = (attachment_rows, download_stats, daily_counts, attachment_share)
    for k, cases in enumerate(examples(), 1):
        score = 0
        if k in todo:
            print(f"动手 {k} 待完成")
        else:
            for i, (source, rows) in enumerate(cases, 1):
                expected = frame(k, rows)
                original = source.copy()
                print(f"\n{k}.{i} 输入 DataFrame\n{source}\n预期 DataFrame\n{expected}", flush=True)
                try:
                    actual = functions[k-1](source)
                    print(f"实际 {type(actual).__name__}\n{actual}")
                    compare(k, actual, expected)
                    pd.testing.assert_frame_equal(source, original)
                    print("通过")
                    score += 1
                except Exception:
                    traceback.print_exc()
                    failed.append(f"{k}.{i}")
                    print("未通过")
        scores.append(score)
        print(f"动手 {k} 已通过 {score}/3")
    print("\n成绩汇总")
    for i, score in enumerate(scores, 1):
        print(f"动手 {i} {score}/3")
    print(f"测试已通过 {sum(scores)}/12，待完成 {todo}，失败项 {failed}")
    if sum(scores) == 12:
        try:
            integration()
        except Exception:
            traceback.print_exc()
            print("联测未通过")


if __name__ == "__main__":
    check()
