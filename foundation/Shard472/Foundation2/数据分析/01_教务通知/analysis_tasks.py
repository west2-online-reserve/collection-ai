"""通知读取、发布方统计与课程调整筛选。直接运行执行离线自测，供 analysis_full.ipynb 导入。"""
import ast
import inspect
import tempfile
import traceback
from pathlib import Path

import pandas as pd


# 动手 1 | 3 项。输入 path 是 CSV 的 Path，返回整张 DataFrame。保留列顺序、重复行和空字符串。
# 例：标题列有 "001" 和空白，读回仍为 "001" 和 ""，别被识别成数字或缺失值。
# 异题示例：books = pd.read_csv(book_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
# 每个单元格先按字符串读，附件 JSON 暂时留在单元格中。这一步不需要循环。
# 用途：读取通知 CSV 并返回原始表格。
def load_notices(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
    path,
    encoding="utf-8-sig",
    dtype=str,
    keep_default_na=False
    )
    return df


# 动手 2 | 3 项。输入 df 的 publisher 为 ["乙","甲","甲"]，输出列依次为 publisher、count、share。
# 按次数降序，次数相同保留首次出现的顺序。第一行为 甲、2、2/3，第二行为 乙、1、1/3。
# share 为 0 到 1 的数值，保留原始精度，展示时再转百分比。空表也要保留三个列名。
# 书架例子：counts = books["shelf"].value_counts(sort=False)
# table = counts.rename_axis("shelf").reset_index(name="books")
# table["fraction"] = table["books"] / len(books)
# table = table.sort_values("books", ascending=False, kind="stable", ignore_index=True)
# 用途：按发布方统计通知条数和占全部通知的比例，返回三列表格。
def publisher_stats(df: pd.DataFrame) -> pd.DataFrame:
    counts = df["publisher"].value_counts(sort=False)
    table = counts.rename_axis("publisher").reset_index(name="count")
    table["share"] = table["count"] / len(df)
    table = table.sort_values(
    "count",
    ascending=False,
    kind="stable",
    ignore_index=True
    )
    return table

# 动手 3 | 3 项。只筛标题，保留原列、内容及顺序。返回 DataFrame，写到 path。
# 例：["春季课程调整通知","教室变动",None] → [True,False,False] → 只有第一行。
# 书架例子：mask = books["name"].str.contains("算法", regex=False, na=False)
# chosen = books.loc[mask].copy()
# chosen.to_csv(target, index=False, encoding="utf-8-sig", mode="x")
# mode="x" 表示只新建，已存在则让 FileExistsError 交给调用者处理。没有匹配也要写表头。
# 用途：筛选标题含“课程调整”的通知，另存完整记录并返回筛选结果。
def export_adjustments(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    mask = df["title"].str.contains(
    "课程调整",
    regex=False,
    na=False
    )
    chosen = df.loc[mask].copy()
    chosen.to_csv(
    path,
    index=False,
    encoding="utf-8-sig",
    mode="x"
    )
    return chosen



# 以下为离线自测。各组互相独立。
# 用途：生成带有虚构标题、发布方、正文和编号的测试表格。
def sample(names: list[str | None], pubs: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"title": names, "publisher": pubs, "content": ["课程调整"] * len(pubs),
                         "code": [f"{i:03}" for i in range(len(pubs))]})


# 用途：核对表格的列、顺序、值和数值精度，忽略行索引标签。
def compare(actual: pd.DataFrame, expected: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected.reset_index(drop=True),
                                  check_dtype=False, rtol=1e-10, atol=1e-12)


# 用途：识别函数体仍然只有 pass 的动手题号。
def pending() -> list[int]:
    result = []
    for k, fn in enumerate([load_notices, publisher_stats, export_adjustments], 1):
        node = ast.parse(inspect.getsource(fn)).body[0]
        if isinstance(node, ast.FunctionDef) and len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
            result.append(k)
    return result


# 用途：验证一项作答，展示学生输出并检查源表、写入文件或文件保护行为。
def test_one(k: int, i: int, df: pd.DataFrame, expected: pd.DataFrame, path: Path) -> None:
    original = df.copy(deep=True)
    print(f"\n{k}.{i} 输入 (DataFrame)\n{df}")
    if k == 3 and i == 3:
        print("预期 FileExistsError，已有文件不变")
        path.write_text("保留", encoding="utf8")
        try:
            export_adjustments(df, path)
        except FileExistsError:
            print("实际 FileExistsError")
            assert path.read_text(encoding="utf8") == "保留"
            return
        raise AssertionError("文件已存在时应抛出 FileExistsError")
    print("预期 (DataFrame)\n", expected)
    if k == 1:
        df.to_csv(path, index=False, encoding="utf-8-sig")
        actual = load_notices(path)
    elif k == 2:
        actual = publisher_stats(df)
    else:
        actual = export_adjustments(df, path)
    print(f"实际 ({type(actual).__name__})\n{actual}")
    assert isinstance(actual, pd.DataFrame), "请返回 DataFrame"
    if k == 1:
        assert not actual.isna().any().any(), "空字符串和 NA 要按原文保留"
    compare(actual, expected)
    compare(df, original)
    if k == 3:
        assert path.read_bytes().startswith(b"\xef\xbb\xbf"), "请使用 utf-8-sig"
        compare(pd.read_csv(path, dtype=str, keep_default_na=False), expected)


# 用途：从虚构 CSV 开始串联三个函数，读回文件并核对数量、比例和筛选结果。
def integration(folder: Path) -> None:
    df = sample(["课程调整甲", "讲座", "课程调整乙", "报告"], ["北", "南", "南", "北"])
    src, dst = folder / "raw.csv", folder / "result.csv"
    df.to_csv(src, index=False, encoding="utf-8-sig")
    data = load_notices(src)
    compare(data, df)
    compare(publisher_stats(data), pd.DataFrame({"publisher":["北","南"], "count":[2,2], "share":[.5,.5]}))
    compare(export_adjustments(data, dst), df.iloc[[0, 2]])
    compare(pd.read_csv(dst, dtype=str, keep_default_na=False), df.iloc[[0, 2]])
    print("离线联测通过，4 条通知、2 个发布方、2 条课程调整，CSV 读回一致")


# 用途：分别运行三组测试并打印成绩、待完成题和失败项。
def check() -> None:
    empty = sample([], [])
    first = sample(["甲,乙", "换行\n示例"], ["东", "西"])
    second = sample(["", "NA"], ["甲", "乙"])
    mixed = sample(["关于课程调整的通知", "讲座", None, "课程调整"], ["乙", "甲", "甲", "丙"])
    stats = ["publisher", "count", "share"]
    groups = [
        [(first, first), (second, second), (empty, empty)],
        [(sample(["x","y","z"], ["乙","甲","甲"]), pd.DataFrame([["甲",2,2/3],["乙",1,1/3]], columns=stats)),
         (mixed, pd.DataFrame([["甲",2,.5],["乙",1,.25],["丙",1,.25]], columns=stats)),
         (empty, pd.DataFrame(columns=stats))],
        [(mixed, mixed.iloc[[0,3]]), (first, first.iloc[:0]), (mixed, empty)]]
    todo = pending()
    scores, failures = [], []
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for k, group in enumerate(groups, 1):
            passed = 0
            if k in todo:
                print(f"动手 {k} 待完成")
            else:
                for i, (df, expected) in enumerate(group, 1):
                    try:
                        test_one(k, i, df.copy(), expected, folder / f"{k}-{i}.csv")
                        print("通过")
                        passed += 1
                    except Exception:
                        traceback.print_exc()
                        failures.append(f"{k}.{i}")
            scores.append(passed)
            print(f"动手 {k} 已通过 {passed}/3")
        print("\n成绩汇总")
        for k, score in enumerate(scores, 1):
            print(f"动手 {k} {score}/3")
        print(f"测试已通过 {sum(scores)}/9，待完成 {todo}，失败项 {failures}")
        if sum(scores) == 9:
            try:
                integration(folder)
            except Exception:
                traceback.print_exc()
                print("离线联测未通过")


if __name__ == "__main__":
    check()
