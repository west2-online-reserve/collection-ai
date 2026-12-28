"""开源之夏 · 经典模式批量采集。只替换动手 1～5 中的 pass。

F5 默认离线，测试使用虚构数据和临时文件。保留自己的 print 即可。
真实采集用 --live，输出到本脚本旁的 projects.csv。已有文件时停止。
配套说明见同目录的 README.md。请保留旁边的 projects_typed.py。
"""
import argparse
import codecs
import traceback
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import patch
import csv
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypedDict

from requests import RequestException
from projects_typed import Project, ProjectDetail, ProjectRow, get_detail, get_page, make_project

PAGE_SIZE = 50  # 与 projects_typed.get_page 的 pageSize 一致
FIELDS = ["项目名", "项目难度", "技术领域标签", "项目简述", "项目产出要求"]
FetchPage = Callable[[int], tuple[int, list[ProjectRow]]]
FetchDetail = Callable[[str], ProjectDetail]


# CSV 的每一格都是字符串。Project 里的技术领域标签原本是 list[str]。
class CsvRow(TypedDict):
    项目名: str
    项目难度: str
    技术领域标签: str
    项目简述: str
    项目产出要求: str


# ============================================================
# 动手 1 · 计算总页数（5 个测试）
# 一页最多放 size 条，剩下哪怕只有一条也要单独占一页。
#
# 语法示例：8 本书，每层书架放 3 本，至少需要 (8 + 3 - 1) // 3 层。
# 输入示例：page_count(104, 50)
# 预期返回：3，因为三页依次有 50、50、4 条。
#
# 注意：0 条返回 0；100 条每页 50 条只需要 2 页。size 保证大于 0。
# ============================================================
# 用途：根据总条数和每页容量返回页数，0 条返回 0 页。
def page_count(total: int, size: int = PAGE_SIZE) -> int:

    if total == 0:
        return 0

    if size == 0:
        raise ValueError

    if total % size == 0:
        return total // size
    else:
        return total // size +1



# ============================================================
# 动手 2 · 翻页并按项目编号去重（4 个测试）
# 你收到的 fetch_page 是一个函数。调用它才会拿到数据。
# 例如 total, first = fetch_page(1)，total 是总条数，first 是第一页的字典列表。
# 离线测试会提供模拟函数，请用传入的 fetch_page，不要直接调用 get_page。
#
# 输入示例：模拟函数返回总数 3，第一页有三行，编号依次为 A、B、A。
# 预期返回：前两行组成的列表。保存完整字典，重复编号保留第一行。
# 如果两个项目同名但编号不同，两个都要保留。
#
# 语法示例：
#     books = ["甲"]
#     books.extend(["乙", "丙"])  # 合并一批，得到 ["甲", "乙", "丙"]
#     books.append("丁")         # 添加单项
#     # 两个方法都直接修改原列表，不要把返回值赋回 books。
#
# 思路：
# 1. 第 1 页只取一次。用 first.copy() 保留这一页，再调用动手 1 算页数。
# 2. range(2, pages + 1) 从第二页到末页。用 _, batch = fetch_page(number)
#    拆出本页列表，合并到候选列表。下划线接收已经知道的总数。
# 3. 再遍历候选行。用 seen: set[str] = set() 登记 row["programCode"]，
#    重复就 continue。用列表按顺序保存第一次出现的整行，最后返回。
# ============================================================
# 用途：获取全部列表页，按 programCode 保留第一次出现的项目行。
def collect_rows(fetch_page: FetchPage) -> list[ProjectRow]:
    total, first = fetch_page(1)
    need_page = page_count(total)
    first_copy = first.copy()
    for i in range(2,need_page + 1):
        _, batch = fetch_page(i)
        first_copy.extend(batch)
    rows = []
    seen = set()
    for record in first_copy:
        code = record["programCode"]
        if code not in seen:
            seen.add(code)
            rows.append(record)
    return rows




# ============================================================
# 动手 3 · 为每个项目配上详情（2 个测试）
# rows 是动手 2 返回的列表。fetch_detail 接收一个字符串编号，返回详情字典。
#
# 输入示例：一行项目和模拟的详情函数
#     row = {"programCode": "A", "programName": "云朵", "difficulty": "基础", "techTag": None}
#     fetch_detail("A") 返回 {"programDesc": "<p>数云。</p>", "outputRequirement": None}
# 预期返回：
#     [{"项目名": "云朵", "项目难度": "基础", "技术领域标签": [],
#       "项目简述": "数云。", "项目产出要求": ""}]
#
# 语法提示：make_project(row, detail) 已经能合并和清洗一条项目。
# 从 projects: list[Project] = [] 开始。每轮用传入的 fetch_detail 查一次编号，
# 把清洗后的字典加进列表。全部处理完再返回。空输入返回 []。
# ============================================================
# 用途：给每个已去重的列表行配上自己的详情，按原顺序返回清洗后的项目。
def collect_projects(rows: list[ProjectRow], fetch_detail: FetchDetail) -> list[Project]:
    projects = []
    for row in rows:
        detail = fetch_detail(row["programCode"])
        project = make_project(row, detail)
        projects.append(project)
    return projects


# ============================================================
# 动手 4 · 让五个字段都适合写入 CSV（2 个测试）
# 输入类型 Project 和输出类型 CsvRow 只有标签一列的类型不同。
#
# 输入示例：
#     {"项目名": "云朵", "项目难度": "基础", "技术领域标签": ["工具", "测试"],
#      "项目简述": "数云。", "项目产出要求": "交付代码。"}
# 预期返回：
#     {"项目名": "云朵", "项目难度": "基础", "技术领域标签": "工具、测试",
#      "项目简述": "数云。", "项目产出要求": "交付代码。"}
#
# 语法示例："、".join(["甲", "乙"]) 得到 "甲、乙"，空列表得到空字符串。
# 返回一个新字典，保留原项目里的标签列表和正文里的换行。
# ============================================================
# 用途：将项目转换成五列字符串，保留原项目和正文中的换行。
def to_csv_row(project: Project) -> CsvRow:
    temp = "、".join(project["技术领域标签"])
    return {
        "项目名": project["项目名"],
        "项目难度": project["项目难度"],
        "技术领域标签": temp,
        "项目简述": project["项目简述"],
        "项目产出要求": project["项目产出要求"]
    }



# ============================================================
# 动手 5 · 保存 CSV（3 个测试）
# 输入示例：path 是 Path("demo.csv")，rows 是由动手 4 的结果组成的列表。
# 预期文件内容（仅一条项目时）：
#     项目名,项目难度,技术领域标签,项目简述,项目产出要求
#     云朵,基础,工具、测试,数云。,交付代码。
# 函数只负责写文件，返回 None。读回检查已经写好。
#
# 语法示例：用字典写一份书单
#     with Path("books.csv").open("x", encoding="utf-8-sig", newline="") as file:
#         writer = csv.DictWriter(file, fieldnames=["书名"])
#         writer.writeheader()
#         writer.writerows([{"书名": "月亮"}])
#
# 上面四行依次做什么？
# 1. path 是目标路径，file 才是打开的文件。with 结束时自动关闭文件。
#    encoding="utf-8-sig" 方便 Excel 识别中文，newline="" 让 csv 管理换行。
# 2. DictWriter 把字典的键和列对齐。fieldnames 传 FIELDS，它决定列名和顺序。
#    例：列名 ["书名", "备注"]，输入 {"备注": "借出", "书名": "月亮"}，
#    即使字典先写备注，文件里仍然是 月亮,借出。创建 writer 本身不会写数据。
# 3. writeheader() 写一次列名。即使 rows == [] 也要执行，不要放进循环。
# 4. writerow 接收一条字典，writerows 接收整份列表。这里直接传 rows。
#    如果备注是 "上卷,下卷"，csv 会自动给这个单元格加引号，不会多出一列。
#    不要自己用逗号拼接，也不要把正文中的换行删掉。
# 练习：把书单例子中的路径、列名、数据分别换成 path、FIELDS、rows。
# 验收：先看表头，再看实际 CSV 和读回值。函数返回 None，成果保存在文件里。
# 用 x 模式保护已有文件。让 csv 模块处理引号、逗号和换行。
# ============================================================
# 用途：新建 UTF-8 BOM 格式的 CSV，写一次表头，再按顺序写入所有行。
def save_csv(path: Path, rows: list[CsvRow]) -> None:
     with path.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


# 笔记题：如果写入前直接把 project 里的标签列表改成字符串，
# 再把同一个项目交给 to_csv_row，会发生什么？为什么？
# 我的笔记：如果直接修改原始字典，第一次调用后，技术领域标签就会从列表变成字符串
# 第二次调用时，由于字符串也是可迭代对象，join() 会在每两个相邻字符之间插入顿号，导致数据错误。
# 因此应该创建并返回新的字典，保留原始数据

# 以下是已提供的辅助代码，无需填写。

# 用途：按 CSV 规则读回并核对表头、每一格内容及行序。
def verify_csv(path: Path, expected: list[CsvRow]) -> None:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != FIELDS or list(reader) != expected:
            raise ValueError("CSV 表头或内容不一致，请检查文件")


# 用途：串行请求公开接口，核对数量，完成后新建并验证 CSV。
def run_live(path: Path) -> None:
    if path.exists():
        raise FileExistsError(f"{path} 已存在，可用 --output 另取文件名")
    total: int | None = None
    visited: set[int] = set()
    requested: set[str] = set()

    # 用途：记录第一页的总数并检查后续页面，阻止重复或越界请求。
    def fetch_page(number: int) -> tuple[int, list[ProjectRow]]:
        nonlocal total
        if number in visited or number != len(visited) + 1:
            raise ValueError(f"页码重复或不连续：{number}")
        if total is not None and (number - 1) * PAGE_SIZE >= total:
            raise ValueError("请求页码超过总页数")
        if visited:
            time.sleep(1)
        count, rows = get_page(number)
        if total is None:
            total = count
        if total != count or not rows:
            raise ValueError("列表为空或总数发生变化，请检查筛选条件")
        visited.add(number)
        print(f"第 {number} 页收到 {len(rows)} 条，接口总数 {count}")
        return count, rows

    # 用途：按项目编号取一次详情并显示进度。
    def fetch_detail(code: str) -> ProjectDetail:
        if not code or code in requested:
            raise ValueError(f"空编号或重复请求：{code!r}")
        time.sleep(1)
        detail = get_detail(code)
        requested.add(code)
        print(f"已获取详情 {len(requested)}/{total}", code)
        return detail

    rows = collect_rows(fetch_page)
    codes = {row["programCode"] for row in rows}
    if not rows or len(rows) != total or len(codes) != total:
        raise ValueError(f"唯一项目数 {len(codes)}，预期 {total}，停止导出")
    projects = collect_projects(rows, fetch_detail)
    if len(projects) != total or requested != codes:
        raise ValueError("详情不完整，停止导出")
    output = [to_csv_row(project) for project in projects]
    save_csv(path, output)
    verify_csv(path, output)
    print(f"CSV 读回一致，共 {len(output)} 条，文件位置 {path}")


# 以下为本文件的离线自测，无需修改。
# 用途：创建一行虚构项目，故意让不同编号拥有同名项目。
def sample(code: str, name: str = "云朵") -> ProjectRow:
    return {"programName": name, "programCode": code, "difficulty": "基础", "techTag": None}


# 用途：比较预期和实际，失败时显示两者。
def equal(actual: object, expected: object) -> None:
    if actual != expected:
        raise AssertionError(f"预期 {expected!r}，实际 {actual!r}")


# 用途：独立运行五组测试，逐项显示结果，结尾汇总，保留练习中的 print。
def check(m: ModuleType) -> None:
    scores: list[tuple[str, int, int]] = []
    failures: list[str] = []
    pending: list[str] = []

    # 用途：先展示测试条件，再留出自己的 print 输出位置。
    def show(inputs: object, wanted: object) -> None:
        print("输入", repr(inputs))
        print("预期", repr(wanted), type(wanted).__name__)
        print("── 你的 print ──")

    # 用途：展示返回值和类型，大列表只预览前三个编号。
    def report(value: object) -> None:
        if isinstance(value, list) and len(value) > 5:
            print("实际 list", len(value), "条，前三项编号",
                  [r.get("programCode") if isinstance(r, dict) else r for r in value[:3]])
        else:
            print("实际", repr(value), type(value).__name__)

    # 用途：运行一组，某个测试报错时仍继续下一项。
    def group(name: str, tests: list[tuple[str, Callable[[], None]]]) -> None:
        functions = [m.page_count, m.collect_rows, m.collect_projects, m.to_csv_row, m.save_csv]
        current = functions[len(scores)]
        import ast
        import inspect
        body = ast.parse(inspect.getsource(current)).body[0]
        if isinstance(body, ast.FunctionDef) and all(isinstance(line, ast.Pass) for line in body.body):
            pending.append(name)
            print(f"{name} 待完成，已通过 0/{len(tests)}")
            scores.append((name, 0, len(tests)))
            return
        passed = 0
        print("\n" + name)
        for label, test in tests:
            print(f"\n{name} · {label}")
            try:
                test()
            except NotImplementedError as exc:
                pending.append(name + " " + label)
                print(label, "待完成", exc)
            except Exception:
                failures.append(name + " " + label)
                print(label, "未通过", traceback.format_exc().strip())
            else:
                passed += 1
                print(label, "通过")
        print(f"{name} 已通过 {passed}/{len(tests)}")
        scores.append((name, passed, len(tests)))

    # 用途：显示页数计算的参数、预期与实际结果。
    def count_case(total: int, expected: int, size: int = 50) -> None:
        show({"total": total, "size": size}, expected)
        actual = m.page_count(total) if size == 50 else m.page_count(total, size)
        report(actual)
        equal(type(actual), int)
        equal(actual, expected)

    group("动手 1 页数", [
        ("空列表", lambda: count_case(0, 0)),
        ("不足一页", lambda: count_case(1, 1)),
        ("刚好整除", lambda: count_case(100, 2)),
        ("最后一页有余数", lambda: count_case(104, 3)),
        ("自定义容量", lambda: count_case(8, 3, 3)),
    ])

    # 用途：模拟容量为 50 的分页，记录请求顺序，并核对保留的项目行。
    def pages(number: int, duplicate: bool = False) -> None:
        rows = [sample(str(i)) for i in range(number)]
        expected = rows.copy()
        if duplicate:
            rows[50] = sample("0", "这个重复项应跳过")
            del expected[50]
        calls: list[int] = []

        # 用途：按页返回一段样本，发现重复请求时立即提示。
        def fetch(page: int) -> tuple[int, list[ProjectRow]]:
            if page in calls or page < 1 or page > max(1, (number + 49) // 50):
                raise AssertionError(f"重复或越界页码 {page}")
            calls.append(page)
            return number, rows[(page - 1) * 50:page * 50]

        order = list(range(1, max(1, (number + 49) // 50) + 1))
        print("输入", number, "条，每页 50，重复编号", "0" if duplicate else "无")
        print("预期页码", order, "返回 list", len(expected), "条，前三项编号",
              [r["programCode"] for r in expected[:3]])
        print("── 你的 print ──")
        actual = m.collect_rows(fetch)
        print("实际页码", calls)
        report(actual)
        equal(calls, order)
        equal(type(actual), list)
        equal(len(actual), len(expected))
        for a, b in zip(actual, expected):
            equal(a, b)

    with patch.object(m, "page_count", new=lambda total, size=50: (total + size - 1) // size):
        group("动手 2 列表", [
            ("0 条也先查一次", lambda: pages(0)),
            ("50 条只取第一页", lambda: pages(50)),
            ("104 条同名不同编号", lambda: pages(104)),
            ("跨页重复保留第一条", lambda: pages(52, True)),
        ])

    # 用途：给每个编号生成不同的简述，检查是否串错项目或重复请求。
    def details(ids: list[str]) -> None:
        calls: list[str] = []

        # 用途：模拟按编号取得详情。
        def fetch(code: str) -> ProjectDetail:
            calls.append(code)
            return {"programCode": code, "programDesc": f"<b>{code}</b>", "outputRequirement": None}

        source = [sample(code) for code in ids]
        expected = [{"项目名": "云朵", "项目难度": "基础", "技术领域标签": [],
                     "项目简述": code, "项目产出要求": ""} for code in ids]
        print("预期详情请求顺序", ids)
        show(source, expected)
        actual = m.collect_projects(source, fetch)
        print("实际详情请求顺序", calls)
        report(actual)
        equal(calls, ids)
        equal(actual, expected)

    group("动手 3 详情", [
        ("空输入", lambda: details([])),
        ("按编号一一配对", lambda: details(["B", "A", "C"])),
    ])

    # 用途：检查标签连接方式与原数据是否被意外改动。
    def convert(tags: list[str], expected: str) -> None:
        data: Project = {"项目名": "云朵", "项目难度": "基础", "技术领域标签": tags.copy(),
                         "项目简述": "甲\n乙", "项目产出要求": "代码"}
        wanted = {**data, "技术领域标签": expected}
        show(data, wanted)
        result = m.to_csv_row(data)
        report(result)
        print("原项目标签应保留", repr(tags), "调用后", repr(data["技术领域标签"]),
              type(data["技术领域标签"]).__name__)
        equal(result, wanted)
        equal(data["技术领域标签"], tags)

    group("动手 4 转换", [
        ("无标签", lambda: convert([], "")),
        ("两项标签", lambda: convert(["甲", "乙"], "甲、乙")),
    ])

    # 用途：在临时目录验证表头、编码、特殊字符和防覆盖行为。
    def csv_case(mode: str) -> None:
        with TemporaryDirectory() as folder:
            path = Path(folder) / "demo.csv"
            rows = [] if mode == "empty" else [
                {"项目名": name, "项目难度": "基础", "技术领域标签": "甲、乙",
                 "项目简述": '第一行,含"引号"\n第二行', "项目产出要求": "代码"}
                for name in ("云朵", "月亮")]
            if mode == "exists":
                path.write_text("保留", encoding="utf-8")
                print("输入 已有文件，原文为保留。预期 FileExistsError，内容不变")
                print("── 你的 print ──")
                try:
                    m.save_csv(path, rows)
                except FileExistsError:
                    print("实际 FileExistsError，原文", path.read_text(encoding="utf-8"))
                    equal(path.read_text(encoding="utf-8"), "保留")
                    return
                raise AssertionError("用 x 模式，遇到已有文件应抛出 FileExistsError")
            from copy import deepcopy
            original = deepcopy(rows)
            print("预期表头", FIELDS, "读回应与输入各行一致")
            show(rows, None)
            result = m.save_csv(path, rows)
            report(result)
            equal(result, None)
            print("实际 CSV ↓")
            print(path.read_text(encoding="utf-8-sig"))
            with path.open(encoding="utf-8-sig", newline="") as file:
                print("读回 list", list(csv.DictReader(file)))
            equal(path.read_bytes().startswith(codecs.BOM_UTF8), True)
            m.verify_csv(path, original)

    group("动手 5 CSV", [
        ("只写表头", lambda: csv_case("empty")),
        ("中文、引号、逗号、换行", lambda: csv_case("normal")),
        ("已有文件保护", lambda: csv_case("exists")),
    ])
    integration = "待五组通过后自动运行"
    if all(a == b for _, a, b in scores):
        try:
            check_pipeline(m)
        except Exception:
            integration = "未通过"
            failures.append("完整流程联测")
            print(traceback.format_exc().strip())
        else:
            integration = "通过"
    print("\n成绩汇总")
    for name, passed, count in scores:
        print(f"{name} {passed}/{count}")
    total = sum(x[1] for x in scores)
    count = sum(x[2] for x in scores)
    print(f"测试已通过 {total}/{count}")
    print("联测（单独计分）", integration)
    if pending:
        print("待完成", "、".join(pending))
    if failures:
        print("未通过", "、".join(failures))
    if total == count and not failures:
        print("恭喜，全部测试通过！")
    elif total != count:
        print(f"还有 {count - total} 个测试点未通过，继续加油！")


# 用途：在临时目录串联五个动手，验证跨页去重、项目配对和 CSV 读回。
def check_pipeline(m: ModuleType) -> None:
    print("\n联测输入 52 行，跨页重复编号 0。预期请求两页、51 份详情、51 条 CSV。")
    print("── 你的 print ──")
    ids = [str(i) for i in range(51)]
    source = [sample(code) for code in ids] + [sample("0", "重复项")]
    pages: list[int] = []
    codes: list[str] = []

    # 用途：提供两页虚构项目并记录访问顺序。
    def fetch(number: int) -> tuple[int, list[ProjectRow]]:
        pages.append(number)
        equal(number, len(pages))
        if number > 2:
            raise ValueError("请求超过末页")
        return 52, source[(number - 1) * 50:number * 50]

    # 用途：将编号写进模拟简述，便于核对每条详情。
    def detail(code: str) -> ProjectDetail:
        codes.append(code)
        return {"programDesc": f"<p>编号{code}</p>", "outputRequirement": "提交测试"}

    rows = m.collect_rows(fetch)
    projects = m.collect_projects(rows, detail)
    output = [m.to_csv_row(item) for item in projects]
    print("实际页码", pages, "详情数", len(codes), "输出条数", len(output))
    equal(pages, [1, 2])
    equal(codes, ids)
    expected = [{"项目名": "云朵", "项目难度": "基础", "技术领域标签": "",
                 "项目简述": "编号" + code, "项目产出要求": "提交测试"} for code in ids]
    equal(len(output), len(expected))
    for actual, want in zip(output, expected):
        equal(actual, want)
    with TemporaryDirectory() as folder:
        path = Path(folder) / "demo.csv"
        m.save_csv(path, output)
        m.verify_csv(path, expected)
        print("读回一致，首条", output[0], "末条", output[-1])


# 用途：无参数跑离线自测，只有明确传入 --live 才访问网站。
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("projects.csv"))
    args = parser.parse_args()
    if not args.live:
        import sys
        check(sys.modules[__name__])
        return
    try:
        run_live(args.output)
    except (RequestException, ValueError, OSError, KeyError, NotImplementedError) as exc:
        raise SystemExit(f"已停止，未自动重试。{exc}") from exc


if __name__ == "__main__":
    main()
