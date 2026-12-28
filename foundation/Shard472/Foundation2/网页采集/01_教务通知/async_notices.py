"""教务通知异步实战 | 改三个 pass 和一道笔记题，保留旁边的 notices.py。
F5 默认使用 httpx 模拟响应，只写临时 CSV，不访问网站。使用 Foundation2 的 .venv。
完成后才可显式传 --live --start 列表页HTTPS网址 --limit 3 --output 新文件.csv
--workers 默认 3，控制同时进行的请求数。已有同格式文件会续采，测速请使用新文件。
"""
import argparse
import ast
import asyncio
import csv
import inspect
import json
import tempfile
import time
import traceback
from pathlib import Path
from typing import TypedDict
from unittest.mock import patch
from urllib.parse import parse_qs, urljoin, urlsplit

import httpx
from lxml import html
import notices as sync


class Row(TypedDict):
    title: str
    publisher: str
    date: str
    url: str


class Attachment(TypedDict):
    name: str
    url: str
    count: int | None


class Record(Row):
    content: str
    attachments: list[Attachment]


# 动手 1 | 请求，3 项。由 request 调用。client 和 sem 已在外层创建。
# 输入 https://demo.invalid/a 和 None，拿到名额后 await client.get(url, params=params)。
# 检查 response.raise_for_status()，返回 response 本身 (httpx.Response)，不要拆成 text。
# 查询参数示例：await client.get(address, params={"page": "2"}) 会把 ?page=2 放在地址末尾。
# 404 等错误要交给调用者。这里不用 sleep，外层负责间隔和重试。
# 用途：使用共享名额发起一次 GET，校验状态并返回响应。
async def get_once(client: httpx.AsyncClient, sem: asyncio.Semaphore,
                   url: str, params: dict[str, str] | None = None) -> httpx.Response:
    async with sem:
        response = await client.get(url, params=params)
        response.raise_for_status()
        return response



# 动手 2 | 批量补全，3 项。由 collect_page 调用。复用第 27 课 gather(*tasks)。
# rows 是已去重的摘要。每行调用 complete_notice(client, sem, row)，不要重新建 sem。
# 例如 [甲, 空正文乙, 丙] → [甲的完整字典, None, 丙的完整字典] (list)，保留 None 的位置。
# 空列表返回 []。任务可以乱序完成，返回顺序要和输入一致。
# 用途：并发补全这一小批摘要，按原顺序返回记录或 None。
async def complete_batch(client: httpx.AsyncClient, sem: asyncio.Semaphore,
                         rows: list[Row]) -> list[Record | None]:
    records = []
    for row in rows:
        record = complete_notice(client, sem, row)
        records.append(record)
    return await asyncio.gather(*records)


# 动手 3 | 顺序保存，3 项。由 collect_page 调用。limit 为总目标，seen 为已保存网址集合。
# 输入已存甲，records=[None, 甲, 乙, 丙]，limit=2 → 只追加乙，seen 变为 {甲,乙}，返回 None。
# 先判断够数，再跳过 None 和重复网址。调用 sync.append_notice(path, record) 成功后再更新 seen。
# 同步写文件无需 await。空记录不能取 ["url"]。不要覆盖旧文件。
# 用途：将有效记录依次追加到 CSV，原地更新 seen。
def save_batch(records: list[Record | None], seen: set[str], limit: int, path: Path) -> None:

    for record in records:
        if len(seen) >= limit:
            break

        if not record:
            continue

        url = record["url"]
        if url not in seen:
            sync.append_notice(path, record)
            seen.add(url)



# 笔记题 | 并发读取的甲、乙、丙依次在 3、1、2 秒完成。按本程序，CSV 里是什么顺序？
# 如果每条请求一完成就直接追加，顺序又会如何？说明原因。
# 我的回答：甲乙丙，什么叫请求一完成就追加，详细一点


# 以下已写好。网络入口、附件计数和列表翻页复用原来的规则。
# 用途：延时并重试临时网络错误，返回成功的 200 响应。
async def request(client: httpx.AsyncClient, sem: asyncio.Semaphore, url: str,
                  params: dict[str, str] | None = None) -> httpx.Response:
    for attempt in range(3):
        await asyncio.sleep(2 ** attempt)
        try:
            response = await get_once(client, sem, url, params)
            if response.status_code != 200:
                raise ValueError(f"预期 200，实际 {response.status_code}")
            return response
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code not in (502, 503, 504) or attempt == 2:
                raise
        except httpx.TransportError:
            if attempt == 2:
                raise
    raise RuntimeError("请求重试结束")


# 用途：将响应按 UTF-8 解码并返回网页树。
async def load_tree(client: httpx.AsyncClient, sem: asyncio.Semaphore, url: str) -> html.HtmlElement:
    response = await request(client, sem, url)
    return html.fromstring(response.content.decode("utf-8-sig", errors="replace"))


# 用途：查询附件下载次数，无可用数据时返回 None，保留真实的零。
async def fetch_count(client: httpx.AsyncClient, sem: asyncio.Semaphore,
                      address: str, page: str) -> int | None:
    query = parse_qs(urlsplit(address).query)
    owner = query.get("owner", [""])[0]
    file_id = query.get("wbfileid", [""])[0]
    if not owner or not file_id:
        return None
    params = dict(owner=owner, wbnewsid=file_id, type="wbnewsfile", randomid="nattach")
    endpoint = urljoin(page, "/system/resource/code/news/click/clicktimes.jsp")
    response = await request(client, sem, endpoint, params)
    try:
        data = response.json()
    except ValueError:
        return None
    count = data.get("wbshowtimes") if isinstance(data, dict) else None
    return count if type(count) is int and count >= 0 else None


# 用途：补全一条通知的正文和附件，不下载附件，正文为空时返回 None。
async def complete_notice(client: httpx.AsyncClient, sem: asyncio.Semaphore, row: Row) -> Record | None:
    page = row["url"]
    tree = await load_tree(client, sem, page)
    parts = tree.xpath('//div[@class="v_news_content"]//p')
    text = sync.clean(" ".join(p.text_content() for p in parts))
    # 部分通知只有空段落和表格。保留单元格之间的分隔，排除脚本与样式。
    if not text:
        pieces = tree.xpath(
            '//div[@class="v_news_content"]//text()'
            '[not(ancestor::script or ancestor::style or ancestor::noscript)]'
        )
        text = sync.clean(" ".join(pieces))
    if not text:
        print("跳过空正文", page)
        return None
    files: list[Attachment] = []
    for node in tree.xpath("//li/a[contains(@href, '/system/_content/download.jsp')]"):
        address = urljoin(page, node.get("href"))
        count = await fetch_count(client, sem, address, page)
        files.append(Attachment(name=sync.clean(node.text_content()), url=address, count=count))
    return Record(**row, content=text, attachments=files)


# 用途：过滤重复网址，按剩余目标分批补全本页，空正文留出的缺口由后续批次补足。
async def collect_page(client: httpx.AsyncClient, sem: asyncio.Semaphore, rows: list[Row],
                       seen: set[str], limit: int, path: Path, workers: int) -> None:
    queued = seen.copy()
    todo: list[Row] = []
    for row in rows:
        if row["url"] not in queued:
            todo.append(row)
            queued.add(row["url"])
    pos = 0
    while pos < len(todo) and len(seen) < limit:
        batch = todo[pos:pos + min(workers, limit - len(seen))]
        records = await complete_batch(client, sem, batch)
        save_batch(records, seen, limit, path)
        pos += len(batch)
        print(f"已保存 {len(seen)}/{limit}")


# 用途：按顺序翻页，复用原来的解析和续采逻辑，核对文件后返回总数。
async def crawl(client: httpx.AsyncClient, start: str, limit: int, path: Path, workers: int) -> int:
    sem = asyncio.Semaphore(workers)
    seen = sync.saved_urls(path)
    visited: set[str] = set()
    origin = urlsplit(start).netloc
    page = start
    while page and page not in visited and len(seen) < limit:
        if not origin or urlsplit(page).scheme != "https" or urlsplit(page).netloc != origin:
            raise ValueError("仅接受同站 HTTPS 页面")
        visited.add(page)
        tree = await load_tree(client, sem, page)
        rows = [r for r in sync.read_list(tree, page) if urlsplit(r["url"]).scheme == "https"
                and urlsplit(r["url"]).netloc == origin]
        if not rows:
            raise ValueError("未找到本站通知")
        await collect_page(client, sem, rows, seen, limit, path, workers)
        page = sync.next_page_url(tree, page)
    if sync.saved_urls(path) != seen:
        raise ValueError("文件和内存中的网址不一致")
    return len(seen)


BASE = "https://demo.invalid"


# 用途：返回一条虚构摘要。
def sample(key: str) -> Row:
    return Row(title=key, publisher="虚构社团", date="示例日期", url=BASE + "/" + key)


# 用途：生成带正文的虚构记录。
def full(key: str) -> Record:
    return Record(**sample(key), content="正文" + key, attachments=[])


# 用途：对本地模拟地址返回列表、正文或附件次数，意外请求会报错。
async def mock(req: httpx.Request) -> httpx.Response:
    key = req.url.path[1:]
    if key == "404":
        return httpx.Response(404)
    if key == "query":
        return httpx.Response(200, text=req.url.params["page"])
    if key.endswith("clicktimes.jsp"):
        assert dict(req.url.params) == dict(owner="7", wbnewsid="8", type="wbnewsfile", randomid="nattach")
        return httpx.Response(200, json={"wbshowtimes": 0})
    if key in ("first", "last"):
        keys = "aab" if key == "first" else "cd"
        links = "".join(f'<li>【虚构社团】<a href="/{k}">{k}</a><span>示例日期</span></li>' for k in keys)
        more = '<a href="/last">下页</a>' if key == "first" else ""
        return httpx.Response(200, text=f'<ul class="list-gl">{links}</ul>{more}')
    assert key in ("a", "b", "c", "d"), key
    if key == "c":
        return httpx.Response(200, text='<div class="v_news_content"><p> </p><style>x</style>'
                              '<table><tr><td>正文c</td></tr></table><script>y</script></div>')
    body = "" if key == "b" else "正文" + key
    extra = '<li><a href="/system/_content/download.jsp?owner=7&amp;wbfileid=8">示例</a></li>' if key == "a" else ""
    return httpx.Response(200, text=f'<div class="v_news_content"><div><p>{body}</p></div></div>{extra}')


# 用途：读回 CSV 并恢复附件列表，检查表头和全部字段。
def readback(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == sync.FIELDS
        records = list(reader)
    for item in records:
        item["attachments"] = json.loads(item["attachments"])
    return records


# 用途：单独检测一个动手，返回响应信息、批次顺序或读回结果。
async def case(client: httpx.AsyncClient, group: int, i: int, folder: Path) -> object:
    sem = asyncio.Semaphore(3 if group == 2 else 1)
    if group == 1:
        if i == 1:
            try:
                await get_once(client, sem, BASE + "/404")
            except httpx.HTTPStatusError as error:
                return error.response.status_code
            return "未抛出状态异常"
        if i == 0:
            response = await get_once(client, sem, BASE + "/query", {"page": "2"})
            return response.status_code, response.text
        used = []

        # 用途：在发送时检查是否占用了传入的唯一名额。
        async def handle(req: httpx.Request) -> httpx.Response:
            used.append(sem.locked())
            return httpx.Response(200)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as local:
            await get_once(local, sem, BASE + "/a")
        return used, sem.locked()
    if group == 2:
        active = peak = 0

        # 用途：模拟一条较慢的通知并记录并发度，隔离动手 1。
        async def stub(c: httpx.AsyncClient, s: asyncio.Semaphore, row: Row) -> Record | None:
            nonlocal active, peak
            assert c is client and s is sem, "请复用传入的 client 和 sem"
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.02 if row["title"] == "a" else 0.001)
            active -= 1
            return None if row["title"] == "b" else full(row["title"])

        keys = ("", "ac", "abc")[i]
        with patch.dict(globals(), complete_notice=stub):
            result = await complete_batch(client, sem, [sample(k) for k in keys])
        assert isinstance(result, list)
        return [r["title"] if r is not None else None for r in result], peak
    path = folder / f"{i}.csv"
    sync.append_notice(path, full("a"))
    seen = sync.saved_urls(path)
    keys = ("abcc", "cd", "c")[i]
    records = [None if k == "b" else full(k) for k in keys]
    result = save_batch(records, seen, (5, 2, 1)[i], path)
    actual = readback(path)
    assert result is None and actual == [full(r["title"]) for r in actual]
    return [r["title"] for r in actual], sorted(seen)


# 用途：通过模拟网络联测翻页、空正文补位、附件零次、续采和全部 CSV 字段。
async def integration(folder: Path) -> None:
    path = folder / "all.csv"
    calls: list[str] = []

    # 用途：记录联测请求路径并返回模拟响应。
    async def handle(req: httpx.Request) -> httpx.Response:
        calls.append(req.url.path.split("/")[-1])
        return await mock(req)

    expected = [full(k) for k in "acd"]
    expected[0]["attachments"] = [Attachment(name="示例", count=0,
        url=BASE + "/system/_content/download.jsp?owner=7&wbfileid=8")]
    print("联测 两页 aab、cd，b 空正文，先取 2 再续到 3。预期 a、c、d，附件次数 0")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        n = await crawl(client, BASE + "/first", 2, path, 2)
        assert n == 2 and readback(path) == expected[:2] and "d" not in calls
        n = await crawl(client, BASE + "/first", 3, path, 2)
        print("请求顺序", calls)
        actual = readback(path)
        print("实际标题", [r["title"] for r in actual], "首条附件", actual[0]["attachments"])
        assert n == 3 and actual == expected
        assert all(calls.count(k) == 1 for k in ("a", "c", "d", "clicktimes.jsp"))
    print("离线联测通过")


# 用途：识别未作答函数，返回待完成题号。
def pending() -> list[int]:
    todo: list[int] = []
    for i, fn in enumerate((get_once, complete_batch, save_batch), 1):
        node = ast.parse(inspect.getsource(fn)).body[0]
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                todo.append(i)
    return todo


# 用途：逐项展示输入、预期和实际值，汇总三组结果，全通过后自动联测。
async def check() -> None:
    a, c = BASE + "/a", BASE + "/c"
    groups = [
        [("query，page=2", (200, "2")), ("404 异常状态", 404), ("容量1，发送中与结束后是否占满", ([True], False))],
        [("空批次，返回顺序与峰值", ([], 0)), ("ac，a较慢，模拟补全峰值", (["a", "c"], 2)),
         ("abc，b为空，模拟补全峰值", (["a", None, "c"], 3))],
        [("已存a，a/空/c/c，目标5", (["a","c"], [a,c])), ("已存a，c/d，目标2", (["a","c"], [a,c])),
         ("已存a，c，目标1", (["a"], [a]))],
    ]
    todo = pending()
    failed: list[str] = []
    scores: list[int] = []
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        async with httpx.AsyncClient(transport=httpx.MockTransport(mock)) as client:
            for k, tests in enumerate(groups, 1):
                passed = 0
                if k in todo:
                    print(f"动手 {k} 待完成")
                else:
                    for i, (label, expected) in enumerate(tests):
                        key = f"{k}.{i+1}"
                        print(f"\n{key} 输入 {label}，预期 {expected!r} ({type(expected).__name__})", flush=True)
                        try:
                            actual = await asyncio.wait_for(case(client, k, i, folder), 3)
                            print(f"实际 {actual!r} ({type(actual).__name__})")
                            if actual == expected and type(actual) is type(expected):
                                print("通过")
                                passed += 1
                                continue
                        except Exception:
                            traceback.print_exc()
                        print("未通过")
                        failed.append(key)
                print(f"动手 {k} 已通过 {passed}/3")
                scores.append(passed)
        print("\n成绩汇总")
        for k, score in enumerate(scores, 1):
            print(f"动手 {k} {score}/3")
        print(f"测试已通过 {sum(scores)}/9，待完成 {todo}，失败项 {failed}")
        if sum(scores) == 9:
            try:
                await asyncio.wait_for(integration(folder), 25)
            except Exception:
                print("离线联测未通过")
                traceback.print_exc()


# 用途：默认执行离线自测，显式联网时采集到指定 CSV 并报告总耗时。
async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--start")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if not args.live:
        await check()
        return
    if pending() or not args.start or not args.output or args.output.suffix.lower() != ".csv":
        print("先完成三个动手，再指定 --start 和 --output 新文件.csv")
        return
    if args.limit < 1 or args.workers < 1:
        print("目标和并发数必须为正数")
        return
    start = time.perf_counter()
    async with httpx.AsyncClient(timeout=15, follow_redirects=False) as client:
        n = await crawl(client, args.start, args.limit, args.output, args.workers)
    print(f"已保存 {n}/{args.limit}，总耗时 {time.perf_counter()-start:.3f} 秒")


if __name__ == "__main__":
    asyncio.run(main())
