"""公开教学通知采集。Python 3.10+，依赖 requests 和 lxml。

先运行 Foundation2/教程/01_网页解析/14_check_crawler.py 离线检查。
联网时传入 --start 列表页网址 --limit 3 --output 本地CSV路径。
limit 是目标总条数。重复运行会扫描已有 CSV，从首页开始跳过已保存的详情。
"""
import argparse
import csv
import json
import time
from pathlib import Path
from urllib.parse import parse_qs, urljoin, urlsplit

import requests
from lxml import html

FIELDS = ["title", "publisher", "date", "url", "content", "attachments"]


# 用途：合并换行和多余空白，返回单行文字。
def clean(text: str) -> str:
    return " ".join(text.split())


# 用途：读取直接属于 li 的发布部门，去掉外层装饰括号。
def read_publisher(node) -> str:
    for text in node.xpath("./text()"):
        text = clean(text)
        if text.startswith("【") and text.endswith("】"):
            return text[1:-1].strip()
    return ""


# 用途：从列表页按顺序返回标题和链接齐全的通知摘要。
def read_list(tree, page_url: str) -> list[dict]:
    rows = []
    for node in tree.xpath('//ul[@class="list-gl"]/li'):
        href = node.xpath("string(./a/@href)").strip()
        title = clean(node.xpath("string(./a)"))
        if title and href:
            rows.append(dict(title=title, url=urljoin(page_url, href),
                             date=clean(node.xpath("string(./span)")),
                             publisher=read_publisher(node)))
    return rows


# 用途：用当前页作基准拼接下页网址，末页返回 None。
def next_page_url(tree, page_url: str) -> str | None:
    hrefs = tree.xpath('//a[normalize-space(.)="下页"]/@href')
    if not hrefs or not hrefs[0].strip():
        return None
    return urljoin(page_url, hrefs[0].strip())


# 用途：限制请求间隔，对超时和临时服务器错误最多重试两次，返回成功的响应。
def request(url: str, params=None) -> requests.Response:
    for attempt in range(3):
        time.sleep(2 ** attempt)
        try:
            response = requests.get(url, params=params, timeout=15, allow_redirects=False)
            if response.status_code in (502, 503, 504) and attempt < 2:
                continue
            response.raise_for_status()
            if response.status_code != 200:
                raise requests.HTTPError(f"未预期的状态码 {response.status_code}", response=response)
            return response
        except (requests.Timeout, requests.ConnectionError):
            if attempt == 2:
                raise


# 用途：读取一个 UTF-8 页面，返回 HTML 树。
def load_tree(url: str):
    response = request(url)
    response.encoding = "utf-8-sig"
    return html.fromstring(response.text)


# 用途：组装附件计数参数，保留零次；缺参数或无有效次数时返回 None。
def fetch_count(address: str, page_url: str) -> int | None:
    query = parse_qs(urlsplit(address).query)
    owner = query.get("owner", [""])[0]
    file_id = query.get("wbfileid", [""])[0]
    if not owner or not file_id:
        return None
    params = dict(owner=owner, wbnewsid=file_id, type="wbnewsfile", randomid="nattach")
    endpoint = urljoin(page_url, "/system/resource/code/news/click/clicktimes.jsp")
    try:
        data = request(endpoint, params).json()
    except requests.exceptions.JSONDecodeError:
        return None
    count = data.get("wbshowtimes") if isinstance(data, dict) else None
    return count if type(count) is int and count >= 0 else None


# 用途：读取详情页的附件名称、网址和计数，不下载附件。
def collect_attachments(tree, page_url: str) -> list[dict]:
    result = []
    for node in tree.xpath("//li/a[contains(@href, '/system/_content/download.jsp')]"):
        url = urljoin(page_url, node.get("href"))
        result.append(dict(name=clean(node.text_content()), url=url, count=fetch_count(url, page_url)))
    return result


# 用途：访问一次详情页，补全通知；没有可提取的正文时返回 None。
def complete_notice(row: dict) -> dict | None:
    tree = load_tree(row["url"])
    parts = tree.xpath('//div[@class="v_news_content"]//p')
    text = clean(" ".join(node.text_content() for node in parts))
    if not text:
        print("跳过空正文，待核对", row["url"])
        return None
    record = row.copy()
    record["content"] = text
    record["attachments"] = collect_attachments(tree, row["url"])
    return record


# 用途：检查已保存记录，返回已收录的详情网址集合；文件不存在时返回空集合。
def saved_urls(path: Path) -> set[str]:
    seen = set()
    if not path.exists() or path.stat().st_size == 0:
        return seen
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != FIELDS:
            raise ValueError("表头不匹配，请检查输出文件")
        for record in reader:
            url = record.get("url")
            if (None in record or not url or url in seen or not record.get("title")
                    or not record.get("content") or not record.get("attachments")
                    or not isinstance(json.loads(record["attachments"]), list)):
                raise ValueError(f"第 {reader.line_num} 行重复或不完整，请检查 CSV")
            seen.add(url)
    with path.open("rb") as stream:
        stream.seek(-1, 2)
        if stream.read(1) not in (b"\r", b"\n"):
            raise ValueError("末行缺少换行，为避免拼接两行已停止追加")
    return seen


# 用途：追加一条完整通知，首次写入表头，关闭文件后返回。
def append_notice(path: Path, record: dict) -> None:
    first = not path.exists() or path.stat().st_size == 0
    data = record.copy()
    data["attachments"] = json.dumps(data["attachments"], ensure_ascii=False)
    with path.open("a", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        if first:
            writer.writeheader()
        writer.writerow(data)


# 动手 1 | 改造第 12 课 collect_notices 的内层 for 循环。
# 输入  page_rows 是本页摘要列表，seen 是已存网址集合，limit 是总目标，path 是 CSV 路径。
# 例子  已保存 A，本页依次为 A、空正文 B、C、D，limit=2。只读取 B 和 C，只写 C。
# 每轮先检查是否够数，再跳过重复。complete_notice(row) 自己读详情，返回字典或 None。
# 用 append_notice(path, record) 保存成功后再 seen.add(...)。可打印 len(seen) 和 limit。
# 用途：处理当前页，逐条追加有效通知并原地更新 seen，调用方无需返回值。
def collect_page(page_rows: list[dict], seen: set[str], limit: int, path: Path) -> None:
    for row in page_rows:
        if len(seen) >= limit:
            break
        url = row["url"]
        if url in seen:
            continue
        record = complete_notice(row)
        if not record:
            continue
        append_notice(path,record)
        seen.add(url)
        print(f"已采集 {len(seen)}/{limit} 条通知")


# 用途：从首页开始翻页，跳过已保存记录并报告实际收集总数。
def crawl(start: str, limit: int, path: Path) -> int:
    seen = saved_urls(path)
    visited_pages = set()
    now_url = start
    origin = urlsplit(start).netloc
    print("已有", len(seen), "目标", limit)
    while now_url and now_url not in visited_pages and len(seen) < limit:
        if urlsplit(now_url).netloc != origin or urlsplit(now_url).scheme != "https":
            raise ValueError("下页不在原站点，停止访问")
        visited_pages.add(now_url)
        print("列表页", now_url)
        tree = load_tree(now_url)
        page_rows = [r for r in read_list(tree, now_url)
                     if urlsplit(r["url"]).netloc == origin and urlsplit(r["url"]).scheme == "https"]
        if not page_rows:
            raise ValueError("未找到本站通知，请检查列表页结构")
        collect_page(page_rows, seen, limit, path)
        now_url = next_page_url(tree, now_url)
    if saved_urls(path) != seen:
        raise ValueError("文件和内存中的网址不一致")
    print("已保存", len(seen), "条", "已达目标" if len(seen) >= limit else "未达到目标")
    return len(seen)


# 用途：读取命令行选项，只有显式指定列表页和输出位置才启动采集。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.start or not args.output:
        parser.print_help()
        return
    if args.limit < 0 or args.output.suffix.lower() != ".csv":
        parser.error("目标条数应为非负整数，输出路径应以 .csv 结尾")
    crawl(args.start, args.limit, args.output)


if __name__ == "__main__":
    main()
