from __future__ import annotations

import argparse
import csv
import html
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


BASE_URL = "https://jwch.fzu.edu.cn/"
LIST_URL = urljoin(BASE_URL, "jxtz.htm")
DEFAULT_OUTPUT = Path("data/fzu_jwc_notices.csv")
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0 Safari/537.36"
)
CSV_FIELDS = [
    "通知人",
    "标题",
    "发布时间",
    "详细链接",
    "正文",
    "附件名称",
    "附件下载次数",
    "附件链接",
]

_thread_local = threading.local()


def clean_text(value: str) -> str:
    """Remove layout whitespace and ornamental brackets from extracted text."""
    value = html.unescape(value or "")
    value = value.replace("\u3000", " ").replace("\xa0", " ")
    value = re.sub(r"[\r\n\t]+", " ", value)
    value = re.sub(r"[\[\]【】（）()]", "", value)
    value = re.sub(r"\s{2,}", " ", value)
    return value.strip()


def get_session() -> requests.Session:
    session = getattr(_thread_local, "session", None)
    if session is not None:
        return session

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": USER_AGENT,
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.7",
        }
    )
    retry = Retry(
        total=3,
        connect=3,
        read=3,
        backoff_factor=0.8,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET", "HEAD"}),
    )
    adapter = HTTPAdapter(max_retries=retry, pool_maxsize=20)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    _thread_local.session = session
    return session


def fetch_text(url: str, timeout: tuple[int, int] = (10, 40)) -> str:
    response = get_session().get(url, timeout=timeout)
    response.raise_for_status()
    meta_charset = re.search(
        rb"charset\s*=\s*[\"']?([a-zA-Z0-9_-]+)",
        response.content[:4096],
        flags=re.IGNORECASE,
    )
    encoding = (
        meta_charset.group(1).decode("ascii")
        if meta_charset
        else response.apparent_encoding or "utf-8"
    )
    return response.content.decode(encoding, errors="replace")


def canonical_detail_url(url: str) -> str:
    """Turn legacy content.jsp links into their equivalent static detail URL."""
    parsed = urlparse(url)
    if not parsed.path.endswith("/content.jsp"):
        return url
    query = parse_qs(parsed.query)
    tree_id = (query.get("wbtreeid") or [""])[0]
    news_id = (query.get("wbnewsid") or [""])[0]
    if tree_id and news_id:
        return urljoin(BASE_URL, f"info/{tree_id}/{news_id}.htm")
    return url


def parse_list_page(page_url: str, page_html: str) -> tuple[list[dict[str, str]], str | None]:
    soup = BeautifulSoup(page_html, "html.parser")
    notices: list[dict[str, str]] = []

    for link in soup.select("ul.list-gl li a[href]"):
        row = link.find_parent("li")
        if row is None or row.select_one(".doclist_time") is None:
            continue

        href = link.get("href", "").strip()
        if not href or href.startswith(("javascript:", "#")):
            continue

        raw_row_text = row.get_text(" ", strip=True)
        date_match = re.search(r"\d{4}-\d{2}-\d{2}", raw_row_text)
        department_match = re.search(r"【([^】]+)】", raw_row_text)
        if date_match is None:
            continue

        notices.append(
            {
                "department": clean_text(department_match.group(1) if department_match else ""),
                "title": clean_text(link.get("title") or link.get_text(" ", strip=True)),
                "date": date_match.group(0),
                "url": canonical_detail_url(urljoin(page_url, href)),
            }
        )

    next_link = soup.select_one(".p_next a[href]")
    next_url = urljoin(page_url, next_link["href"]) if next_link else None
    return notices, next_url


def collect_notice_links(target: int, max_pages: int = 300) -> list[dict[str, str]]:
    # Some older notices only contain images or tables, so collect extra links
    # to guarantee the requested number of text-bearing records.
    wanted = target + max(150, int(target * 0.4))
    notices: list[dict[str, str]] = []
    seen: set[str] = set()
    page_url: str | None = LIST_URL
    page_number = 0

    while page_url and page_number < max_pages and len(notices) < wanted:
        page_number += 1
        try:
            page_html = fetch_text(page_url)
        except requests.RequestException as exc:
            print(f"[列表] 第 {page_number} 页请求失败：{exc}")
            break

        page_items, next_url = parse_list_page(page_url, page_html)
        added = 0
        for item in page_items:
            if item["url"] in seen:
                continue
            seen.add(item["url"])
            notices.append(item)
            added += 1

        print(
            f"[列表] 第 {page_number} 页：新增 {added} 条，"
            f"当前 {len(notices)} 条，目标 {target} 条"
        )
        page_url = next_url

    return notices[:wanted]


def parse_detail(page_url: str, page_html: str) -> dict[str, Any]:
    soup = BeautifulSoup(page_html, "html.parser")
    for unwanted in soup.select("script, style"):
        unwanted.decompose()

    title_node = soup.select_one(".xl_tit h4") or soup.select_one("h4")
    title = clean_text(title_node.get_text(" ", strip=True) if title_node else "")
    if not title and soup.title:
        title = clean_text(soup.title.get_text(" ", strip=True))
        title = re.sub(r"-福州大学教务处$", "", title).strip()

    page_text = soup.get_text(" ", strip=True)
    date_match = re.search(r"发布时间[：:]\s*(\d{4}-\d{2}-\d{2})", page_text)
    if date_match is None:
        date_match = re.search(r"\d{4}-\d{2}-\d{2}", page_text)
    publish_date = date_match.group(1) if date_match and date_match.lastindex else (
        date_match.group(0) if date_match else ""
    )

    content_node = soup.select_one(".v_news_content") or soup.select_one("#vsb_content")
    body = clean_text(content_node.get_text(" ", strip=True) if content_node else "")
    if not body:
        description = soup.select_one('meta[name="description"]')
        body = clean_text(description.get("content", "") if description else "")

    attachments: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for attachment_link in soup.select('a[href*="download.jsp"][href*="wbfileid="]'):
        raw_href = attachment_link.get("href", "").strip()
        attachment_url = urljoin(page_url, raw_href)
        if attachment_url in seen_urls:
            continue

        query = parse_qs(urlparse(attachment_url).query)
        file_id = (query.get("wbfileid") or [""])[0]
        owner = (query.get("owner") or [""])[0]
        if not file_id:
            continue

        seen_urls.add(attachment_url)
        attachments.append(
            {
                "name": clean_text(attachment_link.get_text(" ", strip=True)),
                "url": attachment_url,
                "file_id": file_id,
                "owner": owner,
                "download_count": "",
            }
        )

    return {
        "department": "",
        "title": title,
        "date": publish_date,
        "url": page_url,
        "body": body,
        "attachments": attachments,
    }


def fetch_attachment_counts(attachments: list[dict[str, str]]) -> None:
    """Read download counts from the site's dynamic click-count endpoint."""
    groups: dict[str, list[dict[str, str]]] = {}
    for attachment in attachments:
        groups.setdefault(attachment["owner"], []).append(attachment)

    endpoint = urljoin(BASE_URL, "/system/resource/code/news/click/dynclicksbatch.jsp")
    for owner, group in groups.items():
        file_ids = ",".join(item["file_id"] for item in group)
        try:
            response = get_session().get(
                endpoint,
                params={
                    "clickids": file_ids,
                    "owner": owner,
                    "clicktype": "wbnewsfile",
                },
                timeout=(10, 25),
            )
            response.raise_for_status()
            values = [clean_text(part) for part in response.text.split(",")]
            for attachment, value in zip(group, values, strict=False):
                attachment["download_count"] = value if value.isdigit() else ""
        except requests.RequestException:
            # A count is optional information; keep the attachment even if it fails.
            continue


def scrape_detail(item: dict[str, str]) -> dict[str, Any]:
    try:
        page_html = fetch_text(item["url"])
        detail = parse_detail(item["url"], page_html)
        detail["department"] = item["department"] or detail["department"]
        detail["title"] = detail["title"] or item["title"]
        detail["date"] = detail["date"] or item["date"]
        if detail["attachments"]:
            fetch_attachment_counts(detail["attachments"])
        return detail
    except requests.RequestException as exc:
        raise RuntimeError(f"{item['url']}：{exc}") from exc


def unique_join(values: list[str]) -> str:
    return " | ".join(value for value in values if value)


def detail_to_row(detail: dict[str, Any]) -> dict[str, str]:
    attachments: list[dict[str, str]] = detail["attachments"]
    return {
        "通知人": clean_text(detail["department"]),
        "标题": clean_text(detail["title"]),
        "发布时间": clean_text(detail["date"]),
        "详细链接": detail["url"],
        "正文": clean_text(detail["body"]),
        "附件名称": unique_join([clean_text(item["name"]) for item in attachments]),
        "附件下载次数": unique_join([item["download_count"] for item in attachments]),
        "附件链接": unique_join([item["url"] for item in attachments]),
    }


def collect_details(
    notices: list[dict[str, str]], target: int, workers: int
) -> list[dict[str, Any]]:
    details: list[dict[str, Any]] = []
    failures = 0
    incomplete = 0

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(scrape_detail, item): item for item in notices}
        for completed, future in enumerate(as_completed(futures), start=1):
            item = futures[future]
            try:
                detail = future.result()
                if detail["body"] and detail["title"]:
                    details.append(detail)
                else:
                    incomplete += 1
            except Exception as exc:
                failures += 1
                if failures <= 10:
                    print(f"[详情] 跳过失败页面：{exc}")

            if completed % 10 == 0 or completed == len(futures):
                print(
                    f"[详情] 已处理 {completed}/{len(futures)}，"
                    f"成功 {len(details)}，不完整 {incomplete}，请求失败 {failures}"
                )
            if len(details) >= target:
                for pending in futures:
                    pending.cancel()
                break

    details.sort(key=lambda item: (item["date"], item["url"]), reverse=True)
    return details[:target]


def safe_filename(name: str, fallback: str) -> str:
    name = clean_text(name)
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
    return name[:140] or fallback


def download_attachments(
    details: list[dict[str, Any]], output_dir: Path, workers: int = 4
) -> tuple[int, int]:
    output_dir.mkdir(parents=True, exist_ok=True)
    unique: dict[str, dict[str, str]] = {}
    for detail in details:
        for attachment in detail["attachments"]:
            unique.setdefault(attachment["url"], attachment)

    def download_one(attachment: dict[str, str]) -> bool:
        filename = safe_filename(
            attachment["name"], f"attachment_{attachment['file_id']}.bin"
        )
        target = output_dir / f"{attachment['file_id']}_{filename}"
        if target.exists() and target.stat().st_size > 0:
            return True
        try:
            response = get_session().get(
                attachment["url"], timeout=(15, 120), stream=True
            )
            response.raise_for_status()
            with target.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 128):
                    if chunk:
                        handle.write(chunk)
            return target.stat().st_size > 0
        except (requests.RequestException, OSError) as exc:
            print(f"[附件] 下载失败 {attachment['name']}：{exc}")
            if target.exists():
                target.unlink()
            return False

    success = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(download_one, item) for item in unique.values()]
        for completed, future in enumerate(as_completed(futures), start=1):
            success += int(future.result())
            if completed % 10 == 0 or completed == len(futures):
                print(f"[附件] 已处理 {completed}/{len(futures)}，成功 {success}")

    return success, len(unique)


def write_csv(details: list[dict[str, Any]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for detail in details:
            writer.writerow(detail_to_row(detail))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="爬取福州大学教务处教学通知")
    parser.add_argument("--limit", type=int, default=500, help="目标通知数量")
    parser.add_argument("--workers", type=int, default=8, help="详情页并发数")
    parser.add_argument("--max-pages", type=int, default=300, help="最大列表页数")
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT, help="CSV 输出路径"
    )
    parser.add_argument(
        "--download-attachments", action="store_true", help="同时下载全部附件"
    )
    parser.add_argument(
        "--attachments-dir",
        type=Path,
        default=Path("attachments"),
        help="附件保存目录",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.limit <= 0:
        raise SystemExit("--limit 必须大于 0")
    if args.workers <= 0:
        raise SystemExit("--workers 必须大于 0")

    started = time.time()
    print(f"开始抓取 {args.limit} 条教学通知……")
    notices = collect_notice_links(args.limit, args.max_pages)
    print(f"列表阶段完成，共发现 {len(notices)} 个候选链接。")

    details = collect_details(notices, args.limit, args.workers)
    write_csv(details, args.output)
    print(f"CSV 已写入：{args.output.resolve()}，共 {len(details)} 条。")

    if args.download_attachments and details:
        success, total = download_attachments(details, args.attachments_dir)
        print(f"附件下载完成：成功 {success}/{total} 个。")

    elapsed = time.time() - started
    print(f"总耗时：{elapsed:.1f} 秒")
    if len(details) < args.limit:
        raise SystemExit(
            f"只成功抓取到 {len(details)} 条，未达到目标 {args.limit} 条。"
        )


if __name__ == "__main__":
    main()
