import csv
import re
from itertools import islice
from urllib.parse import urljoin
from pathlib import Path

import requests
from bs4 import BeautifulSoup, Tag

url = "https://jwch.fzu.edu.cn/jxtz.htm"
script_dir = Path(__file__).resolve().parent


# 换用了生成器
def iter_fetch_page(session, url):
    current_url = url

    while current_url:
        try:
            response = session.get(current_url, timeout=10)
            response.encoding = response.apparent_encoding
        except requests.exceptions.RequestException as e:
            print(f"请求失败：{url}")
            print(e)
            return

        soup = BeautifulSoup(response.text, "html.parser")

        links = soup.select("li:has(> span.doclist_time)")
        for link in links:
            date_tag = link.select_one("span.doclist_time")
            a_tag = link.select_one("a[href]")

            if date_tag is None or a_tag is None:  # 不然 pylance 会报静态类型检查错误
                continue

            href = a_tag.get("href")

            full_link = ""
            if isinstance(href, str):
                full_link = urljoin("https://jwch.fzu.edu.cn/", href)
            else:
                continue

            try:
                link_response = session.get(full_link, timeout=10)
            except requests.exceptions.RequestException as e:
                print(f"请求失败：{full_link}")
                print(e)
                continue

            full_link_soup = BeautifulSoup(link_response.content, "html.parser")

            uncontented = full_link_soup.select_one("div.v_news_content")
            if isinstance(uncontented, Tag):
                strcontent = uncontented.get_text(separator="", strip=True)
            else:
                strcontent = ""

            files = full_link_soup.select('li:has(> a[href*="news.DownloadAttachUrl"])')

            file_infos = []

            for file in files:
                query_params = {}

                file_name = (
                    a.get_text(strip=True) if (a := file.select_one("a")) else ""
                )
                download_link = a["href"] if (a := file.select_one("a")) else ""

                match_script = file.select_one("script")
                if match_script is not None:
                    match_text = match_script.get_text(strip=True)
                else:
                    match_text = ""
                match = re.search(
                    r'\s*getClickTimes\((\d*)\s*,\s*(\d*)\s*,\s*"(\w*)"\s*,\s*"(\w*)"\s*',
                    match_text,
                )

                file_count_json = None
                if match:
                    query_params = {
                        "wbnewsid": match.group(1),
                        "owner": match.group(2),
                        "type": match.group(3),
                        "randomid": "n" + match.group(4),
                    }
                    try:
                        file_count_json = session.get(
                            "https://jwch.fzu.edu.cn/system/resource/code/news/click/clicktimes.jsp",
                            params=query_params,
                            timeout=10,
                        ).json()
                    except requests.exceptions.RequestException as e:
                        print("文件计数请求失败")
                        print(e)

                if isinstance(file_count_json, dict):
                    file_count = file_count_json["wbshowtimes"]
                else:
                    file_count = 0

                if not isinstance(download_link, str):
                    download_link = ""

                file_infos.append(
                    {
                        "file_name": file_name,
                        "download_link": "https://jwch.fzu.edu.cn" + download_link,
                        "file_count": file_count,
                    }
                )

            total_file_info = "\n\n".join(
                f"附件名称：{info['file_name']}\n下载链接：{info['download_link']}\n下载计次：{info['file_count']}"
                for info in file_infos
            )

            notice = {
                "date": date_tag.get_text(strip=True),
                "title": a_tag.get_text(strip=True),
                "href": full_link,
                "department": "".join(
                    link.find_all(string=True, recursive=False)
                ).strip("【】\n\r\t "),
                "content": strcontent,
                "file_info": total_file_info,
            }
            yield notice

        next_tag = soup.select_one("span.p_next > a[href]")
        if next_tag and isinstance((next_href := next_tag.get("href")), str):
            current_url = urljoin(current_url, next_href)
        else:
            current_url = None


with (
    requests.Session() as session,
    open(script_dir / "jwch.csv", "w", encoding="utf-8-sig", newline="") as f,
):
    writer = csv.DictWriter(
        f, fieldnames=["department", "title", "date", "href", "content", "file_info"]
    )
    writer.writeheader()
    for notice in islice(iter_fetch_page(session, url), 500):
        writer.writerow(notice)
