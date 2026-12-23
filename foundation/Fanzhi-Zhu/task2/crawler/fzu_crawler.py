"""爬取福州大学教务处的教学通知，保存成 CSV。"""

import csv
import json
import re
from pathlib import Path
from urllib.parse import parse_qs, urljoin, urlparse

import requests
from bs4 import BeautifulSoup

base = "https://jwch.fzu.edu.cn/"
count_url = base + "system/resource/code/news/click/clicktimes.jsp"
data_dir = Path(__file__).parent / "data"
notice_file = data_dir / "fzu_notices.csv"
attachment_file = data_dir / "fzu_attachments.csv"
total = 600

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0.0.0"
}

notice_fields = ["通知人", "标题", "发布时间", "详细链接", "正文", "附件信息"]
attachment_fields = [
    "通知人",
    "标题",
    "发布时间",
    "详细链接",
    "附件名",
    "附件下载次数",
    "附件链接",
]


def clean(text):
    """去掉回车、换行和多余空格。"""
    text = text.replace("\u3000", " ").replace("\xa0", " ").replace("\u200b", "")
    return re.sub(r"\s+", " ", text).strip()


data_dir.mkdir(exist_ok=True)

# 1. 先打开第一页，看看一共有多少页。
first_html = requests.get(base + "jxtz.htm", headers=headers, timeout=20).text
max_page = max(int(n) for n in re.findall(r"jxtz/(\d+)\.htm", first_html))

# 2. 从第一页和最后一页开始往回读，直到凑够 600 条。
links = {}
pages = ["jxtz.htm"] + ["jxtz/" + str(page) + ".htm" for page in range(max_page, 0, -1)]

for page in pages:
    if len(links) >= total:
        break

    response = requests.get(urljoin(base, page), headers=headers, timeout=20)
    response.encoding = "utf-8"
    soup = BeautifulSoup(response.text, "html.parser")

    for li in soup.select("ul.list-gl li"):
        date_tag = li.select_one(".doclist_time")
        title_tag = li.select_one("a[href]")
        if date_tag is None or title_tag is None:
            continue

        href = title_tag["href"]
        if "content.jsp" in href:  # 需要登录，跳过
            continue

        author = re.search(r"【(.*?)】", li.get_text(" ", strip=True)).group(1)
        item = {
            "通知人": clean(author),
            "标题": clean(title_tag.get_text()),
            "发布时间": clean(date_tag.get_text()),
            "详细链接": urljoin(base, href),
        }
        links[item["详细链接"]] = item

# 取最新的一部分。
links = sorted(links.values(), key=lambda x: x["发布时间"], reverse=True)[:total]
print("找到", len(links), "条通知")

# 3. 读已经抓好的通知，这样重新运行时可以跳过。
if notice_file.exists():
    with notice_file.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
else:
    rows = []
    with notice_file.open("w", encoding="utf-8-sig", newline="") as file:
        csv.DictWriter(file, fieldnames=notice_fields).writeheader()

done = {row["详细链接"] for row in rows}

# 4. 抓详情，每抓一条就立刻写进 CSV。
with notice_file.open("a", encoding="utf-8-sig", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=notice_fields)

    for item in links:
        url = item["详细链接"]
        if url in done:
            continue

        print("正在抓：", item["标题"])
        response = requests.get(url, headers=headers, timeout=20)
        response.encoding = "utf-8"
        soup = BeautifulSoup(response.text, "html.parser")

        content = soup.select_one("#vsb_content") or soup.select_one(".v_news_content")
        body = clean(content.get_text(" ", strip=True)) if content else ""

        attachments = []
        for anchor in soup.select('a[href*="download.jsp"]'):
            href = anchor["href"]
            query = parse_qs(urlparse(href).query)
            file_id = query["wbfileid"][0]
            owner = query["owner"][0]

            count = requests.get(
                count_url,
                params={
                    "wbnewsid": file_id,
                    "owner": owner,
                    "type": "wbnewsfile",
                    "randomid": "attach",
                },
                headers={**headers, "Referer": url},
                timeout=20,
            ).json().get("wbshowtimes", 0)

            attachments.append(
                {
                    "name": clean(anchor.get_text(" ", strip=True)),
                    "downloads": count,
                    "url": urljoin(url, href),
                }
            )

        row = {
            "通知人": item["通知人"],
            "标题": item["标题"],
            "发布时间": item["发布时间"],
            "详细链接": url,
            "正文": body,
            "附件信息": json.dumps(attachments, ensure_ascii=False),
        }
        writer.writerow(row)
        file.flush()
        rows.append(row)

# 5. 把附件信息单独展开成一个 CSV，后面的数据分析会用到。
with attachment_file.open("w", encoding="utf-8-sig", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=attachment_fields)
    writer.writeheader()

    for row in rows:
        for attachment in json.loads(row["附件信息"]):
            writer.writerow(
                {
                    "通知人": row["通知人"],
                    "标题": row["标题"],
                    "发布时间": row["发布时间"],
                    "详细链接": row["详细链接"],
                    "附件名": attachment["name"],
                    "附件下载次数": attachment["downloads"],
                    "附件链接": attachment["url"],
                }
            )

print("完成，共", len(rows), "条通知")
