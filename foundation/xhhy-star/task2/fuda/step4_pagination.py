import requests
import time
from bs4 import BeautifulSoup
from urllib.parse import urljoin,urlparse,parse_qs
from pathlib import Path
import json
import re
import csv

def clean_text(text):
    text = re.sub(r'\s+', ' ', text)  # 替换多个空白字符为一个空格
    return text.strip()  # 去除首尾空白字符
def get_download_count(file_id, owner):
    url = "https://jwch.fzu.edu.cn/system/resource/code/news/click/clicktimes.jsp"

    params = {
        "wbnewsid": file_id,
        "owner": owner,
        "type": "wbnewsfile",
        "randomid": "nattach"
    }

    try:
        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()
        data = response.json()
        return data["wbshowtimes"]

    except (requests.exceptions.RequestException, ValueError, KeyError) as e:
        print("下载次数获取失败:", e)
        return None
def get_detail(full_url):
    try:
        detail_response = requests.get(full_url, timeout=15)
        detail_response.raise_for_status()
    except requests.exceptions.RequestException as e:
        print("网页请求失败:", e)
        return "",[]

    detail_response.encoding = detail_response.apparent_encoding
    detail_soup = BeautifulSoup(detail_response.text, "html.parser")
    attachment_tags = detail_soup.select('a[href*="download.jsp"]')
    attachments = []
    for tag in attachment_tags:
        attachment_name = clean_text(tag.get_text(strip=True))
        attachment_href = tag.get("href")
        attachment_url = urljoin(detail_response.url,attachment_href)
        parsed_url = urlparse(attachment_url)
        params = parse_qs(parsed_url.query)
        if not params.get("wbfileid") or not params.get("owner"):
            print("附件参数不全:", attachment_url)
            continue
        file_id = params["wbfileid"][0]
        owner = params["owner"][0]
        download_count = get_download_count(file_id, owner)
        time.sleep(1)
        attachment_info = {
                    "name": attachment_name,
                    "url": attachment_url,
                    "file_id": file_id,
                    "download_count": download_count
                }
        attachments.append(attachment_info)
        '''download_response = requests.get(attachment_url, timeout=15)
        print(download_response.status_code)
        print(download_response.headers.get("Content-Type"))
        download_response.raise_for_status()
        file_path = Path(__file__).parent / f"{file_id}_{attachment_name}"
        with open(file_path, "wb") as f:
            f.write(download_response.content)
            '''
        print(file_id)
        print(attachment_url)
    content_tag = detail_soup.find("div", id="detailCon")
    if content_tag is None:
        print("没有找到内容标签")
        return "",[]
    return clean_text(content_tag.get_text(strip=True)),attachments
urls = ["https://jwch.fzu.edu.cn/jxtz.htm"]
file_path = Path(__file__).parent / "all_notices.json"

if file_path.exists():
    with open(file_path, "r", encoding="utf-8") as f:
        notices = json.load(f)
else:
    notices = []
visited_urls = {notice["url"] for notice in notices}
for page in range(216, 186, -1):
    url = f"https://jwch.fzu.edu.cn/jxtz/{page}.htm"
    urls.append(url)
for url in urls:
    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        print("网页请求失败:", e)
        time.sleep(30)
        break

    response.encoding = response.apparent_encoding
    soup = BeautifulSoup(response.text, "html.parser")

    notice_list = soup.find("ul", class_="list-gl")
    if notice_list is None:
        print("没有找到通知列表")
        continue

    items = notice_list.find_all("li")

    for item in items:
        a = item.find("a")
        date_tag = item.find("span", class_="doclist_time")
        if a is None or date_tag is None:
            print("没有找到标题或日期")
            continue
        title = clean_text(a.get_text())
        date = date_tag.get_text().strip()
        href = a.get("href")
        full_url = urljoin(response.url, href)
        if full_url in visited_urls:
            continue
        content, attachments = get_detail(full_url)
        if not content:
            continue
        time.sleep(1)  # 避免请求过快
        print(title)
        print(content)
        print(full_url)
        print("=====================================")
        text = item.get_text(strip=True)
        match = re.search(r"【(.*?)】", text)
        if match is not None:
            author = clean_text(match.group(1))
        else:
            author = ""
        print("作者:", author)
        notice  = {
            "title": title,
            "date": date,
            "url": full_url,
            "author": author,
            "content": content,
            "attachments": attachments
        }
        notices.append(notice)
        print(f"当前已爬取通知数量: {len(notices)}")
        visited_urls.add(full_url)
        file_path = Path(__file__).parent / "all_notices.json"
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(notices, f, ensure_ascii=False, indent=4)
    time.sleep(1)
file_path = Path(__file__).parent / "all_notices.json"

with open(file_path, "w", encoding="utf-8") as f:
    json.dump(notices, f, ensure_ascii=False, indent=4)
    csv_file_path = Path(__file__).parent / "all_notices.csv"
with open(csv_file_path, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=["通知人", "标题", "日期", "详情链接", "正文", "附件"])
    writer.writeheader()

    for notice in notices:
        writer.writerow({
            "通知人": notice["author"],
            "标题": notice["title"],
            "日期": notice["date"],
            "详情链接": notice["url"],
            "正文": notice["content"],
            "附件": "; ".join([f"{att['name']}|下载次数: {att['download_count']} |{att['url']}" for att in notice["attachments"]])
        })

print("成功爬取通知数量:", len(notices))
