import csv, re, time, requests
from urllib.parse import urljoin
from bs4 import BeautifulSoup

BASE = "https://jwch.fzu.edu.cn/jxtz.htm"
HEADERS = {"User-Agent": "Mozilla/5.0"}

def get_text(url):
    r = requests.get(url, headers=HEADERS, timeout=15)
    r.encoding = "utf-8"
    return r.text

def clean(s):
    return re.sub(r"\s+", " ", s or "").strip()

def parse_list(html):
    soup = BeautifulSoup(html, "html.parser")
    for li in soup.find_all("li"):
        m = re.match(r"(\d{4}-\d{2}-\d{2})\s*【(.+?)】\s*(.+)", li.get_text(" ", strip=True))
        a = li.find("a", href=True)
        if m and a:
            yield m.group(1), m.group(2), m.group(3), urljoin(BASE, a["href"])

def parse_detail(html):
    soup = BeautifulSoup(html, "html.parser")
    node = soup.find("div", class_=re.compile(r"content|article|v_news_content", re.I)) or soup.body
    return clean(node.get_text(" ", strip=True)) if node else ""

print("开始爬取福州大学教务处通知...")
with open("fzu_notices.csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["通知人", "标题", "日期", "详情链接", "正文"])
    seen = set()
    for page in range(1, 31):
        url = f"{BASE}/jxtz.htm" if page == 1 else f"{BASE}/jxtz/{page}.htm"
        print(f"[列表] 第 {page} 页: {url}")
        items = list(parse_list(get_text(url)))
        if not items:
            print(f"[列表] 第 {page} 页没有条目，结束翻页")
            break
        print(f"[列表] 第 {page} 页解析到 {len(items)} 条")
        for date, dept, title, link in items:
            if link in seen:
                continue
            seen.add(link)
            print(f"  [详情] {title[:40]}...")
            writer.writerow([clean(dept), clean(title), date, link, parse_detail(get_text(link))])
            time.sleep(0.5)
print(f"完成，共写入 {len(seen)} 条，文件: fzu_notices.csv")