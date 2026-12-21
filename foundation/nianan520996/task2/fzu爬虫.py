import re
import time
import os
from bs4 import BeautifulSoup
from urllib.parse import urljoin

import requests

LIST_URL = "https://jwch.fzu.edu.cn/jxtz/{}.htm"
save_dir = "./fzu_notice"
os.makedirs(save_dir, exist_ok=True)
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36 Edg/159.0.0.0"
}
MAX_ITEMS = 500
START_PAGE = 217


def clean_text(s: str) -> str:
    s = re.sub(r"[【】\(\)\[\]]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def safe_filename(title: str) -> str:
    title = clean_text(title)
    title = re.sub(r'[\\/:*?"<>|]', "_", title).strip()
    return title[:150]


if __name__ == "__main__":
    k = 0
    m = START_PAGE
    used_names = {}
    while k < MAX_ITEMS and m > 0:
        page_url = LIST_URL.format(m)
        m -= 1
        resp=requests.get(page_url, timeout=15)
        resp.encoding = "utf-8"
        items = re.findall(r'<a href="(.*?)" target="_blank" title="(.*?)".*?>', resp.text)
        for href, title in items:
            if k >= MAX_ITEMS:
                break
            detail_url = urljoin(page_url, href)
            m_id = re.search(r"info/\d+/(\d+)\.htm|wbnewsid=(\d+)", detail_url)
            dedup_key = ("id", next(g for g in m_id.groups() if g)) if m_id else ("url", detail_url)
            detail = requests.get(detail_url, timeout=15)
            detail.encoding = "utf-8"
            name = safe_filename(title)
            if name in used_names:  # 同名不同文的通知，用链接中的编号区分，避免覆盖(ai加的,本来没有考虑到)
                ids = re.findall(r"\d+", href)
                name = f"{name}_{ids[-1] if ids else used_names[name]}"
            used_names[name] = used_names.get(name, 0) + 1
            filename = name + ".html"
            soup=BeautifulSoup(detail.text, "lxml")
            dtext=[p.text.strip() for p in soup.select("p") ]
            text="\n".join(dtext)
            with open(os.path.join(save_dir, filename), "w", encoding="utf-8") as fp:
                fp.write(text)
            print(filename + " 保存成功！")
            k += 1
            time.sleep(0.2)
    print(f"完成，共保存 {k} 条通知。")