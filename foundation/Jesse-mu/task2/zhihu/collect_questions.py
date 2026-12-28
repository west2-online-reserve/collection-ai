import csv
import re
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE_DIR = Path(__file__).resolve().parent
STATE_PATH = BASE_DIR / "zhihu_state.json"
TOPIC_URL = "https://www.zhihu.com/topic/19554298/top-answers"
OUTPUT_PATH = BASE_DIR / "question.csv"

with sync_playwright() as p:
    browser = p.chromium.launch(channel="msedge",headless=False)
    context = browser.new_context(storage_state=str(STATE_PATH))
    page = context.new_page()
    page.goto(TOPIC_URL,wait_until="domcontentloaded")
    page.wait_for_selector("a[href*='/question/']",timeout=30000)

    questions = {}

    def collect_visible_questions():
        links = page.locator("a[href*='/question/']")

        for i in range(links.count()):
            a = links.nth(i)
            href = a.get_attribute("href") or ""
            title = a.inner_text().strip()
            match = re.search(r"/question/(\d+)",href)
            if not match or not title or title == "\u200b":
                continue
            qid = match.group(1)
            if qid not in questions:
                questions[qid] = {
                    "qid":qid,
                    "title":title,
                    "url":
                    f"https://www.zhihu.com/question/{qid}",
                }
        print("当前收集到的问题数量：",len(questions))

    for round_index in range(15):
        collect_visible_questions()

        if len(questions)>= 20:
            break

        page.evaluate("window.scrollBy(0,3000)")
        page.wait_for_timeout(5000)

    result = list(questions.values())[:20]
    with open(OUTPUT_PATH,"w",newline="",encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f,fieldnames=["qid","title","url"])
        writer.writeheader()
        writer.writerows(result)

    print("已保存：",OUTPUT_PATH)
    print(f"共保存{len(result)}个问题")

    for item in result:
        print(item["qid"],item["title"])
    input("按回车键关闭浏览器...")
    browser.close()