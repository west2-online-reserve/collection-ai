"""用 Playwright 爬取知乎“编程”话题下 20 个问题的回答。"""

import csv
from pathlib import Path

from playwright.sync_api import sync_playwright

# 这 20 个问题来自 https://www.zhihu.com/topic/19554298/top-answers
ids = [
    "328444462",
    "26742539",
    "344204034",
    "356351510",
    "21747929",
    "617695917",
    "27462559",
    "20964366",
    "33573424",
    "34098079",
    "23148377",
    "23844552",
    "537844401",
    "360729923",
    "429150333",
    "30325795",
    "43618397",
    "494519458",
    "270352528",
    "497344549",
]


def clean(text):
    return text.replace("\u200b", "").replace("\xa0", " ").strip()


with sync_playwright() as p:
    browser = p.chromium.launch(channel="msedge", headless=False)
    page = browser.new_page()
    page.goto("https://www.zhihu.com/signin")
    input("请扫码登录知乎，登录后按回车……")

    rows = []
    for number, question_id in enumerate(ids, start=1):
        page.goto("https://www.zhihu.com/question/" + question_id)
        page.wait_for_timeout(2500)

        title = clean(page.locator("h1").first.inner_text())

        button = page.locator(".QuestionRichText button")
        if button.count() > 0:
            button.first.click()
            page.wait_for_timeout(500)

        if page.locator(".QuestionRichText").count() > 0:
            description = clean(page.locator(".QuestionRichText").first.inner_text())
        else:
            description = ""

        for _ in range(3):
            if page.locator(".AnswerItem").count() >= 10:
                break
            page.mouse.wheel(0, 3000)
            page.wait_for_timeout(1500)

        answers = []
        for index in range(10):
            item = page.locator(".AnswerItem").nth(index)
            answers.append(clean(item.locator(".RichText").first.inner_text()))

        rows.append([title, description, "\n\n".join(answers)])
        print(number, title)

    browser.close()

output = Path(__file__).parent / "data" / "zhihu_topic.csv"
with output.open("w", encoding="utf-8-sig", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["问题名", "问题具体内容", "回答信息"])
    writer.writerows(rows)

print("完成，共", len(rows), "个问题")
