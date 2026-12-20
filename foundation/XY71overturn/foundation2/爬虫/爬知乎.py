import json
import re
from pathlib import Path
from playwright.sync_api import Page, expect
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
import csv
from datetime import datetime

def test_example(page: Page) -> None:
    page.get_by_role("combobox", name="知乎搜索").click()
    page.get_by_role("combobox", name="知乎搜索").fill("编程")
    page.get_by_text("编程", exact=True).click()
    topic_page = page
    print("链接来源：", topic_page.url)
    links = topic_page.locator('main .ContentItem-title a[href*="/question/"]')
    links.first.wait_for(state="attached")
    for link in links.all()[:5]:
        print(link.inner_text().strip(), link.get_attribute("href"))
    input("请向下滚动话题列表，以找到更多问题，完成后按回车：")
    urls = links.evaluate_all("(links) => links.map(link => link.href)")

    questions = {}
    for url in urls:
        match = re.match(r"https://www\.zhihu\.com/question/(\d+)(?:[/?#]|$)", url)
        if match:
            question_id = match.group(1)
            questions[question_id] = f"https://www.zhihu.com/question/{question_id}"

    print(f"当前页面找到 {len(questions)} 个不同问题")
    question_page = topic_page.context.new_page()
    saved = 0
    try:
        filename = f"编程话题.csv"
        output = Path(__file__).with_name(filename)

        with output.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["问题名", "问题具体内容", "回答信息"])

            for url in questions.values():
                print("正在处理：", url, flush=True)
                question_page.goto(url, wait_until="domcontentloaded")
                if save_question(question_page,writer):
                    saved+=1
                    print(f"已完成{saved}/20个问题")
                if saved>=20:
                    break
    finally:
        question_page.close()

    print(f"本次完成{saved}个问题，每题10条回答")


def save_question(page1: Page,writer)->bool:
    bodies = page1.locator(".AnswerItem .RichContent-inner")
    bodies.first.wait_for(state="visible")
    for _ in range(40):
        before = bodies.count()
        if before >= 10:
            break

        page1.mouse.wheel(0, 900)
        try:
            bodies.nth(before).wait_for(state="attached", timeout=1000)
        except PlaywrightTimeoutError:
            continue  # 这一屏可能仍是长回答，继续往下滚

    print("滚动结束，当前匹配到", bodies.count(), "条回答")
   
    texts = bodies.all_inner_texts()[:10]
    if len(texts)< 10:
        print(f"这行只读到 {len(texts)} 条，跳过")
        return False

    question_name = page1.locator("h1").first.inner_text().strip()

    # 这里找的是问题标题下方的补充描述
    detail = page1.locator(".QuestionRichText")
    question_detail = detail.first.inner_text().strip() if detail.count() else ""

    for answer in texts:
        writer.writerow([question_name, question_detail, answer])

    print(f"已写入《{question_name}》的 {len(texts)} 条回答")
    return True




if __name__ == "__main__":
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.connect_over_cdp("http://127.0.0.1:9222")
        context = browser.contexts[0]
        login_file = Path(r"E:\py项目\zhihu_login.json")
        login_state = json.loads(login_file.read_text(encoding="utf-8-sig"))
        context.add_cookies(login_state["cookies"])
        page = context.new_page()
        page.goto("https://www.zhihu.com/topics", wait_until="domcontentloaded")
        test_example(page)
