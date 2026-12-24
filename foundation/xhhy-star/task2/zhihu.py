import csv
import re
from pathlib import Path
from urllib.parse import urljoin

from playwright.sync_api import Error, Page, sync_playwright

base_dir = Path(__file__).resolve().parent
state_path = base_dir / "zhihu_state.json"


def visit(page: Page, url: str) -> bool:
    response = page.goto(url, wait_until="domcontentloaded", timeout=30000)
    print("页面状态码:", response.status if response else "无响应")
    if not response or response.status != 200 or "/signin" in page.url or "/captcha" in page.url:
        print("无法正常访问，停止采集。")
        return False
    return True


def collect(page: Page) -> None:
    if not visit(page, "https://www.zhihu.com/topic/19554298/top-answers"):
        return
    questions = {}
    for _ in range(11):
        page.wait_for_timeout(1800)
        for item in page.locator(".AnswerItem h2.ContentItem-title").all():
            link = item.locator('meta[itemprop="url"], a[href]').first
            if not link.count():
                continue
            url = link.get_attribute("content") or link.get_attribute("href") or ""
            match = re.match(r"https://www\.zhihu\.com/question/\d+(?=/|[?#]|$)", urljoin(page.url, url))
            if match:
                questions[match.group()] = item.inner_text().strip()
            if len(questions) == 20:
                break
        if len(questions) == 20 or page.locator('text=安全验证').count():
            break
        page.mouse.wheel(0, 3000)
    print("问题数量:", len(questions))
    if not questions:
        print("未读到公开列表，请确认页面是否需要登录或验证。")
        return

    output = base_dir / "zhihu_answers.csv"
    if output.exists():
        print("已有结果，请先备份并移开原文件。")
        return
    for i, (url, title) in enumerate(questions.items(), 1):
        if not visit(page, url):
            break
        page.wait_for_timeout(1800)
        expand = page.locator(".QuestionHeader-detail button:has-text('显示全部')").first
        if expand.is_visible():
            expand.click()
        detail = page.locator(".QuestionHeader-detail .RichText").first
        content = detail.inner_text().strip() if detail.count() else ""
        answers = {}
        for _ in range(12):
            if page.locator("text=安全验证").count() or "/signin" in page.url:
                print("需要验证或登录，停止采集。")
                return
            for item in page.locator(".AnswerItem").all():
                more = item.locator("button.ContentItem-more").first
                if more.is_visible():
                    more.click(timeout=3000)
                    page.wait_for_timeout(400)
                body = item.locator(".RichContent-inner .RichText").first
                if body.count() and not more.is_visible():
                    answer = body.inner_text().strip()
                    if answer:
                        answers[item.get_attribute("data-zop") or answer] = answer
                if len(answers) == 10:
                    break
            if len(answers) == 10:
                break
            page.mouse.wheel(0, 3000)
            page.wait_for_timeout(1600)
        print(f"第{i}题，读取到{len(answers)}条回答")
        if not answers:
            print("未读到回答，停止采集。")
            return
        with output.open("a", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            if f.tell() == 0:
                writer.writerow(["问题名", "问题具体内容", "回答信息"])
            for answer in answers.values():
                writer.writerow([title, content, answer])


if __name__ == "__main__":
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=False)
        try:
            context = browser.new_context(storage_state=str(state_path) if state_path.exists() else None)
            collect(context.new_page())
        except Error as e:
            print("浏览器访问失败，停止采集。", str(e).splitlines()[0])
        finally:
            browser.close()
