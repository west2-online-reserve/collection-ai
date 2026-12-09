import argparse
import csv
import json
import re
import subprocess
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import BrowserContext, Page, TimeoutError, sync_playwright


TOPIC_URL = "https://www.zhihu.com/topic/19554298/top-answers"
TOPIC_ID = "19554298"
PROFILE_DIR = Path(".browser/zhihu-clean-profile")
CHECKPOINT = Path("data/zhihu_checkpoint.json")
OUTPUT = Path("data/zhihu_topic_answers.csv")
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
CDP_PORT = 9223
CDP_URL = f"http://127.0.0.1:{CDP_PORT}"


def clean(text):
    return re.sub(r"\s+", " ", text or "").strip()


def is_logged_in(context):
    return any(
        cookie["name"] == "z_c0" and cookie["value"]
        for cookie in context.cookies()
    )


def edge_is_running():
    try:
        with urllib.request.urlopen(
            CDP_URL + "/json/version", timeout=2
        ) as response:
            return response.status == 200
    except OSError:
        return False


def start_edge():
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.Popen(
        [
            EDGE,
            f"--remote-debugging-port={CDP_PORT}",
            f"--user-data-dir={PROFILE_DIR.resolve()}",
            "--no-first-run",
            "--no-default-browser-check",
            "https://www.zhihu.com/signin?next=%2Ftopic%2F19554298%2Ftop-answers",
        ]
    )
    for _ in range(30):
        if edge_is_running():
            return
        time.sleep(1)
    raise RuntimeError("Edge 调试端口没有启动。")


def wait_for_login(page, context):
    if is_logged_in(context):
        return

    page.goto(
        f"https://www.zhihu.com/signin?next=%2Ftopic%2F{TOPIC_ID}%2Ftop-answers",
        wait_until="domcontentloaded",
        timeout=60_000,
    )
    page.bring_to_front()
    print("请在弹出的 Edge 窗口中扫码登录知乎。")
    print("登录成功后程序会自动继续。")

    deadline = time.time() + 15 * 60
    while time.time() < deadline:
        if is_logged_in(context):
            print("已检测到知乎登录状态。")
            return
        page.wait_for_timeout(1_000)
    raise TimeoutError("等待知乎登录超时。")


def handle_challenge(page):
    if "/account/unhuman" not in page.url:
        return
    page.bring_to_front()
    print("知乎要求安全验证，请在浏览器窗口中完成验证。")
    while "/account/unhuman" in page.url:
        page.wait_for_timeout(1_000)


def collect_question_links(page, target=60):
    questions = {}
    previous_count = -1
    idle_rounds = 0

    for _ in range(40):
        anchors = page.locator('a[href*="/question/"]')
        for index in range(anchors.count()):
            anchor = anchors.nth(index)
            href = anchor.get_attribute("href") or ""
            match = re.search(r"/question/(\d+)", href)
            if not match:
                continue
            question_id = match.group(1)
            title = clean(anchor.inner_text())
            if len(title) >= 6:
                questions.setdefault(
                    question_id,
                    {
                        "id": question_id,
                        "title": title,
                        "url": f"https://www.zhihu.com/question/{question_id}",
                    },
                )

        print(f"已发现 {len(questions)} 个问题")
        if len(questions) >= target:
            break

        idle_rounds = idle_rounds + 1 if len(questions) == previous_count else 0
        if idle_rounds >= 5:
            break
        previous_count = len(questions)
        page.mouse.wheel(0, 2_000)
        page.wait_for_timeout(1_200)

    return list(questions.values())


def extract_question_content(page):
    selectors = [
        ".QuestionRichText--expandable",
        ".QuestionRichText",
        ".QuestionHeader-detail [itemprop='text']",
        ".QuestionHeader-detail",
    ]
    for selector in selectors:
        locator = page.locator(selector)
        if locator.count():
            text = clean(locator.first.inner_text())
            if text:
                return text
    return ""


def extract_answers(page, limit):
    answers = []
    seen = set()
    idle_rounds = 0
    previous_count = -1

    for _ in range(24):
        items = page.locator(".AnswerItem")
        for index in range(items.count()):
            item = items.nth(index)
            rich = item.locator(".RichText")
            if not rich.count():
                rich = item.locator(".RichContent-inner")
            if not rich.count():
                continue

            for button_text in ["阅读全文", "显示全部"]:
                button = item.get_by_text(button_text, exact=False)
                if button.count():
                    try:
                        button.first.click(timeout=1_000)
                    except TimeoutError:
                        pass

            text = clean(rich.first.inner_text())
            if text and text not in seen:
                seen.add(text)
                answers.append(text)
            if len(answers) >= limit:
                return answers

        idle_rounds = idle_rounds + 1 if len(answers) == previous_count else 0
        if idle_rounds >= 6:
            break
        previous_count = len(answers)
        page.mouse.wheel(0, 2_500)
        page.wait_for_timeout(1_200)

    return answers


def scrape_question(page, question, answers_per_question):
    page.goto(
        f"https://www.zhihu.com/question/{question['id']}",
        wait_until="domcontentloaded",
        timeout=60_000,
    )
    page.wait_for_timeout(1_500)
    handle_challenge(page)

    expand = page.get_by_text("显示全部", exact=False)
    if expand.count():
        try:
            expand.first.click(timeout=1_000)
        except TimeoutError:
            pass

    title_locator = page.locator("h1.QuestionHeader-title")
    title = (
        clean(title_locator.first.inner_text())
        if title_locator.count()
        else question["title"]
    )
    content = extract_question_content(page)
    answers = extract_answers(page, answers_per_question)
    return {
        "id": question["id"],
        "title": title,
        "content": content,
        "answers": answers,
        "url": question["url"],
    }


def load_checkpoint():
    if not CHECKPOINT.exists():
        return []
    try:
        data = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def save_checkpoint(results):
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    CHECKPOINT.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def save_csv(results):
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["问题ID", "问题名", "问题具体内容", "回答序号", "回答信息"],
        )
        writer.writeheader()
        for question in results:
            for index, answer in enumerate(question["answers"], start=1):
                writer.writerow(
                    {
                        "问题ID": question["id"],
                        "问题名": question["title"],
                        "问题具体内容": question["content"] or "无补充内容",
                        "回答序号": index,
                        "回答信息": answer,
                    }
                )


def main():
    parser = argparse.ArgumentParser(description="用 Playwright 爬取一个知乎话题")
    parser.add_argument("--questions", type=int, default=20)
    parser.add_argument("--answers", type=int, default=10)
    args = parser.parse_args()

    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    results = [
        item
        for item in load_checkpoint()
        if len(item.get("answers", [])) >= args.answers
    ]
    completed_ids = {item["id"] for item in results}

    if not edge_is_running():
        start_edge()

    with sync_playwright() as playwright:
        browser = playwright.chromium.connect_over_cdp(CDP_URL)
        context: BrowserContext = browser.contexts[0]
        page: Page = context.pages[-1] if context.pages else context.new_page()

        wait_for_login(page, context)
        page.goto(TOPIC_URL, wait_until="domcontentloaded", timeout=60_000)
        page.wait_for_timeout(2_000)
        handle_challenge(page)

        candidates = collect_question_links(page, target=60)
        print(f"共收集到 {len(candidates)} 个候选问题。")

        for question in candidates:
            if len(results) >= args.questions:
                break
            if question["id"] in completed_ids:
                continue

            try:
                item = scrape_question(page, question, args.answers)
            except Exception as error:
                print(f"问题 {question['id']} 抓取失败：{error}")
                continue

            answer_count = len(item["answers"])
            print(
                f"问题 {len(results) + 1}: {item['title']} "
                f"（{answer_count} 条回答）"
            )
            if answer_count >= args.answers:
                results.append(item)
                completed_ids.add(item["id"])
                save_checkpoint(results)
                save_csv(results)

            time.sleep(1.2)

        browser.close()

    save_csv(results)
    print(f"完成：{len(results)} 个问题，CSV 已保存到 {OUTPUT.resolve()}")
    if len(results) < args.questions:
        raise SystemExit(f"未达到目标，只抓取到 {len(results)} 个问题。")


if __name__ == "__main__":
    main()
