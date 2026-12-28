import csv 
import time
from pathlib import Path

from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright

BASE_DIR = Path(__file__).resolve().parent
QUESTIONS_CSV = BASE_DIR / "question.csv"
ANSWERS_CSV = BASE_DIR / "zhihu_answers.csv"
STATE_PATH = BASE_DIR / "zhihu_state.json"

def load_done_titles():
    """已有十条回答的问题就算抓过"""
    if not ANSWERS_CSV.exists():
        return set()
    done = set()
    with open(ANSWERS_CSV,newline="",encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            parts = [p for p in row["answers"].split("\n\n")if p.strip()]
            #回答按空行强行拆开
            if len(parts)>=10:
                done.add(row["title"])
    return done

def crawl_one(page,context,question):
    """获得页面和问题，爬取标题，描述和回答"""
    page.goto(question["url"],wait_until="domcontentloaded")
    page.wait_for_selector("h1",timeout=30000)
    page.wait_for_timeout(5000)
    more_button = page.locator(".QuestionRichText-more")
    if more_button.count()>0:
        more_button.click()
        page.wait_for_timeout(1000)

    soup = BeautifulSoup(page.content(),"lxml")

    for scroll_index in range(15):#划到底页加载
        if len(soup.select(".AnswerItem"))>=10:
            break
        if page.evaluate(
            "window.innerHeight + window.scrollY >= document.body.scrollHeight - 100"
        ):
            break
        page.mouse.wheel(0,3000)
        page.wait_for_timeout(2000)
        soup = BeautifulSoup(page.content(),"lxml")


    title = soup.select_one("h1").get_text("",strip=True)
    desc_tag = soup.select_one(".QuestionRichText span[itemprop='text']")
    description = desc_tag.get_text("",strip=True) if desc_tag else ""

    answers = []
    for item in soup.select(".AnswerItem"):
        content_tag = item.select_one(".RichText")
        content = content_tag.get_text("",strip=True) if content_tag else ""
        if content:
            answers.append(content)

    if len(answers)<10:
                api_url = (
                    "https://www.zhihu.com/api/v4/questions/"
                    f"{question['qid']}/answers?limit=10&offset=0"
                    "&include=data%5B%2A%5D.content"
                )
                response = context.request.get(api_url,timeout=20000)
                data = response.json()

                answers = []
                for item in data.get("data",[]):
                    content_html = item.get("content","")
                    content = BeautifulSoup(content_html,"lxml").get_text("",strip=True)
                    if content:
                        answers.append(content)

    return{
        "title":title or question["title"],
        "description":description,
        "answers":"\n\n".join(answers[:10]),
    }

def main():
    with open(QUESTIONS_CSV,newline="",encoding="utf-8-sig")as f:
        questions = list(csv.DictReader(f))
    done_titles = load_done_titles()
    file_is_empty = not ANSWERS_CSV.exists() or ANSWERS_CSV.stat().st_size == 0
    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel="msedge",
            headless=False,
            args=["--disable-blink-features=AutomationControlled"],
        )
        context = browser.new_context(storage_state=str(STATE_PATH))
        context.add_init_script(
            "Object.defineProperty(navigator,'webdriver',{get:() => undefined})"
        )
        page = context.new_page()

        with open(ANSWERS_CSV,"a",newline="",encoding="utf-8-sig")as f:
            writer = csv.DictWriter(
                f,fieldnames=["title","description","answers"]
            )
            if file_is_empty:
                writer.writeheader()

            for index,question in enumerate(questions,start=1):
                if question["title"] in done_titles:
                    print(f"[{index}/{len(questions)}]已抓过，跳过：{question['title']}")
                    continue

                try:
                    record = crawl_one(page,context,question)
                except Exception as error:
                    print(f"[{index}/{len(questions)}]失败：{question['title']}:{error}")
                    time.sleep(2)
                    continue

                writer.writerow(record)
                f.flush()
                done_titles.add(question["title"])
                print(f"[{index}/{len(questions)}]完成：{record['title']}")
                time.sleep(2)

        input("按回车键关闭浏览器...")
        browser.close()

if __name__ == "__main__":
    main()
