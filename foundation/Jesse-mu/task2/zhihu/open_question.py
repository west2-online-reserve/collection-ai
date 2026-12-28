import csv 
from pathlib import Path
from bs4 import BeautifulSoup

from playwright.sync_api import sync_playwright

BASE_DIR = Path(__file__).resolve().parent
QUESTIONS_CSV = BASE_DIR / "question.csv"
STATE_PATH = BASE_DIR / "zhihu_state.json"

with open(QUESTIONS_CSV,newline="",encoding="utf-8-sig") as f:
    first_question = next(csv.DictReader(f))

print("要打开的问题：",first_question["title"])
print("链接：",first_question["url"])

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

    page.goto(first_question["url"],wait_until="domcontentloaded")
    page.wait_for_selector("h1",timeout=30000)
    page.wait_for_timeout(5000)

    print("页面标题：",page.title())

    more_button = page.locator(".QuestionRichText-more")
    if more_button.count()>0:
        more_button.click()
        page.wait_for_timeout(1000) ##展开

    html_path = BASE_DIR / "question_page.html"
    html_path.write_text(page.content(),encoding="utf-8")
    soup = BeautifulSoup(page.content(),"lxml")

    title = soup.select_one("h1").get_text(strip=True)
    desc_tag = soup.select_one(".QuestionRichText span[itemprop='text']")
    description = desc_tag.get_text("",strip=True) if desc_tag else ""
    print("问题标题：",title)
    print("问题描述：",description)

    for scroll_index in range(10):
        if len(soup.select(".AnswerItem")) >= 10:
            break
        page.evaluate("window.scrollTo(0,document.body.scrollHeight)")
        page.wait_for_timeout(3000)
        soup = BeautifulSoup(page.content(),"lxml")

    answers = []
    for item in soup.select(".AnswerItem"):
        author_tag = item.select_one(".AuthorInfo-name")
        author = author_tag.get_text(strip=True) if author_tag else ""

        content_tag = item.select_one(".RichText")
        content = content_tag.get_text("",strip=True) if content_tag else ""

        answers.append({"author":author,"content":content})

    print("当前页面的回答数量：",len(answers))
    for ans in answers[:3]:
            print("作者：",ans["author"])
            print("内容前100字：",ans["content"][:100])
            print("-" * 40)
    

    print("已保存：",html_path)

    page.screenshot(path=str(BASE_DIR / "question_page.png"))
    print("已保存截图：", BASE_DIR / "question_page.png")

    ##保存成csv
    ANSWERS_PATH = BASE_DIR / "zhihu_answers.csv"
    with open(ANSWERS_PATH,"w",newline="",encoding="utf-8-sig") as f:
         writer = csv.DictWriter(
              f,fieldnames=["title","description","answers"]
         )
         writer.writeheader()
         writer.writerow({
            "title":title,
            "description":description,
            "answers":"\n\n".join(ans["content"] for ans in answers[:10]),
         })
         print("答案已保存：",ANSWERS_PATH)

    input("按回车键关闭浏览器...")
    browser.close()