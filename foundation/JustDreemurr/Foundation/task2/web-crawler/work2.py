import contextlib
import csv
import random
from pathlib import Path

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

script_dir = Path(__file__).resolve().parent
cookies_path = script_dir / "zhihu_cookies.json"
main_url = "https://www.zhihu.com"
output_file = Path(script_dir / "page.html")

def save_login_state():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        context = browser.new_context()
        page = context.new_page()
        page.goto("https://www.zhihu.com/signin")

        print("请在弹出的浏览器中完成登录...")
        page.wait_for_url("https://www.zhihu.com/", timeout=0)
        page.wait_for_timeout(2000)

        context.storage_state(path=cookies_path)
        print("登录态已保存至 zhihu_cookies.json")
        browser.close()

def is_cookies_valid() -> bool:
    if not cookies_path.is_file():
        print("Cookies 文件不存在")
        return False
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            context = browser.new_context(
                user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36",
                storage_state=cookies_path
                )
            response = context.request.get("https://www.zhihu.com/api/v4/me")

            if response.status == 200:
                data = response.json()
                # 确保返回了有效的用户标识
                if data.get("id") or data.get("url_token"):
                    print(f"登录态有效，当前用户: {data.get('name')}")
                    return True
            print(f"登录态失效，状态码: {response.status}")
            return False
        except (PlaywrightError, ValueError, OSError) as e:
            print(f"验证出错: {e}")
            return False
        finally:
            browser.close()    


def scrape_while_scrolling_front(url, max_stale_rounds, max_results_nums):
    results = []
    seen_ids = set()

    print("正在从首页抓取问题...")

    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            args=[
                "--disable-blink-features=AutomationControlled",  # 移除 Blink 的自动化标记
                "--no-sandbox",
                "--disable-infobars",
            ],
            ignore_default_args=["--enable-automation"],
            )
        context = browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36",
            storage_state=cookies_path
            )    

        page = context.new_page()

        page.goto(url, wait_until="domcontentloaded", timeout=30000)
        page.wait_for_selector(".ContentItem.AnswerItem", timeout=15000)

        stale_rounds = 0

        while stale_rounds < max_stale_rounds and len(results) < max_results_nums:
            items_locator = page.locator(".ContentItem.AnswerItem")
            count = items_locator.count()
            new_found = 0

            for i in range(count):
                item = items_locator.nth(i)
                try:
                    title = item.locator('h2.ContentItem-title>div>meta[itemprop="name"]').get_attribute("content",timeout=2000)
                    url_prop = item.locator('h2.ContentItem-title>div>meta[itemprop="url"]').get_attribute("content",timeout=2000)
                    if not url_prop or url_prop in seen_ids:
                        continue

                    seen_ids.add(url_prop)
                    results.append({"title": title,
                                    "url": url_prop})
                    new_found += 1

                    if len(results) >= max_results_nums:
                        break

                except PlaywrightError as e:
                    print(f"首页卡片解析跳过: {e}")
                    continue

            if new_found == 0:
                stale_rounds += 1
            else:
                stale_rounds = 0

            page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            page.wait_for_timeout(1500)  # 等待新数据渲染
        

        #test_html = page.content()
        #output_file.write_text(test_html, encoding="utf-8")

        browser.close()

        print("抓取完成！")

        return results

def scrape_while_scrolling_question(question_list, max_stale_rounds, max_answer_num):
    seen_ids = set()

    print("正在抓取回答...")

    with sync_playwright() as p:

        browser = p.chromium.launch(
            headless=True,
            args=[
                "--disable-blink-features=AutomationControlled",  # 移除 Blink 的自动化标记
                "--no-sandbox",
                "--disable-infobars",
            ],
            ignore_default_args=["--enable-automation"],
            )
        context = browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36",
            storage_state=cookies_path
            )    
        for question in question_list:
            results = []
            page = context.new_page()

            page.goto(question["url"], wait_until="domcontentloaded", timeout=30000)
            page.wait_for_selector("h1.QuestionHeader-title", timeout=15000)

            full_content_button = page.locator("button.Button.QuestionRichText-more")
            
            if full_content_button.count() > 0 and full_content_button.is_visible():
                full_content_button.click()

            desc = page.locator("div.QuestionRichText span#content")

            question["content"] = desc.inner_text(timeout=2000).strip() if desc.count() > 0 else ""

            stale_rounds = 0

            while stale_rounds < max_stale_rounds and len(results) < max_answer_num:
                items_locator = page.locator("div.List-item div.ContentItem.AnswerItem")
                count = items_locator.count()
                new_found = 0

                for i in range(count):
                    item = items_locator.nth(i)
                    try:
                        id = item.get_attribute("name",timeout=2000)
                        if not id or id in seen_ids:
                            continue

                        read_full_content_button = item.locator('//button[text()="阅读全文"]')
                        if read_full_content_button.count() > 0 and read_full_content_button.is_visible():
                            read_full_content_button.click()

                        author_name = item.locator(".AuthorInfo-name").inner_text(timeout=2000).strip()
                        content = item.locator('span#content').inner_text(timeout=2000)
                        seen_ids.add(id)
                        results.append({"id": id, 
                                        "author_name": author_name,
                                        "content": content})
                        new_found += 1
                        if len(results) >= max_answer_num:
                            break

                    except PlaywrightError as e:
                        print(e)
                        continue

                if new_found == 0:
                    page.mouse.wheel(0, -600)
                    page.wait_for_timeout(300)
                    stale_rounds += 1
                else:
                    stale_rounds = 0

                page.mouse.wheel(0, 2000)
                page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                with contextlib.suppress(PlaywrightTimeoutError):
                    page.wait_for_function(
                        "prev => document.querySelectorAll('div.List-item div.ContentItem.AnswerItem').length > prev",
                        arg=count,
                        timeout=5000,
                    )
                        
            question["answers"] = "\n\n".join(
                f"作者：{result['author_name']}\n内容：{result['content']}"
                for result in results
            )

            print(f"成功抓取到{len(results)}条回答")
            print("防风控触发限流时间...")
            page.wait_for_timeout(random.randint(1000, 2000))

            page.close()
            


        browser.close()

    print("抓取完成！")


if not is_cookies_valid():
    save_login_state()

questions = scrape_while_scrolling_front(main_url, 3, 20)
scrape_while_scrolling_question(questions, 3, 10)

with open(script_dir / "zhihu_result.csv", "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(
        f,
        extrasaction="ignore",
        fieldnames=["title", "content", "answers"]                
    )
    writer.writeheader()
    for question in questions:
        writer.writerow(question)


