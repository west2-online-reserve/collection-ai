import re
from playwright.sync_api import sync_playwright, Page, ElementHandle
from pathlib import Path
from urllib.parse import urljoin
import csv
from random import uniform

STATE_FILE = Path(__file__).parent / 'zhihu_state.json'
PROFILE_DIR = r'D:\edge_crawl_profile'
TOPIC_URL = 'https://www.zhihu.com/topic/19554298/unanswered'
ZHIHU_URL = 'https://www.zhihu.com/'
MAX_ROUNDS = 10
URL_TARGET_NUM = 5
URLS_SEL = '.ContentItem-title'
WAIT_QUESTION_SEL = '[id="root"]'
QUESTION_TITLE_SEL = 'h1'
TEXT_SEL = '[itemprop="text"]'
TOPIC_SEL = '.TopicMetaCard-title'


def clean(text: str) -> str:
    return re.sub(r'[\s\u00a0]+', ' ', text).strip()

def get_content(text: list[ElementHandle]) -> list:
    result = []
    for i in range(5):
        if i < len(text):
            result.append(clean(text[i].inner_text()))
        else:
            result.append('')
    return result

def scroll(page: Page, target_sel: str, target_num: int) -> None:
    for _ in range(MAX_ROUNDS):
        target = page.query_selector_all(target_sel)
        if len(target) >= target_num:
            break
        page.mouse.wheel(0, 3000)
        page.wait_for_timeout(3000)
    target = page.query_selector_all(target_sel)
    if len(target) < target_num:
        print(f'【警告】通过滚动屏幕无法获得足够的数量，仅能获取{len(target)}个')

def get_urls(page: Page) -> list:
    print('进行对具体问题页面的爬取')
    urls = []
    scroll(page, URLS_SEL, URL_TARGET_NUM)
    urls_nodes = page.query_selector_all(URLS_SEL)[: URL_TARGET_NUM]
    for url_nodes in urls_nodes:
        url_node = url_nodes.query_selector('a')
        url = url_node.get_attribute('href') if url_node else None
        if url:
            urls.append(url)
    return urls

def click_button(page: Page) -> None:
    buttons = page.query_selector_all('button')
    for button in buttons:
        try:
            if '显示全部' in (button.inner_text() or ''):
                button.click()
                page.wait_for_timeout(1000)
                break
        except Exception as e:
            print(f'【警告】展开按钮未能点击，原因：{e}')

def csv_write(content: list, headers: list) -> None:
    with open('zhihu.csv', 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(content)

def main():
    with sync_playwright() as p:
        context = p.chromium.launch_persistent_context(
            user_data_dir=PROFILE_DIR,
            channel='msedge',
            headless=False,
            args=['--disable-blink-features=AutomationControlled'],
            viewport=None,
            locale='zh-CN',
        )
        page = context.new_page()

        page.goto(TOPIC_URL)
        page.wait_for_selector(TOPIC_SEL, timeout=10000)
        page.wait_for_timeout(uniform(3000, 6000))
        urls = get_urls(page)

        question_lst = []
        for url in urls:
            url = urljoin(ZHIHU_URL, url=url)
            page.goto(url)
            print(f'正在爬取：{url}')
            page.wait_for_timeout(uniform(3000, 6000))
            page.wait_for_selector(WAIT_QUESTION_SEL, timeout=10000)
            question_title = page.query_selector(QUESTION_TITLE_SEL)
            if question_title:
                question_title = clean(question_title.inner_text())
            else:
                question_title = ''
                print(f'【警告】没能找到标题节点')
            click_button(page)
            scroll(page, TEXT_SEL, 6)
            text = page.query_selector_all(TEXT_SEL)
            if text:
                question_detail = clean(text[0].inner_text())
            else:
                question_detail = ''
                print(f'【警告】没能找到具体标题节点')
            answer = text[1: 6]
            answer = get_content(answer)
            question_dict = {
                '问题名': question_title,
                '问题具体内容': question_detail,
                '回答1': answer[0],
                '回答2': answer[1],
                '回答3': answer[2],
                '回答4': answer[3],
                '回答5': answer[4]
                }
            question_lst.append(question_dict)
            print(f'爬取完毕：{url}')
        context.close()
    headers = ['问题名', '问题具体内容', '回答1', '回答2', '回答3', '回答4', '回答5']
    csv_write(question_lst, headers)

if __name__ == '__main__':
    main()
