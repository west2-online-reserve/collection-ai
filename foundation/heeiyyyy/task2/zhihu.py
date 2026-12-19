# -*- coding: utf-8 -*-
import csv
import json
import os
import time

from DrissionPage import ChromiumPage

TOPIC_URL = 'https://www.zhihu.com/topic/19551137/unanswered'   # 话题页地址
QUESTION_LIMIT = 20     # 爬几个问题
ANSWER_LIMIT = 10       # 每个问题爬几条回答
COOKIE_FILE = 'zhihu_cookie.json'
OUT_CSV = 'zhihu_answers.csv'


def login(page):
    page.get('https://www.zhihu.com/')
    time.sleep(2)

    # 1. 先尝试用上次保存的 cookie 自动登录
    if os.path.exists(COOKIE_FILE):
        try:
            with open(COOKIE_FILE, encoding='utf-8') as f:
                page.set.cookies(json.load(f))
            page.get('https://www.zhihu.com/')
            time.sleep(2)
        except Exception as e:
            print('读取 cookie 失败，这次手动登录：', e)

    # 2. 已经登录就直接开始
    if page.ele('css:div.AppHeader-profile', timeout=2):
        print('已经是登录状态，直接开始')
        return

    # 3. 没登录，人工扫码
    print('请在弹出的浏览器窗口里扫码登录知乎')
    input('登录完成、能看到右上角头像后，按回车继续 >>> ')
    save_cookie(page)


def save_cookie(page):
    try:
        cookies = [dict(c) for c in page.cookies(all_domains=True)]
        with open(COOKIE_FILE, 'w', encoding='utf-8') as f:
            json.dump(cookies, f, ensure_ascii=False, indent=2)
        print('cookie 已保存到', COOKIE_FILE)
    except Exception as e:
        print('cookie 保存失败，不影响本次抓取：', e)


def collect_question_links(page):
    print('打开话题页：', TOPIC_URL)
    page.get(TOPIC_URL)
    time.sleep(3)

    # 话题页是往下滚动才加载更多问题
    for i in range(10):
        page.scroll.to_bottom()
        time.sleep(1.2)

    links = []
    for a in page.eles('css:a[href*="/question/"]'):
        href = a.attr('href') or ''
        if '/question/' not in href:
            continue
        qid = href.split('/question/')[1].split('?')[0].strip('/')
        if not qid.isdigit():
            continue
        url = 'https://www.zhihu.com/question/' + qid
        if url not in links:
            links.append(url)
        if len(links) >= QUESTION_LIMIT:
            break

    print('一共找到', len(links), '个问题')
    return links


def parse_question(page, url):
    page.get(url)
    time.sleep(2)

    title_ele = page.ele('css:h1.QuestionHeader-title')
    title = title_ele.text.strip() if title_ele else ''

    describe_ele = page.ele('css:div.QuestionRichText')
    describe = describe_ele.text.strip() if describe_ele else ''

    # 回答是边往下滚动边加载的，所以每一轮都要：展开、提取、再滚动
    answers = []
    seen_answers = set()  # 防止同一条回答被重复保存
    no_new_count = 0       # 连续多少轮没有发现新回答

    for i in range(50):
        # 展开当前已经加载出来的回答
        for btn in page.eles('text:展开阅读全文'):
            try:
                btn.click()
            except Exception:
                pass
        time.sleep(0.3)

        old_count = len(answers)

        # 优先从每个回答卡片里提取正文
        for item in page.eles('css:div.List-item'):
            rich = item.ele('css:div.RichText')
            if not rich:
                rich = item.ele('css:div.RichContent-inner')
            if not rich:
                continue

            text = rich.text.strip()
            if text and text not in seen_answers:
                seen_answers.add(text)
                answers.append(text)

            if len(answers) >= ANSWER_LIMIT:
                break

        # 兜底：有些页面结构没有 List-item，改从 RichContent-inner 提取
        if len(answers) == old_count:
            for rich in page.eles('css:div.RichContent-inner'):
                text = rich.text.strip()
                if text and text not in seen_answers:
                    seen_answers.add(text)
                    answers.append(text)
                if len(answers) >= ANSWER_LIMIT:
                    break

        # 已经拿够设定数量，就不再继续加载
        if len(answers) >= ANSWER_LIMIT:
            break

        # 如果这一轮有新回答，就把计数清零；否则累加
        if len(answers) == old_count:
            no_new_count += 1
        else:
            no_new_count = 0

        # 连续 8 轮都没有新回答，说明页面可能已经加载完或暂时没有更多内容
        if no_new_count >= 8:
            break

        # 不要直接跳到底部，改成一段一段往下滚，给知乎触发加载的机会
        page.scroll.down(700)
        time.sleep(1.2)

    return title, describe, answers


def main():
    page = ChromiumPage()
    login(page)

    links = collect_question_links(page)

    rows = []
    for i, url in enumerate(links, 1):
        title, descibe, answers = parse_question(page, url)
        print(f'[{i}/{len(links)}] {title}  回答 {len(answers)} 条')
        for text in answers:
            rows.append([title, descibe, text])
        time.sleep(1.5)  
    with open(OUT_CSV, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['问题名', '问题具体内容', '回答内容'])
        writer.writerows(rows)

    print('抓完了，共', len(rows), '行，已保存到', OUT_CSV)


if __name__ == '__main__':
    main()
