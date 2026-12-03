import os
import re
import time
from random import uniform

from crawler import COOKIE_FILE, Zhihu
from login import first_login
from save_csv import save_csv

ZHIHU_URL = 'https://www.zhihu.com'
TOPIC_URL = 'https://www.zhihu.com/topic/19554298/top-answers'
MAX_QUESTIONS = 20
MAX_ANSWERS = 10
MAX_CONSECUTIVE_ERRORS = 3


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    if not os.path.exists(COOKIE_FILE):
        print('未检测到登录状态，请先手动登录')
        first_login(ZHIHU_URL)

    data = []
    seen_answers = set()
    try:
        crawler = Zhihu()
        crawler.start(TOPIC_URL)
        questions = crawler.get_questions(MAX_QUESTIONS)
        print(f'去重后找到 {len(questions)} 个问题，准备抓取')
        if not questions:
            raise RuntimeError('话题页没有拿到任何问题链接，可能被风控或页面结构已变')

        errors = 0
        for index, question in enumerate(questions[:MAX_QUESTIONS], start=1):
            title = question['title'] or question['url']
            print(f'question {index}. {title[:30]}')
            page = None
            try:
                page = crawler.open_question(question['url'])
                title = question['title'] or crawler.get_question_title(page) or '（无标题）'
                content = crawler.get_question_content(page)
                answers = crawler.get_answers(page, MAX_ANSWERS)
                print(f'  回答 {len(answers)} 个')

                added = 0
                for answer in answers:
                    key = (question['url'], re.sub(r'\s+', '', answer))
                    if key in seen_answers:
                        continue
                    seen_answers.add(key)
                    data.append({
                        '问题名': title,
                        '问题具体内容': content,
                        '回答信息': answer,
                    })
                    added += 1
                print(f'  新增 {added} 条')
                errors = 0
            except Exception as e:
                errors += 1
                print(f'question {index} 出错：{e}，继续下一条')
                if errors >= MAX_CONSECUTIVE_ERRORS:
                    print('连续多条失败，大概率被风控，提前结束抓取')
                    break
            finally:
                if page is not None:
                    page.close()
                time.sleep(uniform(1.5, 3))
    except Exception as e:
        print(f'抓取失败：{e}')
    finally:
        if crawler is not None:
            crawler.close()

    if not data:
        print('没有抓取到数据，未生成 CSV')
        return
    save_csv(data)
    print(f'共抓取 {len(data)} 条回答记录')


if __name__ == '__main__':
    main()
