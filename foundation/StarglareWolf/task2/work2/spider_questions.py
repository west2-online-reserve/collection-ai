import json
from DrissionPage import ChromiumPage
import time
from spider_answers import spider_answers
import pandas as pd

page = ChromiumPage()

main_url = 'https://www.zhihu.com/topic/19554298/top-answers'
page.get(main_url)
time.sleep(3)

# 不重复的问题所在容器
final_question = []

# 需要转为 csv 的一系列容器
question_csv = []
answer_csv = []
comment_csv = []

# 抓取问题编号
question_number = 1

# 用于处理重复问题
set_question = set()
# 用于如果数量不够，通过下滑获取数据后，防止重复加载资源
current_place = 0
# 需要抓取的问题数量
question_num = 20

while len(final_question) < question_num:
    all_questions = page.eles('.List-item TopicFeedItem')
    current_questions = all_questions[current_place:]

    for question in current_questions:
        answer_item = question.ele('.ContentItem AnswerItem')
        time.sleep(3)
        if answer_item:
            list_json = json.loads(answer_item.attr('data-zop'))
            # print(list_json['title'])
            if list_json['title'] and (list_json['title'] not in set_question):
                set_question.add(list_json['title'])
                final_question.append(question.ele('css:a[href]'))

        if len(final_question) >= question_num:
           break

    current_place = len(all_questions)

    page.scroll(1500)
    time.sleep(2)
# print(final_question)

# 通过转换为字符串，避免直接引用网址对象，导致页面刷新或加载报错。因为引用对象和网页 DOM 绑定，一旦 page 跳转，原网页结构就会销毁
urls = [ele.link for ele in final_question]
# print(urls)

for url in urls:
    if url:
        page.get(url)
        time.sleep(0.5)
        view_all = page.ele('.:Card ViewAll')
        a_tag2 = view_all.ele('css:a[href]', timeout=2)
        if a_tag2:
            href2 = a_tag2.attr('href')
            time.sleep(0.5)
            if href2:
                page.get(href2)
                time.sleep(3)
                title = page.ele('.QuestionHeader-title')
                if title:
                    item = {
                        "话题编号": question_number,
                        "标题": title.text
                    }

                    question_csv.append(item)

                answers, comments = spider_answers(page, question_number)
                answer_csv += answers
                comment_csv += comments

                question_number += 1
                time.sleep(3)


if question_csv:
    df = pd.DataFrame(question_csv)
    df.to_csv('话题归纳.csv', index=False, encoding='utf-8-sig')
    print("话题爬取工作结束")

if answer_csv:
    df = pd.DataFrame(answer_csv)
    df.to_csv('答复归纳.csv', index=False, encoding='utf-8-sig')
    print("答复爬取工作结束")

if comment_csv:
    df = pd.DataFrame(comment_csv)
    df.to_csv('评论归纳.csv', index=False, encoding='utf-8-sig')
    print('评论爬取工作结束')
