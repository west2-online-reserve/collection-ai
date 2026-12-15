import re

from DrissionPage import ChromiumPage
import time
from spider_comments import spider_comments

# page = ChromiumPage()
#
# page.get('https://www.zhihu.com/question/21747929')
# time.sleep(3)
#
# title = page.ele('.QuestionHeader-title')
# if title:
#     print(title.text)
#
# List = page.ele('.List')
#
# list_num = 20
# list_item = []
# item_direction = 0
#
# while len(list_item) < list_num:
#     all_list_item = List.eles('.List-item', timeout = 2)
#     current_list_item = all_list_item[item_direction:]
#
#     for item in current_list_item:
#         list_item.append(item)
#         if len(list_item) >= list_num:
#             break
#
#     item_direction = len(all_list_item)
#
#     page.scroll(1000)
#
# page.scroll.to_top()
# time.sleep(2)
#
# print(list_item)
#
# for item in list_item:
#     time.sleep(2)
#     answer = item.ele('.:RichText ztext CopyrightRichText-richText')
#     if answer:
#         print(answer.text)
#         spider_comments(item, page)
#

def spider_answers(page, question_number):
    List = page.ele('.List')

    # 答复的数量
    list_num = 10
    # 最终答复的所在容器
    list_item = []
    # 定位，每次从上一次的结尾开始读，避免资源重复调用
    item_direction = 0

    # 最终需要转为 csv 的部分
    answer_item = []
    comment_item = []

    # 答复的编号
    answer_number = 1

    while len(list_item) < list_num:
        all_list_item = List.eles('.List-item', timeout=2)
        current_list_item = all_list_item[item_direction:]

        for item in current_list_item:
            list_item.append(item)
            if len(list_item) >= list_num:
                break

        item_direction = len(all_list_item)

        page.scroll(1000)

    page.scroll.to_top()
    time.sleep(2)

    # print(list_item)

    for item in list_item:
        time.sleep(2)
        answer = item.ele('.:RichText ztext CopyrightRichText-richText')
        if answer:

            raw_text = answer.text

            clean_text = raw_text.replace('\n', ' ').replace('\r', ' ').replace('\t', ' ')
            # 重点：把英文双引号替换成中文双引号，防止破坏 CSV 格式
            clean_text = clean_text.replace('"', '“')
            # 使用正则去掉所有不可见的控制字符（防止特殊换行符作祟）
            clean_text = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', clean_text)

            a_item = {
                "答复编号": answer_number,
                "对照问题编号": question_number,
                "答复内容": clean_text
            }
            answer_item.append(a_item)

            current_comments = spider_comments(item, page, answer_number, question_number)
            comment_item += current_comments
            answer_number += 1

    return answer_item, comment_item

