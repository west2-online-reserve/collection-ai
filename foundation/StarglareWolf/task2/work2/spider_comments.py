from DrissionPage import ChromiumPage
import time

# 启动一个真实的浏览器
# page = ChromiumPage()
# # 打开知乎
# main_url = 'https://www.zhihu.com/question/285586045/answer/1164579350'
#
# page.get(main_url)
# time.sleep(3)
#
# # title = page.ele('.QuestionHeader-title')
# # content = page.ele('.QuestionAnswer-content')
# # print(title.text)
# # print(content.text)
#
# comment_button = page.ele('.Button ContentItem-action FEfUrdfMIKpQDJDqkjte Button--plain Button--withIcon Button--withLabel fEPKGkUK5jyc4fUuT0QP B46v1Ak6Gj5sL2JTS4PY RuuQ6TOh2cRzJr6WlyQp')
# if comment_button:
#     comment_button.click()
#     time.sleep(2)
#
#     svg_icon = page.ele('.ZDI ZDI--ArrowRightSmall24')
#     if svg_icon:
#         detail_button = svg_icon.parent().child()
#         if detail_button:
#             try:
#                 detail_button.click()
#             except Exception as e:
#                 pass
#             time.sleep(3)
#
# modal_content = page.ele('.:Modal-content')
# time.sleep(1)
# # 终于获得评论区模态框的滚动位置了😭，自己想方设法才找到的，不容易啊，要不是那个破自动哈希生成动态定位，劳资要这么麻烦吗？！一晚上啊奶奶的！！！
# if modal_content:
#     first_data_id = modal_content.ele('css:div[data-id]')
#     if first_data_id:
#         ele_scroll = first_data_id.parent(2)
#         ele_scroll.scroll(1500)
#
#     time.sleep(3)
#
#     top_comments = modal_content.eles('css:div[data-id]:nth-of-type(-n+20)', timeout=2)[:20]
#
#     if top_comments:
#         for blogger in top_comments:
#             comment = blogger.ele('css:[class*="CommentContent"]', timeout=0.3)
#             if comment:
#                 print(comment.text)
#
# close_button = page.ele('css:button[aria-label="关闭"]')
# if close_button:
#     try:
#         close_button.click()
#     except Exception as e:
#         pass



def spider_comments(item, page, answer_number, question_number):

    # title = page.ele('.QuestionHeader-title')
    # content = page.ele('.QuestionAnswer-content')
    # print(title.text)
    # print(content.text)

    comment_button = item.ele(
        '.Button ContentItem-action FEfUrdfMIKpQDJDqkjte Button--plain Button--withIcon Button--withLabel fEPKGkUK5jyc4fUuT0QP B46v1Ak6Gj5sL2JTS4PY RuuQ6TOh2cRzJr6WlyQp')

    if comment_button:
        try:
            comment_button.scroll.to_center()
            time.sleep(0.5)
            comment_button.click()
        except Exception as e:
            print('没有找到 comment_button 位置')
        time.sleep(2)

        detail_button = item.ele('.css-vurnku')
        if detail_button:
            try:
                detail_button.click()
            except Exception as e:
                pass
            time.sleep(3)

    # 评论编号，从 1 开始
    comment_number = 1
    # 装评论的容器
    comment_item = []

    modal_content = page.ele('.:Modal-content')
    time.sleep(1)
    # 终于获得评论区模态框的滚动位置了😭，自己想方设法才找到的，不容易啊，要不是那个破自动哈希生成动态定位，劳资要这么麻烦吗？！一晚上啊奶奶的！！！
    if modal_content:
        first_data_id = modal_content.ele('css:div[data-id]')
        if first_data_id:
            ele_scroll = first_data_id.parent(2)
            ele_scroll.scroll(1500)

        time.sleep(3)

        top_comments = modal_content.eles('css:div[data-id]:nth-of-type(-n+20)', timeout=2)[:20] # 固定抓取 20 条评论

        if top_comments:
            for blogger in top_comments:
                comment = blogger.ele('css:[class*="CommentContent"]', timeout=0.3)
                if comment:
                    c_item = {
                        "评论编号":comment_number,
                        "对应问题编号":question_number,
                        "对应答复编号":answer_number,
                        "评论内容":comment.text
                    }
                    # print(comment.text)
                    comment_item.append(c_item)

                    comment_number += 1
                    time.sleep(0.5)

    close_button = page.ele('css:button[aria-label="关闭"]')
    if close_button:
        try:
            close_button.click()
        except Exception as e:
            pass

    return comment_item