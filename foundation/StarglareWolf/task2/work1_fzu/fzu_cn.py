import re

import requests

import pandas as pd

from bs4 import BeautifulSoup
import time

def deal_str(text):
    # 1. 先把所有的空白字符（包括空格、制表符）替换成普通空格
    text = re.sub(r'[ \t]+', ' ', text)

    # 2. 把连续 2 个以上的换行符（也就是大段空白），替换成 1 个换行符
    text = re.sub(r'\n\s*\n', '\n', text)

    # 3. 去掉首尾的空白
    text = text.strip()

    return text

all_data = []

headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

# 启动网址入口, 之后因为需要换页, 所以会有一个循环替代掉这个 response
response = requests.get('https://jwch.fzu.edu.cn/jxtz.htm', headers = headers)
# 编码
response.encoding = 'utf-8'

initial_page = True

# 分页的网址前缀
webpage_former_url = 'https://jwch.fzu.edu.cn/'

# 进入文章页面的网址前缀
article_url = 'https://jwch.fzu.edu.cn/'

# 换页的方式的转换
transform_page_way = False

# 由于第一页和第二页的后缀不同，所以转换时多了一点步骤，这是用来判断的，一旦 i > 1,就不需要那个步骤了
i = 0

# 成功抓取数据数量
success_count = 0

# 还要改一下
# 要求不少于 500 份数据
while success_count < 500:
    # 当前网页的 html 代码
    html = response.text

    # 将其翻译为一个 bs 对象
    soup = BeautifulSoup(html, 'lxml')
    # 在其中找到正文所在的组成位置
    tags = soup.select('.list-gl li')

    for tag in tags:
        # 获取作者名字
        author = re.findall(r'【(.*?)】', tag.text)

        a_tag = tag.find('a')
        # 获取相关文章网址后缀
        link = a_tag.get('href')
        # 获取文章详细链接
        article_link = article_url + link
        try:
            res = requests.get(article_link, headers=headers)
            # 编码
            res.encoding = 'utf-8'

            if res.status_code != 200:
                continue

            # 将正文部分所在转换成一个 bs 对象
            article_soup = BeautifulSoup(res.text, 'lxml')
            # 获取正文
            news = article_soup.find('div', 'xl_news')
            # 获取发布时间
            release_time = article_soup.find('span', class_='xl_sj_icon')
            # 获取文章标题
            article_title = article_soup.find('div', class_='xl_tit')

            # 获取附件所在位置
            attach = article_soup.find('ul', style='list-style-type:none;')
            # print(url + link)

            # 只有存在正文才能向下进行
            if news:
                success_count += 1
                print(f"处理到{success_count}")
                # 处理正文格式
                text = deal_str(news.text)

                item = {
                    "通知人": author if author else "未知",  # 假设 author 是个字符串
                    "标题": deal_str(article_title.text) if article_title else "未知",
                    "发布日期": deal_str(release_time.text) if release_time else "未知",
                    "详细链接": article_link,
                    "正文": text  # 正文先别打印，存进字典里
                }

                # 有附件部分才行动
                if attach:
                    attach_list = []
                    # 返回一个附件所在的列表
                    lis = attach.find_all('li')
                    # 挨个查找
                    for li in lis:
                        a = li.find('a')
                        if a:
                            href = a.get('href')
                            # 获取单个附件的链接
                            site = article_url + href
                            # 将附件下载到对应文件夹中方便查看
                            file_path = '附件/' + a.text
                            file_response = requests.get(site, allow_redirects=True)
                            with open(file_path, 'wb') as f:
                                f.write(file_response.content)

                            # 输出相关信息以及附件网址
                            attach_list.append((li.text, site))

                    item['附件'] = attach_list
                    item['附件详细'] = '附件详细请见附件文件夹'

                all_data.append(item)

                # 控制访问频率
                time.sleep(1)
        except requests.exceptions.ConnectionError:
            print('服务器强制中断连接')
            continue
        except Exception as e:
            print('其它问题')
            continue

    # 加页阶段
    page_url = webpage_former_url

    if i > 0:
        page_url += 'jxtz/'
    page = soup.find('div', class_='ecms_pagination')
    # 换页
    i += 1
    if page:
        span = page.find('span', class_='p_next p_fun')
        if span:
            a_tag = span.find('a')
            href = a_tag.get('href')
            page_url += href
            response = requests.get(page_url, headers=headers)
            response.encoding = 'utf-8'

print(success_count)

if all_data:
    df = pd.DataFrame(all_data)
    df.to_csv('教务处通知汇总.csv', index=False, encoding='utf-8-sig')
    print("爬取工作结束")
