import requests
import re
import csv
import time
import random
from bs4 import BeautifulSoup
from urllib.parse import urljoin
from pathlib import Path


headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36 Edg/158.0.0.0'}
url_fzu = 'https://jwch.fzu.edu.cn/'
url_jxtz = 'https://jwch.fzu.edu.cn/jxtz/'
list_info = []
path = Path(__file__).parent / 'new.csv'

for num in range(0, 50):
    if num == 0:
        url_now = 'https://jwch.fzu.edu.cn/jxtz.htm'
    else:
        url_now = urljoin(url_jxtz, f'{217-num}.htm')
        print(url_now)
    response_jxtz = requests.get(url=url_now, headers=headers)
    response_jxtz.encoding = 'utf-8'
    soup_jxtz = BeautifulSoup(response_jxtz.text, 'html.parser')
    list_gl = soup_jxtz.find('ul', class_='list-gl')
    list_news = list_gl.find_all('li')
    for news in list_news:
        # 爬取通知人
        news_text = news.get_text()
        notifier = re.findall(r'【\w+】', news_text)[0]
        notifier = re.sub(r'[【】]', '', notifier)
        # 爬取标题
        title = news.find('a').get_text()
        # 爬取发布时间
        publish_time = news.find('span', class_='doclist_time').get_text()
        publish_time = re.sub(r'[\s\u00a0]+', ' ', publish_time).strip()
        # 爬取详细链接
        url_news = news.find('a')
        url_news = url_news.get('href')
        url_news = urljoin(url_fzu, url_news)

        # 对通知链接发起请求
        response_news = requests.get(url=url_news,headers= headers)
        response_news.encoding = 'utf-8'
        soup_news = BeautifulSoup(response_news.text, 'html.parser')
        # 爬取正文
        content = soup_news.find('div', class_='v_news_content').get_text()
        content = re.sub(r'[\s\u00a0]+', ' ', content)
        lines = content.split()
        if(lines):
            lines.pop(-1)
        if(lines):
            lines.pop(-1)
        content = ' '.join(lines)
        # 判断附件是否存在
        info_attachment = soup_news.find('div', class_='wapper')
        info_attachment = info_attachment.find('ul', style='list-style-type:none;')
        if info_attachment:
            info_attachment = info_attachment.find('a')
            # 爬取附件名称
            name_attachment = info_attachment.get_text()
            # 爬取附件链接
            link_attachment = info_attachment.get('href')
            link_attachment = urljoin(url_fzu, link_attachment)
            # 爬取下载次数
            wbnewsid = re.findall(r'[\d]+', str(link_attachment))[1]
            url_attachment = 'https://jwch.fzu.edu.cn/system/resource/code/news/click/clicktimes.jsp?'
            params = {
            'wbnewsid': wbnewsid,
            'owner': '1744984858',
            'type': 'wbnewsfile',
            'randomid': 'nattach'
            }
            response_attachment = requests.get(url=url_attachment, headers=headers, params=params)
            response_attachment.encoding = 'utf-8'
            wbshowtimes = response_attachment.text
            wbshowtimes = re.findall(r'[\d]+', wbshowtimes)[0]
        else:
            link_attachment = '无附件'
            wbshowtimes = '略'
            wbnewsid = '略'
        dict_news ={
        '通知人': notifier,
        '标题': title,
        '发布时间': publish_time,
        '详细链接': url_news,
        '正文': content,
        '附件链接': link_attachment,
        '附件名称': wbnewsid,
        '下载次数': wbshowtimes
        }
        list_info.append(dict_news)
        print('爬取成功')
        time.sleep(random.uniform(0.5, 1))

# 写 csv
headers = ['通知人', '标题', '发布时间', '详细链接', '正文', '附件链接', '附件名称', '下载次数']
with open(path, 'w', encoding='utf-8-sig', newline='') as f:
     writer = csv.DictWriter(f, fieldnames=headers)
     writer.writeheader()
     writer.writerows(list_info)



# 标题：关于 2026 年元旦放假课程调整的通知
# 发布时间：2025-12-29
# 详细链接：https://jwch.fzu.edu.cn/info/1036/14431.htm
# 正文：（略去，但你应该爬取）
# 附件信息：（留空）
