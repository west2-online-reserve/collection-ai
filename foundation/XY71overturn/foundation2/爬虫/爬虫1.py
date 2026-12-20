import requests
import os
from bs4 import BeautifulSoup
from urllib.parse import urljoin
import time
import csv

base = os.path.dirname(os.path.abspath(__file__))   # 脚本自身所在目录

path = os.path.join(base, f'fzu.txt')   # 文件路径

notices = []


for i in range(1,50):
    if i == 1:
        url = f'https://jwch.fzu.edu.cn/jxtz.htm'
    else:
        page=217+1-i
        url = f'https://jwch.fzu.edu.cn/jxtz/{page}.htm'

    record = requests.get(url)
    record.encoding = 'utf-8'
    soup = BeautifulSoup(record.text, 'html.parser')
    notice_list = soup.find('ul',class_='list-gl')
    all_links= notice_list.find_all('a')

    for link in all_links:
        notice_item = link.find_parent('li')
        item_text = notice_item.get_text(strip=True)
        detail_time = item_text[0:10]
        detail_responsor = item_text.split('【',1)[1].split('】',1)[0]
        url1=link.get('href')
        url1 = urljoin(url, url1)
        time.sleep(2)
        detail_responce = requests.get(url1)
        detail_responce.encoding = 'utf-8'
        detail_soup = BeautifulSoup(detail_responce.text, 'html.parser')
        detail_title = detail_soup.find('title').text.strip()
        detail_content = detail_soup.find('div', class_='v_news_content')
        if detail_content:
            detail_content =detail_content.get_text(strip=True).replace('\xa0',' ')
        else:
            detail_content = ''


    
        script = detail_soup.find('script',string=lambda text: text and 'getClickTimes(' in text and 'wbnewsfile' in text)
        if script:
            script_text = script.string.strip()
            text_inside = script_text.split('(',1)[1].split(')',1)[0]
            text_inside_values = text_inside.replace('"', '').split(',')
            params={
            "wbnewsid": text_inside_values[0] if len(text_inside_values) > 0 else None,
            "owner": text_inside_values[1] if len(text_inside_values) > 1 else None,
            "type": text_inside_values[2] if len(text_inside_values) > 2 else None,
            "randomid":"n"+text_inside_values[3] if len(text_inside_values) > 3 else None
        }
            files = requests.get(url=f"https://jwch.fzu.edu.cn/system/resource/code/news/click/clicktimes.jsp",params=params).json()
            file_clicktimes = files.get('wbshowtimes')
        else:
            script_text = None  

        if script:
            filename = detail_soup.find('ul',style = "list-style-type:none;")
            file_tag = filename.find('a',href = True)
            filename_string = file_tag.get_text(strip=True)
            file_link = urljoin(detail_responce.url,file_tag['href'])

    

        notice={
        "通知人": detail_responsor,
        "标题": detail_title,
        "发布时间": detail_time,
        "详细链接": url1,
        "正文": detail_content,
        "附件下载次数": file_clicktimes if script else None,
        "附件名称":filename_string if script else None,
        "附件链接":file_link if script else None
    }
        notices.append(notice)

header=["通知人","标题","发布时间","详细链接","正文","附件下载次数","附件名称","附件链接"]

with open("fzu.csv",mode='w',encoding='utf-8',newline='') as file:
    writer = csv.DictWriter(file,fieldnames=header)
    writer.writeheader()
    writer.writerows(notices)
        
print("爬取成功")

