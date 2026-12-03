import requests
from lxml import etree
import re
from urllib.parse import urljoin
import csv
import os


crawled_urls = set()
csv_file = '爬取福大数据.csv'
if os.path.exists(csv_file):
    with open(csv_file, 'r', encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            crawled_urls.add(row['详细链接'])

if not os.path.exists(csv_file):
    with open(csv_file, 'w', newline='', encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            '通知人',
            '标题',
            '发布时间',
            '详细链接',
            '正文',
            '附件信息'
        ])

headers = {
    'user-agent':'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/157.0.0.0 Safari/537.36 Edg/157.0.0.0'
}
for page in range(216,180,-1):
    url = f'https://jwch.fzu.edu.cn/jxtz/{page}.htm'
    response = requests.get(url=url, headers=headers)
    tree = etree.HTML(response.content)

    items = tree.xpath('//ul[@class="list-gl"]/li')
    for item in items:
        title = item.xpath("./a/@title")[0]
        date = item.xpath('./span[@class="doclist_time"]/text()')[0].strip()
        # 通知人
        text = "".join(item.xpath('./text()')).strip()
        department = re.search(r'【(.*?)】', text).group(1)
        # 链接
        href = item.xpath("./a/@href")[0]
        content_url = urljoin(url, href)
        if content_url in crawled_urls:
            print(f'跳过：{title}')
            continue
        # 请求详情页
        detail_response = requests.get(content_url, headers=headers)
        detail_tree = etree.HTML(detail_response.content)
        # 正文
        content = detail_tree.xpath('//div[@class="v_news_content"]//text()')
        content = ''.join(content).strip()

        # 附件
        Appendix_dl_list = []
        Appendix_url_list = []

        Appendix_title = detail_tree.xpath('//ul[@style="list-style-type:none;"]/li/a//text()')
        Appendix_href = detail_tree.xpath('//ul[@style="list-style-type:none;"]/li/a/@href')
        for href in Appendix_href:
            Appendix_url = urljoin(content_url, href)
            Appendix_url_list.append(Appendix_url)

            # 下载次数
            ajax_url = 'https://jwch.fzu.edu.cn/system/resource/code/news/click/clicktimes.jsp'
            params = {
                'wbnewsid':re.search(r'wbfileid=(\d+)',Appendix_url).group(1),
                'owner':'1744984858',
                'type':'wbnewsfile',
                'randomid':'nattach'
            }
            Appendix_dl = requests.get(ajax_url, headers=headers,params=params).json()['wbshowtimes']
            Appendix_dl_list.append(Appendix_dl)

        if Appendix_href:
            Appendix_info_list = []
            for name,dl,attachment_url in zip(Appendix_title,Appendix_dl_list,Appendix_url_list):
                info = (
                    f'附件名:{name}'
                    f'附件下载次数:{dl}'
                    f'附件链接:{attachment_url}'
                )
                Appendix_info_list.append(info)

            Appendix_info = '\n'.join(Appendix_info_list)
        else:
            Appendix_info = ''

        with open(csv_file, 'a', newline='', encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow([
                department,
                title,
                date,
                content_url,
                content,
                Appendix_info
            ])
        crawled_urls.add(content_url)

        print(f'已保存：{title}')
print('over')