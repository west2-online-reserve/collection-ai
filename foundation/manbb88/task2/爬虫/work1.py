import requests
import csv
import re
import time as ptime
from lxml import etree

filed_name = ["标题", "时间", "作者", "正文", "附件名称", "附件链接", "附件下载次数"]
url = "https://jwch.fzu.edu.cn/jxtz.htm"

with open("fzu.csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=filed_name)
    writer.writeheader()

    for cnt in range(50):
        page = requests.get(url).content
        tree = etree.HTML(page)

        urls = tree.xpath('//ul[@class="list-gl"]//a/@href')

        for u in urls:
            nurl = "https://jwch.fzu.edu.cn/" + u
            npage = requests.get(nurl).content
            ntree = etree.HTML(npage)
            title = ntree.xpath('//div[@class="wapper"]//h4/text()')[0]
            time = ntree.xpath('//div[@class="wapper"]//span[@class="xl_sj_icon"]/text()')[0]
            key = ntree.xpath('//meta[@name="keywords"]/@content')[0]      
            key = key.split(',')
            person = key[1]
            para = []
            p_list = ntree.xpath('//div[@id="vsb_content"]//p')
            for p in p_list:
                text = " ".join(p.xpath('.//text()')).strip()
                if text:
                    para.append(text)
            txt = "\n".join(para)
            ex_href = ntree.xpath('//ul[@style="list-style-type:none;"]//a/@href')
            ex_name = ''
            ex_url = ''
            ex_count = ''
            if ex_href:
                ex_href = ntree.xpath('//ul[@style="list-style-type:none;"]//a/@href')[0]
                ex_name = ntree.xpath('//ul[@style="list-style-type:none;"]//a/text()')[0]
                ex_url = 'https://jwch.fzu.edu.cn' + ex_href
                w_id = re.findall(r"wbfileid=(\d+)", ex_href)[0]
                ex_ajks = f'https://jwch.fzu.edu.cn/system/resource/code/news/click/clicktimes.jsp?wbnewsid={w_id}&owner=1744984858&type=wbnewsfile&randomid=nattach'
                ex_ajks_page = requests.get(ex_ajks).text
                ex_count = re.findall(r'"wbshowtimes":(\d+)', ex_ajks_page)[0]
            writer.writerow({
                "标题": title,
                "时间": time,
                "作者": person,
                "正文": txt,
                "附件名称": ex_name,
                "附件链接": ex_url,
                "附件下载次数": ex_count
            })
            ptime.sleep(0.2)
        next = tree.xpath('//span[@class="p_next p_fun"]//a/@href')[0]
        first = 'https://jwch.fzu.edu.cn/'
        if cnt >0 :
            first = 'https://jwch.fzu.edu.cn/jxtz/'
        url = first + next
print("爬取完成")