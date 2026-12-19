
import csv
import re
import time
import os
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin

PAGES = 40                                    
NOTICE = 'NOTICE.csv'
HEAD = {'User-Agent': 'Mozilla/5.0'}

def get(url):
    r = requests.get(url, headers=HEAD, timeout=15)
    r.encoding = 'utf-8'
    return r


def clean(s):   # 清洗一段字符串
    if not s:
        return ''# 防止空字符串报错
    s = s.replace('\r', ' ').replace('\n', ' ').replace('\t', ' ')# 去掉回车，换行，制表符
    s = re.sub(r'【|】|（|）|\(|\)|\[|\]', '', s)# 去掉各种括号
    return re.sub(r'\s+', ' ', s).strip()# 把空白字符都压缩成一个，然后去掉首尾空格


# 打开文件准备写；用 a 追加，这样中途断了已爬的不会丢
f = open(NOTICE, 'a', newline='', encoding='utf-8-sig')
w = csv.writer(f)
# os.path是os下专门处理文件路径的子模块，os.path.getsize（）代表拿到文件时大小
if os.path.getsize(NOTICE) == 0:   #文件为空时才写表头                
    w.writerow(['通知人', '标题', '发布时间', '详细链接',
                '附件名', '附件下载次数', '附件链接'])

count = 0
for page in range(1, PAGES + 1):
    # 页码换算：第1页是 jxtz.htm，第2页是 216.htm，第3页是 215.htm，也就是218减去页码
    if page == 1:
        list_url = 'https://jwch.fzu.edu.cn/jxtz.htm'
    else:
        list_url = 'https://jwch.fzu.edu.cn/jxtz/%d.htm' % (218 - page)

    soup = BeautifulSoup(get(list_url).text, 'html.parser')

    for li in soup.select('ul.list-gl li'): # 返回class为list-gl的ul下所有li
    # 这步还想过用find_all结合attrs那一套，但是要先抓ul再去ul里面抓li，更麻烦一点点
        a = li.find('a')
        if not a:
            continue

        date_tag = li.select_one('.doclist_time')
        date = date_tag.get_text(strip=True) if date_tag else ''# 三元表达式，这里问了ai告诉我这样更方便 值1 if 条件 else 值2
        m = re.search(r'【(.*?)】', li.get_text())# 去掉【和最近的】，并去掉html标签保留文字
        dept = m.group(1) if m else ''               # 少数 li 没有【】，防一手
        title = a.get('title') or a.get_text()  # or代表左边空就用右边
        link = urljoin(list_url, a['href'])
        # 拼接网址
        # 进入网址
        detail = get(link)
        names, nums, links = [], [], []
        if 'sso.fzu.edu.cn' not in detail.url:           # 不需要登录的页面，才进去解析附件
            dsoup = BeautifulSoup(detail.text, 'html.parser')
            for li2 in dsoup.find_all('li'):
                if '附件' not in li2.get_text():
                    continue
                a2 = li2.find('a')
                m = re.search(r'getClickTimes\((\d+),\s*(\d+)', str(li2))
                n = '0'
                if m:
                    api = ('https://jwch.fzu.edu.cn/system/resource/code/news/'
                           'click/clicktimes.jsp?wbnewsid=%s&owner=%s'
                           '&type=wbnewsfile&randomid=n' % (m.group(1), m.group(2)))
                    n = str(get(api).json()['wbshowtimes'])
                # 洗一下附件名称
                names.append(clean(a2.get_text()))
                # 下载次数
                nums.append(n)
                # 附件链接
                links.append(urljoin(link, a2['href']))

        w.writerow([clean(dept), clean(title), clean(date), link,
                    ' | '.join(names), ' | '.join(nums), ' | '.join(links)])
        f.flush()# 立刻存到硬盘                                    
        count += 1
        print(count, date, title[:30])
        time.sleep(0.2)                              # 歇一下，别把服务器打崩

f.close()
print('完成，共', count, '条，存在', NOTICE)
