import csv
import html
import json
import re
import time
import requests

API_LIST = 'https://summer.ospp.ac.cn/api/getProList'
API_DETAIL = 'https://summer.ospp.ac.cn/api/getProDetail'

# 列表接口的请求体：照 F12 里"负载"抄
BODY = {
    
    'pageNum': '1',
    'pageSize': '200',      # 一共 104 个项目，200 够装下
    'programType': 1,
    
}

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
                  '(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Referer': 'https://summer.ospp.ac.cn/org/projectlist',
    'Accept': '*/*',
}

LANG = {0: '中文&English', 1: '中文'}      # 对照网页翻译过的


def clean(text):
    #去掉 HTML 标签，转义符还原，留纯文字
    if not text:
        return ''
    text = str(text)
    text = re.sub(r'</p>|<br\s*/?>', '\n', text) # 段落换成换行
    text = re.sub(r'<[^>]+>', '', text) # 剩下的标签全删
    text = html.unescape(text) # &nbsp; 这类还原
    return text.strip()


def pick_lines(items):

    #[None, {'title':'1. xxx', 'children':[{...}]}, {...}]
    #有的是直接字符串，有的是字典套字典。
    
    lines = []
    for item in items or []:                          # items 可能是 None，用 or [] 兜住
        if not isinstance(item, dict):                # 不是字典（比如 None）就跳过
            continue
        if item.get('title'):
            lines.append(clean(item['title']))        # 大标题
        for child in item.get('children') or []:      # 下面的小标题
            if isinstance(child, dict) and child.get('title'):
                lines.append(clean(child['title']))   # 小标题也是字典，取 title
            elif isinstance(child, str) and child:
                lines.append(clean(child))            # 少数情况直接是文字
    return '\n'.join(lines)                          # 用换行连起来，一段一行


    


def tags_text(value):
    if not value:
        return ''
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return value
    parts = []
    for x in value:
        if isinstance(x, list):
            parts.append(':'.join(str(i) for i in x))
        else:
            parts.append(str(x))
    return '、'.join(p for p in parts if p)


# ---------- 1. 拿项目列表 ----------
r = requests.post(API_LIST, json=BODY, headers=HEADERS, timeout=30)
data = r.json()
projects = data['rows']
print('列表拿到', len(projects), '个项目')

# ---------- 2. 一个个点进详情 ----------
table = []
for p in projects:
    detail_body = {'programId': p['proId'], 'lang': 'zh'}     # 用 proId 换详情
    d = requests.post(API_DETAIL, json=detail_body, headers=HEADERS, timeout=30).json()

    table.append([
        d.get('programName', ''),                    # 项目名称
        d.get('difficulty', ''),                     # 项目难度
        tags_text(d.get('techTag')),                 # 技术领域标签
        clean(d.get('programDesc')),                 # 项目简述
        pick_lines(d.get('outputRequirement')),      # 项目产出要求
    ])
    time.sleep(0.2)

# ---------- 3. 存 CSV ----------
with open('ospp_projects.csv', 'w', newline='', encoding='utf-8-sig') as f:
    writer = csv.writer(f)
    writer.writerow(['项目名', '项目难度', '技术领域标签', '项目简述', '项目产出要求'])
    writer.writerows(table)

print('已保存 ospp_projects.csv，共', len(table), '行')
