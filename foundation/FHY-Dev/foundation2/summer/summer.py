import requests
import time
import re
import csv
from random import uniform


LIST_URL = 'https://summer.ospp.ac.cn/api/getProList'
DETAIL_URL = 'https://summer.ospp.ac.cn/api/getProDetail'
HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/159.0.0.0 Safari/537.36 Edg/159.0.0.0'
}
INFO_KEY = 'rows'
NAME_KEY = 'programName'
DIFF_KEY = 'difficulty'
TAGS_KEY = 'techTag'
ID_KEY = 'programCode'
BRIEF_KEY = 'programDesc'
OUTPUT_KEY = 'outputRequirement'

list_params = {
    'completionTime': [],
    'difficulty': [],
    'lang': "zh",
    'orgName': [],
    'pageNum': "1",
    'pageSize': "50",
    'programName': "",
    'programType': 1,
    'programmingLanguageTag': [],
    'supportLanguage': [],
    'techTag': []
}
list_resp = requests.post(url=LIST_URL, json=list_params, headers=HEADERS)
time.sleep(uniform(3,5))
list_ = list_resp.json()
list_ = list_[INFO_KEY]
list_infos = []
for dict_ in list_[:3]:
    id = dict_[ID_KEY]
    detail_params = {
    'programId': id,
    'type': "org"
    }
    detail_resp = requests.post(url=DETAIL_URL, json=detail_params, headers=HEADERS)
    time.sleep(uniform(3,5))
    infos = detail_resp.json()
    name = infos[NAME_KEY]
    diff = infos[DIFF_KEY]
    tag = infos[TAGS_KEY]
    tag = re.sub(r'[\[\]"]', ' ', tag).split(',')
    tag = [i.strip() for i in tag if i.strip() != 'datas']
    brief = infos[BRIEF_KEY]
    brief = re.sub(r'<.*?>', ' ', brief)
    output = infos[OUTPUT_KEY][1]['title']
    dict_info = {
        '项目名': name,
        '项目难度': diff,
        '标签': tag,
        '项目简述': brief,
        '产出要求': output
    }
    list_infos.append(dict_info)

with open('summer.csv', 'w', encoding='utf-8-sig') as f:
    headers = ['项目名', '项目难度', '标签', '项目简述', '产出要求']
    writer = csv.DictWriter(f, fieldnames=headers)
    writer.writeheader()
    writer.writerows(list_infos)


# 通过浏览器抓包工具找到开源之夏项目列表的接口，并使用 requests 等库进行请求，获取到项目列表
# 获得每个项目的项目名、项目难度、技术领域标签
# 获取每个项目的具体信息，包括项目简述、项目产出要求