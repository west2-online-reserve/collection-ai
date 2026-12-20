import requests
from bs4 import BeautifulSoup
import json
import os
import csv

base = os.path.dirname(os.path.abspath(__file__))

path = os.path.join(base, f'开源之夏.json')

projects=[]
url='https://summer.ospp.ac.cn/api/getProList'
headers = {
    'User-Agent' : 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36'
}
text = {}
data = {
    'completionTime':[],
    'difficulty':[],
    'lang':'zh',
    'orgName':[],
    'pageNum':'',
    'pageSize':'50',
    'programName':"",
    'programeType':1,
    'programmingLanguagetag':[],
    'supportLanguage':[],
    'techTag':[]
}
for i in range(1,4):
    data['pageNum']=str(i)
    texts = requests.post(url=url,headers=headers,data=data)
    response = texts.json()
    for row in response["rows"]:
        code = row["programCode"]
        text[code]=row

for row in text.values() :
    procode = row["programCode"]
    pro_diffculty = row["difficulty"]
    program_name = row["programName"]
    tag_pairs = json.loads(row.get("techTag") or "[]")
    tag_names = [name for category, name in tag_pairs]
    protech = "、".join(tag_names)  # 42-44行来自codex
    url1 = 'https://summer.ospp.ac.cn/api/getProDetail'
    data1 = {
        'programId':f'{procode}',
        'type':'org'
    }
    prodetails = requests.post(url=url1,headers=headers,data=data1).json()
    prodesc = prodetails["programDesc"]
    desc_soup = BeautifulSoup(prodesc,'html.parser')
    program_desc = desc_soup.get_text(separator='\n',strip=True)
    requirments = []
    for item in prodetails.get("outputRequirement") or [] :
        if not isinstance(item,dict):
            continue
        if item.get("title"):
            requirments.append(item["title"])
        for child in item.get("children") or []:
            if isinstance(child,str) and child.strip():
                requirments.append(child.strip())
    project = {
        "项目名" : program_name,
        "项目难度" : pro_diffculty,
        "技术领域标签" : protech,
        "项目简述" : program_desc,
        "项目产出要求" : "\n".join(requirments)
    }

    projects.append(project)

header = ["项目名","项目难度","技术领域标签","项目简述","项目产出要求"]

with open("开源之夏.csv",mode='w',encoding='utf-8',newline='') as file:
    writer = csv.DictWriter(file,fieldnames=header)
    writer.writeheader()
    writer.writerows(projects)

print("爬取成功")

    
    
    

    


