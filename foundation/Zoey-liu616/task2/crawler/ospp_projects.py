import requests
import json
import time
from lxml import etree

url= "https://summer.ospp.ac.cn/api/getProList"
payload ={
    "completionTime": [],
"difficulty": [],
"lang": "zh",
"orgName": [],
"pageNum": "1",
"pageSize": "50",
"programName": "",
"programType": 1,
"programmingLanguageTag": [],
"supportLanguage": [],
"techTag": []
}

response = requests.post(url,json=payload,timeout=30)
print("状态码：",response.status_code)

data=response.json()

projects = data["rows"]
total = data["total"]
page_size = int(payload["pageSize"])

total_pages=(total+page_size-1)//page_size

print("总页数：",total_pages)

for page in range(2,total_pages+1):
    payload["pageNum"]=str(page)

    time.sleep(1)

    response = requests.post(url,json=payload,timeout=30)
    response.raise_for_status()
    data= response.json()

    projects.extend(data["rows"])

    print(f"第{page}页获取成功")

for project in projects:
    name =project["programName"]
    difficulty = project["difficulty"]
    tags = json.loads(project["techTag"] or "[]")

    tag_list=[]

    for tag in tags:
        tag_list.append(tag[1])

    print("项目名称：",name)
    print("项目难度：",difficulty)
    print("技术标签：","、".join(tag_list))
    print("-"*50)

print("实际获取项目总数：",len(projects))

detail_url="https://summer.ospp.ac.cn/api/getProDetail"
def extract_requirements(requirements):
    result=[]

    if isinstance(requirements,str):
        if requirements.strip():
            result.append(requirements.strip())

    elif isinstance(requirements,list):
        for item in requirements:
            result.extend(extract_requirements(item))

    elif isinstance(requirements,dict):
        if requirements.get("title"):
            result.extend(extract_requirements(requirements["title"]))

        if requirements.get("children"):
            result.extend(extract_requirements(requirements["children"]))

    return result
    

all_projects = []

for index, project in enumerate(projects, start=1):
    print(f"正在获取第{index}/{len(projects)}个项目", flush=True)

    detail_payload = {
        "programId": project["programCode"],
        "type": "org"
    }

    name = project["programName"]
    difficulty = project["difficulty"]
    tags = json.loads(project["techTag"] or "[]")

    tag_list = []

    for tag in tags:
        tag_list.append(tag[1])

    try:
        detail_response = requests.post(
            detail_url,
            json=detail_payload,
            timeout=30
        )

        detail_response.raise_for_status()
        detail_data = detail_response.json()

        if detail_data["programCode"] != project["programCode"]:
            raise ValueError("项目编号不匹配")

        description = detail_data["programDesc"] or ""

        if description:
            tree = etree.HTML(description)

            if tree is not None:
                description = "\n".join(tree.xpath("//text()"))
            else:
                description = ""

        requirements = detail_data["outputRequirement"] or []
        requirement_list = extract_requirements(requirements)

        all_projects.append({
            "项目名称": name,
            "项目难度": difficulty,
            "技术标签": tag_list,
            "项目简述": description,
            "项目产出要求": requirement_list
        })

        print("获取成功：", name)

    except Exception as e:
        print("获取失败：", name, e)

    time.sleep(1)

with open("ospp_projects.json", "w", encoding="utf-8") as file:
    json.dump(all_projects, file, ensure_ascii=False, indent=4)

print("实际保存项目数量：", len(all_projects))
print("项目数据保存成功！")