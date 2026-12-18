import requests
import json
from bs4 import BeautifulSoup
import pandas as pd

headers = {
    'User-Agent' : 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36 Edg/158.0.0.0'
}
url = 'https://summer.ospp.ac.cn/api/getProList'
final_data = []
for page in range(1, 4):
    payload = {
        'completionTime': [],
        'difficulty': [],
        'lang': 'zh',
        'orgName': [],
        'pageNum': str(page),
        'pageSize': '50',
        'programName': '',
        'programType': '1',
        'programmingLanguageTag': [],
        'supportLanguage': [],
        'techTag': []
    }
    response = requests.post(url, json=payload, headers=headers)
    json_data = response.json()
    id_list = []
    for row in json_data['rows']:
        id_list.append(row['programCode'])
    for id in id_list:
        detail_url = 'https://summer.ospp.ac.cn/api/getProDetail'
        detail_payload = {
            "programId": id,
            "type": "org"
        }
        detail_response =requests.post(detail_url, json=detail_payload, headers=headers)
        data = detail_response.json()
        program_name = data['programName']
        program_difficulty = data['difficulty']
        program_tech = json.loads(data['techTag'])
        tech_list = []
        for tech in program_tech:
            tech_list.append(tech[1])
        program_tech_str = ', '.join(tech_list)
        program_desc  = data['programDesc']
        soup = BeautifulSoup(program_desc, 'html.parser')
        program_desc_text = soup.get_text(strip=True)
        program_out = data['outputRequirement']
        program_output = []
        for item in program_out:
            if not isinstance(item, dict):
                continue
            if item['title'] != '':
                program_output.append(item['title'])
        program_out = ', '.join(program_output)

        final_data.append({
            'program_name': program_name,
            'program_difficulty': program_difficulty,
            'program_tech': program_tech_str,
            'program_desc': program_desc_text,
            'program_out': program_out
        })
    print(f"已获取第{page}页的数据")

df = pd.DataFrame(final_data)
df.to_csv('program_data.csv', index=False, encoding='utf-8-sig')
print("数据已保存到program_data.csv文件中。")