import requests
import re

item_list_url = 'https://summer.ospp.ac.cn/api/getProList'
deatial_url = 'https://summer.ospp.ac.cn/api/getProDetail'
headers = {
    'user-agent':'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36 Edg/158.0.0.0'
}
params = {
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

def first_post(url):
    response = requests.post(url, headers=headers, data=params)
    first_post_data: dict = response.json()
    return first_post_data

def extract_data(data):
    crawled_data = []
    items: list = data['rows']
    for item in items:
        name = item['programName']
        difficulty = item['difficulty']
        program_code = item['programCode']

        detail_data = detail_request(deatial_url, program_code)

        tags = extract_tags(detail_data)
        program_desc = detail_data['programDesc']
        output_requirement = detail_data['outputRequirement']
        requirements = [i['title'] for i in output_requirement if isinstance(i, dict)]
        # 下载项目申请书
        org_program_id = detail_data['orgProgramId']

        resp = requests.post(
            url='https://summer.ospp.ac.cn/api/publicApplication', # AI拿到的url，这我真找不到了
            headers={**headers, 'Content-Type': 'application/json'},
            json={'proId': org_program_id},
            timeout=30,
        )
        resp.raise_for_status()
        pdf_bytes = resp.content

        if pdf_bytes[:5] == b'%PDF-':
            print(f'[OK] {name} 申请书 {len(pdf_bytes):,} 字节')
            with open(f'{program_code}.pdf', 'wb') as f:
                f.write(pdf_bytes)
        else:
            print(f'[SKIP] {program_code} 无申请书')

        save = {
            'name': name,
            'difficulty': difficulty,
            'tags': tags,
            'desc': program_desc,
            'requirements': requirements,
        }
        crawled_data.append(save)

    return crawled_data

def extract_tags(data):
    tech_tag = data['techTag']
    tags: list = re.findall(r'\[".*?","(.*?)"]', tech_tag, re.S)
    return tags

def detail_request(url, program_code):
    r = requests.post(url, headers=headers, data={'programId': program_code, 'type': "org"})
    data = r.json()
    return data


if __name__ == '__main__':
    crawled_data = extract_data(first_post(item_list_url))
    print(crawled_data)