import requests
import time
from bs4 import BeautifulSoup
import pandas as pd

cookies = {
    'UM_distinctid': '1a25e8fe895165e-004f99e834f3588-4c657b58-168000-1a25e8fe8961a2e',
    'cna': 'a9c516c2fc3c4498941d10df2d853e97',
    'tgt': '1796905182.784.9009.543730|4b65966ad79974973fd2a7fff29b638e',
}

headers = {
    'accept': '*/*',
    'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8,en-GB;q=0.7,en-US;q=0.6',
    'Content-Type': 'application/json',
    'Origin': 'https://m.summer.ospp.ac.cn',
    'Priority': 'u=1, i',
    'referer': 'https://m.summer.ospp.ac.cn/project',
    'sec-ch-ua': '"Not-A.Brand";v="99", "Microsoft Edge";v="157", "Chromium";v="157"',
    'sec-ch-ua-mobile': '?1',
    'sec-ch-ua-platform': '"Android"',
    'sec-fetch-dest': 'empty',
    'sec-fetch-mode': 'cors',
    'sec-fetch-site': 'same-origin',
    'User-Agent': 'Mozilla/5.0 (Linux; Android 16; Pixel 10) AppleWebKit/537.36 (KHTML, like Gecko) Edg/157.0.0.0 Mobile Safari/537.36',
    'cookie': 'UM_distinctid=1a25e8fe895165e-004f99e834f3588-4c657b58-168000-1a25e8fe8961a2e; cna=a9c516c2fc3c4498941d10df2d853e97; tgt=1796905182.784.9009.543730|4b65966ad79974973fd2a7fff29b638e',
}

csv_lis = []
# 总共有 21 页
for pageNum in range(1, 21 + 1):
    json_data = {
        'supportLanguage': [],
        'techTag': [],
        'difficulty': [],
        'completionTime': [],
        'programmingLanguageTag': [],
        'programType': 1,
        'pageNum': pageNum,
        'pageSize': 5,
    }

    response = requests.post('https://m.summer.ospp.ac.cn/api/getProList', cookies=cookies, headers=headers,
                             json=json_data)

    rows = response.json().get('rows', [])
    for item in rows:
        dic = {}
        time.sleep(0.5)
        programCode = item.get('programCode')

        json = {
            'programId': programCode,
        }

        response2 = requests.post('https://m.summer.ospp.ac.cn/api/getProDetail', cookies = cookies, headers = headers, json = json)
        response2.encoding = 'utf-8'

        if response2.status_code == 200:
            response2_json = response2.json()

            # 获取仓库链接
            repo = response2_json.get('repo')

            # 编程语言
            programming_language_tag = response2_json.get('programmingLanguageTag')

            # 技术领域
            tech_tag = response2_json.get('techTag')

            # 环境要求
            arch = response2_json.get('arch')

            # 开发周期
            completion_time = str(response2_json.get('completionTime')) + '个月'

            # 开源协议
            licenses = response2_json.get('license')

            # 获取项目产出要求
            output_requirement = [rep["title"] for rep in response2_json.get('outputRequirement', []) if rep and "title" in rep]

            # 获取项目技术要求
            tech_requirement = [rep["title"] for rep in response2_json.get('techRequirement', []) if rep and "title" in rep]

            # 获取项目简介
            project_brief = response2_json.get('programDesc')
            soup = BeautifulSoup(project_brief, 'html.parser')
            # 保留换行
            clean_brief = soup.text

            # 获取项目名称
            program_name = response2_json.get('programName')

            # 获取项目难度
            difficulty = response2_json.get('difficulty')

            # 获取项目导师
            nickname = response2_json.get('nickname')
            first_name = response2_json.get('firstName')
            professor = first_name if first_name else nickname
            # 获取导师邮箱
            professor_email = response2_json.get('email')


            # 获取学生姓名
            matched_student_name = response2_json.get('matchedStudentName')

            if program_name:
                dic['项目名称'] = program_name
                print('项目名称: ', program_name)
            if difficulty:
                dic['难度'] = difficulty
                print('难度: ', difficulty)
            if professor:
                dic['导师'] = professor
                print('导师: ', professor)
            if professor_email:
                dic['导师邮箱'] = professor_email
            if matched_student_name:
                dic['学生'] = matched_student_name
                print('学生: ', matched_student_name)
            else:
                dic['学生'] = 'null'
            if tech_tag:
                dic['技术领域'] = tech_tag
                print('技术领域: ', tech_tag)
            if programming_language_tag:
                dic['编程语言'] = programming_language_tag
                print('编程语言: ', programming_language_tag)
            if arch:
                dic['环境要求'] = arch
                print('环境要求: ', arch)
            if licenses:
                dic['开源协议'] = licenses
                print("开源协议: ", licenses)
            if clean_brief:
                dic['项目简介'] = clean_brief
                print('项目简介: ', clean_brief)
            if output_requirement:
                output = ''
                print('项目产出要求：')
                for title in output_requirement:
                    output += title
                    print(title)
                dic['项目产出要求'] = output
            if tech_requirement:
                output = ''
                print('项目技术要求：')
                for title in tech_requirement:
                    output += title
                    print(title)
                dic['项目技术要求'] = output
            if repo:
                dic['项目仓库'] = repo
                print('项目仓库： ', repo)

            csv_lis.append(dic)

            print()

        else:
            print('no link!')

if csv_lis:
    df = pd.DataFrame.from_records(csv_lis)
    df.to_csv('summerospp.csv', index=False, encoding = 'utf-8-sig')
    print('爬取工作完成')

