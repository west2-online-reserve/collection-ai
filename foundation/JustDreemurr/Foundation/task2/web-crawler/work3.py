from urllib.parse import urljoin
from pathlib import Path
from bs4 import BeautifulSoup

import requests
import csv
import json

script_dir = Path(__file__).resolve().parent
url = "https://summer.ospp.ac.cn"

def fetch_project(session, pro_id):
    data = {"programId":pro_id,"type":"org"}
    response = session.post("https://summer.ospp.ac.cn/api/getProDetail", json=data, timeout=10)
    data = response.json()
    soup = BeautifulSoup(data["programDesc"], "html.parser")
    result = {
        "output_requirement": "\n".join([
            item["title"]
            for item in data["outputRequirement"]
            if item is not None
            ]),
        "program_desc": soup.get_text().strip(),
    }
    return result



with (
    requests.Session() as session,
    open(script_dir / "ospp_summer.csv", "w", encoding="utf-8-sig", newline="") as f
):
    
    writer = csv.DictWriter(
        f,
        extrasaction="ignore",
        fieldnames=["title", "difficulty", "tag", "program_desc", "output_requirement"]                
    )
    list_data = {
        "supportLanguage": [],
        "techTag": [],
        "programmingLanguageTag": [],
        "programName": "",
        "difficulty": [],
        "completionTime": [],
        "pageNum": "1",
        "pageSize": "9999",
        "programType": "1",
        "lang": "zh",
        "orgName": [],
    }
    list_response = requests.post(
        urljoin(url, "/api/getProList"), json=list_data, timeout=10
    )

    pro_list = list_response.json()["rows"]

    writer.writeheader()
    for pro in pro_list:
        tags = json.loads(pro["techTag"])
        descs = fetch_project(session, pro["programCode"])
        if descs is None:
            descs = {}
        content = {
            "title": pro["programName"],
            "difficulty": pro["difficulty"],
            "tag": " , ".join([tag[1] 
                               for tag in tags
                               ]),
            "program_desc": descs.get("program_desc", ""),
            "output_requirement": descs.get("output_requirement", "")
        }
        writer.writerow(content)


