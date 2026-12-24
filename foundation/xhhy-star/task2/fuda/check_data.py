import json
from pathlib import Path

file_path = Path(__file__).parent / "all_notices.json"

with open(file_path, "r", encoding="utf-8") as f:
    notices = json.load(f)

urls = [notice["url"] for notice in notices]

print("通知总数:", len(notices))
print("重复通知:", len(urls) - len(set(urls)))

print("空正文数量:", sum(
    not notice["content"] for notice in notices
))

attachments = [
    att
    for notice in notices
    for att in notice["attachments"]
]

print("附件总数:", len(attachments))

print("下载次数缺失:", sum(
    att.get("download_count") is None
    for att in attachments
))