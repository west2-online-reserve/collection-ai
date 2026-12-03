import csv


csv_file = '知乎数据.csv'
fieldnames = [
    "问题名",
    "问题具体内容",
    "回答信息"
]


def save_csv(data):
    rows = []
    seen = set()
    for item in data:
        title = (item.get('问题名') or '').strip()
        answer = (item.get('回答信息') or '').strip()
        if not title or not answer:
            continue
        key = (title, answer)
        if key in seen:
            continue
        seen.add(key)
        rows.append(item)

    with open(csv_file, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f'数据保存完成，共 {len(rows)} 条（已按“问题名 + 回答”去重）')
