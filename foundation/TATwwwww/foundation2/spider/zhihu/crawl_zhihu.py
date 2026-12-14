import json, time, random, csv, re
from DrissionPage import ChromiumPage

TOPIC_URL = "https://www.zhihu.com/topic/20760895/hot"
QUESTION_LIMIT, ANSWER_LIMIT = 10, 5
OUTPUT_FILE = "zhihu_data.csv"

page = ChromiumPage()
page.get("https://www.zhihu.com")
cookies = json.load(open("zhihu_cookies.json", encoding="utf-8"))
page.set.cookies([{"name": k, "value": v, "domain": ".zhihu.com", "path": "/"} for k, v in cookies.items()])

# 收集问题链接
page.get(TOPIC_URL); time.sleep(3)
seen_ids, links = set(), [] #去重
for _ in range(15):
    for a in page.eles('xpath://a[contains(@href, "/question/")]'):
        m = re.search(r"/question/(\d+)", a.attr("href") or "")
        if m and m.group(1) not in seen_ids:
            seen_ids.add(m.group(1))
            links.append(f"https://www.zhihu.com/question/{m.group(1)}")
    if len(links) >= QUESTION_LIMIT: break
    page.scroll.to_bottom(); time.sleep(random.uniform(2, 3.5))
links = links[:QUESTION_LIMIT]
print(f"收集到 {len(links)} 个问题，开始爬取...\n")

# 爬取回答
rows, seen = [], set() # 去重
for i, url in enumerate(links, 1):
    page.get(url); time.sleep(random.uniform(2, 3))
    title = page.ele("tag:h1", timeout=5)
    title = title.text.strip() if title else ""
    desc = page.ele('xpath://div[contains(@class, "QuestionRichText")]', timeout=3)
    desc = desc.text.strip() if desc else ""

    print(f"[{i}/{len(links)}] 正在爬取：{title[:30]}...")
# 每滚一次数一下回答卡片数量
    for _ in range(10):
        page.scroll.to_bottom(); time.sleep(random.uniform(1.5, 2.5))
        if len(page.eles('xpath://div[contains(@class, "AnswerCard") or contains(@class, "AnswerItem")]')) >= ANSWER_LIMIT:
            break
# 展开所有回答
    for card in page.eles('xpath://div[contains(@class, "AnswerCard") or contains(@class, "AnswerItem")]')[:ANSWER_LIMIT]:
        btn = card.ele('xpath:.//button[contains(text(), "展开")]', timeout=0.5)
        if btn: btn.click(by_js=True); time.sleep(0.5)
        content = card.ele('xpath:.//div[contains(@class, "RichText")]', timeout=0.5) \
                  or card.ele('xpath:.//div[contains(@class, "RichContent-inner")]', timeout=0.5)
        text = content.text.strip() if content else ""
        key = (title, re.sub(r"\s+", " ", text).strip())
        if len(text) > 5 and key not in seen:
            seen.add(key)
            rows.append({"问题名": title, "问题具体内容": desc, "回答信息": text})

    print(f"    完成，累计 {len(rows)} 行")
    time.sleep(random.uniform(3, 6))

with open(OUTPUT_FILE, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["问题名", "问题具体内容", "回答信息"])
    writer.writeheader(); writer.writerows(rows)
print(f"\n完成，共 {len(rows)} 行 → {OUTPUT_FILE}")
page.quit()