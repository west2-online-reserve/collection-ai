"""第 15、17、18 课。按第一次出现的顺序收集问题编号。"""
from urllib.parse import urlsplit

from browser import advance, visit

TOPIC = "https://www.zhihu.com/topic/19554298/top-answers"


# 用途：返回去掉重复 href 后的列表，每个地址只保留第一次出现的位置。
def unique_in_order(links: list[str]) -> list[str]:
    seen = set()
    new_links = []
    for link in links:
        if link not in seen:
            seen.add(link)
            new_links.append(link)
    return new_links


# 用途：返回 /question/ 后面的问题 ID；不是问题链接时返回 None。
def question_id(href: str) -> str | None:
    parts = urlsplit(href).path.split("/")
    if len(parts) >= 3 and parts[1] == "question" and parts[2]:
        return parts[2]
    else:
        return None


# 用途：按首次出现顺序返回不同的问题 ID 列表。
def unique_question_ids(hrefs: list[str]) -> list[str]:
    question_list = []
    for href in hrefs:
        if question_id(href):
            question_list.append(question_id(href))
    return unique_in_order(question_list)


# 用途：返回 current 里还没有在 previous 中出现的问题 ID，保持 current 中的顺序。
def new_qids(previous: list[str], current: list[str]) -> list[str]:
    seen = set(previous)
    result = []
    for qid in current:
        if qid not in seen:
            result.append(qid)
    return result


# 用途：从话题主栏读取本站问题链接，滚动后只追加新编号。
def topic_questions(page):
    selector = 'main a[href*="/question/"]'
    visit(page, TOPIC, selector)
    links = page.locator(selector)
    ids = []
    for turn in range(6):
        hrefs = links.evaluate_all("nodes => nodes.map(n => n.href)")
        current = unique_question_ids([h for h in hrefs if urlsplit(h).hostname == "www.zhihu.com"])
        ids.extend(new_qids(ids, [qid for qid in current if qid.isdecimal()]))
        if len(ids) >= 30 or turn == 5 or not advance(page, links):
            break
    return ids
