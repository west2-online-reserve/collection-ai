"""第 20、21、22 课。按卡片读取正文，再把标题、描述和回答组装成一题。"""
import re
from urllib.parse import urlsplit

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from browser import advance, check_access

AREA = "#QuestionAnswers-answers"
CARDS = AREA + " .AnswerItem"


# 用途：从问题页返回标题字符串，不带页面标签名或网站后缀。
def read_title(page) -> str:
    return(page.locator(".QuestionHeader h1.QuestionHeader-title").inner_text().strip())


# 用途：返回提问者补充的描述，模拟页没有描述时返回空字符串。
def read_description(page) -> str:
    node = page.locator(".QuestionRichText .RichText")
    if node.count() == 0:
        return ""
    return node.inner_text().strip()


# 用途：展开问题描述，已展开时返回 False，仍折叠的本地样本不能当全文。
def expand_description(page, live):
    card = page.locator(".QuestionHeader, .QuestionRichText")
    button = card.get_by_role("button", name="显示全部", exact=True)
    if not button.count():
        return False
    if not live or button.count() != 1:
        raise ValueError("描述仍折叠或按钮不唯一")
    button.click()
    button.wait_for(state="hidden", timeout=4000)
    return True


# 用途：新增的回答展开逻辑，无法确认展开时跳过该卡片。
def ensure_open(card, live):
    button = card.get_by_role("button", name="阅读全文", exact=True)
    if not button.count():
        return True
    if not live or button.count() != 1:
        return False
    try:
        button.click(timeout=3000)
        button.wait_for(state="hidden", timeout=4000)
        return True
    except PlaywrightTimeoutError:
        return False


# 用途：从卡片元数据提取本题回答编号，排除推荐的其他问题。
def answer_id(card, qid):
    meta = card.locator('meta[itemprop="url"][content*="/answer/"]')
    if meta.count() != 1:
        return None
    path = urlsplit(meta.get_attribute("content")).path
    match = re.fullmatch(rf"/question/{qid}/answer/([0-9]+)/?", path)
    return match[1] if match else None


# 用途：第 20 课增加编号去重和展开判断，返回当前已收集的有效正文。
def read_answers(page, qid, found, target, live):
    cards = page.locator(CARDS)
    for i in range(cards.count()):
        if len(found) >= target:
            break
        card = cards.nth(i)
        aid = answer_id(card, qid)
        if not aid or aid in found or not ensure_open(card, live):
            continue
        content = card.locator(".RichContent-inner .RichText")
        if content.count() != 1 or not content.is_visible():
            continue
        text = content.inner_text().strip()
        if not text:
            continue
        found[aid] = text
    return list(found.values())


# 用途：统计回答区域中的卡片数量，包括还没有有效正文的卡片。
def count_cards(page) -> int:
    return page.locator(AREA + " .AnswerItem").count()


# 用途：等待第一个新增卡片出现，超时返回 False。
def wait_for_growth(page, before: int) -> bool:
    cards = page.locator(AREA + " .AnswerItem")
    try:
        cards.nth(before).wait_for(state="attached", timeout=4000)
    except PlaywrightTimeoutError:
        return False
    return True


# 用途：尝试加载一批回答，返回卡片数是否实际增加。
def load_once(page) -> bool:
    area = page.locator(AREA)
    button = area.get_by_role("button", name="加载更多", exact=True)
    if button.is_visible():
        before = count_cards(page)
        button.click()
        return wait_for_growth(page, before)
    return advance(page, page.locator(CARDS))


# 用途：保留第 21 课的加载循环，各轮共用 found，防止重复收集。
def collect_answers(page, qid, target, live, max_rounds=5):
    found = {}
    answers = read_answers(page, qid, found, target, live)
    for i in range(max_rounds):
        if len(answers) >= target or not live:
            break
        check_access(page)
        if not load_once(page):
            break
        check_access(page)
        answers = read_answers(page, qid, found, target, live)
    return answers[:target]


# 用途：返回包含问题标题和展开后描述的字典。
def read_header(page, live) -> dict:
    heading = page.locator(".QuestionHeader h1.QuestionHeader-title")
    if heading.count() != 1 or not heading.is_visible():
        raise ValueError("标题缺失或不唯一")
    title = read_title(page)
    expand_description(page, live)
    if page.locator(".QuestionRichText .RichText").count() > 1:
        raise ValueError("描述不唯一")
    description = read_description(page)
    return {
        "title": title,
        "description": description
    }


# 用途：把当前问题及其回答整合为一个字典，不足目标也保留已有回答。
def collect_question(page, qid, target=10, live=False) -> dict:
    record = read_header(page, live)
    answers = collect_answers(page, qid, target, live)
    check_access(page)
    record["answers"] = answers
    return record


# 用途：根据标题和有效回答数返回本题的检查结果，方便批量检查时定位缺口。
def collection_status(record: dict, target: int = 10) -> str:
    if not record["title"].strip():
        return "标题缺失"

    count = len(record["answers"])

    if count >= target:
        return "达标"

    return f"还差 {target-count} 条"
