"""浏览器适配。遇到访问限制时向外抛出异常，停止整批采集。"""
from urllib.parse import urlsplit

from lxml import html
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError


class StopCollection(Exception):
    """网页无法正常访问。"""


# 用途：发现拒绝、登录、验证或异常文档时停止整批任务。
def check_access(page, status=200):
    if status != 200:
        raise StopCollection(f"HTTP {status}")
    if (urlsplit(page.url).path.startswith(("/signin", "/unhuman"))
            or "安全验证" in page.title()
            or page.locator(".SignFlow:visible, .SignFlowModal:visible").count()):
        raise StopCollection("需要登录或验证")
    if page.locator("body").inner_text().lstrip().startswith("{"):
        raise StopCollection("收到 JSON，未取得网页")


# 用途：只打开一次指定页面，检查主文档及首个目标元素。
def visit(page, url, selector):
    response = page.goto(url, wait_until="domcontentloaded", timeout=30000)
    if response is None:
        raise StopCollection("主文档无响应")
    check_access(page, response.status)
    if (urlsplit(page.url).hostname != urlsplit(url).hostname
            or urlsplit(page.url).path.rstrip("/") != urlsplit(url).path.rstrip("/")):
        raise StopCollection("跳转到了其他页面")
    page.locator(selector).first.wait_for(state="visible", timeout=10000)
    check_access(page)


# 用途：滚动一次并等待列表项增加，超时则停止继续滚动。
def advance(page, items):
    before = items.count()
    page.wait_for_timeout(1500)
    page.evaluate("window.scrollTo(0, document.documentElement.scrollHeight)")
    try:
        items.nth(before).wait_for(state="attached", timeout=4000)
    except PlaywrightTimeoutError:
        check_access(page)
        return False
    check_access(page)
    return True


# 用途：仅保留本地 HTML 中解析需要的结构和文字，丢弃脚本及外部资源。
def load_sample(page, path):
    tree = html.fromstring(path.read_text(encoding="utf-8-sig"))
    for element in list(tree.iter()):
        if element.tag in ("script", "style", "iframe", "noscript", "template", "svg"):
            element.drop_tree()
            continue
        if not isinstance(element.tag, str):
            continue
        for key in list(element.attrib):
            if key not in ("class", "id", "role", "itemprop", "content", "hidden"):
                del element.attrib[key]
    page.set_content(html.tostring(tree, encoding="unicode"))
