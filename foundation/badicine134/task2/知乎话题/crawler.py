import re
import time

from playwright.sync_api import sync_playwright

COOKIE_FILE = '知乎cookie.json'
BASE_URL = 'https://www.zhihu.com'
TOPIC_ITEM_SELECTOR = '.ContentItem-title a'
QUESTION_CONTENT_SELECTOR = '.QuestionRichText .RichText, .QuestionRichText'
QUESTION_TITLE_SELECTOR = 'h1'
ANSWER_ITEM_SELECTOR = '.AnswerItem'
MORE_ANSWER_SELECTOR = 'a.QuestionMainAction, .QuestionMainAction'
RETRY_TEXT_PATTERN = re.compile(r'^(加载失败[，,]?\s*)?(点击重试|重试|重新加载|点击刷新|刷新)$')
NO_ANSWER_TEXTS = ('暂无回答', '还没有回答', '暂时没有回答')


class Zhihu:
    def __init__(self, headless=False):
        self.playwright = sync_playwright().start()
        try:
            self.browser = self._launch(headless)
            self.context = self.browser.new_context(
                storage_state=COOKIE_FILE
            )
            self.context.add_init_script(
                "Object.defineProperty(navigator, 'webdriver', {get: () => undefined})"
            )
            self.page = self.context.new_page()
            self.page.set_default_timeout(8000)
            self.page.set_default_navigation_timeout(30000)
        except Exception:
            self.close()
            raise

    def _launch(self, headless):
        args = ['--disable-blink-features=AutomationControlled']
        return self.playwright.chromium.launch(
            headless=headless, channel='chrome', args=args)

    def start(self, url):
        self.topic_url = url
        self.page.goto(url, wait_until='domcontentloaded', timeout=30000)
        self.page.wait_for_timeout(1000)
        if '/topic/' not in self.page.url:
            raise RuntimeError(f'话题页未正常打开，当前地址：{self.page.url}')
        if not self._wait_feed():
            raise RuntimeError('话题页内容加载失败（已自动点击重试），请稍后重试')
        self._scroll(self.page, times=2)
        print('话题页面已打开')

    def _wait_feed(self, timeout=15):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.page.locator(TOPIC_ITEM_SELECTOR).count() > 0:
                return True
            if self._click_retry(self.page):
                self.page.wait_for_timeout(1200)
                continue
            self.page.wait_for_timeout(500)
        return False

    def get_questions(self, wanted=20, max_scrolls=12):
        seen = {}
        idle = 0
        for _ in range(max_scrolls):
            self._collect_links(seen)
            if len(seen) >= wanted:
                break
            before = len(seen)
            self._scroll(self.page, times=1, step=2500, wait=1200)
            self._click_retry(self.page)
            if len(seen) > before:
                idle = 0
            else:
                idle += 1
                if idle >= 3:
                    break

        questions = [
            {'id': qid, 'url': f'{BASE_URL}/question/{qid}', 'title': title}
            for qid, title in seen.items()
        ]
        return questions[:wanted]

    def _collect_links(self, seen):
        links = self.page.locator(TOPIC_ITEM_SELECTOR)
        total = links.count()
        for index in range(total):
            link = links.nth(index)
            href = link.get_attribute('href') or ''
            match = re.search(r'/question/(\d+)', href)
            if not match:
                continue
            qid = match.group(1)
            title = (link.inner_text() or '').strip()
            if not seen.get(qid):
                seen[qid] = title

    @staticmethod
    def get_question_title(page):
        title = page.locator(QUESTION_TITLE_SELECTOR)
        return title.first.inner_text().strip() if title.count() else ''

    def open_question(self, url):
        page = self.context.new_page()
        try:
            self._goto(page, url)
            self._open_all_answers(page)
            self._check_page(page)
            if not self._wait_answers(page, timeout=12):
                print('  回答列表没有出现，刷新页面重试')
                page.reload(wait_until='domcontentloaded')
                page.wait_for_timeout(1500)
                self._check_page(page)
                if not self._wait_answers(page, timeout=12):
                    raise RuntimeError(f'回答列表加载失败（已自动点击重试并刷新）：{url}')

            page = self._open_all_answers(page)
            self._wait_answers(page, timeout=8)
            self._scroll(page, times=3, step=2000)
            return page
        except Exception:
            page.close()
            raise

    def _goto(self, page, url, attempts=3):
        last_error = None
        for attempt in range(1, attempts + 1):
            try:
                page.goto(url, wait_until='domcontentloaded',
                          timeout=30000, referer=self.topic_url)
                page.wait_for_timeout(1500)
                if '/question/' in page.url:
                    return
                last_error = RuntimeError(f'页面被跳转到 {page.url}，cookie 可能已失效')
            except Exception as e:
                last_error = e
            page.wait_for_timeout(1500 * attempt)
        raise RuntimeError(f'打开问题页失败：{url}（{last_error}）')

    def _wait_answers(self, page, timeout=12):
        start = time.time()
        while time.time() - start < timeout:
            if page.locator(ANSWER_ITEM_SELECTOR).count() > 0:
                return True
            if time.time() - start > 4 and self._has_no_answer_text(page):
                return True
            if self._click_retry(page):
                page.wait_for_timeout(1200)
                continue
            page.wait_for_timeout(500)
        return False

    @staticmethod
    def _has_no_answer_text(page):
        for text in NO_ANSWER_TEXTS:
            if page.get_by_text(text, exact=False).count() > 0:
                return True
        return False

    @staticmethod
    def _scroll(page, times=3, step=1500, wait=800):
        for _ in range(times):
            page.evaluate(f'window.scrollBy(0, {step})')
            page.mouse.wheel(0, step)
            page.wait_for_timeout(wait)

    def _open_all_answers(self, page):
        more = page.locator(MORE_ANSWER_SELECTOR)
        if more.count() == 0:
            return page
        before = len(page.context.pages)
        try:
            more.first.click(timeout=5000)
        except Exception as e:
            print(f'  点击“查看全部回答”失败：{e}')
            return page
        page.wait_for_timeout(1500)
        pages = page.context.pages
        if len(pages) > before:
            new_page = pages[-1]
            try:
                new_page.wait_for_load_state('domcontentloaded', timeout=15000)
            except Exception:
                pass
            page.close()
            return new_page
        try:
            page.wait_for_load_state('domcontentloaded', timeout=15000)
        except Exception:
            pass
        return page

    def _check_page(self, page):
        url = page.url
        if '/question/' not in url:
            raise RuntimeError(
                f'问题页被跳转到 {url}，cookie 可能已失效，请删除 {COOKIE_FILE} 后重新登录')
        if '/account/unhuman' in url:
            raise RuntimeError('触发知乎安全验证（unhuman），请降低抓取速度后重试')
        html = page.content()
        if '"code":40362' in html or '网络环境存在异常' in html:
            raise RuntimeError(
                f'被知乎风控拦截（40362），请删除 {COOKIE_FILE} 重新登录并放慢速度')

    def get_question_content(self, page):
        content = page.locator(QUESTION_CONTENT_SELECTOR)
        if content.count() == 0:
            return ''
        return content.first.inner_text().strip()

    def get_answers(self, page, limit=10):
        items = page.locator(ANSWER_ITEM_SELECTOR)
        answers = []
        seen_ids = set()
        seen_texts = set()
        stalled = 0

        for _ in range(10):
            for index in range(items.count()):
                item = items.nth(index)
                answer_id = item.get_attribute('name') or ''
                if answer_id and answer_id in seen_ids:
                    continue
                rich = item.locator('.RichText')
                text = (rich.first.inner_text() if rich.count() else item.inner_text()).strip()
                if not text:
                    continue
                key = answer_id or text
                if key in seen_ids or text in seen_texts:
                    continue
                seen_ids.add(key)
                seen_texts.add(text)
                answers.append(text)
                if len(answers) >= limit:
                    return answers

            before = items.count()
            page.evaluate('window.scrollTo(0, document.body.scrollHeight)')
            page.wait_for_timeout(1200)
            if items.count() > before:
                stalled = 0
            elif stalled >= 2:
                break
            else:
                stalled += 1
        return answers

    def close(self):
        self.context.close()
        self.browser.close()
        self.playwright.stop()
