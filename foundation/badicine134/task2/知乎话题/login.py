from playwright.sync_api import sync_playwright


def first_login(url):
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        context = browser.new_context()
        page = context.new_page()

        page.goto(url)
        input('请手动登录，完成后在此程序按回车:')

        context.storage_state(path='zhihu_cookie.json')
        print('登录状态已保存')

        browser.close()


if __name__ == '__main__':
    first_login('https://www.zhihu.com/')