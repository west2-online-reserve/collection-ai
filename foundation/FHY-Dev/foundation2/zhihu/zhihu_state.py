from playwright.sync_api import sync_playwright
from pathlib import Path

STATE_FILE = Path(__file__).parent / 'zhihu_state.json'
PROFILE_DIR = r'D:\edge_crawl_profile'
def main():
    with sync_playwright() as p:
        context = p.chromium.launch_persistent_context(
            user_data_dir=PROFILE_DIR,
            channel='msedge',
            headless=False,
            args=['--disable-blink-features=AutomationControlled'],
            viewport=None,
            locale='zh-CN',
        )
        page = context.new_page()
        page.goto('https://www.zhihu.com/', wait_until='domcontentloaded')
        print('扫码后回车')
        input()
        context.storage_state(path=STATE_FILE)
        context.close()
    print(f'已成功保存登录态：{STATE_FILE}')

if __name__ == '__main__':
    main()