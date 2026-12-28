from pathlib import Path
#from importlib import import_module

#sync_playwright = import_module("playwright.sync_api").sync_playwright
from playwright.sync_api import sync_playwright

STATE_PATH = Path(__file__).resolve().parent / "zhihu_state.json"

with sync_playwright() as p:
    browser = p.chromium.launch(channel="msedge", headless=False)
    context = browser.new_context()
    page = context.new_page()

    page.goto("https://www.zhihu.com/signin")
    print("Please log in to Zhihu in the opened browser window.")
    print("After logging in, press Enter here to continue...")
    input()

    page.wait_for_timeout(2000)  # Wait for 2 seconds to ensure the page is fully loaded
    context.storage_state(path=str(STATE_PATH))
    
    print(f"Browser state saved to {STATE_PATH}")

    browser.close()

