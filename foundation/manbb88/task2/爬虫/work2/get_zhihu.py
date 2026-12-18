import json
import time
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.edge.options import Options
import pandas as pd
import random
from selenium.webdriver.common.keys import Keys

options = Options()
options.add_experimental_option("excludeSwitches", ["enable-automation"])
options.add_experimental_option('useAutomationExtension', False)
options.add_argument("--disable-blink-features=AutomationControlled")

driver = webdriver.Edge(options=options)
driver.get('https://www.zhihu.com')
time.sleep(random.uniform(1,3))

with open('cookies.json', 'r', encoding='utf-8') as f:
    cookies = json.load(f)
    for cookie in cookies:
        cookie.pop('sameSite', None)
        try:
            driver.add_cookie(cookie)
        except Exception:
            pass

driver.refresh()
driver.get('https://www.zhihu.com/topic/19554298/top-answers')
time.sleep(random.uniform(1,3))

for _ in range(2):
    driver.execute_script("window.scrollTo(0, document.documentElement.scrollHeight);")
    time.sleep(random.uniform(1,3))

cards = driver.find_elements(By.CSS_SELECTOR, '.ContentItem-title a')
print(f"共找到 {len(cards)} 个回答卡片。")

q_list = []

for card in cards[:20]:
    try:
        title = card.text.strip()
        url = card.get_attribute('href')
        q_list.append({'title': title, 'url': url})
    except Exception:
        continue

data = []

for card in q_list[:20]:
    try:
        title = card['title']
        url = card['url']
        print(f"标题: {title}, URL: {url}")
    except Exception:
        continue

    driver.get(url)
    time.sleep(random.uniform(1,3))

    try:
        link = driver.find_element(By.CSS_SELECTOR, 'a.QuestionMainAction')
        link.click()
        time.sleep(random.uniform(1,3))
    except Exception:
        pass

    try:
        bton = driver.find_element(By.CSS_SELECTOR, '.Button.QuestionRichText-more')
        bton.click()
        time.sleep(random.uniform(1,3))
        q_detail = driver.find_element(By.CSS_SELECTOR, '.QuestionRichText').text.strip()
    except Exception:
        try:
            q_detail = driver.find_element(By.CSS_SELECTOR, '.QuestionRichText').text.strip()
        except Exception:
            q_detail = ""

    for _ in range(20):
        driver.find_element(By.TAG_NAME, 'body').send_keys(Keys.PAGE_DOWN)
        time.sleep(1)

    ans = []

    try:
        ans = driver.find_elements(By.CSS_SELECTOR, '.RichText.ztext.CopyrightRichText-richText')[:10]
    except Exception:
        pass

    for a in ans:
        ans_text = a.text.strip()
        data.append({
            'title': title,
            'q_detail': q_detail,
            'ans': ans_text
        })

    time.sleep(random.uniform(1,3))

df = pd.DataFrame(data)
df.to_csv('zhihu_answers.csv', index=False, encoding='utf-8-sig')
print("数据已保存到zhihu_answers.csv文件中。")