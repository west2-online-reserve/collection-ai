import json
from selenium import webdriver

driver = webdriver.Edge()
driver.get('https://www.zhihu.com/signin')

input("请扫码登录后按回车继续...")

cookies = driver.get_cookies()

with open('cookies.json', 'w', encoding='utf-8') as f:
    json.dump(cookies, f, ensure_ascii=False, indent=2)

print("Cookies已保存到cookies.json文件中。")
driver.quit()