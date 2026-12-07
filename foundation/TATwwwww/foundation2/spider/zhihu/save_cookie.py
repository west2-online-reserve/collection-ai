import json, time
from DrissionPage import ChromiumPage

page = ChromiumPage()                      # 启动浏览器
page.get("https://www.zhihu.com/signin")
input("扫码登录后按回车...")
time.sleep(2)

cookies = {c["name"]: c["value"] for c in page.cookies()}
with open("zhihu_cookies.json", "w", encoding="utf-8") as f:
    json.dump(cookies, f, ensure_ascii=False, indent=2)     # 保存到文件

print(f"已保存 {len(cookies)} 个 Cookie")
page.quit()