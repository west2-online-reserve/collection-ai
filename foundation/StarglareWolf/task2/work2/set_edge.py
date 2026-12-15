# 用来手动配置默认浏览器的

from DrissionPage import ChromiumOptions

# 把引号里的路径换成你刚刚复制的那个！
path = r''  # 根据你需要的默认浏览器窗口输入 edge://version(Edge 版本) 获取你的浏览器可执行文件位置然后复制粘贴到这里运行就可以了

# 这行代码会把路径永久记录到配置文件里
ChromiumOptions().set_browser_path(path).save()
print("浏览器路径配置成功！")