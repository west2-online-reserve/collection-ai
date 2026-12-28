import sys
from character import Character


class Game:
    def __init__(self) -> None:
        self.characters = {
            "学姐": Character("学姐", "社团里的艺术少女"),
            "小白": Character("小白", "课堂上的元气同学"),
            "姐姐": Character("姐姐", "食堂里的温柔姐姐"),
            "None": Character("None", "无")
        }
        self.current_target = self.characters["None"]

    def start(self) -> None:
        print("========== 游戏开始：校园 if·恋 ==========")
        print("你是一名刚刚踏入大学校园的新生。")
        print("在开学典礼上，拿下压倒性成绩第一的你被选为新生代表发言。")
        print("在全场上千人的注视下，你气质非凡，发言流畅，很快成为焦点人物。")
        print("消息迅速传开，关于‘神秘新生代表’的讨论充斥着整个校园。")
        print("于是，在这个新的舞台上，你与三位不同的女生产生了交集……")
        if not self.scene_senpai():
            if not self.scene_xiaobai():
                if not self.scene_jiejie():
                    print("\n啥，眼前三妹子都不要？？死现充别玩 galgame")

    def scene_senpai(self) -> bool:
        print("\n【场景一：社团学姐】")
        print("你路过社团活动室，学姐正拿着画板注意到你。")
        print("学姐：『这位新生？要不要来试试？』")
        choice = input("1. 主动表现兴趣，拿起一只笔作画\n2. 表示抱歉，没兴趣，转身离开\n请选择：")
        if choice == "1":
            print("\n你随手挑起一只笔，在纸上几笔勾勒出惊艳的图案，引得周围阵阵惊呼。")
            print("学姐目光一震，眼神变得格外认真。你进入【学姐线】！")
            self.current_target = self.characters["学姐"]
            self.story_loop()
            return True
        else:
            print("在纵目睽睽下，你扬长而去。")
            return False

    def scene_xiaobai(self) -> bool:
        print("\n【场景二：图书馆的未解之谜】")
        print("午后的图书馆格外安静，只有零星的键盘敲击声。")
        print("你正准备找个位置坐下，却发现旁边的白发少女已经对着同一个报错发呆了十分钟。")
        print("小白：『奇怪……明明逻辑没问题，为什么一直返回 None 啊……』")
        print("你瞥了一眼她的代码，发现了一处格外熟悉的缩进错误。")
        choice = input("1. 小声提醒她检查一下 return 的缩进\n2. 假装没看见，去找个位置自习\n请选择：")
        if choice == "1":
            print("\n你：『那个……你的 return 好像缩进错了。』")
            print("小白愣了一下，将光标移到那行代码前，按了一下退格键。")
            print("屏幕上终于出现了绿色的 Accepted。")
            print("小白：『……』")
            print("小白：『所以我刚才浪费了四十分钟，就因为四个空格？』")
            print("你深有同感地点了点头。")
            print("小白：『谢谢你！那个……方便加个好友吗？以后有问题可以一起讨论。』")
            print("你进入了【小白线】！")
            self.current_target = self.characters["小白"]
            self.story_loop()
            return True
        else:
            print("\n你决定尊重每一位程序员独立解决问题的权利。")
            print("毕竟，有些缩进错误，只有亲自经历过才会刻骨铭心。")
            print("你默默走向了图书馆的另一端。")
            return False

    def scene_jiejie(self) -> bool:
        print("\n【场景三：姐姐】")
        print("你偶然在校外的咖啡店敲代码，一位看起来成熟知性的姐姐似乎对你感兴趣，缓缓朝你走了过来...")
        print("姐姐：『你的代码思路很有趣呢，能给我讲讲你的实现方法吗？』")
        choice = input("1. 缓缓低眉，毫不在意的开始解释\n2. 头也不抬，保持敲代码的状态\n请选择：")
        if choice == "1":
            print("\n你耐心地向姐姐解释了你的代码实现方法，姐姐听得津津有味。")
            print("姐姐：『原来如此，你的思路很独特呢！』")
            print("你进入了【姐姐线】！")
            self.current_target = self.characters["姐姐"]
            self.story_loop()
            return True
        else:
            print("\n你专注于自己的代码，姐姐似乎有些失望，但也没有打扰你。")
            print("你继续敲代码，享受着属于自己的编程时光。")
            return False

    def story_loop(self) -> None:
        """角色线主循环"""
        while True:
            print("\n你要做什么？")
            print("1. 和她聊天")
            print("2. 送她礼物")
            print("3. 查看好感度")
            print("4. 离开（退出游戏）")
            choice = input("请输入选项：")
            if choice == "1":
                self.current_target.talk()
            elif choice == "2":
                gift = input("请输入你要送的礼物（鲜花、编程笔记、奶茶、奇怪的石头、精致的钢笔、可爱玩偶、夜宵外卖）：")
                self.current_target.give_gift(gift)
            elif choice == "3":
                print(f"{self.current_target.name} 的当前好感度为：{self.current_target.affinity}")
            elif choice == "4":
                print("你选择离开，游戏结束。")
                sys.exit(0)
            else:
                print("无效输入，请重新选择。")
            if self.current_target == self.characters["None"] or self.current_target.check_ending():
                break


if __name__ == "__main__":
    game = Game()
    game.start()
