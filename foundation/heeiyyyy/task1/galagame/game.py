import sys
from story import DIALOGUES,GIFT_EFFECTS

class Character:
    def __init__(self, name, role, affinity=0):
        self.name = name
        self.role = role
        self.affinity = affinity
        self.dialogue_index = 0

    def talk(self):
        print(f"你正在和{self.name}对话...")
        # TODO: 补充具体对话，对话内容可以从剧本里面截取 根据主人公的不同，使用不同的对话（你也可以根据好感度的不同/对话次数的不同 改变对话和选项）
        All_dialogues = DIALOGUES.get(self.name)
        if self.dialogue_index >= len(All_dialogues):
            print("今天聊的够多啦！")
            return
        dialogue = All_dialogues[self.dialogue_index]
        print(f"{self.name}:{dialogue["text"]}")
        print(f"A:{dialogue['optionA']}")
        print(f"B:{dialogue['optionB']}")
        _ = input("请选择A/B")
        print("你们聊的很开心，好感度略有提升")
        self.change_affinity(5)
        self.dialogue_index +=1
        
    def give_gift(self, gift):
        print(f"你送给 {self.name} 一份 {gift}。")
        effect = 0
        _gift = GIFT_EFFECTS.get(gift)
        effect = _gift.get(self.name,0)
        if effect != 0:
            print(f"{self.name} 对 {gift} 的反应：好感度变化 {effect}")
        self.change_affinity(effect)
        # TODO: 完成礼物好感度逻辑（送出不同礼物加不同的好感度） 并调用change_affinity（）函数 传入此次好感度变化的数值value
        

    def change_affinity(self, value):
        self.affinity += value
        print(f"{self.name} 的好感度变化 {value} -> 当前好感度：{self.affinity}")

    def check_ending(self):
        if self.affinity >= 100:
            print(f"恭喜！你和 {self.name} 的故事进入了结局线！")
            return True
        return False


class Game:
    def __init__(self):
        self.characters = {
            "学姐": Character("学姐", "社团里的艺术少女"),
            "松下琉璃": Character("松下琉璃", "日系少女"),
            "姐姐": Character("姐姐", "食堂里的温柔姐姐"),
            "None": Character("None", "无")
        }
        self.current_target = self.characters["None"]

    def start(self):
        print("========== 游戏开始：校园 if·恋 ==========")
        print("你是一名刚刚踏入大学校园的新生。")
        print("在开学典礼上，拿下压倒性成绩第一的你被选为新生代表发言。")
        print("在全场上千人的注视下，你气质非凡，发言流畅，很快成为焦点人物。")
        print("消息迅速传开，关于‘神秘新生代表’的讨论充斥着整个校园。")
        print("于是，在这个新的舞台上，你与三位不同的女生产生了交集……")

        # 依次进入三个场景 如果三个都不选....
        if not self.scene_senpai():  # 学姐场景
            if not self.scene_songxialiuli():  # 松下琉璃场景
                if not self.scene_jiejie():  # 姐姐场景
                    print("\n啥，眼前三妹子都不要？？死现充别玩galgame")

    def scene_senpai(self):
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

    def scene_songxialiuli(self):
        print("\n【场景二：松下琉璃】")
        print("你走进图书馆，发现松下琉璃正在奋笔疾书，却被一道算法题难住了。")
        print("松下琉璃：『桥豆麻袋……这位前辈,可以帮我写一下这题吗？』")
        choice = input("1. 主动帮她解题\n2. 敷衍几句，转身离开\n请选择：")
        if choice == "1":
                    print("\n你拿起笔，在一番思索后写下了答案，转头迎上琉璃清澈的眼睛。")
                    print("琉璃琥珀色的眼睛泛起光。你进入【松下琉璃线】！")
                    self.current_target = self.characters["松下琉璃"]
                    self.story_loop()
                    return True
        else:
            print("在纵目睽睽下，你扬长而去。")
            return False
        # TODO 两种选择 如果选择了1 则进入该位角色的故事线 并返回 True 如果选择了 2 则进入下一位角色的选择 并且返回False
        #注意 除了判断外 你可以同时输出角色的反应 
        #比如在上一位角色的判断中 选择了1时 输出了print("\n你随手挑起一只笔，在纸上几笔勾勒出惊艳的图案，引得周围阵阵惊呼。")
        #写法可以借鉴学姐线

    def scene_jiejie(self):
        print("\n【场景三：姐姐")
        print("你偶然在校外的咖啡店敲代码,一位看起来成熟知性的姐姐似乎对你感兴趣，缓缓朝你走了过来...")
        print("姐姐：『你的代码思路很有趣呢，能给我讲讲你的实现方法吗？』")

        choice = input("1. 缓缓低眉，毫不在意的开始解释\n2. 头也不抬，保持敲代码的状态\n请选择：")
        if choice == "1":
            print("\n你耐心地把逻辑讲给姐姐听，她露出欣赏的神色。")
            print("姐姐微笑着点头：『有机会再多聊聊？』你进入【姐姐线】！")
            self.current_target = self.characters["姐姐"]
            self.story_loop()
            return True
        else:
            print("你继续敲代码，姐姐摇摇头离开了。")
            return False
        # TODO 两种选择 如果选择了1 则进入该位角色的故事线 并返回 True 如果选择了 2 则进入下一位角色的选择 并且返回False
        #要求同上
        
    def story_loop(self):
        """角色线主循环"""
        while True:
            print("\n你要做什么？")
            print("1. 和她聊天")
            print("2. 送她礼物")
            print("3. 查看好感度")
            print("4. 离开（退出游戏）")

            choice = input("请输入选项：")

            # TODO 完成输入不同选项时 进行的操作 

            #输入1---关于聊天的内容可以自己构思 也可以从剧本中截取
            if choice == "1":
                self.current_target.talk()

            #输入2----
            elif choice == "2":
                print("可用礼物:",','.join(GIFT_EFFECTS.keys()))
                gift = input()
                self.current_target.give_gift(gift)
                        


            #输入3----
            elif choice == "3":
                print(f"{self.current_target.name} 当前好感度：{self.current_target.affinity}")




            elif choice == "4":
                print("你选择离开，游戏结束。")
                sys.exit(0)

            else:
                print("无效输入，请重新选择。")

            if self.current_target == self.characters["None"] or self.current_target.check_ending():
                break
            
