"""游戏流程：开场、三次出场选择和角色线主循环。"""

from characters import Character
from story import (
    ENDING_AFFINITY,
    ENDINGS,
    GIFT_EFFECTS,
    NO_ROUTE_ENDING,
    PROLOGUE,
    SCENES,
)
from ui import ask_choice, divider


class Game:
    def __init__(self) -> None:
        self.characters = {
            "学姐": Character("学姐", "社团里的艺术少女"),
            "小白": Character("小白", "课堂上的元气同学"),
            "姐姐": Character("姐姐", "食堂里的温柔姐姐"),
            "None": Character("None", "无"),
        }
        self.current_target = self.characters["None"]

    def start(self) -> None:
        """开始并玩完一局游戏。"""
        self.show_prologue()

        # 上一场没成功才进入下一场。
        if not self.scene_senpai():
            if not self.scene_xiaobai():
                if not self.scene_jiejie():
                    print("\n啥，眼前三妹子都不要？？死现充别玩 galgame")
                    self.show_text_ending(NO_ROUTE_ENDING)

        print("\n感谢游玩《校园·if 恋》。")

    def show_prologue(self) -> None:
        divider("序章")
        for line in PROLOGUE:
            print(line)

    def scene_senpai(self) -> bool:
        """场景一：学姐。选 1 进入学姐线，返回 True。"""
        scene = SCENES["senpai"]
        divider(scene["title"])
        for line in scene["intro"]:
            print(line)

        choice = ask_choice(scene["options"], ["1", "2"])
        if choice == "1":
            for line in scene["accept"]:
                print(line)
            self.current_target = self.characters["学姐"]
            self.story_loop()
            return True
        else:
            for line in scene["reject"]:
                print(line)
            return False

    def scene_xiaobai(self) -> bool:
        """场景二：小白。选 1 进入小白线，返回 True。"""
        scene = SCENES["xiaobai"]
        divider(scene["title"])
        for line in scene["intro"]:
            print(line)

        choice = ask_choice(scene["options"], ["1", "2"])
        if choice == "1":
            for line in scene["accept"]:
                print(line)
            self.current_target = self.characters["小白"]
            self.story_loop()
            return True
        else:
            for line in scene["reject"]:
                print(line)
            return False

    def scene_jiejie(self) -> bool:
        """场景三：姐姐。选 1 进入姐姐线，返回 True。"""
        scene = SCENES["jiejie"]
        divider(scene["title"])
        for line in scene["intro"]:
            print(line)

        choice = ask_choice(scene["options"], ["1", "2"])
        if choice == "1":
            for line in scene["accept"]:
                print(line)
            self.current_target = self.characters["姐姐"]
            self.story_loop()
            return True
        else:
            for line in scene["reject"]:
                print(line)
            return False

    def story_loop(self) -> None:
        """当前女主角的对话、送礼和查看好感度循环。"""
        target = self.current_target
        divider(f"{target.name}线")
        print(f"角色：{target.role}")
        print(f"好感度：{target.affinity}/{ENDING_AFFINITY}")

        while True:
            print("\n你要做什么？")
            print("1. 和她聊天")
            print("2. 送她礼物")
            print("3. 查看好感度")
            print("4. 离开（退出游戏）")

            choice = ask_choice("请输入选项：", ["1", "2", "3", "4"])

            if choice == "4":
                print("你选择离开，游戏结束。")
                return
            elif choice == "1":
                target.talk()
            elif choice == "2":
                self.do_gift()
            else:
                self.show_affinity()

            if target.check_ending():
                self.show_ending()
                return

    def do_gift(self) -> None:
        """选择一件礼物送给当前女主角。"""
        gifts = list(GIFT_EFFECTS.keys())

        print("\n要送她什么？")
        for index, gift in enumerate(gifts, start=1):
            print(f"{index}. {gift}")
        print("0. 返回")

        numbers = ["0"] + [str(i) for i in range(1, len(gifts) + 1)]
        choice = ask_choice("请选择：", numbers)

        if choice == "0":
            return

        gift = gifts[int(choice) - 1]
        self.current_target.give_gift(gift)

    def show_affinity(self) -> None:
        """显示当前女主角的好感度。"""
        target = self.current_target
        print(f"\n【{target.name}】")
        print(f"好感度：{target.affinity}/{ENDING_AFFINITY}")
        print(f"聊过 {target.talk_count} 次，送过 {target.gift_count} 件礼物。")

    def show_ending(self) -> None:
        """播放当前女主角的专属结局。"""
        target = self.current_target
        divider("结局")
        for line in ENDINGS[target.name]:
            print(line)
        print(f"\n最终好感度：{target.affinity}/{ENDING_AFFINITY}")
        print("—— 全剧终 ——")

    def show_text_ending(self, lines: list[str]) -> None:
        """播放一段通用结局。"""
        divider("结局")
        for line in lines:
            print(line)
        print("—— 全剧终 ——")
