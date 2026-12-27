"""角色类：记录好感度，并负责对话和送礼。"""

from story import DIALOGUES, ENDING_AFFINITY, GIFT_EFFECTS
from ui import ask_choice


class Character:
    def __init__(self, name: str, role: str, affinity: int = 0) -> None:
        self.name = name
        self.role = role
        self.affinity = affinity
        self.talk_count = 0
        self.gift_count = 0

    def talk(self) -> None:
        """播放当前角色的一段对话，并根据 A/B 选项改变好感度。"""
        dialogues = DIALOGUES[self.name]
        dialogue = dialogues[self.talk_count % len(dialogues)]

        print(f"\n你正在和{self.name}聊天……")
        print(f"{self.name}：『{dialogue['prompt']}』")
        print(f"A. {dialogue['choices']['A']['text']}")
        print(f"B. {dialogue['choices']['B']['text']}")

        choice = ask_choice("请选择（A/B）：", ["A", "B"])
        selected = dialogue["choices"][choice]

        print(f"你：『{selected['text']}』")
        print(f"{self.name}：『{selected['reply']}』")

        self.talk_count += 1
        self.change_affinity(selected["affinity"])

    def give_gift(self, gift: str) -> None:
        """送出一件礼物，并按礼物表改变好感度。"""
        print(f"\n你送给{self.name}一份「{gift}」。")

        effects = GIFT_EFFECTS[gift]
        if self.name in effects:
            value = effects[self.name]
        else:
            # 礼物表里没有单独写这个角色时，使用 default。
            value = effects.get("default", 0)

        self.gift_count += 1
        print(f"{self.name}收下了礼物。")
        self.change_affinity(value)

    def change_affinity(self, value: int) -> None:
        """修改好感度，并把结果限制在 0 到 100 之间。"""
        self.affinity += value
        if self.affinity > ENDING_AFFINITY:
            self.affinity = ENDING_AFFINITY
        elif self.affinity < 0:
            self.affinity = 0

        print(f"{self.name}的好感度变化 {value:+d} -> 当前好感度：{self.affinity}")

    def check_ending(self) -> bool:
        """好感度达到 100 时进入结局。"""
        if self.affinity >= ENDING_AFFINITY:
            print(f"\n恭喜！你和{self.name}的故事进入了结局线！")
            return True
        return False
