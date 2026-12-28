from data import DIALOGUES, GIFT_EFFECTS


class Character:
    def __init__(self, name: str, role: str, affinity: int = 0) -> None :
        self.name = name
        self.role = role
        self.affinity = affinity

    def talk(self) -> None :
        print(f"你正在和{self.name}对话...")
        print(f"{DIALOGUES[self.name][0]['text']}")
        print(f"1. {DIALOGUES[self.name][0]['optionA']}")
        print(f"2. {DIALOGUES[self.name][0]['optionB']}")
        choice = input("请选择：")
        self.change_affinity(5)

    def give_gift(self, gift: str) -> None :
        print(f"你送给 {self.name} 一份 {gift}。")
        gift_data = GIFT_EFFECTS.get(gift, {})
        default_value = gift_data.get("default", -10)
        value = gift_data.get(self.name, default_value)
        self.change_affinity(value)

    def change_affinity(self, value: int) -> None:
        self.affinity += value
        print(f"{self.name} 的好感度变化 {value} -> 当前好感度：{self.affinity}")

    def check_ending(self) -> bool:
        if self.affinity >= 100:
            print(f"恭喜！你和 {self.name} 的故事进入了结局线！")
            return True
        return False
