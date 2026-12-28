from story_data import DIALOGUES, GIFT_EFFECTS
class Character:
    def __init__(self, name: str, role: str, affinity: int = 0) -> None:
        self.name: str = name
        self.role: str = role
        self.affinity: int = affinity
        self.talk_count: int = 0  # 对话次数

    def talk(self) -> None:
        print(f"你正在和{self.name}对话...")
        # TODO: 补充具体对话，对话内容可以从剧本里面截取 根据主人公的不同，使用不同的对话（你也可以根据好感度的不同/对话次数的不同 改变对话和选项）
        dialogue = DIALOGUES.get(self.name, [])
        if not dialogue:
            print(f"{self.name}没有和你想说的话。")
            return
        item = dialogue[self.talk_count % len(dialogue)]  # 这里简单取第一个对话，你可以根据需要选择不同的对话
        self.talk_count += 1

        print(f"{self.name}: {item['text']}")
        print(f"      A. {item['optionA']}")
        print(f"      B. {item['optionB']}")

        answer = input("请选择 A 或 B：")
        if answer.upper() == "A":
            self.change_affinity(5)  # 假设选择 A 增加好感度
        elif answer.upper() == "B":
            self.change_affinity(-5)  # 假设选择 B 减少好感度
        else:
            print("你没有回答清楚，未改变好感度。")

    def give_gift(self, gift: str) -> None:
        print(f"你送给 {self.name} 一份 {gift}。")
        # TODO: 完成礼物好感度逻辑（送出不同礼物加不同的好感度）并调用 change_affinity（）函数 传入此次好感度变化的数值 value
        if gift not in GIFT_EFFECTS:
            print(f"{self.name} 对 {gift} 没有特别的反应。")
            return
        effects = GIFT_EFFECTS[gift]
        if self.name in effects:
            value = effects.get(self.name) #?
        else:
            value = effects.get("default", 0)
        self.change_affinity(value)

    def change_affinity(self, value: int) -> None:
        self.affinity += value
        print(f"{self.name} 的好感度变化 {value} -> 当前好感度：{self.affinity}")

    def check_ending(self) -> bool: 
        if self.affinity >= 100:
            print(f"恭喜！你和 {self.name} 的故事进入了结局线！")
            return True
        return False