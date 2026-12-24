from cards import Card, Slash, Dodge, Peach
from typing import List
class Player:
    def __init__(self, name:str, max_hp: int = 4) -> None:
        self.name = name
        self.max_hp = max_hp
        self.hp = max_hp

        self.hand_cards : List[Card] = []
        self.is_alive = True

    def draw_cards(self, card: Card) -> None:
        self.hand_cards.append(card)
        print(f"{self.name}摸了一张牌{card}")

    def take_damage(self, amount: int = 1) -> None:
        self.hp = max(0, self.hp - amount)
        print(f"{self.name}受到了{amount}点伤害，当前血量：{self.hp}")

        if self.hp <= 0:
            self.is_alive = False
            print(f"{self.name}阵亡了！")

    def __str__(self) -> str:
        cards_str = ", ".join([str(card)for card in self.hand_cards])
        return f"玩家【{self.name}】血量：{self.hp}/{self.max_hp}手牌：[{cards_str}]"

    def heal(self, amount: int = 1) -> None:
        if self.is_alive:
            old_hp = self.hp
            self.hp = min(self.max_hp, self.hp + amount)
            print(f"{self.name}回复了{self.hp - old_hp}点血量！")