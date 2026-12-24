from typing import List
class Card:
    def __init__(self, name: str, card_type:str) -> None:
        self.name = name
        self.card_type = card_type

    def __str__(self) -> str:
        return f"{self.name} ({self.card_type})"

class Slash(Card):
    def __init__(self) -> None:
        super().__init__(name = "Slash", card_type = "基本牌")

class Dodge(Card):
    def __init__(self) -> None:
        super().__init__(name = "Dodge", card_type = "基本牌") 

class Peach(Card):
    def __init__(self) -> None:
        super().__init__(name = "Peach", card_type = "基本牌")