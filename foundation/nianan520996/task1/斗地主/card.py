"""斗地主的牌：一张牌、一副牌、洗牌与发牌。

沿用本目录最初的约定：
- cardvalue 把牌面（"A" / "2" / "w" ...）映射成可以比较大小的整数
- card 用 NamedTuple 保存 (点数, id)，点数负责规则比较，id 只用于区分同点数的 4 张牌
- 显示手牌时只看点数、不带花色，w/W 分别代表小王 / 大王
"""
import random
from typing import List, NamedTuple, Tuple

cardvalue = {"A": 14, "2": 15, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8,
             "9": 9, "10": 10, "J": 11, "Q": 12, "K": 13, "w": 16, "W": 17}

valuecard = {v: k for k, v in cardvalue.items()}  



class card(NamedTuple):
    rank: int
    id: int = 0

    def __str__(self) -> str:
        return valuecard[self.rank]

#将牌降序排序
def sort_hand(cards: List[card]) -> List[card]:
    return sorted(cards, key=lambda c: (-c.rank))

#打印牌
def cards_text(cards: List[card]) -> str:
    return " ".join(str(c) for c in sort_hand(cards))

#造一副牌的值
def new_deck() -> List[card]:
    deck = [card(r, i) for r in range(3, 16) for i in range(4)]
    deck += [card(16), card(17)]
    return deck

#发牌
def deal() -> Tuple[List[List[card]], List[card]]:
    deck = new_deck()
    random.shuffle(deck)
    hands = [[], [], []]
    for i, c in enumerate(deck[:51]):#i取下标，c取元素
        hands[i % 3].append(c)
    return [sort_hand(h) for h in hands], deck[51:]


