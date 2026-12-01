import random
from dataclasses import dataclass

SUITS = ("♠", "♥", "♦", "♣")   #牌的花色
RANKS = ("2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A") #牌的点数
RANK_VALUES = {"2":2,"3":3,"4":4,"5":5,"6":6,"7":7,"8":8,"9":9,"10":10,"J":10,"Q":10,"K":10,"A":11}

@dataclass(frozen=True)
class Card:
    suit : str
    rank : str
    def value(self):
        return RANK_VALUES[self.rank]
    def __str__(self):
        return f"{self.suit} {self.rank}"

class Deck:
    def __init__(self):
        self.cards = [Card(s,r) for s in SUITS for r in RANKS]  #生成52张的牌堆

    #洗牌
    def shuffle(self):
        random.shuffle(self.cards)

    #抽牌
    def draw(self):
        if not self.cards:
            raise IndexError("牌堆已空无法继续抽牌")
        return self.cards.pop()
    
    #返回牌堆中牌的数量
    def __len__(self):
        return len(self.cards)

    #展示牌堆
    def __str__(self):
        return " ".join(str(c) for c in self.cards)