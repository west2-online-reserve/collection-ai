from cards import Deck
from hand import Hand

#玩家
class Player:
    def __init__(self,name = "菜虚鲲"):
        self.name = name
        self.hand = Hand()   

        #实现抽牌
    def hit(self,deck:Deck):
        card = deck.draw()
        self.hand.add_card(card)
        return card

#庄家（电脑玩家）
class Dealer:
    def __init__(self,name = "庄家"):
        self.name = name
        self.hand = Hand()   

    def hit(self,deck:Deck):
        card = deck.draw()
        self.hand.add_card(card)
        return card

    def should_hit(self):
        return self.hand.value() < 17
    
     #庄家必须抽牌直到点数大于17点
    def play(self,deck:Deck):
        while self.should_hit():
            self.hit(deck)