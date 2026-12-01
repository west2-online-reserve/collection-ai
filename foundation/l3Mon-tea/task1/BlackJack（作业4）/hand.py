from cards import Card

class Hand:
   def __init__(self):
      self.cards = []

    #往手牌里加一张牌
   def add_card(self,card:Card):
      self.cards.append(card)

    #计算手牌的点数
   def value(self):
        if not self.cards:
            return 0

        total = 0
        ace_acount = 0

        for c in self.cards:
            total += c.value()
            if c.rank == "A":
                ace_acount += 1

        while total > 21 and ace_acount >= 1:   #如果爆牌的话就把一张："A"的点数降到1
            total -= 10
            ace_acount -= 1

        return total

   #判断是否爆牌
   def if_burst(self):
       return self.value() > 21
   
   #打印手牌
   def __str__(self):
       return " ".join(str(card) for card in self.cards)

