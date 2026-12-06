import random

cards = []

for i in range(4):
    for j in range(3, 11):
        cards.append(str(j))
    cards.append("J")
    cards.append("Q")
    cards.append("K")
    cards.append("A")
    cards.append("2")

cards.append("小王")
cards.append("大王")

random.shuffle(cards)

player1 = cards[0:17]
player2 = cards[17:34]
player3 = cards[34:51]
others = cards[51:54]

with open("player1.txt", "w", encoding="utf-8") as f:
    f.write(" ".join(player1))

with open("player2.txt", "w", encoding="utf-8") as f:
    f.write(" ".join(player2))

with open("player3.txt", "w", encoding="utf-8") as f:
    f.write(" ".join(player3))

with open("others.txt", "w", encoding="utf-8") as f:
    f.write(" ".join(others))