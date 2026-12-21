import random

card=["A","2","3","4","5","6","7","8","9","10","J","Q","K"]
cards=card*4
cards.extend(['大王', '小王'])
card_value={'A':14,'2':15,'3':3,'4':4,'5':5,'6':6,'7':7,'8':8,'9':9,'10':10,'J':11,'Q':12,'K':13 ,"小王":16,"大王":17}
random.shuffle(cards)
player1=cards[:17]
player2=cards[17:34]
player3=cards[34:51]
other=cards[51:]
player1.sort(key=lambda x:card_value[x],rsverse=True)
player2.sort(key=lambda x:card_value[x],reverse=True)
player3.sort(key=lambda x:card_value[x],reverse=True)
other.sort(key=lambda x:card_value[x],reverse=True)

with open('player1.txt','w')as f:
    f.write(str(player1))
with open('player2.txt','w')as f:
    f.write(str(player2))
with open('player3.txt','w')as f:
    f.write(str(player3))
with open('other.txt','w')as f:
    f.write(str(other))