from cards import Deck
from player import Player,Dealer

def play_single_round():
    #初始化牌堆并洗牌
    deck = Deck()
    deck.shuffle()

    player = Player()
    dealer = Dealer()

    #给双方发初始的两张牌
    for i in range(2):
        player.hand.add_card(deck.draw())
        dealer.hand.add_card(deck.draw())

    #展示初始界面
    print("\n" + "=" * 30)
    print("新的一局开始了！")

    #玩家只能看到自己的手牌和庄家的第一张明牌
    print(f"{player.name}的牌：{player.hand}     点数:[{player.hand.value()}]")
    print(f"{dealer.name}的牌：{dealer.hand.cards[0]}     点数:[?]")
    print("=" * 30)

    #玩家回合
    if player.hand.value() == 21:   #如果拿到21点就不用抽牌了
        print("天胡!你直接拿到了21点!")
    else:
        while True:
            choice = input("请选择: [H]要牌 或 [S]停牌 -> ").strip().lower()

            if choice == "h":
                new_card = player.hit(deck)
                print(f"你抽到了{new_card}")
                print(f"{player.name}的牌：{player.hand}     点数:[{player.hand.value()}]")

                #一抽牌就判断有没有爆
                if player.hand.if_burst():
                    print("你爆牌了!")
                    return "lose"

            elif choice == "s":
                print("你停止了要牌")
                break

            else:
                print("无效输入!请重新选择")

    #庄家回合
    print(f"{dealer.name}翻开暗牌!:{dealer.hand}     点数:[{dealer.hand.value()}]")

    dealer.play(deck)
    print(f"庄家最终手牌:{dealer.hand}     点数:[{dealer.hand.value()}]")
    if dealer.hand.if_burst():
        print("庄家爆牌了!")

    #结算胜负
    player_score = player.hand.value()
    dealer_score = dealer.hand.value()

    if dealer.hand.if_burst(): #庄家如果爆牌了就是玩家胜利
        print("你赢了")
        return "win"
          #都没爆牌，比点数
    elif player_score > dealer_score:
        print("你赢了!")
        return "win"
    elif player_score < dealer_score:
        print("你输了。")
        return "lose"
    else:
        print("平局!")
        return "push"

            




