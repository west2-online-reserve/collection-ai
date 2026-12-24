import random
from typing import List
from player import Player
from cards import Card, Slash, Dodge, Peach


class Game:
    def __init__(self) -> None:
        self.players: List[Player] = []
        self.deck: List[Card] = []

    def init_deck(self) -> None:
        self.deck = [Slash() for _ in range(30)]
        self.deck.extend(Dodge() for _ in range(15))
        self.deck.extend(Peach() for _ in range(10))

        random.shuffle(self.deck)

    def start(self) -> None:
        self.init_deck()

        p1 = Player("刘备")
        p2 = Player("曹操")
        self.players = [p1, p2]

        print("===游戏开始===")
        for p in self.players:
            for _ in range(4):
                card = self.deck.pop()
                p.draw_cards(card)

        self.game_loop()          

    def game_loop(self) -> None:
        round_num = 1

        while all(p.is_alive for p in self.players):
            print(f"\n======第{round_num}回合=======")

            for attacker in self.players:
                if not attacker.is_alive:
                    continue

                defenders = [p for p in self.players if p != attacker]
                defender = defenders[0]

                print(f"\n---{attacker.name}的回合---")
                print(attacker)

                new_card = self.deck.pop()
                attacker.draw_cards(new_card)

                peaches = [
                    c for c in attacker.hand_cards
                    if isinstance(c, Peach)
                ]

                if peaches and attacker.hp < attacker.max_hp:
                    attacker.hand_cards.remove(peaches[0])
                    print(f"{attacker.name}使用了桃牌！")
                    attacker.heal(1)

                slashes = [c for c in attacker.hand_cards if isinstance(c, Slash)]

                if slashes:
                    slash_card = slashes[0]
                    attacker.hand_cards.remove(slash_card)
                    print(f"{attacker.name}使用了{slash_card}攻击{defender.name}")

                    dodges = [c for c in defender.hand_cards if isinstance(c, Dodge)]
                    if dodges:
                        dodge_card = dodges[0]
                        defender.hand_cards.remove(dodge_card)
                        print(f"{defender.name}使用了{dodge_card}闪避了攻击")
                    else:
                        print(f"{defender.name}没有闪避牌，受到了1点伤害")
                        defender.take_damage(1)
                else:
                    print(f"{attacker.name}没有【杀】牌，无法攻击")

                if not defender.is_alive:
                    break

            round_num += 1
            if round_num > 10 and all(p.is_alive for p in self.players):
                print("游戏结束，回合数达到上限")
                break

        survivors = [p for p in self.players if p.is_alive]
            
        if len(survivors) == 1:
            print(f"\n游戏结束，{survivors[0].name}获得胜利！")
        else:
            print("\n游戏结束，平局！")