import random
from collections import Counter
from typing import Dict, List, Optional

from card import card, cards_text, deal, sort_hand
from rules import (BOMB, ROCKET, SINGLE, PlayInfo, analyze, can_beat, gen_plays)


class Player:

    def __init__(self, name: str, is_human: bool = False) -> None:
        self.name = name
        self.hand: List[card] = []
        self.is_human = is_human
        self.is_landlord = False
        self.play_count = 0

    def role(self) -> str:
        return "地主" if self.is_landlord else "农民"


def show_hand(hand: List[card]) -> None:
    hand = sort_hand(hand)
    for i in range(0, len(hand), 9):
        print("  " + " ".join("[%2d]%-4s" % (j, str(hand[j]))
                              for j in range(i, min(i + 9, len(hand)))))


def hand_power(hand: List[card]) -> float:
    count = Counter(c.rank for c in hand)
    power = 0.0
    power += 3.0 if (16 in count and 17 in count) else 0.0
    power += 2.0 * count[17] + 2.0 * count[16] + 1.5 * count[15] + 0.8 * count[14]
    power += 3.0 * sum(1 for v in count.values() if v == 4)
    power += 0.6 * sum(1 for v in count.values() if v == 3)
    return power + random.uniform(-0.5, 0.5)


def ai_bid(hand: List[card], highest: int) -> int:
    power = hand_power(hand)
    willing = 3 if power >= 9.5 else 2 if power >= 7.0 else 1 if power >= 4.8 else 0
    return willing if willing > highest else 0


def human_bid(highest: int) -> int:
    """询问玩家叫分，0 表示不叫。"""
    while True:
        tip = "（0=不叫，需大于 %d 分）" % highest if highest else "（0=不叫）"
        try:
            line = input("你的叫分 %s：" % tip).strip()
        except (EOFError, KeyboardInterrupt):
            raise
        if line == "q":
            raise KeyboardInterrupt
        try:
            bid = int(line)
        except ValueError:
            print("请输入 0~3 的数字")
            continue
        if bid == 0:
            return 0
        if not (highest < bid <= 3):
            print("只能叫 0（不叫）或比 %d 大的分数（最多 3 分）" % highest)
            continue
        return bid


class Game:

    def __init__(self, human: bool = True, verbose: bool = False) -> None:
        self.verbose = verbose or human
        self.players = [
            Player("你" if human else "AI-1", is_human=human),
            Player("电脑甲" if human else "AI-2"),
            Player("电脑乙" if human else "AI-3"),
        ]
        self.bottom: List[card] = []
        self.landlord = 0
        self.base = 1                       # 叫分，也就是底分
        self.multiplier = 1                 # 炸弹、春天带来的倍数
        self.last_info: Optional[PlayInfo] = None
        self.last_cards: List[card] = []
        self.last_player: Optional[int] = None
        self.current = 0
        self.steps = 0

    def say(self, *args) -> None:
        if self.verbose:
            print(*args)

    # ---------------- 发牌与叫地主 ----------------
    def deal_cards(self) -> None:
        hands, self.bottom = deal()
        for p, h in zip(self.players, hands):
            p.hand = h
            p.is_landlord = False
            p.play_count = 0

    def bid_phase(self) -> bool:
        """轮流叫分，最高者当地主；三家都不叫则返回 False 重新发牌。"""
        start = random.randrange(3)
        highest, winner = 0, -1
        for offset in range(3):
            i = (start + offset) % 3
            if highest == 3:
                break
            p = self.players[i]
            if p.is_human:
                self.say("\n你的手牌：")
                show_hand(p.hand)
                bid = human_bid(highest)
            else:
                bid = ai_bid(p.hand, highest)
            self.say("%s：%s" % (p.name, "不叫" if bid == 0 else "叫 %d 分" % bid))
            if bid > highest:
                highest, winner = bid, i
        if winner < 0:
            self.say("三家都不叫，重新发牌。")
            return False
        self.landlord, self.base = winner, highest
        self.players[winner].is_landlord = True
        self.players[winner].hand = sort_hand(self.players[winner].hand + self.bottom)
        self.say("\n底牌：%s" % cards_text(self.bottom))
        self.say("%s 当地主（底分 %d 分）\n" % (self.players[winner].name, self.base))
        return True

    # ---------------- AI 出牌 ----------------
    def ai_play(self, idx: int) -> List[card]:
        hand = self.players[idx].hand
        me = self.players[idx]
        last = self.last_info
        plays = gen_plays(hand)

        # 能一把走完就直接走（跟牌时仍然要压得过上家）
        for info, cards in plays:
            if len(cards) == len(hand) and can_beat(info, last):
                return cards

        # 队友的牌不压：压自己人只会帮地主
        if last is not None and self.last_player is not None:
            leader = self.players[self.last_player]
            if leader.is_landlord == me.is_landlord:
                return []

        if last is None:
            # 本轮先出：优先出张数多的小牌，把大牌和炸弹留着
            pool = [x for x in plays if x[0].kind not in (BOMB, ROCKET)] or plays
            enemy_min = min(len(p.hand) for p in self.players
                            if p.is_landlord != me.is_landlord)
            if enemy_min <= 1:
                # 对手报单，别送单张；实在只能出单张就出最大的
                multi = [x for x in pool if len(x[1]) >= 2]
                if multi:
                    pool = multi
                else:
                    singles = [x for x in pool if x[0].kind == SINGLE]
                    if singles:
                        return max(singles, key=lambda x: x[0].main)[1]
            return min(pool, key=lambda x: (-len(x[1]) * 3 + x[0].main))[1]

        # 跟牌：用最小能压过的牌，尽量不动炸弹
        beats = [x for x in plays if can_beat(x[0], last)]
        if not beats:
            return []
        normal = [x for x in beats if x[0].kind not in (BOMB, ROCKET)]
        pool = normal or beats
        return min(pool, key=lambda x: (x[0].main, -len(x[1])))[1]

    # ---------------- 玩家出牌 ----------------
    def show_hint(self, hand: List[card]) -> None:
        """列出几手能出的牌，并给出可以直接复制的编号。"""
        plays = gen_plays(hand)
        if self.last_info:
            cand = [x for x in plays if can_beat(x[0], self.last_info)]
        else:
            cand = [x for x in plays if x[0].kind not in (BOMB, ROCKET)] or plays
        cand.sort(key=lambda x: (x[0].main, -len(x[1])))
        if not cand:
            print("  没有能压过的牌，建议输入 p 不出。")
            return
        position = {c: i for i, c in enumerate(hand)}
        print("  提示（把编号复制到输入框即可）：")
        for info, cards in cand[:6]:
            print("    %-8s %-24s 编号：%s" % (
                info.kind, cards_text(cards),
                " ".join(str(position[c]) for c in cards)))

    def human_play(self, idx: int) -> List[card]:
        hand = sort_hand(self.players[idx].hand)
        print("\n" + "=" * 62)
        print("你的手牌（%d 张）：" % len(hand))
        show_hand(hand)
        print("  剩余张数：" + " | ".join(
            "%s %s %d张%s" % (p.name, p.role(), len(p.hand),
                             "  << 报单！" if len(p.hand) == 1 else "")
            for p in self.players))
        if self.last_cards:
            print("  上家 %s 出：%s  [%s]" % (
                self.players[self.last_player].name,
                cards_text(self.last_cards), self.last_info.kind))
        else:
            print("  本轮你先出，必须出牌。")
        print("  输入编号出牌（空格分隔）；p=不出；h=提示；q=退出")
        while True:
            line = input("> ").strip()
            low = line.lower()
            if low in ("q", "quit", "exit"):
                raise KeyboardInterrupt
            if low in ("h", "help", "提示"):
                self.show_hint(hand)
                continue
            if low in ("p", "pass", "过", "不出", ""):
                if self.last_info is None:
                    print("本轮你先出，不能不出。")
                    continue
                return []
            try:
                idxs = [int(x) for x in line.replace(",", " ").split()]
            except ValueError:
                print("输入无效：请输入编号（如 0 3 4），或 p / h / q")
                continue
            if (not idxs or any(i < 0 or i >= len(hand) for i in idxs)
                    or len(set(idxs)) != len(idxs)):
                print("编号越界或重复，请重新输入。")
                continue
            chosen = [hand[i] for i in idxs]
            info = analyze(chosen)
            if info is None:
                print("牌型不合法：%s" % cards_text(chosen))
                continue
            if not can_beat(info, self.last_info):
                print("压不过上家的 %s" % self.last_info.kind)
                continue
            return chosen

    # ---------------- 一局的主循环 ----------------
    def run(self) -> Dict:
        while True:
            self.deal_cards()
            if self.bid_phase():
                break
        self.current = self.landlord
        self.say("=" * 62)
        self.say("%s 先出牌。" % self.players[self.current].name)
        result = {"landlord_win": False, "winner": self.current,
                  "spring": False, "multiplier": 1, "unit": 0,
                  "delta": [0, 0, 0]}

        for _ in range(600):                 # 防止意外死循环
            self.steps += 1
            if self.last_player == self.current:
                # 一圈没人压，回到出牌者本人，重新自由出牌
                self.last_info, self.last_cards, self.last_player = None, [], None
            i = self.current
            p = self.players[i]
            if p.is_human:
                cards = self.human_play(i)
            else:
                cards = self.ai_play(i)
                self.say("%s(%s，剩 %d 张)：%s" % (
                    p.name, p.role(), len(p.hand),
                    cards_text(cards) if cards else "不出"))

            if cards:
                info = analyze(cards)
                assert info is not None, "出了不合法的牌：%s" % cards_text(cards)
                assert can_beat(info, self.last_info), "压不过上家：%s" % cards_text(cards)
                for c in cards:
                    p.hand.remove(c)          # 从手牌里拿掉出过的牌
                p.play_count += 1
                self.last_info, self.last_cards, self.last_player = info, cards, i
                if info.kind in (BOMB, ROCKET):
                    self.multiplier *= 2
                    self.say("  >> %s！倍数 x%d" % (info.kind, self.multiplier))
                if not p.hand:
                    result["winner"] = i
                    result["landlord_win"] = p.is_landlord
                    break
            else:
                assert self.last_info is not None, "本轮先出不能不出牌"
            self.current = (self.current + 1) % 3

        # 春天 / 反春天
        landlord = self.players[self.landlord]
        farmers = [p for p in self.players if not p.is_landlord]
        if result["landlord_win"] and all(p.play_count == 0 for p in farmers):
            result["spring"] = True
            self.multiplier *= 2
            self.say("  >> 春天！倍数 x%d" % self.multiplier)
        elif (not result["landlord_win"]) and landlord.play_count == 1:
            result["spring"] = True
            self.multiplier *= 2
            self.say("  >> 反春天！倍数 x%d" % self.multiplier)

        # 结算：地主赢则 +2 倍，两个农民各 -1 倍；农民赢则反过来
        unit = self.base * self.multiplier
        sign = 1 if result["landlord_win"] else -1
        result["multiplier"] = self.multiplier
        result["unit"] = unit
        result["delta"] = [
            (2 * unit if p.is_landlord else -unit) * sign for p in self.players
        ]
        self.say("\n" + "=" * 62)
        self.say("本局结束：%s 获胜（%s），%s" % (
            "地主" if result["landlord_win"] else "农民",
            self.players[result["winner"]].name,
            "春天/反春天" if result["spring"] else "常规胜"))
        self.say("底分 %d x 倍数 %d = %d 分/家" % (self.base, self.multiplier, unit))
        for p, delta in zip(self.players, result["delta"]):
            self.say("  %-6s %+3d  剩牌：%s" % (p.name, delta, cards_text(p.hand)))
        self.say("=" * 62)
        return result
