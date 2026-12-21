import random
import sys

from card import card, cardvalue, deal, new_deck
from game import Game
from rules import (BOMB, FOUR_TWO_ONE, FOUR_TWO_PAIR, PAIR, PAIR_STRAIGHT,
                   PLANE, PLANE_ONE, PLANE_PAIR, ROCKET, SINGLE, STRAIGHT,
                   TRIPLE, TRIPLE_ONE, TRIPLE_PAIR, analyze, can_beat, gen_plays)


def print_check(name, success):
    """输出一项检查的结果。"""
    print("[%s] %s" % ("通过" if success else "失败", name))
    return success


def cards(*names):
    """把牌面字符串（"3"…"A"/"2"/"w"/"W"）转成 card 列表，不带花色。"""
    return [card(cardvalue[n]) for n in names]


def kind(*names):
    """快速判断一手牌的牌型，非法返回 None。"""
    info = analyze(cards(*names))
    return info.kind if info else None


def check_deal():
    """一副牌 54 张不重不漏，发牌 17 x 3 + 底牌 3。"""
    deck = new_deck()
    ok = len(deck) == 54 and len(set(deck)) == 54
    for _ in range(50):
        hands, bottom = deal()
        all_cards = hands[0] + hands[1] + hands[2] + bottom
        ok = ok and len(all_cards) == 54 and len(set(all_cards)) == 54
        ok = ok and all(len(h) == 17 for h in hands) and len(bottom) == 3
    return ok


def check_types():
    """14 种合法牌型都能认出来。"""
    cases = [
        (SINGLE, ("3",)),
        (PAIR, ("3", "3")),
        (TRIPLE, ("3", "3", "3")),
        (TRIPLE_ONE, ("9", "9", "9", "3")),
        (TRIPLE_PAIR, ("9", "9", "9", "3", "3")),
        (STRAIGHT, ("3", "4", "5", "6", "7")),
        (STRAIGHT, ("10", "J", "Q", "K", "A")),
        (PAIR_STRAIGHT, ("3", "3", "4", "4", "5", "5")),
        (PLANE, ("3", "3", "3", "4", "4", "4")),
        (PLANE_ONE, ("3", "3", "3", "4", "4", "4", "7", "8")),
        (PLANE_PAIR, ("3", "3", "3", "4", "4", "4",
                      "7", "7", "8", "8")),
        (FOUR_TWO_ONE, ("5", "5", "5", "5", "9", "J")),
        (FOUR_TWO_PAIR, ("5", "5", "5", "5", "9", "9", "J", "J")),
        (BOMB, ("6", "6", "6", "6")),
        (ROCKET, ("w", "W")),
    ]
    ok = True
    for expected, names in cases:
        got = kind(*names)
        if got != expected:
            print("    提示：%s 期望 %s，实际 %s" % (names, expected, got))
            ok = False
    return ok


def check_invalid():
    """不合法的牌必须返回 None。"""
    bad = [
        ("3", "4"),                          # 两张不同的单牌
        ("3", "4", "5", "6"),                # 顺子不足 5 张
        ("J", "Q", "K", "A", "2"),           # 顺子里有 2
        ("3", "4", "6", "7", "8"),           # 顺子断了
        ("3", "3", "4", "5", "6"),           # 乱凑
        ("3", "4", "4", "5", "5"),           # 乱凑
        ("2", "2", "2", "2", "3", "3", "3", "3"),  # 两个炸弹一起出
    ]
    ok = True
    for names in bad:
        if kind(*names) is not None:
            print("    提示：%s 应该不合法" % (names,))
            ok = False
    return ok


def check_compare():
    """大小比较：王炸 > 炸弹 > 普通牌，同型同长度才能比。"""
    def beat(new, old):
        return can_beat(analyze(cards(*new)), analyze(cards(*old)))

    checks = [
        (True, ("4",), ("3",)),
        (False, ("3",), ("4",)),
        (False, ("A",), ("2",)),
        (True, ("5", "5", "5", "5"), ("2",)),
        (False, ("2",), ("5", "5", "5", "5")),
        (True, ("w", "W"), ("2", "2", "2", "2")),
        (False, ("2", "2", "2", "2"), ("w", "W")),
        (True, ("4", "5", "6", "7", "8"), ("3", "4", "5", "6", "7")),
        (False, ("4", "5", "6", "7", "8", "9"), ("3", "4", "5", "6", "7")),
        (True, ("9", "9", "9", "3"), ("8", "8", "8", "4")),
        (False, ("9", "9", "9", "3"), ("8", "8", "8", "4", "4")),
    ]
    ok = True
    for expected, new, old in checks:
        if beat(new, old) != expected:
            print("    提示：%s 压 %s 的结果不对" % (new, old))
            ok = False
    return ok


def check_plays():
    """枚举出来的每一手牌都得合法，而且确实来自手牌。"""
    for _ in range(200):
        deck = new_deck()
        random.shuffle(deck)
        hand = deck[:random.randint(1, 20)]
        for info, chosen in gen_plays(hand):
            if analyze(chosen) is None or len(chosen) > len(hand):
                return False
            if any(c not in hand for c in chosen):
                return False
    return True


def check_ai_games():
    """让 3 个 AI 打几局，验证整个流程不会卡住或出非法牌。"""
    for _ in range(5):
        g = Game(human=False, verbose=False)
        r = g.run()
        if r["winner"] not in (0, 1, 2) or g.steps > 600:
            return False
    return True


def run():
    print("--- 斗地主代码检查开始 ---\n")
    total = 0
    passed = 0
    for name, func in [
        ("发牌：54 张不重不漏，3 家各 17 张 + 底牌 3 张", check_deal),
        ("牌型判定：14 种合法牌型", check_types),
        ("牌型判定：不合法的牌会被拒绝", check_invalid),
        ("大小比较：炸弹特权 / 同型同长度", check_compare),
        ("出牌候选：生成器只产出合法组合", check_plays),
        ("完整流程：3 个 AI 自动对战 5 局", check_ai_games),
    ]:
        total += 1
        try:
            success = func()
        except Exception as error:                  # noqa: BLE001
            print("    提示：出现异常 %s：%s" % (type(error).__name__, error))
            success = False
        passed += 1 if print_check(name, success) else 0
    print("\n--- 检查结束：%d/%d 项通过 ---" % (passed, total))
    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    run()
