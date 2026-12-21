from collections import Counter
from typing import Dict, List, NamedTuple, Optional, Tuple

from card import card, sort_hand

# 牌型
SINGLE = "单牌"
PAIR = "对子"
TRIPLE = "三张"
TRIPLE_ONE = "三带一"
TRIPLE_PAIR = "三带二"
STRAIGHT = "顺子"
PAIR_STRAIGHT = "连对"
PLANE = "飞机"
PLANE_ONE = "飞机带单"
PLANE_PAIR = "飞机带两对"
FOUR_TWO_ONE = "四带二单"
FOUR_TWO_PAIR = "四带两对"
BOMB = "炸弹"
ROCKET = "王炸"


class PlayInfo(NamedTuple):
    kind: str        # 牌型
    main: int        # 用来比较大小的主点数（顺子/连对/飞机用起点点数）
    length: int      # 顺子张数 / 连对对数 / 飞机组数，其余牌型为 0
    size: int        # 这一手有几张牌


def analyze(cards: List[card]) -> Optional[PlayInfo]:
    n = len(cards)
    if n == 0:
        return None
    count = Counter(c.rank for c in cards)
    ranks = sorted(count)
    values = sorted(count.values())

    def make(kind: str, main: int, length: int = 0) -> PlayInfo:
        return PlayInfo(kind, main, length, n)

    # 王炸
    if n == 2 and set(ranks) == {16, 17}:
        return make(ROCKET, 17)
    #四张牌，一个牌名是炸弹
    if n == 4 and len(count) == 1:
        return make(BOMB, ranks[0])
    # 单张、对子、三张
    if n == 1:
        return make(SINGLE, ranks[0])
    if n == 2 and len(count) == 1:
        return make(PAIR, ranks[0])
    if n == 3 and len(count) == 1:
        return make(TRIPLE, ranks[0])
    # 三带一、三带二
    if n == 4 and values == [1, 3]:
        return make(TRIPLE_ONE, max(ranks, key=lambda r: count[r]))
    if n == 5 and values == [2, 3]:
        return make(TRIPLE_PAIR, max(ranks, key=lambda r: count[r]))
    # 顺子：至少 5 张、点数不重复且连续，最大到 A(14)，不能含 2 和王
    if n >= 5 and len(count) == n and ranks[-1] <= 14 and ranks[-1] - ranks[0] + 1 == n:
        return make(STRAIGHT, ranks[0], n)
    # 连对：至少 3 对、连续，最大到 A
    if (n >= 6 and n % 2 == 0 and values == [2] * (n // 2)
            and ranks[-1] <= 14 and ranks[-1] - ranks[0] + 1 == len(count)):
        return make(PAIR_STRAIGHT, ranks[0], len(count))
    # 四带二（不算炸弹）
    if n == 6 and 4 in count.values():
        return make(FOUR_TWO_ONE, max(ranks, key=lambda r: count[r]))
    if n == 8 and 4 in count.values():
        four = max(ranks, key=lambda r: count[r])
        rest = [v for r, v in count.items() if r != four]
        if len(rest) == 2 and all(v == 2 for v in rest):
            return make(FOUR_TWO_PAIR, four)
    # 飞机不带
    if n % 3 == 0 and n // 3 >= 2 and values == [3] * (n // 3):
        if ranks[-1] <= 14 and ranks[-1] - ranks[0] + 1 == len(ranks):
            return make(PLANE, ranks[0], len(ranks))
    # 飞机带单（n = 4k，带牌不能是主体点数的第 4 张）
    if n % 4 == 0 and n // 4 >= 2:
        k = n // 4
        triples = sorted(r for r, v in count.items() if v >= 3)
        for i in range(len(triples) - k + 1):
            body = triples[i:i + k]
            if body[-1] > 14 or body[-1] - body[0] + 1 != k:
                continue
            rest = dict(count)
            for r in body:
                rest[r] -= 3
                if rest[r] == 0:
                    del rest[r]
            if any(r in body for r in rest):
                continue
            if sum(rest.values()) == k:
                return make(PLANE_ONE, body[0], k)
    # 飞机带对（n = 5k，剩下的牌必须正好是 k 个对子）
    if n % 5 == 0 and n // 5 >= 2:
        k = n // 5
        triples = sorted(r for r, v in count.items() if v >= 3)
        for i in range(len(triples) - k + 1):
            body = triples[i:i + k]
            if body[-1] > 14 or body[-1] - body[0] + 1 != k:
                continue
            rest = dict(count)
            for r in body:
                rest[r] -= 3
                if rest[r] == 0:
                    del rest[r]
            if len(rest) == k and all(v == 2 for v in rest.values()):
                return make(PLANE_PAIR, body[0], k)
    return None


def can_beat(new: PlayInfo, old: Optional[PlayInfo]) -> bool:
    if old is None:
        return True
    if new.kind == ROCKET:
        return True
    if old.kind == ROCKET:
        return False
    if new.kind == BOMB and old.kind != BOMB:
        return True
    if old.kind == BOMB and new.kind != BOMB:
        return False
    if new.kind != old.kind:
        return False
    if new.kind in (STRAIGHT, PAIR_STRAIGHT, PLANE, PLANE_ONE, PLANE_PAIR):
        if new.length != old.length:
            return False
    return new.main > old.main


def _pick_pairs(pool: List[card], k: int) -> Optional[List[card]]:
    by_rank: Dict[int, List[card]] = {}
    for c in pool:
        by_rank.setdefault(c.rank, []).append(c)
    chosen: List[card] = []
    for r in sorted(x for x, v in by_rank.items() if len(v) >= 2)[:k]:
        chosen += by_rank[r][:2]
    return chosen if len(chosen) == 2 * k else None


def _pick_singles(pool: List[card], k: int) -> Optional[List[card]]:
    by_rank: Dict[int, List[card]] = {}
    for c in pool:
        by_rank.setdefault(c.rank, []).append(c)
    chosen: List[card] = []
    for round_i in range(4):
        for r in sorted(by_rank):
            if len(chosen) >= k:
                break
            if len(by_rank[r]) > round_i:
                chosen.append(by_rank[r][round_i])
        if len(chosen) >= k:
            break
    return chosen if len(chosen) == k else None


def gen_plays(hand: List[card]) -> List[Tuple[PlayInfo, List[card]]]:
    """枚举手牌里所有值得考虑的出牌，返回 [(牌型, 牌列表), ...]。

    带牌只取最小的一组就够了：三带一只比三张的点数，带什么不影响大小。
    AI 出牌和玩家的"提示"功能都用这个函数。
    """
    by_rank: Dict[int, List[card]] = {}
    for c in sort_hand(hand):
        by_rank.setdefault(c.rank, []).append(c)
    ranks = sorted(by_rank)
    plays: List[Tuple[PlayInfo, List[card]]] = []
    seen = set()

    def add(cards: List[card]) -> None:
        key = tuple(sorted((c.rank, c.id) for c in cards))
        if key in seen:
            return
        info = analyze(cards)
        if info is not None:
            seen.add(key)
            plays.append((info, cards))

    def rest_pool(exclude: Dict[int, int], skip=()) -> List[card]:
        """带牌池：排掉主体用掉的牌，并跳过主体点数。"""
        result: List[card] = []
        for r, group in by_rank.items():
            if r not in skip:
                result.extend(group[exclude.get(r, 0):])
        return sorted(result, key=lambda c: (c.rank, c.id))

    # 单张 / 对子 / 三张 / 炸弹 / 王炸
    for r in ranks:
        group = by_rank[r]
        add(group[:1])
        if len(group) >= 2:
            add(group[:2])
        if len(group) >= 3:
            add(group[:3])
        if len(group) == 4:
            add(group[:4])
    if 16 in by_rank and 17 in by_rank:
        add([by_rank[16][0], by_rank[17][0]])

    # 三带一 / 三带二 / 四带二
    for r in ranks:
        group = by_rank[r]
        if len(group) >= 3:
            pool = rest_pool({r: 3}, skip=(r,))
            if pool:
                add(group[:3] + [pool[0]])
            pairs = _pick_pairs(pool, 1)
            if pairs:
                add(group[:3] + pairs)
        if len(group) == 4:
            pool = rest_pool({r: 4}, skip=(r,))
            if len(pool) >= 2:
                add(group + pool[:2])
            pairs = _pick_pairs(pool, 2)
            if pairs:
                add(group + pairs)

    # 顺子
    for start in range(3, 15):
        for length in range(5, 16 - start):
            seg = list(range(start, start + length))
            if all(len(by_rank.get(r, [])) >= 1 for r in seg):
                add([by_rank[r][0] for r in seg])
    # 连对
    for start in range(3, 15):
        for length in range(3, 16 - start):
            seg = list(range(start, start + length))
            if all(len(by_rank.get(r, [])) >= 2 for r in seg):
                add([c for r in seg for c in by_rank[r][:2]])
    # 飞机（不带 / 带单 / 带对）
    for start in range(3, 15):
        for k in range(2, 16 - start):
            seg = list(range(start, start + k))
            if not all(len(by_rank.get(r, [])) >= 3 for r in seg):
                break
            body = [c for r in seg for c in by_rank[r][:3]]
            add(body)
            pool = rest_pool({r: 3 for r in seg}, skip=tuple(seg))
            singles = _pick_singles(pool, k)
            if singles:
                add(body + singles)
            pairs = _pick_pairs(pool, k)
            if pairs:
                add(body + pairs)
    return plays
