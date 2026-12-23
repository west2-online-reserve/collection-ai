"""娜比娅偷吃事件：回合制战斗练习。"""

import random
import time
from typing import Literal

Action = Literal["attack", "defend", "special"]
NabiyaAction = Literal["attack", "defend"]
BattleResult = Literal["nagato", "nabiya", "draw"]

NAGATO_MAX_HP = 115
NABIYA_MAX_HP = 105
NAGATO_ATTACK_DICE = 3
NAGATO_DEFEND_DICE = 2
NABIYA_ATTACK_DICE = 3
NABIYA_DEFEND_DICE = 2
SPECIAL_ATTACK_DAMAGE = 24
SPECIAL_ATTACK_SUCCESS_RATE = 0.45
CRITICAL_HIT_THRESHOLD = 15

NAGATO_LOW_HP_THRESHOLD = 30
NABIYA_SPECIAL_HP_THRESHOLD = 20
NABIYA_DEFEND_HP_THRESHOLD = 40
MAX_BATTLE_TURNS = 50


def display_status(character_name: str, current_hp: int, max_hp: int) -> None:
    """输出角色状态，格式为：[角色名]HP: 当前生命值 / 最大生命值。"""
    if max_hp <= 0:
        raise ValueError("最大生命值必须大于 0")
    if current_hp < 0:
        raise ValueError("当前生命值不能是负数")
    print(f"[{character_name}]HP: {current_hp} / {max_hp}")


def roll_dice(num_dice: int) -> int:
    """投掷指定数量的六面骰子，并返回点数总和。"""
    if num_dice < 0:
        raise ValueError("骰子数量不能是负数")

    total = 0
    count = 0
    while count < num_dice:
        total += random.randint(1, 6)
        count += 1
    return total


def choose_nagato_action(nagato_hp: int, nabiya_hp: int) -> Action:
    """根据双方生命值，选择长门这一回合的行动。"""
    if nagato_hp < NAGATO_LOW_HP_THRESHOLD:
        return "defend"
    elif nabiya_hp < NABIYA_SPECIAL_HP_THRESHOLD:
        return "special"
    else:
        return "attack"


def calculate_attack_damage(num_dice: int) -> int:
    """调用 roll_dice() 计算攻击的基础伤害。"""
    return roll_dice(num_dice)


def calculate_defense_value(num_dice: int) -> int:
    """调用 roll_dice() 计算这一回合的防御值。"""
    return roll_dice(num_dice)


def check_critical_hit(base_damage: int) -> bool:
    """基础伤害达到 15 时触发 BIG SEVEN。"""
    return base_damage >= CRITICAL_HIT_THRESHOLD


def nabiya_ai_action(nabiya_hp: int) -> NabiyaAction:
    """娜比娅生命值不高于 40 时防御，否则攻击。"""
    if nabiya_hp <= NABIYA_DEFEND_HP_THRESHOLD:
        return "defend"
    else:
        return "attack"


def calculate_final_damage(base_damage: int, defense_bonus: int) -> int:
    """用防御值抵消基础伤害，最终伤害不会小于 0。"""
    if base_damage < 0:
        raise ValueError("基础伤害不能是负数")
    if defense_bonus < 0:
        raise ValueError("防御值不能是负数")

    return max(0, base_damage - defense_bonus)


def apply_damage(current_hp: int, base_damage: int, defense_bonus: int = 0) -> int:
    """结算一次攻击，返回扣除伤害后的生命值。"""
    final_damage = calculate_final_damage(base_damage, defense_bonus)
    return max(0, current_hp - final_damage)


def is_battle_over(nagato_hp: int, nabiya_hp: int) -> bool:
    """任意一方 HP 小于等于 0 时，战斗结束。"""
    return nagato_hp <= 0 or nabiya_hp <= 0


def get_battle_result(nagato_hp: int, nabiya_hp: int) -> BattleResult:
    """根据双方剩余生命值，返回胜者或平局。"""
    if nagato_hp > 0 and nabiya_hp <= 0:
        return "nagato"
    elif nabiya_hp > 0 and nagato_hp <= 0:
        return "nabiya"
    else:
        return "draw"


def main_battle_loop(
    pause_seconds: float = 0.0,
    max_turns: int = MAX_BATTLE_TURNS,
) -> BattleResult:
    """运行完整战斗，返回 nagato、nabiya 或 draw。"""
    if pause_seconds < 0:
        raise ValueError("暂停时间不能是负数")
    if max_turns <= 0:
        raise ValueError("最大回合数必须大于 0")

    nagato_hp = NAGATO_MAX_HP
    nabiya_hp = NABIYA_MAX_HP
    nagato_defense = 0
    nabiya_defense = 0
    turn = 1

    while nagato_hp > 0 and nabiya_hp > 0 and turn <= max_turns:
        print(f"\n--- 第 {turn} 回合 ---")
        display_status("长门", nagato_hp, NAGATO_MAX_HP)
        display_status("娜比娅", nabiya_hp, NABIYA_MAX_HP)

        # 长门的回合
        action = choose_nagato_action(nagato_hp, nabiya_hp)

        if action == "attack":
            damage = calculate_attack_damage(NAGATO_ATTACK_DICE)
            if check_critical_hit(damage):
                damage = damage * 2
                print("长门触发 BIG SEVEN，伤害翻倍！")
            print(f"长门发动炮击，基础伤害 {damage} 点。")

            old_hp = nabiya_hp
            nabiya_hp = apply_damage(nabiya_hp, damage, nabiya_defense)
            print(f"娜比娅受到 {old_hp - nabiya_hp} 点伤害。")
            nabiya_defense = 0

        elif action == "defend":
            nagato_defense = calculate_defense_value(NAGATO_DEFEND_DICE)
            print(f"长门进入防御姿态，获得 {nagato_defense} 点防御值。")

        else:
            if random.random() < SPECIAL_ATTACK_SUCCESS_RATE:
                old_hp = nabiya_hp
                nabiya_hp = apply_damage(
                    nabiya_hp, SPECIAL_ATTACK_DAMAGE, nabiya_defense
                )
                print(f"「四万神的守护」成功，娜比娅受到 {old_hp - nabiya_hp} 点伤害。")
            else:
                print("长门：「唔…失手了…」")
            nabiya_defense = 0

        if is_battle_over(nagato_hp, nabiya_hp):
            break

        # 娜比娅的回合
        enemy_action = nabiya_ai_action(nabiya_hp)

        if enemy_action == "attack":
            damage = calculate_attack_damage(NABIYA_ATTACK_DICE)
            print(f"娜比娅发起反击，基础伤害 {damage} 点。")

            old_hp = nagato_hp
            nagato_hp = apply_damage(nagato_hp, damage, nagato_defense)
            print(f"长门受到 {old_hp - nagato_hp} 点伤害。")
            nagato_defense = 0

        else:
            nabiya_defense = calculate_defense_value(NABIYA_DEFEND_DICE)
            print(f"娜比娅利用地形躲闪，获得 {nabiya_defense} 点防御值。")

        turn += 1
        if pause_seconds > 0:
            time.sleep(pause_seconds)

    print("\n=== 战斗结束 ===")
    display_status("长门", nagato_hp, NAGATO_MAX_HP)
    display_status("娜比娅", nabiya_hp, NABIYA_MAX_HP)

    result = get_battle_result(nagato_hp, nabiya_hp)
    if result == "nagato":
        print("长门获胜，娜比娅被赶跑了！")
    elif result == "nabiya":
        print("娜比娅获胜，长门没能拦住她。")
    else:
        print("战斗以平局收场。")

    return result
