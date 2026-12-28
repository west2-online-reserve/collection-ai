"""娜比娅偷吃事件：回合制战斗练习。"""

from __future__ import annotations
import random
from typing import Literal

Action = Literal["attack", "defend", "special"]
NabiyaAction = Literal["attack", "defend"]
BattleResult = Literal["nagato", "nabiya", "draw"]

# 这些数值可以让战斗持续数个回合，同时让防御有用但不会抵消大多数普通攻击。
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


# ──────────────────────────────────────────
# 任务 01 / 12   打印状态｜f-string
# 要求  接收名字、当前 HP、最大 HP，打印一行。-> None 表示调用方不需要拿到结果。
# 语法  f"第{page}页" 会把 page 的值嵌入文字。大括号外的标点和空格原样保留。
# 提示  先写固定文字，再找出三个会变化的位置。print 显示内容，return 只把值交给调用者。
# 自测  输入 "长门", 100, 115 时，检查器要看到 [长门]HP: 100 / 115
#       用英文方括号。README 用了【】，这里按检查器来。再试当前 HP 为 0 的情况。
# 思考  TODO 要求校验最大值，题面没指定非法时的行为。区分当前值为零与上限为零。
# 答辩  如果只返回拼好的字符串，检查器为什么捕捉不到输出？
# ──────────────────────────────────────────
def display_status(character_name: str, current_hp: int, max_hp: int) -> None:
    """输出角色状态，格式为：[角色名]HP: 当前生命值 / 最大生命值。"""
    # TODO：检查最大生命值是否合法，并使用 print() 输出角色状态。
    if max_hp <= 0:
        raise ValueError("最大生命值必须为正整数")
    current_hp = max(current_hp, 0)
    current_hp = min(current_hp, max_hp)
    print(f"[{character_name}]HP: {current_hp} / {max_hp}")  # noqa: PIE790


# ──────────────────────────────────────────
# 任务 02 / 12   累计点数｜while 与异常
# 要求  用 while 重复指定次数，每次取得一个 1 至 6 的整数，最后返回总和。负次数抛 ValueError。
# 语法  在文件顶部已有的 future 导入之后写 import random。random.randint(2, 5) 包含 2 和 5。
#       while 条件: 每轮开始前检查条件。raise ValueError("页数不能为负") 会中断正常流程。
# 提示  画两列“已完成次数、累计点数”。一轮结束时两列分别增加多少？别在循环里提前返回。
# 自测  检查器会固定给出 1、6、3，要求调用 3 次且总和为 10。另试 0 次和 -1 次。
# 答辩  为什么不能只生成一个随机数再乘次数？为什么检查器要固定随机结果？
# ──────────────────────────────────────────
def roll_dice(num_dice: int) -> int:
    """投掷指定数量的六面骰子并返回点数总和。"""
    # TODO：先处理非法骰子数量，再用 while 循环调用 random.randint(1, 6)。
    if num_dice < 0:
        raise ValueError("骰子数量不能为负")
    total = 0
    i = 0
    while i < num_dice:
        total += random.randint(1, 6)
        i += 1
    return total


# ──────────────────────────────────────────
# 任务 03 / 12   选择行动｜有优先级的分支
# 要求  长门 HP 低于 30 时防御，否则若娜比娅 HP 低于 20 则用特殊技能，其余情况普通攻击。
# 语法  if / elif / else 从上到下只执行首个命中的分支。elif 与 if 对齐。
#       Action 是文件开头的 Literal 类型别名。查看其中允许的字符串，拼写和大小写都要一致。
# 提示  输入按“长门、娜比娅”排列。先判断两个条件同时成立时谁优先，尽量引用顶部阈值常量。
# 自测  对比 (29, 19)、(30, 19)、(30, 20)。每次只让一个值跨过边界。
# 答辩  两个分支交换位置后，哪组输入会受影响？
# ──────────────────────────────────────────
def choose_nagato_action(nagato_hp: int, nabiya_hp: int) -> Action:
    """根据双方生命值选择长门的行动。"""
    # TODO：长门生命值低于 30 时防御，娜比娅生命值低于 20 时使用特殊攻击，
    # TODO：其余情况进行普通攻击；注意使用 if/elif/else 保持判断顺序。
    if nagato_hp < NAGATO_LOW_HP_THRESHOLD:
        return "defend"
    elif nabiya_hp < NABIYA_SPECIAL_HP_THRESHOLD:
        return "special"
    else:
        return "attack"


# ──────────────────────────────────────────
# 任务 04 / 12   基础值｜调用已有函数
# 要求  把收到的数量交给 roll_dice，返回它算出的整数。这里先不处理翻倍或防御。
# 语法  size = len(names) 表示先调用 len，再让 size 接收结果。只写 len 得到的是函数本身。
# 提示  区分输入的数量和下层函数返回的总和。回想第三练里 print 与 return 的区别。
# 自测  检查器让下层函数固定返回 10。传入 3 时，检查下层接收的参数和本层返回值。
# 答辩  为什么把结果打印出来还不能让另一个函数用它做计算？
# ──────────────────────────────────────────
def calculate_attack_damage(num_dice: int) -> int:
    """调用 roll_dice() 计算基础攻击伤害。"""
    # TODO：把骰子数量传给 roll_dice()，并返回它的结果。
    return roll_dice(num_dice)


# ──────────────────────────────────────────
# 任务 05 / 12   防御值｜复用与参数传递
# 要求  同样借助 roll_dice，计算并返回本次防御值。保存和消耗由主循环负责。
# 语法  调用 len(words) 时，括号里是实参。调用者使用的变量名不必和函数定义中的形参同名。
# 提示  想想为什么数量由调用者提供。不要把某个角色的默认数量写死在函数里。
# 自测  检查器会依次用 3 和 2 调用任务四、五，同时记录下层收到的参数。再自己换个数量。
# 答辩  如果两个函数目前做法相似，分开命名对阅读主循环有什么帮助？
# ──────────────────────────────────────────
def calculate_defense_value(num_dice: int) -> int:
    """调用 roll_dice() 计算本回合的防御值。"""
    # TODO：把骰子数量传给 roll_dice()，并返回它的结果。
    return roll_dice(num_dice)


# ──────────────────────────────────────────
# 任务 06 / 12   判断阈值｜比较表达式
# 要求  基础值达到或超过 CRITICAL_HIT_THRESHOLD 就算触发。只回答是否触发。
# 语法  age >= 18 这个表达式本身就是 bool，值为 True 或 False。字符串 "False" 仍是文字。
# 提示  只判断，不在这里改数值。找出文件顶部的阈值定义。
# 自测  试 14、15、16。哪一个能区分严格大于和大于等于？
# 答辩  为什么返回整数 1 可能过不了使用 is True 的检查？
# ──────────────────────────────────────────
def check_critical_hit(base_damage: int) -> bool:
    """判断基础伤害是否达到暴击阈值。"""
    # TODO：当基础伤害大于等于 CRITICAL_HIT_THRESHOLD 时返回 True。
    return base_damage >= CRITICAL_HIT_THRESHOLD


# ──────────────────────────────────────────
# 任务 07 / 12   娜比娅的选择｜两条互斥路径
# 要求  HP 不超过 40 时防御，其余情况攻击。返回值必须属于 NabiyaAction。
# 语法  Literal 用来列出允许的值。类型标注不自动替你检查每个分支的实际返回值。
# 提示  对照第三题的 Action 和这里的 NabiyaAction。注意两题对等号的要求不同。
# 自测  试 0、40、41。即使主循环一般会提前结束，检查器也可以单独传入 0。
# 答辩  如果只有 if 分支有 return，另一路会得到什么？
# ──────────────────────────────────────────
def nabiya_ai_action(nabiya_hp: int) -> NabiyaAction:
    """根据娜比娅生命值选择她的行动。"""
    # TODO：娜比娅生命值小于等于 40 时防御，否则攻击。
    if nabiya_hp <= NABIYA_DEFEND_HP_THRESHOLD:
        return "defend"
    else:
        return "attack"


# ──────────────────────────────────────────
# 任务 08 / 12   抵消后的数值｜输入检查与下限
# 要求  两个参数只要有一个为负就抛 ValueError。合法输入相减后，结果最低为 0。
# 语法  or 只需一边成立。max(3, 7) 取较大者。raise 会抛出异常，return 则是正常结束。
# 提示  “传入负数”和“两个合法数相减得到负数”是两种情况，分开处理。
# 自测  (20, 7) 应得 13，(7, 10) 应得 0。分别试 (-1, 0)、(1, -1)，核对异常类型。
# 答辩  如果先把所有负输入都改成零，会漏掉什么问题？
# ──────────────────────────────────────────
def calculate_final_damage(base_damage: int, defense_bonus: int) -> int:
    """用防御值抵消基础伤害，并返回不会小于零的最终伤害。"""
    # TODO：拒绝负数伤害或防御值，再计算 max(0, 基础伤害 - 防御值)。
    if base_damage < 0 or defense_bonus < 0:
        raise ValueError("基础伤害和防御值都必须为非负整数")
    return max(0, base_damage - defense_bonus)


# ──────────────────────────────────────────
# 任务 09 / 12   更新生命值｜默认参数与函数组合
# 要求  先复用任务八，再更新当前 HP。剩余 HP 最低为 0，返回更新后的整数。
# 语法  def greet(name, times=1): 表示省略第二项时用 1。传入 0 时仍使用传入的 0。
# 提示  任务八返回要扣的量，本题返回剩余量。给两者取不同名字，手推后再写。
# 自测  (10, 20) 应得 0，(100, 20, 5) 应得 85，(100, 5, 10) 应得 100。
# 答辩  任务八已经处理了下限，这里为什么还要再检查一次？
# ──────────────────────────────────────────
def apply_damage(current_hp: int, base_damage: int, defense_bonus: int = 0) -> int:
    """结算一次攻击并返回不会小于零的剩余生命值。"""
    # TODO：调用 calculate_final_damage()，再从当前生命值中扣除最终伤害。
    return max(0, current_hp - calculate_final_damage(base_damage, defense_bonus))


# ──────────────────────────────────────────
# 任务 10 / 12   结束条件｜组合布尔值
# 要求  任意一方 HP 小于或等于 0 即结束。返回布尔值，暂不决定谁胜出。
# 语法  or 表示至少一项成立，and 要求两项都成立。两侧分别写完整的比较表达式。
# 提示  用“仍有生命、已耗尽”给双方分类，画出四种组合。先填真值，再选运算符。
# 自测  (1, 1)、(0, 1)、(1, 0)、(0, 0)。额外试 (-1, 1)，检查是否漏掉负值。
# 答辩  只有一方生命耗尽时，误用 and 会发生什么？
# ──────────────────────────────────────────
def is_battle_over(nagato_hp: int, nabiya_hp: int) -> bool:
    """判断是否至少有一名角色的生命值归零。"""
    # TODO：只要任意一方 HP 小于等于 0，就返回 True。
    return nagato_hp <= 0 or nabiya_hp <= 0


# ──────────────────────────────────────────
# 任务 11 / 12   判定结果｜覆盖所有分支
# 要求  仅一方存活时返回对应胜者。两方均存活或均耗尽时都判平局。
# 语法  return 会立即离开当前函数。每条可能的执行路径都要交回 BattleResult 允许的字符串。
# 提示  沿用上一题四格表，再添一列“结果”。去文件开头核对英文名字与拼写。
# 自测  依次试 (1, 0)、(0, 1)、(0, 0)、(1, 1)，检查是否有路径意外返回 None。
# 答辩  为什么两方都还活着，也可能需要给出结果？结合回合上限解释。
# ──────────────────────────────────────────
def get_battle_result(nagato_hp: int, nabiya_hp: int) -> BattleResult:
    """根据双方剩余生命值返回胜者或平局。"""
    # TODO：仅一方存活时返回对应结果；双方同时归零或都存活时返回 draw。
    if ( nagato_hp <= 0 and nabiya_hp <= 0 ) or (nagato_hp > 0 and nabiya_hp > 0):
        return "draw"
    elif nagato_hp <= 0:
        return "nabiya"
    else:
        return "nagato"

# ──────────────────────────────────────────
# 任务 12 / 12   主循环｜把前 11 个函数接起来
# 要求  按下方官方 TODO 组织回合，校验参数、显示状态、更新双方数据，结束后打印中文结果并返回结果标识。
# 语法  break 只跳出最近一层循环，循环后的结算还能执行。return 会直接离开整个函数。
#       random.random() 取值范围为 [0, 1)。time.sleep(x) 暂停 x 秒，使用前需在顶部导入 time。
#       按关键字传参如 max_turns=1 可以保留前一个参数的默认值。
# 提示  分三次写，别一次调试所有分支。
#       ① 先核对初始值和参数范围。可先约定暂停非负、回合上限为正，明确说明你对 0 的处理。
#       ② 画表记录回合、两方 HP、两方防御值。对照下方步骤，标出何时保存、使用和清零。
#       ③ 加入中途结束与回合上限。每条继续执行的路径都要能推进回合数，循环外再统一结算。
# 自测  先限制为 1 回合，观察是否恰好执行一轮；再检查长门行动后已结束时，对方是否仍然行动。
#       在本文件目录运行 python check_my_code.py。逐项看检查结果，未完成的后续任务可以暂时失败。
#       所有函数完成后再运行 python start_the_battle.py。检查器通过后仍要自测未覆盖的边界。
# 答辩  哪些数据需要跨回合保留？哪条路径能防止无限循环？如何让一次随机测试可以复现？
# ──────────────────────────────────────────
def main_battle_loop(
    pause_seconds: float = 0.0,
    max_turns: int = MAX_BATTLE_TURNS,
) -> BattleResult:
    """运行完整战斗，并返回 nagato、nabiya 或 draw。"""

    # TODO：先检查 pause_seconds 和 max_turns 是否合理，不合理时抛出 ValueError。
    if( pause_seconds < 0 or max_turns <= 0 ):
        raise ValueError("暂停秒数必须为非负数，最大回合数必须为正整数")
    # TODO：初始化 nagato_hp、nabiya_hp、nagato_defense_bonus、
    # TODO：nabiya_defense_bonus，以及从 1 开始的 turn。
    nagato_hp = NAGATO_MAX_HP
    nabiya_hp = NABIYA_MAX_HP
    nagato_defense_bonus = 0
    nabiya_defense_bonus = 0
    turn = 1
    # TODO：战斗循环可以按照下面的结构开始：
    # while nagato_hp > 0 and nabiya_hp > 0 and turn <= max_turns:
    #     输出当前回合和双方状态。
    while(is_battle_over(nagato_hp, nabiya_hp) == False and turn <= max_turns):
        print(f"======== 第 {turn} 回合 ========")
        display_status("长门", nagato_hp, NAGATO_MAX_HP)
        display_status("娜比娅", nabiya_hp, NABIYA_MAX_HP)
        action = choose_nagato_action(nagato_hp, nabiya_hp)
        if action == "attack":
            base_damage = calculate_attack_damage(NAGATO_ATTACK_DICE)
            if check_critical_hit(base_damage):
                base_damage *= 2
            nabiya_hp = apply_damage(nabiya_hp, base_damage, nabiya_defense_bonus)

        elif action == "defend":
            nagato_defense_bonus = calculate_defense_value(NAGATO_DEFEND_DICE)
        elif action == "special":
            if random.random() < SPECIAL_ATTACK_SUCCESS_RATE:
                nabiya_hp = apply_damage(nabiya_hp, SPECIAL_ATTACK_DAMAGE, nabiya_defense_bonus)
            else:
                print("唔…失手了…")

        nabiya_defense_bonus = 0
        if is_battle_over(nagato_hp, nabiya_hp):
            break
        enemy_action = nabiya_ai_action(nabiya_hp)
        if enemy_action == "attack":
            base_damage = calculate_attack_damage(NABIYA_ATTACK_DICE)
            nagato_hp = apply_damage(nagato_hp, base_damage, nagato_defense_bonus)
        elif enemy_action == "defend":
            nabiya_defense_bonus = calculate_defense_value(NABIYA_DEFEND_DICE)
        nagato_defense_bonus = 0
        turn += 1
        if pause_seconds > 0:
            import time
            time.sleep(pause_seconds)
    result = get_battle_result(nagato_hp, nabiya_hp)
    print(f"战斗结束，结果：{result}")
    return result
    # TODO：长门回合：
    # 1. 调用 choose_nagato_action(nagato_hp, nabiya_hp) 获取 action。
    # 2. action == "attack" 时，调用 calculate_attack_damage()；
    #    如果 check_critical_hit() 返回 True，就把基础伤害翻倍。
    # 3. action == "defend" 时，调用 calculate_defense_value()，
    #    把结果保存到 nagato_defense_bonus。
    # 4. action == "special" 时，用 random.random() 判断是否小于
    #    SPECIAL_ATTACK_SUCCESS_RATE；成功时使用 SPECIAL_ATTACK_DAMAGE。
    # 5. 造成伤害时统一调用 apply_damage()，并在攻击后清零对方的防御值。
    # 6. 长门行动后，如果 is_battle_over() 返回 True，使用 break 结束循环。
    #
    # TODO：娜比娅回合：
    # 1. 调用 nabiya_ai_action(nabiya_hp) 获取 enemy_action。
    # 2. attack 时调用 calculate_attack_damage()，再用 apply_damage()
    #    扣除长门生命值；defend 时保存娜比娅的防御值。
    # 3. 娜比娅的攻击或防御结束后，清零已经消耗的长门防御值。
    #
    # TODO：双方回合完成后让 turn 增加 1，并根据 pause_seconds 调用 time.sleep()。
    # TODO：循环结束后调用 get_battle_result()，输出中文结果并返回 result。
