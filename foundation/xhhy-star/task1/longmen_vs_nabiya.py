import random
import time

CRITICAL_HIT_THRESHOLD = 15

NAGATO_MAX_HP = 115
NABIYA_MAX_HP = 105



def display_status(name, current_hp, max_hp):
    print(f"[{name}]HP: {current_hp} / {max_hp}")
    
def roll_dice(num_dice):
    if num_dice <= 0:
        raise ValueError("骰子数量必须大于0")
    total = 0
    count = 0

    while count < num_dice:

        roll = random.randint(1, 6) #随机投骰子

        total += roll #加点数
        count += 1   #加次数

    return total

def choose_nagato_action(nagato_hp, nabiya_hp):
    if(nagato_hp < 30):
        return "defend"
    elif(nabiya_hp < 20):
        return "special"
    else:
        return "attack"


def calculate_attack_damage(num_dice):   
    return roll_dice(num_dice)   


def calculate_defense_value(num_dice):
    return roll_dice(num_dice)


def check_critical_hit(damage):
    if damage >= CRITICAL_HIT_THRESHOLD:
        return True
    else:
        return False


def nabiya_ai_action(nabiya_hp):
    if nabiya_hp <= 40:
        return "defend"
    else:
        return "attack"


def calculate_final_damage(base_damage, defense_value):
    if base_damage < 0 or defense_value < 0:
        raise ValueError("提示：伤害和防御值不能为负数")
    final_damage = base_damage - defense_value
    final_damage = max(0, final_damage)
    return final_damage
    

def apply_damage(current_hp, base_damage, defense_value = 0):
    final_damage = calculate_final_damage(base_damage, defense_value)
    new_hp = max(0, current_hp - final_damage)
    return new_hp  #老是搞忘写return导致print的值为None，真是个小笨蛋

def is_battle_over(nagato_hp, nabiya_hp):
    if nagato_hp <= 0 or nabiya_hp <= 0:
        return True
    else:
        return False

def get_battle_result(nagato_hp, nabiya_hp):
    if nagato_hp > 0 and nabiya_hp > 0 or nagato_hp <= 0 and nabiya_hp <= 0:
        return "draw"
    elif nagato_hp > 0 and nabiya_hp <= 0:
        return "nagato"
    else:
        return "nabiya"


def main_battle_loop(max_turns = 100, pause_seconds = 0.5):
    nagato_hp = NAGATO_MAX_HP
    nabiya_hp = NABIYA_MAX_HP
    nagato_def = 0
    nabiya_def = 0
    turns = 1

    print("=== 战斗开始! ===")
    while not is_battle_over(nagato_hp, nabiya_hp) and turns <= max_turns:
        print(f"第 {turns} 回合")
        #==== 长门的回合 ====
        nagato_action = choose_nagato_action(nagato_hp, nabiya_hp)
        if nagato_action == "attack":
            base_damage = calculate_attack_damage(3)
            if check_critical_hit(base_damage):
                print("触发BIG SEVEN暴击!")
                base_damage *= 2
            nabiya_hp = apply_damage(nabiya_hp, base_damage, nabiya_def)
        elif nagato_action == "defend":
            nagato_def = calculate_defense_value(2)
            print(f"长门进入防御姿态，获得{nagato_def}点威仪值")
        elif nagato_action == "special":
            if random.random() < 0.45:
                print("长门召唤四万神的守护! 造成24点固定伤害")
                nabiya_hp = apply_damage(nabiya_hp, 24, nabiya_def)
            else:
                print("长门失手了.....")
        

        display_status("长门", nagato_hp, 115)
        display_status("娜比娅", nabiya_hp, 105)
        time.sleep(pause_seconds)

        if is_battle_over(nagato_hp, nabiya_hp):
            break


        nabiya_action = nabiya_ai_action(nabiya_hp)

        if nabiya_action == "attack":
            base_damage = calculate_attack_damage(3)
            nagato_hp = apply_damage(nagato_hp, base_damage, nagato_def)
        elif nabiya_action == "defend":
            nabiya_def = calculate_defense_value(2)
            print(f"娜比娅试图逃窜，获得{nabiya_def}点防御。")
        nabiya_def = 0  
        display_status("长门", nagato_hp, 115)
        display_status("娜比娅", nabiya_hp, 105)
        time.sleep(pause_seconds)


        
        nagato_def = 0
        turns += 1

    print("\n=== 战斗结束 ===")
    result = get_battle_result(nagato_hp, nabiya_hp)

    if result == "nagato":
        print("长门大人获得胜利！")
    elif result == "nabiya":
        print("娜比娅偷吃成功逃跑了！")
    else:
        print("平局!")

    return result



# 最开始我的变量名打的是longmen不是nagato，no！！！！
"""我写这份作业的时候没有直接复制文档，所以是自己手搓了所有代码，pass的作用是占位符,
如果你一时没有思路，可以先写pass，防止报错。""" 







    