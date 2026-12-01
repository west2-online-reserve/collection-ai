import random
import copy
from config import POKEMON_DATA
from models import Pokemon, Player
from battle import BattleEngine

def generate_pokemon_pool():
    return [Pokemon(data) for data in POKEMON_DATA]

def main():
    print(" 欢迎来到宝可梦对战游戏！ ")
    pool = generate_pokemon_pool()
    player = Player("蔡徐坤")
    enemy = Player("电脑", is_ai=True)

    print("\n【选择你的宝可梦】")
    for i, p in enumerate(pool):
        skills = " / ".join([f"{m.name}" for m in p.moves])
        print(f"{i + 1}. {p.name} ({p.p_type}) - HP:{p.max_hp} 攻:{p.base_atk} 防:{p.defense}")
        print(f"   [技能: {skills}]")
    
    while len(player.team) < 3:
        choice = int(input(f"\n请选择第 {len(player.team) + 1} 只宝可梦 (输入编号): ")) - 1
        if 0 <= choice < len(pool):
            if pool[choice] not in player.team:
                player.team.append(pool[choice])
                print(f" 你选择了 {pool[choice].name}!")
            else:
                print(" 你已经选择过这只宝可梦了，请换一只。")
        else:
            print(" 输入编号无效。")

    enemy_raw = random.sample(pool, 3)
    enemy.team = copy.deepcopy(enemy_raw)
    for p in enemy.team:
        p.name = "【敌】" + p.name
    print("\n 电脑已经组建好了队伍！")

    engine = BattleEngine(player, enemy)
    engine.start()

    input("\n游戏结束,感谢游玩！按回车键退出。")

if __name__ == "__main__":
    main()
