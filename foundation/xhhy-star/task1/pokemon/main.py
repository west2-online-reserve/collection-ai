import random
from pokemons import Charmander, Pokemon, Squirtle, Bulbasaur, Pikachu, TideStone
from battle import start_battle

def choose_player_team() -> list[Pokemon]:
    print("请选择 3 个宝可梦用于组成你的队伍：")
    print("1. 皮卡丘（电）  2.妙蛙种子（草）3.杰尼龟（水）4.小火龙（火）5.潮汐石兽（水）")
    print("请输入3个数字，用空格隔开（例如：1 2 4）:")

    pokedex = {"1": Pikachu, "2": Bulbasaur, "3": Squirtle, "4":Charmander, "5":TideStone}

    while True:
        try:
            choices = input("请输入数字选择你的宝可梦：").split()
            if len(choices) != 3:
                print("必须选择 3 个宝可梦哦！")
                continue
            team = [pokedex[c]() for c in choices]
            return team
        except KeyError:
            print("输入了不存在的编号，请重新输入！")

def main() -> None:
    player_team = choose_player_team()

    pool = [Pikachu, Bulbasaur, Squirtle, Charmander, TideStone]
    enemy_team = [random.choice(pool)() for _ in range(3)]

    print("\n你的队伍：")
    for i, p in enumerate(player_team, start=1):
        p.name = f"[玩家{i}号]{p.name}"
        print(p)

    print("\n电脑的队伍：")
    for i, p in enumerate(enemy_team, start=1):
        p.name = f"[电脑{i}号]{p.name}"
        print(p)

    start_battle(player_team, enemy_team)

if __name__ == "__main__":
    main()
