from __future__ import annotations
from collections import deque
import copy
import random
import sys

import pokemon


def valid_choice(choice, range):
    # 判断输入的选择是否合法
    return choice.isdigit() and 1 <= int(choice) <= range


class Play:
    def __init__(self, all_pokemon, computer_pokemon) -> None:
        self.all_pokemon = all_pokemon
        self.computer_pokemon = computer_pokemon
        self.player_team = []
        self.computer_team = []
        self.current_player_pokemon = None
        self.current_computer_pokemon = None
        self.turn = 0

    def player_choose_pokemon_team(self, pokemon_to_choose: list, num=3):
        # 玩家选择队伍中的 Pokemon
        print(f"为你的队伍选择 {num} 只宝可梦：")
        pokemon_to_choose = copy.deepcopy(pokemon_to_choose) # 必须深拷贝，否则操作的对象会变为同样的对象
        index = 0
        while len(self.player_team) < num:
            self.print_pokemon_list(pokemon_to_choose)
            choice = input(f"请输入编号选择你的第 {index + 1} 只宝可梦：")
            if valid_choice(choice, len(pokemon_to_choose)):
                self.player_team.append(pokemon_to_choose.pop(int(choice) - 1))
                index += 1
            else:
                print("不合法的输入，请重新选择")
        print("这是你的宝可梦队伍：")
        self.print_pokemon_list(self.player_team)

    def computer_choose_pokemon_team(self, pokemon_to_choose: list, num=3):
        # 电脑选择对战的队伍
        print(f"你的对手正在选择 {num} 只宝可梦")
        self.computer_team.extend(random.sample(pokemon_to_choose, num))
        print("这是你对手的队伍：")
        self.print_pokemon_list(self.computer_team)

    def print_pokemon_list(self, pokemon_list):
        # 打印 Pokemon 列表
        for i, p in enumerate(pokemon_list, 1):
            print(f"{i}: {p}")

    def player_choose_pokemon(self):
        # 玩家选择当前战斗的 Pokemon
        print("你的队伍：")
        self.print_pokemon_list(self.player_team)
        while True:
            choice = input("选择你要用于战斗的宝可梦：")
            if valid_choice(choice, len(self.player_team)):
                chosen_pokemon = self.player_team[int(choice) - 1]
                if chosen_pokemon.alive is True:
                    print(f"你选择了 {chosen_pokemon.name}")
                    self.current_player_pokemon = chosen_pokemon
                    return chosen_pokemon  # 返回选择的 Pokemon
                else:
                    print(f"{chosen_pokemon.name} 被击败了！选择一只其他宝可梦！")
            else:
                print("不合法的输入，请重新选择")

    def computer_choose_pokemon(self):
        # 电脑随机选择一个存活的 Pokemon
        available_pokemon = [p for p in self.computer_team if p.alive is True]
        chosen_pokemon = random.choice(available_pokemon)
        print(f"你的对手选择了 {chosen_pokemon}")
        self.current_computer_pokemon = chosen_pokemon
        return chosen_pokemon  # 返回选择的 Pokemon

    def game_finished(self):
        # 游戏结束
        sys.exit()

    def check_game_status(self):
        # 检查游戏状态，判断玩家或电脑是否失败
        is_player_fail = all(pokemon.alive is False for pokemon in self.player_team)
        is_computer_fail = all(pokemon.alive is False for pokemon in self.computer_team)
        if is_player_fail and is_computer_fail:
            print("你和对手的所有宝可梦都已被击败，游戏平局！")
            self.game_finished()
        elif not is_player_fail and is_computer_fail:
            print("对手的所有宝可梦都已被击败，你赢了！")
            self.game_finished()
        elif is_player_fail and not is_computer_fail:
            print("你的所有宝可梦都已被击败，你输了！")
            self.game_finished()

        if self.current_player_pokemon and not self.current_player_pokemon.alive:
            self.player_choose_pokemon()
        if self.current_computer_pokemon and not self.current_computer_pokemon.alive:
            self.computer_choose_pokemon()

    def player_use_skills(self):
        # 玩家选择技能
        if self.current_player_pokemon is None:
            return

        if not self.current_player_pokemon.can_act():
            return
        
        print("选择你的宝可梦要使用的技能：")
        skills = self.current_player_pokemon.skills
        for i, skill in enumerate(skills, 1):
            print(f"{i}: {skill}")
        while True: # AI 提醒：输入错误会浪费行动机会
            choice = input("请输入编号选择要使用的技能：")
            if valid_choice(choice, len(skills)):
                player_skill = self.current_player_pokemon.skills[int(choice) - 1]
                self.current_player_pokemon.use_skill(
                    player_skill, self.current_computer_pokemon
                )
                break
            else:
                print("不合法的输入，请选择有效的技能")

    def computer_use_skills(self):
        # 电脑随机选择技能
        if self.current_computer_pokemon is None:
            return

        if not self.current_computer_pokemon.can_act():
            return
        
        computer_skill = random.choice(self.current_computer_pokemon.skills)
        self.current_computer_pokemon.use_skill(
            computer_skill, self.current_player_pokemon
        )

    def battle_round_begin(self):
        
        if self.current_player_pokemon is None or self.current_computer_pokemon is None:
            return

        self.turn += 1
        print(f"\n========== 第 {self.turn} 回合 ==========")
        self.current_player_pokemon.begin()
        self.current_player_pokemon.apply_status_effect()
        self.current_computer_pokemon.begin()
        self.current_computer_pokemon.apply_status_effect()

        self.check_game_status()

    def battle_round(self):
        player = self.current_player_pokemon
        computer = self.current_computer_pokemon

        if player is None or computer is None:
            return

        
        # 回合进行
        print(
            f"\n{player.name} vs {computer.name}"
        )

        actions = deque([
            (player, False),
            (computer, False)
        ])
        while actions and player.alive and computer.alive:
            actor, is_extra = actions.popleft()

            opponent = computer if actor is player else player

            action_name = "额外行动" if is_extra else "行动"
            actor_name = "玩家" if actor is player else "电脑"

            print(f"\n【{actor_name}{action_name}】")

            if not actor.can_act():
                continue

            if not actor.release_skill(opponent):
                if actor is player:
                    self.player_use_skills()
                else:
                    self.computer_use_skills()

            for p in (player, computer):
                while p.extra_action > 0:
                    actions.appendleft((p, True))
                    p.extra_action -= 1

        self.check_game_status()

    def run(self):
        # 游戏主循环
        self.player_choose_pokemon_team(self.all_pokemon)
        self.computer_choose_pokemon_team(self.computer_pokemon)

        print("选择你准备用于出战的第一只宝可梦")
        self.current_player_pokemon = self.player_choose_pokemon()
        self.current_computer_pokemon = self.computer_choose_pokemon()

        while True:
            self.battle_round_begin()
            self.battle_round()


if __name__ == "__main__":
    pokemon1 = pokemon.Bulbasaur()
    pokemon2 = pokemon.Pikachu()
    pokemon3 = pokemon.Charmander()
    pokemon4 = pokemon.Squirtle()
    pokemon5 = pokemon.Deepseek()
    all_pokemon = [pokemon1, pokemon2, pokemon3, pokemon4, pokemon5]
    computer_pokemon = [pokemon1, pokemon2, pokemon3, pokemon4]
    play = Play(all_pokemon,computer_pokemon)
    play.run()
