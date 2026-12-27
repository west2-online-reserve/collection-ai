"""宝可梦对战游戏的组队、回合流程和终端交互。"""

import random

from pokemon import ALL_POKEMON, Pokemon
from skills import Skill


class Play:
    def __init__(self) -> None:
        self.player_team: list[Pokemon] = []
        self.computer_team: list[Pokemon] = []
        self.player_active: Pokemon | None = None
        self.computer_active: Pokemon | None = None
        self.round = 0

    # ------------------------------------------------------------ 组队

    def print_pokemon_list(self, pokemon_list: list[Pokemon]) -> None:
        for index, pokemon in enumerate(pokemon_list, start=1):
            print(f"{index}. {pokemon} HP：{pokemon.hp}/{pokemon.max_hp}")

    def choose_player_team(self) -> None:
        """让玩家从 5 只宝可梦中选出 3 只，可以一次输入多个编号。"""
        candidates = [pokemon_class() for pokemon_class in ALL_POKEMON]

        print("请选择 3 只宝可梦组成你的队伍：")
        while len(self.player_team) < 3:
            self.print_pokemon_list(candidates)
            text = input("请输入编号（多个编号用空格隔开）：")

            for part in text.split():
                if len(self.player_team) == 3:
                    break

                if not part.isdigit():
                    print(f"「{part}」不是数字，请重新输入。")
                    continue

                number = int(part)
                if number < 1 or number > len(candidates):
                    print(f"没有编号为 {number} 的宝可梦。")
                    continue

                chosen = candidates[number - 1]
                if chosen in self.player_team:
                    print(f"{chosen.name} 已经在你的队伍里了。")
                    continue

                self.player_team.append(chosen)
                print(f"你选择了 {chosen.name}。")

        print("\n你的队伍是：")
        self.print_pokemon_list(self.player_team)

    def choose_computer_team(self) -> None:
        """电脑从另外一组宝可梦实例中随机选择 3 只。"""
        candidates = [pokemon_class() for pokemon_class in ALL_POKEMON]
        self.computer_team = random.sample(candidates, 3)
        print("电脑已经选好了它的队伍。")

    # ------------------------------------------------------------ 出场选择

    def choose_player_active(self) -> None:
        """选择一只还活着的宝可梦上场。"""
        while True:
            print("\n你的队伍：")
            self.print_pokemon_list(self.player_team)

            text = input("请选择要出战的宝可梦编号：")
            if not text.isdigit():
                print("请输入数字。")
                continue

            number = int(text)
            if number < 1 or number > len(self.player_team):
                print("没有这个编号。")
                continue

            chosen = self.player_team[number - 1]
            if not chosen.alive:
                print(f"{chosen.name} 已经倒下了，请选择别的宝可梦。")
                continue

            self.player_active = chosen
            print(f"你选择了 {chosen.name}！")
            return

    def choose_computer_active(self) -> None:
        """电脑随机派出一只还活着的宝可梦。"""
        alive_pokemon = [p for p in self.computer_team if p.alive]
        self.computer_active = random.choice(alive_pokemon)
        print(f"电脑选择了 {self.computer_active.name}！")

    def has_alive(self, team: list[Pokemon]) -> bool:
        """队伍里是否还有存活的宝可梦。"""
        for pokemon in team:
            if pokemon.alive:
                return True
        return False

    # ------------------------------------------------------------ 回合

    def show_active(self) -> None:
        """显示双方当前出场宝可梦的 HP 和状态。"""
        if self.player_active is None or self.computer_active is None:
            return

        for pokemon in (self.player_active, self.computer_active):
            print(
                f"{pokemon.name}  HP：{pokemon.hp}/{pokemon.max_hp}  "
                f"状态：{pokemon.status_text()}"
            )

    def choose_player_skill(self) -> Skill:
        """让玩家选择技能；如果正在蓄力，就自动使用蓄力技能。"""
        if self.player_active is None:
            raise RuntimeError("还没有选择出场的宝可梦")

        pokemon = self.player_active

        if pokemon.charging_skill is not None:
            print(f"{pokemon.name} 正在蓄力，本回合自动释放「{pokemon.charging_skill.name}」。")
            return pokemon.charging_skill

        print(f"\n{pokemon.name} 的技能：")
        for index, skill in enumerate(pokemon.skills, start=1):
            print(f"{index}. {skill}")

        while True:
            text = input("请选择一个技能：")
            if not text.isdigit():
                print("请输入数字。")
                continue

            number = int(text)
            if 1 <= number <= len(pokemon.skills):
                return pokemon.skills[number - 1]

            print("没有这个技能编号。")

    def choose_computer_skill(self) -> Skill:
        """电脑随机选择一个技能；蓄力时自动释放。"""
        if self.computer_active is None:
            raise RuntimeError("电脑还没有选择出场的宝可梦")

        pokemon = self.computer_active
        if pokemon.charging_skill is not None:
            return pokemon.charging_skill

        return random.choice(pokemon.skills)

    def can_act(self, pokemon: Pokemon) -> bool:
        """麻痹状态有 30% 概率让宝可梦无法行动。"""
        if pokemon.has_paralysis() and random.random() < 0.3:
            print(f"{pokemon.name} 因为麻痹无法行动！")
            return False
        return True

    def play_round(self) -> None:
        """进行一个完整回合。"""
        if self.player_active is None or self.computer_active is None:
            return

        player = self.player_active
        computer = self.computer_active

        self.round += 1
        print(f"\n========== 第 {self.round} 回合 ==========")
        self.show_active()

        player_skill = self.choose_player_skill()
        computer_skill = self.choose_computer_skill()

        if self.can_act(player):
            player.use_skill(player_skill, computer)

        if computer.alive and self.can_act(computer):
            computer.use_skill(computer_skill, player)

        # 回合结束：先结算中毒、灼伤、寄生种子等状态。
        for pokemon in (player, computer):
            if pokemon.alive:
                pokemon.apply_statuses()

        # 再触发草属性的回合结束回复。
        for pokemon in (player, computer):
            if pokemon.alive:
                pokemon.end_round()

    # ------------------------------------------------------------ 主循环

    def run(self) -> None:
        print("========== 宝可梦对战 ==========")
        self.choose_player_team()
        self.choose_computer_team()

        print("\n请选择你的首发宝可梦：")
        self.choose_player_active()
        self.choose_computer_active()

        while True:
            player_alive = self.has_alive(self.player_team)
            computer_alive = self.has_alive(self.computer_team)

            if not player_alive and not computer_alive:
                print("\n双方的宝可梦都倒下了，平局！")
                break

            if not player_alive:
                print("\n你的宝可梦全部倒下了，你输了……")
                break

            if not computer_alive:
                print("\n电脑的宝可梦全部倒下了，你赢了！")
                break

            if self.player_active is None or not self.player_active.alive:
                self.choose_player_active()

            if self.computer_active is None or not self.computer_active.alive:
                self.choose_computer_active()

            self.play_round()


if __name__ == "__main__":
    Play().run()
