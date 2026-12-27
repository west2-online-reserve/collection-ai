"""宝可梦的技能。

每个技能类都实现 execute()，具体伤害和闪避由 Pokemon.attack_opponent() 处理。
"""

import random
from typing import TYPE_CHECKING

import effects

if TYPE_CHECKING:
    from pokemon import Pokemon


class Skill:
    name = "技能"

    def execute(self, user: "Pokemon", opponent: "Pokemon") -> None:
        raise NotImplementedError

    def __str__(self) -> str:
        return self.name


class Thunderbolt(Skill):
    name = "十万伏特"

    def execute(self, user: "Pokemon", opponent: "Pokemon") -> None:
        hit = user.attack_opponent(opponent, 1.4, self.name)

        # 只有打中以后才有机会让对手麻痹。
        if hit and opponent.alive and random.randint(1, 100) <= 10:
            opponent.add_status(effects.ParalysisEffect())


class QuickAttack(Skill):
    name = "电光一闪"

    def execute(self, user: "Pokemon", opponent: "Pokemon") -> None:
        hit = user.attack_opponent(opponent, 1.0, self.name)

        if hit and opponent.alive and random.randint(1, 100) <= 10:
            print(f"{user.name} 触发了连续攻击！")
            user.attack_opponent(opponent, 1.0, self.name)


class SeedBomb(Skill):
    name = "种子炸弹"

    def execute(self, user: "Pokemon", opponent: "Pokemon") -> None:
        hit = user.attack_opponent(opponent, 1.3, self.name)

        if hit and opponent.alive and random.randint(1, 100) <= 15:
            opponent.add_status(effects.PoisonEffect())


class ParasiticSeeds(Skill):
    name = "寄生种子"

    def execute(self, user: "Pokemon", opponent: "Pokemon") -> None:
        print(f"{user.name} 向 {opponent.name} 播种了寄生种子！")
        opponent.add_status(effects.LeechEffect(user))


class AquaJet(Skill):
    name = "水枪"

    def execute(self, user: "Pokemon", opponent: "Pokemon") -> None:
        user.attack_opponent(opponent, 1.4, self.name)


class Shield(Skill):
    name = "护盾"

    def execute(self, user: "Pokemon", opponent: "Pokemon") -> None:
        user.shield = True
        print(f"{user.name} 用护盾保护了自己，下一次受到的伤害减半。")


class Ember(Skill):
    name = "火花"

    def execute(self, user: "Pokemon", opponent: "Pokemon") -> None:
        hit = user.attack_opponent(opponent, 1.0, self.name)

        if hit and opponent.alive and random.randint(1, 100) <= 10:
            opponent.add_status(effects.BurnEffect())


class FlameCharge(Skill):
    name = "蓄能爆炎"

    def execute(self, user: "Pokemon", opponent: "Pokemon") -> None:
        # 第一次使用只蓄力，下个回合自动释放。
        if user.charging_skill is not self:
            user.charging_skill = self
            print(f"{user.name} 开始蓄力，下个回合释放「{self.name}」！")
            return

        user.charging_skill = None
        print(f"{user.name} 放出了蓄力已久的「{self.name}」！")
        # 释放时对手的闪避率增加 20%。
        hit = user.attack_opponent(opponent, 3.0, self.name, 0.20)

        if hit and opponent.alive and random.randint(1, 100) <= 80:
            opponent.add_status(effects.BurnEffect())


class Tackle(Skill):
    name = "撞击"

    def execute(self, user: "Pokemon", opponent: "Pokemon") -> None:
        user.attack_opponent(opponent, 1.0, self.name)


class Bite(Skill):
    name = "咬住"

    def execute(self, user: "Pokemon", opponent: "Pokemon") -> None:
        user.attack_opponent(opponent, 1.2, self.name)
