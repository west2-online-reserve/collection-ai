"""宝可梦的基类、属性类和具体宝可梦。

继承关系：
    Pokemon
    ├── GrassPokemon    ── Bulbasaur
    ├── FirePokemon     ── Charmander
    ├── WaterPokemon    ── Squirtle
    ├── ElectricPokemon ── Pikachu
    └── NormalPokemon   ── Eevee
"""

import random

import skills
from effects import Effect
from skills import Skill

# 键是攻击方属性，值是它能克制的属性。
# 例如草既能克水，也能克电；只被火克制。
TYPE_ADVANTAGE = {
    "草": ["水", "电"],
    "水": ["火"],
    "火": ["草"],
    "电": ["水"],
}


class Pokemon:
    name: str
    type: str

    def __init__(self, hp: int, attack: int, defense: int, dodge_rate: float) -> None:
        self.max_hp = hp
        self.hp = hp
        self.attack = attack
        self.defense = defense
        self.dodge_rate = dodge_rate
        self.alive = True

        self.statuses: list[Effect] = []
        self.shield = False
        self.charging_skill: Skill | None = None
        self.countering = False
        self.attack_stacks = 0

        self.skills = self.initialize_skills()

    def initialize_skills(self) -> list[Skill]:
        """由具体宝可梦实现，返回它的两个技能。"""
        raise NotImplementedError

    # ------------------------------------------------------------ 伤害和回复

    def current_attack(self) -> float:
        """火属性叠加攻击力以后的实际攻击力。"""
        return self.attack * (1 + 0.1 * self.attack_stacks)

    def heal(self, amount: int, reason: str = "回复") -> int:
        """回复 HP，返回实际回复量。"""
        if not self.alive or amount <= 0:
            return 0

        healed = min(amount, self.max_hp - self.hp)
        self.hp += healed

        if healed > 0:
            print(
                f"{self.name} 因「{reason}」回复了 {healed} 点 HP！"
                f"剩余 HP：{self.hp}/{self.max_hp}"
            )
        return healed

    def take_fixed_damage(self, damage: int, reason: str) -> int:
        """中毒、灼伤、寄生种子这类不计算防御的伤害。"""
        if not self.alive:
            return 0

        actual = min(damage, self.hp)
        self.hp -= actual
        print(
            f"{self.name} 因「{reason}」损失了 {actual} 点 HP！"
            f"剩余 HP：{self.hp}/{self.max_hp}"
        )

        if self.hp <= 0:
            self.hp = 0
            self.alive = False
            print(f"{self.name} 倒下了！")
        return actual

    def modify_incoming_damage(self, damage: int) -> int:
        """属性被动修改伤害；普通属性不改。"""
        return damage

    def take_damage(self, damage: int) -> int:
        """受到一次攻击伤害，返回实际损失的生命值。"""
        if not self.alive:
            return 0

        damage = self.modify_incoming_damage(damage)

        if self.shield:
            self.shield = False
            damage = max(1, damage // 2)
            print(f"{self.name} 的护盾抵挡了一半伤害！")

        actual = min(max(1, damage), self.hp)
        self.hp -= actual
        print(
            f"{self.name} 受到了 {actual} 点伤害！"
            f"剩余 HP：{self.hp}/{self.max_hp}"
        )

        if self.hp <= 0:
            self.hp = 0
            self.alive = False
            print(f"{self.name} 倒下了！")
        return actual

    # ------------------------------------------------------------ 攻击

    def use_skill(self, skill: Skill, opponent: "Pokemon") -> None:
        """使用一个技能。"""
        if not self.alive or not opponent.alive:
            return

        print(f"\n{self.name} 使用了「{skill.name}」！")
        skill.execute(self, opponent)

    def type_effectiveness(self, opponent: "Pokemon") -> float:
        """返回属性倍率：2 倍、0.5 倍或 1 倍。"""
        if opponent.type in TYPE_ADVANTAGE.get(self.type, []):
            return 2.0
        if self.type in TYPE_ADVANTAGE.get(opponent.type, []):
            return 0.5
        return 1.0

    def attack_opponent(
        self,
        opponent: "Pokemon",
        power: float,
        skill_name: str,
        dodge_bonus: float = 0.0,
    ) -> bool:
        """进行一次攻击，打中返回 True，被闪避返回 False。"""
        if not self.alive or not opponent.alive:
            return False

        dodge_rate = min(0.9, opponent.dodge_rate + dodge_bonus)
        if random.random() < dodge_rate:
            print(f"{opponent.name} 闪开了「{skill_name}」！")
            opponent.on_dodge(self)
            return False

        damage = self.current_attack() * power - opponent.defense
        if damage < 1:
            damage = 1

        effectiveness = self.type_effectiveness(opponent)
        if effectiveness > 1:
            print("效果拔群！")
        elif effectiveness < 1:
            print("效果不太好……")

        damage = int(damage * effectiveness)
        actual = opponent.take_damage(damage)

        if actual > 0:
            self.on_damage_dealt()
        return True

    def on_damage_dealt(self) -> None:
        """造成伤害后的被动，由子类覆盖。"""
        pass

    def on_dodge(self, attacker: "Pokemon") -> None:
        """成功闪避后的被动，由子类覆盖。"""
        pass

    # ------------------------------------------------------------ 状态

    def add_status(self, status: Effect) -> None:
        """添加状态；如果已经有同名状态，就刷新它的持续时间。"""
        if not self.alive:
            return

        for old_status in self.statuses:
            if old_status.name == status.name:
                old_status.duration = status.duration
                old_status.just_applied = True
                print(f"{self.name} 的「{status.name}」状态被刷新了！")
                return

        self.statuses.append(status)
        print(f"{self.name} 陷入了「{status.name}」状态！")

    def apply_statuses(self) -> None:
        """回合结束时结算状态伤害，并减少状态持续回合。"""
        if not self.alive:
            return

        for status in self.statuses[:]:
            if status.just_applied:
                status.just_applied = False
                continue

            status.apply(self)
            status.decrease_duration()

            if status.duration <= 0:
                print(f"{self.name} 的「{status.name}」状态解除了。")
                self.statuses.remove(status)

            if not self.alive:
                break

    def has_paralysis(self) -> bool:
        """判断这只宝可梦是否处于麻痹状态。"""
        for status in self.statuses:
            if status.name == "麻痹":
                return True
        return False

    def end_round(self) -> None:
        """回合结束时的被动，由属性类覆盖。"""
        pass

    def status_text(self) -> str:
        """返回一段简短的状态文字，方便在终端显示。"""
        names = [status.name for status in self.statuses]

        if self.shield:
            names.append("护盾")
        if self.charging_skill is not None:
            names.append("蓄力中")
        if self.attack_stacks > 0:
            names.append(f"攻击+{self.attack_stacks * 10}%")

        if names:
            return "、".join(names)
        return "正常"

    def __str__(self) -> str:
        return f"{self.name}（{self.type}属性）"


# ============================================================ 属性类


class GrassPokemon(Pokemon):
    type = "草"

    def end_round(self) -> None:
        """草属性：每回合恢复 10% 最大 HP。"""
        if self.alive and self.hp < self.max_hp:
            self.heal(max(1, self.max_hp // 10), "草属性被动")


class FirePokemon(Pokemon):
    type = "火"

    def on_damage_dealt(self) -> None:
        """火属性：造成伤害后攻击力提高 10%，最多叠加 4 次。"""
        if self.attack_stacks < 4:
            self.attack_stacks += 1
            print(
                f"{self.name} 的攻击力提高了！"
                f"当前攻击加成：{self.attack_stacks * 10}%"
            )


class WaterPokemon(Pokemon):
    type = "水"

    def modify_incoming_damage(self, damage: int) -> int:
        """水属性：受到伤害时有 50% 概率减少 30% 伤害。"""
        if damage > 0 and random.random() < 0.5:
            reduced = max(1, int(damage * 0.7))
            print(f"{self.name} 的水属性被动发动，减免了部分伤害！")
            return reduced
        return damage


class ElectricPokemon(Pokemon):
    type = "电"

    def on_dodge(self, attacker: "Pokemon") -> None:
        """电属性：成功闪避后，立即用第一个技能还击。"""
        if self.countering or attacker.countering or not attacker.alive:
            return

        self.countering = True
        print(f"{self.name} 利用静电立刻还击！")
        self.skills[0].execute(self, attacker)
        self.countering = False


class NormalPokemon(Pokemon):
    type = "一般"


# ============================================================ 具体宝可梦


class Pikachu(ElectricPokemon):
    name = "皮卡丘"

    def __init__(self) -> None:
        super().__init__(80, 35, 5, 0.30)

    def initialize_skills(self) -> list[Skill]:
        return [skills.Thunderbolt(), skills.QuickAttack()]


class Bulbasaur(GrassPokemon):
    name = "妙蛙种子"

    def __init__(self) -> None:
        super().__init__(100, 35, 10, 0.10)

    def initialize_skills(self) -> list[Skill]:
        return [skills.SeedBomb(), skills.ParasiticSeeds()]


class Squirtle(WaterPokemon):
    name = "杰尼龟"

    def __init__(self) -> None:
        super().__init__(80, 25, 20, 0.20)

    def initialize_skills(self) -> list[Skill]:
        return [skills.AquaJet(), skills.Shield()]


class Charmander(FirePokemon):
    name = "小火龙"

    def __init__(self) -> None:
        super().__init__(80, 35, 15, 0.10)

    def initialize_skills(self) -> list[Skill]:
        return [skills.Ember(), skills.FlameCharge()]


class Eevee(NormalPokemon):
    name = "伊布"

    def __init__(self) -> None:
        super().__init__(85, 30, 10, 0.15)

    def initialize_skills(self) -> list[Skill]:
        return [skills.Tackle(), skills.Bite()]


ALL_POKEMON = [Pikachu, Bulbasaur, Squirtle, Charmander, Eevee]
