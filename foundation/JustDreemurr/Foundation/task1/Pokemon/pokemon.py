from __future__ import annotations
import skills
from skills import Skill
from effects import Effect
import random

def valid_choice(choice, range):
    # 判断输入的选择是否合法
    return choice.isdigit() and 1 <= int(choice) <= range

class Pokemon:
    name: str
    type: str

    def __init__(self, hp: int, attack: int, defense: int, avoid:int) -> None:
        # 初始化 Pokemon 的属性
        self.hp = hp
        self.max_hp = hp
        self.attack = attack
        self.defense = defense
        self.avoid = avoid
        self.skills = self.initialize_skills()
        self.alive = True
        self.statuses = []
        self.extra_action = False
        self.is_paralyzed = False
        self.reduced_damage = False
        self.is_shielded = False
        self.fury = 0
        self.charging_skill = None

    def initialize_skills(self):
        # 抽象方法，子类应实现具体技能初始化
        raise NotImplementedError

    def use_skill(self, skill: Skill, opponent: Pokemon):
        if skill.requires_charge:
            self.charging_skill = skill
            print(f"{self.name} 正在蓄力{skill.name}！")
            return
        
        print(f"{self.name} 使用了 {skill.name}")
        skill.execute(self, opponent)

    def release_skill(self, opponent: Pokemon) -> bool:
        if self.charging_skill is None:
            return False

        skill = self.charging_skill
        self.charging_skill = None

        print(f"{self.name} 释放了 {skill.name}！")
        skill.execute(self, opponent)

        return True

    def heal_self(self, amount):
        # 为自身恢复生命值
        if not isinstance(amount, int):
            amount = int(amount)

        self.hp += amount
        if self.hp > self.max_hp:
            self.hp = self.max_hp
        print(f"{self.name} 恢复了 {amount} 点 HP！当前 HP：{self.hp}/{self.max_hp}")

    def receive_damage(self, damage: int | float, opponent: Pokemon | None) -> bool:
        # 计算伤害并减去防御力，更新 HP
        if not isinstance(damage, int):
            damage = int(damage)

        # 中毒和烧伤等持续伤害没有攻击者。
        if opponent is not None:
            self.defended_damage(opponent)
            self.fury_attack(opponent)
            damage *= 1 + (0.1 * opponent.fury)
            damage *= opponent.type_effectiveness(self)

        if self.reduced_damage:
            damage *= 0.7
            self.reduced_damage = False

        if self.is_shielded:
            damage *= 0.5
            self.reduced_damage = False
        
        damage -= self.defense

        if damage <= 0:
            print(f"{self.name} 的防御抵消了这次攻击！")
            return True

        if random.randint(1,100) <= self.avoid:
            print(f"{self.name} 回避了这次攻击！")
            if opponent is not None:
                self.dodged_damage(opponent)
            return False

        damage = int(damage)

        self.hp -= damage
        print(
            f"{self.name} 受到了 {damage} 点伤害！剩余 HP：{self.hp}/{self.max_hp}"
        )
        if self.hp <= 0:
            self.alive = False
            print(f"{self.name} 被击败了！")
        return True

    def add_status_effect(self, effect: Effect):
        # 添加状态效果
        self.statuses.append(effect)

    def apply_status_effect(self):
        # 应用所有当前的状态效果，并移除持续时间结束的效果
        for status in self.statuses[:]:  # 使用切片防止列表在遍历时被修改
            status.apply(self)
            status.decrease_duration()
            if status.duration <= 0:
                print(f"{self.name} 的 {status.name} 效果消失了。")
                self.statuses.remove(status)

    def type_effectiveness(self, opponent: Pokemon):
        # 计算属性克制的抽象方法，具体实现由子类提供
        raise NotImplementedError

    def begin(self):
        # 新回合开始时触发的方法
        pass

    def dodged_damage(self, opponent: Pokemon) -> None:
        pass

    def defended_damage(self, opponent: Pokemon) -> None:
        pass

    def fury_attack(self, opponent: Pokemon) -> None:
        pass

    def __str__(self) -> str:
        return f"{self.name}（属性：{self.type}）"

    def can_act(self) -> bool:
        if not self.alive:
            return False

        if self.is_paralyzed:
            print(f"{self.name} 因麻痹无法行动！")
            self.is_paralyzed = False
            return False

        return True


# GlassPokemon 类
class GrassPokemon(Pokemon):
    type = "草"

    def type_effectiveness(self, opponent: Pokemon):
        # 针对敌方 Pokemon 的类型，调整效果倍率
        effectiveness = 1.0
        opponent_type = opponent.type

        if opponent_type == "水":
            effectiveness = 2.0
        elif opponent_type == "火":
            effectiveness = 0.5
        return effectiveness

    def begin(self):
        # 每个回合开始时执行玻璃属性特性
        self.grass_attribute()

    def grass_attribute(self):
        # 草属性特性：每回合恢复最大 HP 的 10%
        amount = min(self.max_hp * 0.1, self.max_hp - self.hp)
        self.hp += amount
        if self.hp > self.max_hp:
            self.hp = self.max_hp
        print(
            f"{self.name} 在回合开始时恢复了 {amount} 点 HP！当前 HP：{self.hp}/{self.max_hp}"
        )

class ThunderPokemon(Pokemon):
    type = "电"

    def type_effectiveness(self, opponent: Pokemon):
        # 针对敌方 Pokemon 的类型，调整效果倍率
        effectiveness = 1.0
        opponent_type = opponent.type

        if opponent_type == "水":
            effectiveness = 2.0
        elif opponent_type == "草":
            effectiveness = 0.5
        return effectiveness   

    def dodged_damage(self, opponent):
        if opponent is None:
            return

        print(f"{self.name} 获得了额外的一次行动！")
        self.extra_action = True

class WaterPokemon(Pokemon):
    type = "水"

    def type_effectiveness(self, opponent: Pokemon):
        # 针对敌方 Pokemon 的类型，调整效果倍率
        effectiveness = 1.0
        opponent_type = opponent.type

        if opponent_type == "火":
            effectiveness = 2.0
        elif opponent_type == "电":
            effectiveness = 0.5
        return effectiveness   

    def defended_damage(self, opponent):
        if opponent is None:
            return

        if random.randint(1, 100) <= 50:
            print(f"{self.name} 弹开了部分伤害！")
            self.reduced_damage = True

class FirePokemon(Pokemon):
    type = "火"

    def type_effectiveness(self, opponent: Pokemon):
        # 针对敌方 Pokemon 的类型，调整效果倍率
        effectiveness = 1.0
        opponent_type = opponent.type

        if opponent_type == "草":
            effectiveness = 2.0
        elif opponent_type == "水":
            effectiveness = 0.5
        return effectiveness   

    def fury_attack(self, opponent):
        if opponent is None:
            return

        self.fury += 1



# Bulbasaur 类，继承自 GlassPokemon ps：纪念：glass,grass 不分之人
class Bulbasaur(GrassPokemon):
    name = "妙蛙种子"

    def __init__(self, hp=100, attack=50, defense=10, avoid=10) -> None:
        # 初始化 Bulbasaur 的属性
        super().__init__(hp, attack, defense, avoid)

    def initialize_skills(self):
        # 初始化技能，具体技能是 SeedBomb 和 ParasiticSeeds
        return [skills.SeedBomb(damage=self.attack), skills.ParasiticSeeds(amount=10)]

class Pikachu(ThunderPokemon):
    name = "皮卡丘"

    def __init__(self, hp=80, attack=35, defense=5, avoid=30) -> None:
        super().__init__(hp, attack, defense, avoid)

    def initialize_skills(self):
        return [skills.Thunderbolt(damage=int(self.attack * 1.4)), skills.QuickAttack(damage=self.attack)]

class Squirtle(WaterPokemon):
    name = "杰尼龟"

    def __init__(self, hp=80, attack=25, defense=20, avoid=20) -> None:
        super().__init__(hp, attack, defense, avoid)

    def initialize_skills(self):
        return [skills.AquaJet(damage=self.attack), skills.Shield()]

class Charmander(FirePokemon):
    name = "小火龙"

    def __init__(self, hp=80, attack=35, defense=15, avoid=10) -> None:
        super().__init__(hp, attack, defense, avoid)

    def initialize_skills(self):
        return [skills.Ember(damage=self.attack), skills.FlameCharge(damage=3*self.attack)]

class Deepseek(WaterPokemon):
    name = "大肥鱼"

    def __init__(self, hp=80, attack=1, defense=100, avoid=50) -> None:
        super().__init__(hp, attack, defense, avoid)

    def initialize_skills(self):
        return [skills.errors(), skills.riceattack(damage=1)]

