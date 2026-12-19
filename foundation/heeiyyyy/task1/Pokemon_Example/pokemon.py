from __future__ import annotations
import skills
from skills import Skill
from effects import Effect
import random 

class Pokemon:
    name: str
    type: str

    def __init__(self, hp: int, attack: int, defense: int,dodge_rate: int) -> None:
        # 初始化 Pokemon 的属性
        self.hp = hp
        self.max_hp = hp
        self.attack = attack
        self.defense = defense
        self.skills = self.initialize_skills()
        self.alive = True
        self.statuses = []
        self.dodge_rate = dodge_rate
        self.shield_turns = 0
        self.chargong = False
        self.base_attack = attack
    def initialize_skills(self):
        # 抽象方法，子类应实现具体技能初始化
        raise NotImplementedError

    def use_skill(self, skill: Skill, opponent: Pokemon):
        # 使用技能
        print(f"{self.name} uses {skill.name}")
        skill.execute(self, opponent)

    def heal_self(self, amount):
        # 为自身恢复生命值
        if not isinstance(amount, int):#判断对象是不是某个类型
            amount = int(amount)

        self.hp += amount
        if self.hp > self.max_hp:
            self.hp = self.max_hp
        print(f"{self.name} heals {amount} HP! Current HP: {self.hp}/{self.max_hp}")

    def receive_damage(self, damage):
        # 计算伤害并减去防御力，更新 HP
        if not isinstance(damage, int):
            damage = int(damage)

        damage -= self.defense
        if damage <= 0:
            print(f"{self.name}'s defense absorbed the attack!")
            return

        if self.shield_turns > 0:              # ← 护盾减半在这里
            self.shield_turns -= 1
            damage = int(damage * 0.5)
            print(f"{self.name}'s shield halved the damage!")

        self.hp -= damage
        print(
            f"{self.name} received {damage} damage! Remaining HP: {self.hp}/{self.max_hp}"
        )
        if self.hp <= 0:
            self.alive = False
            print(f"{self.name} has fainted!")

    def add_status_effect(self, effect: Effect):
        # 添加状态效果
        self.statuses.append(effect)
        #每回合重复执行并且有倒计时时挂状态

    def apply_status_effect(self):
        # 应用所有当前的状态效果，并移除持续时间结束的效果
        for status in self.statuses[:]:  # 使用切片防止列表在遍历时被修改
            status.apply(self)
            status.decrease_duration()
            if status.duration <= 0:
                print(f"{self.name}'s {status.name} effect has worn off.")
                self.statuses.remove(status)

    def type_effectiveness(self, opponent: Pokemon):
        # 计算属性克制的抽象方法，具体实现由子类提供
        raise NotImplementedError

    def begin(self):
        # 新回合开始时触发的方法
        pass

    def __str__(self) -> str:
        return f"{self.name} type: {self.type}"


# GlassPokemon 类
class GlassPokemon(Pokemon):
    type = "Glass"

    def type_effectiveness(self, opponent: Pokemon):
        # 针对敌方 Pokemon 的类型，调整效果倍率
        effectiveness = 1.0
        opponent_type = opponent.type

        if opponent_type == "Water":
            effectiveness = 2.0
        elif opponent_type == "Fire":
            effectiveness = 0.5
        return effectiveness

    def begin(self):
        # 每个回合开始时执行玻璃属性特性
        self.glass_attribute()

    def glass_attribute(self):
        # 玻璃属性特性：每回合恢复最大 HP 的 10%
        amount = self.max_hp * 0.1
        self.hp += amount
        if self.hp > self.max_hp:
            self.hp = self.max_hp
        print(
            f"{self.name} heals {amount} HP at the start of the turn! Current HP: {self.hp}/{self.max_hp}"
        )


class WaterPokemon(Pokemon):
    type = "Water"

    def type_effectiveness(self, opponent: Pokemon):
        # 针对敌方 Pokemon 的类型，调整效果倍率
        effectiveness = 1.0
        opponent_type = opponent.type

        if opponent_type == "Fire":
            effectiveness = 2.0
        elif opponent_type == "Electric":
            effectiveness = 0.5
        return effectiveness

    def receive_damage(self,damage):
        # 水性特性：收到伤害时有百分之五十免除百分之三十的伤害
        if random.andint(1,100) <= 50:
            damage = int(0.7*damage)
            print(f"{self.name} gainde a 10% damage redution")
        super().receive_damage(damage)


class FirePokemon(Pokemon):
    type = "Fire"

    def type_effectiveness(self, opponent: Pokemon):
        effectiveness = 1.0
        opponent_type = opponent.type

        if opponent_type == "Glass":
            effectiveness = 2.0
        elif opponent_type == "Water":
            effectiveness = 0.5
        return effectiveness

    def on_deal_damage(self) -> None:
        if self.attack_layers < 4:
            self.attack_layers += 1
            self.attack =int(self.base_attack * (1 + 0.1 * self.attack_layers))
            print("{self.name}'s attack rose!(layer {selff.attack_layers},attack{self.attack})")

class ElectricPokemon(Pokemon):
        type ="Electric"

        def __init__(self,hp: int,attack: int,defense: int,dodge_rate: int = 20)->None:
            super().__init__(hp,attack,defense,dodge_rate)
            self.is_countering = False

        def type_effectiveness(self, opponent) -> float:
            opponent_type = opponent.type
            if opponent_type == "Water":
                return 2.0  
            if opponent_type in ("Grass", "Glass"):  
                return 0.5  
            return 1.0

        def on_dodge(self, opponent) -> None:
        # 电属性被动：闪避成功后，立刻随机用一个技能打回去
            if self.is_countering:
                return
            self.is_countering = True
            print(f"{self.name} dodged and immediately counterattacks!")
            self.use_skill(random.choice(self.skills), opponent)
            self.is_countering = False



# Bulbasaur 类，继承自 GlassPokemon
class Bulbasaur(GlassPokemon):
    name = "Bulbasaur"

    def __init__(self, hp=100, attack=50, defense=10) -> None:
        # 初始化 Bulbasaur 的属性
        super().__init__(hp, attack, defense)

    def initialize_skills(self):
        # 初始化技能，具体技能是 SeedBomb 和 ParasiticSeeds
        return [skills.SeedBomb(damage=50), skills.ParasiticSeeds(amount=10)]


class Squirtle(WaterPokemon):
    name = "Squirtle"

    def __init__(self, hp: int = 80, attack: int = 25, defense: int = 20,dodge: int = 20) -> None:
        super().__init__(hp,attack,defense,dodge)

    def initialize_skills(self):
        return [skills.AquaJet(power=1.4), skills.Shield()]


class Charmander(FirePokemon):
    name = "Charmander"

    def __init__(self, hp: int = 80, attack: int = 35, defense: int = 15, dodge_rate: int = 10) -> None:
        super().__init__(hp, attack, defense, dodge_rate)

    def initialize_skills(self):
        return [skills.Ember(power=1.0, burn_chance=10),skills.FlameCharge(power=3.0, burn_chance=80)]


class Pikachu(ElectricPokemon):
    #皮卡丘：HP 80 / 攻击 35 / 防御 5 / 电 / 闪避 30%

    name = "Pikachu"

    def __init__(self, hp: int = 80, attack: int = 35, defense: int = 5, dodge_rate: int = 30) -> None:
        super().__init__(hp, attack, defense, dodge_rate)

    def initialize_skills(self):
        return [skills.Thunderbolt(power=1.4, paralysis_chance=10),skills.QuickAttack(power=1.0, double_chance=10)]

    
class Wartortle(WaterPokemon):

    name = "Wartortle"

    def __init__(self, hp: int = 90, attack: int = 30, defense: int = 25, dodge_rate: int = 15) -> None:
        super().__init__(hp, attack, defense, dodge_rate)

    def initialize_skills(self):
        return [skills.AquaJet(power=1.2),skills.Shield()]