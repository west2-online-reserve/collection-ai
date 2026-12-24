import random
from skills import *

class Pokemon:
    type: str

    def __init__(self, name: str, hp: int, attack: int, defense: int, evade: float) -> None:
        self.name: str = name
        self.hp: int = hp
        self.max_hp: int = hp
        self.attack: int = attack
        self.defense: int = defense
        self.evade: float = evade
        self.is_charging: bool = False

        self.skills: list[Skill] = []

        self.burn_turns: int = 0
        self.poison_turns: int = 0
        self.paralyzed_turns: int = 0
        self.shield_turns: int = 0
        self.seed_turns: int = 0
        self.seed_source: Pokemon | None = None

    def __str__(self) -> str:
        return f"名字: 【{self.name}】, 当前HP: {self.hp}/{self.max_hp} "

    def take_damage(self, damage: int) -> None:
        self.hp -= damage
        if self.hp < 0:
            self.hp = 0
        print(f"{self.name}受到了{damage}点伤害!剩余HP:{self.hp}")

        if self.hp < 0:
            self.hp = 0

    def is_fainted(self) -> bool:
        return self.hp <= 0

    def turn_end_effect(self) -> None:
        if self.burn_turns > 0:
            self.hp -= 10
            self.burn_turns -= 1
            print(f"{self.name} 受到烧伤，扣除 10 HP！")
            if self.hp <= 0:
                print(f"{self.name} 已经倒下了！")
                self.hp = 0
                return
            
        if self.poison_turns > 0:
            loss = int(self.max_hp * 0.1)
            self.hp -= loss
            self.poison_turns -= 1
            print(f"{self.name} 受到中毒，扣除 {loss} HP！")

        if self.hp <= 0: 
            self.hp = 0


class FirePokemon(Pokemon):
    def __init__(self, name: str, hp: int, attack: int, defense: int, evade: float) -> None:
        super().__init__(name, hp, attack, defense, evade)
        self.type: str = "火"
        self.buff_stacks: int = 0

    def trigger_fire_passive(self) -> None:
        if self.buff_stacks < 4:
            self.buff_stacks += 1
            self.attack = int(self.attack * 1.1)
            print(f"{self.name}触发火系被动，攻击力提升 10%!(当前层数：{self.buff_stacks})")


class WaterPokemon(Pokemon):
    def __init__(self, name: str, hp: int, attack: int, defense: int, evade: float) -> None:
        super().__init__(name, hp, attack, defense, evade)
        self.type: str = "水"
    def take_damage(self, damage: int) -> None:
        if random.random() < 0.5:
            damage = int(damage * 0.7)
            print(f"{self.name}触发水系被动，减免部分伤害！")
            super().take_damage(damage)
        else:
            super().take_damage(damage)

class GrassPokemon(Pokemon):
    def __init__(self, name: str, hp: int, attack: int, defense: int, evade: float) -> None:
        super().__init__(name, hp, attack, defense, evade)
        self.type: str = "草"

    def turn_end_effect(self) -> None:
        heal = int(self.max_hp * 0.1)
        if self.hp > 0 and self.hp < self.max_hp:
            self.hp += heal
            if self.hp > self.max_hp:
                self.hp = self.max_hp
            print(f"{self.name}触发草系被动，回复了{heal}HP!")

        super().turn_end_effect()


class ElectricPokemon(Pokemon):
    def __init__(self, name: str, hp: int, attack: int, defense: int, evade: float) -> None:
        super().__init__(name, hp, attack, defense, evade)
        self.type: str = "电"

class Charmander(FirePokemon):
    def __init__(self)-> None:
        super().__init__("小火龙", 80, 35, 15, 0.1)
        self.skills = [Ember(), Flamethrower()]

class Squirtle(WaterPokemon):
    def __init__(self)-> None:
        super().__init__("杰尼龟", 80, 25, 20, 0.2)
        self.skills = [AquaJet(), Shield()]

class Bulbasaur(GrassPokemon):
    def __init__(self)-> None:
        super().__init__("妙蛙种子", 100, 35, 10, 0.1)
        self.skills = [SeedBomb(), ParasiticSeeds()]

class Pikachu(ElectricPokemon):
    def __init__(self)-> None:
        super().__init__("皮卡丘", 80, 35, 5, 0.3)
        self.skills = [Thunderbolt(), QuickAttack()]
class TideStone(WaterPokemon):
    def __init__(self) -> None:
        super().__init__("潮汐石兽", 95, 22, 22, 0.15)
        self.skills = [AquaJet(), Shield()]