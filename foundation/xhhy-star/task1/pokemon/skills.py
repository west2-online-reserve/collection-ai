import random

class Skill:
    def __init__(self, name: str, power: float, skill_type: str, effect: str | None = None, effect_chance: float = 0.0) -> None:
        self.name: str = name
        self.power: float = power #威力倍率，1.0为100%攻击力
        self.skill_type: str = skill_type
        self.effect: str | None = effect
        self.effect_chance: float = effect_chance #0.1是10%概率触发特效

    def __str__(self) -> str:
        return f"{self.name}"


class Ember(Skill):
    def __init__(self) -> None:
        super().__init__("火花", 1.0, "火", "burn", 0.1)

class Flamethrower(Skill):
    def __init__(self) -> None:
        super().__init__("蓄能爆炎", 3.0, "火", "burn", 0.8) 

class AquaJet(Skill):
    def __init__(self) -> None:
        super().__init__("水枪", 1.4, "水")

class Shield(Skill):
    def __init__(self) -> None:
        super().__init__("护盾", 0.0, "水")

class SeedBomb(Skill):
    def __init__(self) -> None:
        super().__init__("种子炸弹", 1.0, "草", "poison", 0.15)

class ParasiticSeeds(Skill):
    def __init__(self) -> None:
        super().__init__("寄生种子", 0.0, "草") 

class Thunderbolt(Skill):
    def __init__(self) -> None:
        super().__init__("十万伏特", 1.4, "电", "paralyze", 0.1)

class QuickAttack(Skill):
    def __init__(self) -> None:
        super().__init__("电光一闪", 1.0, "电")