import random
from typing import TYPE_CHECKING
import effects

if TYPE_CHECKING:
    from pokemon import Pokemon


class Skill:
    name: str
    requires_charge = False

    def __init__(self) -> None:
        pass

    def execute(self, user: "Pokemon", opponent: "Pokemon"):
        raise NotImplementedError

    def __str__(self) -> str:
        return f"{self.name}"


class SeedBomb(Skill):
    name = "种子炸弹"

    def __init__(self, damage: int, activation_chance: int = 15) -> None:
        super().__init__()
        self.damage = damage
        self.activation_chance = activation_chance  # 确保激活几率被正确初始化

    def execute(self, user: "Pokemon", opponent: "Pokemon") -> None:
        # 造成伤害
        if not opponent.receive_damage(self.damage, user):
            return

        # 判断是否触发状态效果
        if random.randint(1, 100) <= self.activation_chance:
            opponent.add_status_effect(effects.PoisonEffect())
            print(f"{opponent.name} 因 {self.name} 中毒了！")
        else:
            print(f"这次 {self.name} 没有让 {opponent.name} 中毒。")


class ParasiticSeeds(Skill):
    name = "寄生种子"

    def __init__(self, amount: int) -> None:
        super().__init__()
        self.amount = amount

    def execute(self, user: "Pokemon", opponent: "Pokemon") -> None:
        # 给使用者添加治疗效果
        user.add_status_effect(effects.HealEffect(self.amount))
        print(f"{user.name} 通过 {self.name} 恢复了 {self.amount} 点 HP")

        # 给对手添加中毒效果
        opponent.add_status_effect(effects.PoisonEffect())
        print(f"{opponent.name} 因 {self.name} 中毒了！")
        
class Thunderbolt(Skill):
    name = "十万伏特"
    def __init__(self, damage: int, activation_chance: int = 20) -> None:
        super().__init__()
        self.damage = damage
        self.activation_chance = activation_chance

    def execute(self, user: "Pokemon", opponent: "Pokemon") -> None:

        if not opponent.receive_damage(self.damage, user):
            return

        # 判断是否触发状态效果
        if random.randint(1, 100) <= self.activation_chance:
            opponent.is_paralyzed = True
            print(f"{opponent.name} 因 {self.name} 麻痹了！")
        else:
            print(f"这次 {self.name} 没有让 {opponent.name} 麻痹。")

class QuickAttack(Skill):
    name = "快速攻击"
    def __init__(self, damage: int, activation_chance: int = 10) -> None:
        super().__init__()
        self.damage = damage
        self.activation_chance = activation_chance

    def execute(self, user: "Pokemon", opponent: "Pokemon") -> None:

        opponent.receive_damage(self.damage, user)

        # 判断是否触发状态效果
        if random.randint(1, 100) <= self.activation_chance:
            opponent.receive_damage(self.damage, user)
            print(f"{self.name} 再次对 {opponent.name} 攻击！")

class AquaJet(Skill):
    name = "水枪"
    def __init__(self, damage: int) -> None:
        super().__init__()
        self.damage = damage

    def execute(self, user: "Pokemon", opponent: "Pokemon") -> None:
        opponent.receive_damage(self.damage, user)

class Shield(Skill):
    name = "护盾"
    def __init__(self) -> None:
        super().__init__()
    
    def execute(self, user: "Pokemon", opponent: "Pokemon") -> None:
        user.is_shielded = True

class Ember(Skill):
    name = "火花"

    def __init__(self, damage: int, activation_chance: int = 10) -> None:
        super().__init__()
        self.damage = damage
        self.activation_chance = activation_chance  # 确保激活几率被正确初始化

    def execute(self, user: "Pokemon", opponent: "Pokemon") -> None:
        # 造成伤害
        if not opponent.receive_damage(self.damage, user):
            return

        # 判断是否触发状态效果
        if random.randint(1, 100) <= self.activation_chance:
            opponent.add_status_effect(effects.BurnedEffect())
            print(f"{opponent.name} 因 {self.name} 烧伤了！")
        else:
            print(f"这次 {self.name} 没有让 {opponent.name} 烧伤。")

class FlameCharge(Skill):
    name = "蓄能爆炎"
    requires_charge = True
 
    def __init__(self, damage: int, activation_chance: int = 80) -> None:
        super().__init__()
        self.damage = damage
        self.activation_chance = activation_chance  # 确保激活几率被正确初始化

    def execute(self, user: "Pokemon", opponent: "Pokemon") -> None:
        # 造成伤害
        if not opponent.receive_damage(self.damage, user):
            return

        # 判断是否触发状态效果
        if random.randint(1, 100) <= self.activation_chance:
            opponent.add_status_effect(effects.BurnedEffect())
            print(f"{opponent.name} 因 {self.name} 烧伤了！")
        else:
            print(f"这次 {self.name} 没有让 {opponent.name} 烧伤。")   

class ItWorksOnlyWithRiceError(RuntimeError):
    """这个世界是由米饭构成的..."""
    pass

class errors(Skill):
    name = "We Need Rice！"

    def __init__(self) -> None:
        super().__init__()

    def execute(self, user: "Pokemon", opponent: "Pokemon") -> None:
        raise ItWorksOnlyWithRiceError("本小姐需要更多的白米饭！")

class riceattack(Skill):
    name = "白米饭冲撞！"
    def __init__(self, damage: int) -> None:
        super().__init__()
        self.damage = damage

    def execute(self, user: "Pokemon", opponent: "Pokemon") -> None:
        # 造成伤害
        opponent.receive_damage(self.damage, user)

        opponent.is_paralyzed = True
        print(f"{opponent.name} 因 {self.name} 麻痹了！")
        
        