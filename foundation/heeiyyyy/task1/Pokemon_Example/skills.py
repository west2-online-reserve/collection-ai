import random
from typing import TYPE_CHECKING
import effects

if TYPE_CHECKING:
    from pokemon import Pokemon


class Skill:
    name: str

    def __init__(self) -> None:
        pass

    def execute(self, user: "Pokemon", opponent: "Pokemon"):
        raise NotImplementedError

    def __str__(self) -> str:
        return f"{self.name}"


class AttackSkill(Skill):
    #攻击技能模板：子类只要给出倍率 power 就够了

    def __init__(self, power: float) -> None:
        super().__init__()
        self.power = power  # 技能倍率，1.4 表示 140% 攻击力

    def hit(self, user, opponent) -> bool:
        """结算一次攻击，返回是否命中"""
        # 第一步：闪避判定，对手按自己的闪避率躲开
        dodge_rate = getattr(opponent, "dodge_rate", 0)
        if random.randint(1, 100) <= dodge_rate:
            print(f"{opponent.name} dodged the attack!")
            # 电属性的被动：闪避后立刻反击（其他属性没有这个方法就跳过）
            on_dodge = getattr(opponent, "on_dodge", None)
            if on_dodge is not None:
                on_dodge(user)
            return False

        # 第二步：伤害 = 攻击力 × 技能倍率 × 属性克制倍率
        damage = int(user.attack * self.power * user.type_effectiveness(opponent))
        opponent.receive_damage(damage)

        # 第三步：通知攻击方「我打中了」，火属性在这里叠攻击力
        on_deal_damage = getattr(user, "on_deal_damage", None)
        if on_deal_damage is not None:
            on_deal_damage()
        return True

    def execute(self, user, opponent) -> None:
        # 默认就是一个纯伤害技能
        self.hit(user, opponent)

class SeedBomb(Skill):
    name = "Seed Bomb"

    def __init__(self, damage: int, activation_chance: int = 15) -> None:
        super().__init__()
        self.damage = damage
        self.activation_chance = activation_chance  # 确保激活几率被正确初始化

    def execute(self, user: "Pokemon", opponent: "Pokemon") -> None:
        # 造成伤害
        opponent.receive_damage(self.damage)
        print(
            f"{user.name} used {self.name}, dealing {self.damage} damage to {opponent.name}"
        )

        # 判断是否触发状态效果
        if random.randint(1, 100) <= self.activation_chance:
            opponent.add_status_effect(effects.PoisonEffect())
            print(f"{opponent.name} is poisoned by {self.name}!")
        else:
            print(f"{self.name} did not poison {opponent.name} this time.")


class ParasiticSeeds(Skill):
    name = "Parasitic Seeds"

    def __init__(self, amount: int) -> None:
        super().__init__()
        self.amount = amount

    def execute(self, user: "Pokemon", opponent: "Pokemon") -> None:
        # 给使用者添加治疗效果
        user.add_status_effect(effects.HealEffect(self.amount))
        print(f"{user.name} heals {self.amount} HP with {self.name}")

        # 给对手添加中毒效果
        opponent.add_status_effect(effects.PoisonEffect())
        print(f"{opponent.name} is poisoned by {self.name}!")



class AquaJet(AttackSkill):
    name = "Aqua Jet"

    def __init__(self, power: float = 1.4) -> None:
        super().__init__()
        
              
class Shield(Skill):
    #护盾：让使用者下一回合受到的伤害减半

    name = "Shield"

    def execute(self, user, opponent) -> None:
        # 只是给自己挂一个 buff，真正的减伤在 Pokemon.receive_damage 里做
        user.shield_turns = 1
        print(f"{user.name} raises a water shield, next damage taken is halved!")


class Thunderbolt(AttackSkill):
    #十万伏特：140% 攻击力的电属性伤害，10% 概率麻痹

    name = "Thunderbolt"

    def __init__(self, power: float = 1.4, paralysis_chance: int = 10) -> None:
        super().__init__(power)
        self.paralysis_chance = paralysis_chance

    def execute(self, user, opponent) -> None:
        if not self.hit(user, opponent):
            return
        if random.randint(1, 100) <= self.paralysis_chance:
            opponent.add_status_effect(effects.ParalysisEffect())
            print(f"{opponent.name} is paralyzed by {self.name}!")


class QuickAttack(AttackSkill):
    #电光一闪：100% 攻击力的快速攻击，10% 概率再来一次

    name = "Quick Attack"

    def __init__(self, power: float = 1.0, double_chance: int = 10) -> None:
        super().__init__(power)
        self.double_chance = double_chance

    def execute(self, user, opponent) -> None:
        if not self.hit(user, opponent):
            return
        if random.randint(1, 100) <= self.double_chance:
            print(f"{user.name} attacks a second time with {self.name}!")
            self.hit(user, opponent)


class Ember(AttackSkill):
    #火花：100% 攻击力的火属性伤害，10% 概率灼烧

    name = "Ember"

    def __init__(self, power: float = 1.0, burn_chance: int = 10) -> None:
        super().__init__(power)
        self.burn_chance = burn_chance

    def execute(self, user, opponent) -> None:
        if not self.hit(user, opponent):
            return
        if random.randint(1, 100) <= self.burn_chance:
            opponent.add_status_effect(effects.BurnEffect())
            print(f"{opponent.name} is burned by {self.name}!")


class FlameCharge(AttackSkill):
    """蓄能爆炎：需要先蓄力 1 回合，再打出 300% 攻击力的火属性伤害，80% 灼烧

    注意：蓄力那回合不造成伤害，下一回合要再选一次这个技能才会放出去；
    放出去时对手处于「面对这招」的状态，闪避率 +20%。
    """

    name = "Flame Charge"

    def __init__(self, power: float = 3.0, burn_chance: int = 80) -> None:
        super().__init__(power)
        self.burn_chance = burn_chance

    def execute(self, user, opponent) -> None:
        # 第一次使用：只蓄力，不造成伤害
        if not getattr(user, "charging", False):
            user.charging = True
            print(f"{user.name} is charging up {self.name}...")
            return

        # 第二次使用：放出大招，同时对手闪避率 +20%
        user.charging = False
        old_dodge_rate = getattr(opponent, "dodge_rate", 0)
        opponent.dodge_rate = old_dodge_rate + 20
        hit_ok = self.hit(user, opponent)
        opponent.dodge_rate = old_dodge_rate

        if hit_ok and random.randint(1, 100) <= self.burn_chance:
            opponent.add_status_effect(effects.BurnEffect())
            print(f"{opponent.name} is burned by {self.name}!")
