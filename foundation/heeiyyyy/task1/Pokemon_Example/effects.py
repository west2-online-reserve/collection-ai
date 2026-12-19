from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pokemon import Pokemon


class Effect:
    name: str

    def __init__(self, duration: int) -> None:
        # 初始化效果持续时间
        self.duration = duration

    def apply(self, pokemon: "Pokemon") -> None:
        # 应用效果的抽象方法，子类需要实现
        raise NotImplementedError

    def decrease_duration(self) -> None:
        # 减少效果持续时间
        self.duration -= 1
        print(f"{self.name} effect duration decreased. Remaining: {self.duration}")


class PoisonEffect(Effect):
    name = "Poison"

    def __init__(self, damage: int = 10, duration: int = 3) -> None:
        super().__init__(duration)
        self.damage = damage

    def apply(self, pokemon: "Pokemon") -> None:
        pokemon.receive_damage(self.damage)
        print(f"{pokemon.name} takes {self.damage} poison damage!")


class HealEffect(Effect):
    name = "Heal"

    def __init__(self, amount: int, duration: int = 3) -> None:
        super().__init__(duration)
        self.amount = amount

    def apply(self, pokemon: "Pokemon") -> None:
        pokemon.heal_self(self.amount)
        print(f"{pokemon.name} heals {self.amount} HP!")


class BurnEffect(Effect):
    #灼烧：每回合受到固定伤害，持续 2 回合（伤害无视防御力）

    name = "Burn"

    def __init__(self, damage: int = 10, duration: int = 2) -> None:
        super().__init__(duration)
        self.damage = damage

    def apply(self, pokemon) -> None:
        # 直接扣血，不走 receive_damage，否则 10 点伤害会被防御力吃掉
        pokemon.hp -= self.damage
        print(f"{pokemon.name} takes {self.damage} burn damage! Remaining HP: {pokemon.hp}")
        if pokemon.hp <= 0:
            pokemon.alive = False
            print(f"{pokemon.name} has fainted!")


class ParalysisEffect(Effect):
    #麻痹：持续 2 回合，每回合有一半几率动不了（判定写在 Pokemon.use_skill 里）

    name = "Paralysis"

    def __init__(self, duration: int = 2) -> None:
        super().__init__(duration)

    def apply(self, pokemon) -> None:
        # 麻痹不需要每回合掉血，这里什么都不用做
        pass
