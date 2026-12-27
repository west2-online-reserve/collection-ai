"""异常状态和持续效果。

Effect 是父类，其他效果继承它并实现 apply()。
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pokemon import Pokemon


class Effect:
    name = "状态"

    def __init__(self, duration: int) -> None:
        self.duration = duration
        # 新加上的状态在当回合结束时先不扣血、不减回合。
        self.just_applied = True

    def apply(self, pokemon: "Pokemon") -> None:
        raise NotImplementedError

    def decrease_duration(self) -> None:
        self.duration -= 1


class PoisonEffect(Effect):
    name = "中毒"

    def __init__(self) -> None:
        super().__init__(3)

    def apply(self, pokemon: "Pokemon") -> None:
        damage = max(1, pokemon.max_hp // 10)
        pokemon.take_fixed_damage(damage, "中毒")


class BurnEffect(Effect):
    name = "灼伤"

    def __init__(self) -> None:
        super().__init__(2)

    def apply(self, pokemon: "Pokemon") -> None:
        pokemon.take_fixed_damage(10, "灼伤")


class LeechEffect(Effect):
    name = "寄生种子"

    def __init__(self, source: "Pokemon") -> None:
        super().__init__(3)
        self.source = source

    def apply(self, pokemon: "Pokemon") -> None:
        damage = max(1, pokemon.max_hp // 10)
        actual = pokemon.take_fixed_damage(damage, "寄生种子")
        if actual > 0 and self.source.alive:
            self.source.heal(actual, "寄生种子")


class ParalysisEffect(Effect):
    name = "麻痹"

    def __init__(self) -> None:
        super().__init__(2)

    def apply(self, pokemon: "Pokemon") -> None:
        # 麻痹不会扣血，能否行动由 play.py 判断。
        pass
