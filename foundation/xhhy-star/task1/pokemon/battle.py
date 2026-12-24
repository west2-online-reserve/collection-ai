import random

from skills import Skill
from pokemons import FirePokemon, Pokemon

TYPE_CHART: dict[str, dict[str, float]] = {"火": {"草": 2.0, "水": 0.5, "火": 0.5},
             "水": {"火": 2.0, "草": 0.5, "水": 0.5, "电": 0.5},
             "草": {"水": 2.0, "火": 0.5, "草": 0.5, "电": 2.0},
             "电": {"水": 2.0, "草": 0.5, "电": 0.5}}

def calculate_damage(attacker: Pokemon, defender: Pokemon, skill: Skill) -> int:
    base_damage = attacker.attack * skill.power
    damage = base_damage - defender.defense

    if damage < 1:
        damage = 1


    multiplier = TYPE_CHART.get(skill.skill_type, {}).get(defender.type, 1.0)
    damage = int(damage * multiplier)

    if multiplier > 1.0:
        print("效果拔群！(伤害翻倍)")
    elif multiplier < 1.0:
        print("效果不佳...(伤害减半)")

    return damage

    


def apply_effect(target: Pokemon, skill: Skill) -> None:
    if target.is_fainted() or not skill.effect_chance:
        return

    if random.random() >= skill.effect_chance:
        return

    if skill.effect == "burn":
        target.burn_turns = 2
        print(f"{target.name}陷入了烧伤状态！")

    elif skill.effect == "poison":
        target.poison_turns = 99
        print(f"{target.name}陷入了中毒状态！")

    elif skill.effect == "paralyze":
        target.paralyzed_turns = 1
        print(f"{target.name}陷入了麻痹状态！")


def attack_once(
    attacker: Pokemon,
    defender: Pokemon,
    skill: Skill,
    allow_counter: bool = True
) -> bool:

    if attacker.is_fainted() or defender.is_fainted():
        return False

    # 计算闪避率
    evade = defender.evade

    if skill.name == "蓄能爆炎":
        evade = min(1.0, evade + 0.2)

    if random.random() < evade:
        print(f"{defender.name} 成功闪避了攻击！")

        # 电系被动
        if (
            allow_counter
            and defender.type == "电"
            and defender.paralyzed_turns == 0
        ):
            print(f"{defender.name} 触发电系被动，发起反击！")

            counter_skill = random.choice(defender.skills)

            use_skill(
                defender,
                attacker,
                counter_skill,
                allow_counter=False
            )

        return False

    # 寄生种子
    if skill.name == "寄生种子":
        defender.seed_turns = 3
        defender.seed_source = attacker
        print(f"{defender.name} 被植入了寄生种子！")
        return True

    # 正常伤害
    damage = calculate_damage(attacker, defender, skill)

    # 护盾减伤
    if defender.shield_turns == 1:
        damage = int(damage * 0.5)
        print(f"{defender.name} 的护盾减少了伤害！")

    old_hp = defender.hp
    defender.take_damage(damage)

    # 火系被动
    if isinstance(attacker, FirePokemon) and defender.hp < old_hp:
        attacker.trigger_fire_passive()

    # 技能附加状态
    apply_effect(defender, skill)

    return True


def use_skill(
    attacker: Pokemon,
    defender: Pokemon,
    skill: Skill,
    allow_counter: bool = True
) -> None:

    if attacker.is_fainted() or defender.is_fainted():
        return

    print(f"\n{attacker.name} 使用了 {skill.name}！")

    # 护盾：下一回合生效
    if skill.name == "护盾":
        attacker.shield_turns = 2
        print(f"{attacker.name} 撑起了护盾！")
        return

    # 蓄能爆炎
    if skill.name == "蓄能爆炎":

        if not attacker.is_charging:
            attacker.is_charging = True
            print(f"{attacker.name} 正在蓄力...")
            return

        attacker.is_charging = False
        print(f"{attacker.name} 释放了蓄能爆炎！")

    hit = attack_once(
        attacker, defender, skill, allow_counter
    )

    # 电光一闪：10% 概率触发第二次攻击
    if (
        skill.name == "电光一闪"
        and hit
        and not attacker.is_fainted()
        and not defender.is_fainted()
    ):
        if random.random() < 0.1:
            print(f"{attacker.name} 触发了第二次攻击！")
            attack_once(
                attacker, defender, skill, allow_counter
            )


def settle_seed(target: Pokemon) -> None:
    source = target.seed_source

    if (
        target.seed_turns <= 0
        or target.is_fainted()
        or source is None
        or source.is_fainted()
    ):
        return

    loss = min(target.hp, int(target.max_hp * 0.1))

    target.hp -= loss
    source.hp = min(source.max_hp, source.hp + loss)

    target.seed_turns -= 1

    print(f"{target.name} 被寄生种子吸取了 {loss} HP！")

    if target.seed_turns == 0:
        target.seed_source = None


def choose_player_skill(pokemon: Pokemon) -> Skill:
    # 正在蓄力时，直接释放蓄力技能
    if pokemon.is_charging:
        return next(
            skill for skill in pokemon.skills
            if skill.name == "蓄能爆炎"
        )

    print(f"\n{pokemon.name} 的技能：")

    for i, skill in enumerate(pokemon.skills):
        print(f"{i + 1}. {skill.name}")

    try:
        choice = int(input("选择技能编号："))

        if 1 <= choice <= len(pokemon.skills):
            return pokemon.skills[choice - 1]

    except ValueError:
        pass

    print("输入无效，默认使用第一个技能！")
    return pokemon.skills[0]


def choose_enemy_skill(pokemon: Pokemon) -> Skill:
    if pokemon.is_charging:
        return next(
            skill for skill in pokemon.skills
            if skill.name == "蓄能爆炎"
        )

    return random.choice(pokemon.skills)


def start_battle(
    player_team: list[Pokemon],
    enemy_team: list[Pokemon]
) -> None:

    if not player_team or not enemy_team:
        print("队伍不能为空！")
        return

    player_team = player_team.copy()
    enemy_team = enemy_team.copy()

    # 选择首发宝可梦
    if len(player_team) > 1:
        print("\n请选择首发宝可梦：")

        for i, pokemon in enumerate(player_team):
            print(f"{i + 1}. {pokemon.name}")

        try:
            choice = int(input("请选择："))

            if 1 <= choice <= len(player_team):
                first = player_team.pop(choice - 1)
                player_team.insert(0, first)

        except ValueError:
            print("输入无效，默认选择第一只！")

    if len(enemy_team) > 1:
        first = enemy_team.pop(
            random.randrange(len(enemy_team))
        )
        enemy_team.insert(0, first)

    player_idx = 0
    enemy_idx = 0

    print("\n=== 战斗开始！===")

    while True:
        player_pokemon = player_team[player_idx]
        enemy_pokemon = enemy_team[enemy_idx]

        print(
            f"\n=== 当前出战："
            f"{player_pokemon.name} VS {enemy_pokemon.name} ==="
        )

        # 玩家回合
        if player_pokemon.paralyzed_turns > 0:
            print(f"{player_pokemon.name} 因麻痹无法行动！")
            player_pokemon.paralyzed_turns -= 1

        else:
            selected_skill = choose_player_skill(player_pokemon)

            use_skill(
                player_pokemon,
                enemy_pokemon,
                selected_skill
            )

        # 电脑回合
        if (
            not player_pokemon.is_fainted()
            and not enemy_pokemon.is_fainted()
        ):
            if enemy_pokemon.paralyzed_turns > 0:
                print(f"{enemy_pokemon.name} 因麻痹无法行动！")
                enemy_pokemon.paralyzed_turns -= 1

            else:
                enemy_skill = choose_enemy_skill(enemy_pokemon)

                use_skill(
                    enemy_pokemon,
                    player_pokemon,
                    enemy_skill
                )

        # 回合结束结算
        print("\n--- 回合结束结算 ---")

        if not player_pokemon.is_fainted():
            player_pokemon.turn_end_effect()

        if not enemy_pokemon.is_fainted():
            enemy_pokemon.turn_end_effect()

        settle_seed(player_pokemon)
        settle_seed(enemy_pokemon)

        # 护盾持续时间更新
        for pokemon in (player_pokemon, enemy_pokemon):
            if pokemon.shield_turns > 0:
                pokemon.shield_turns -= 1

        # 队伍轮换
        if player_pokemon.is_fainted():
            print(f"{player_pokemon.name} 倒下了！")
            player_idx += 1

        if enemy_pokemon.is_fainted():
            print(f"{enemy_pokemon.name} 倒下了！")
            enemy_idx += 1

        # 胜负判定
        player_lost = player_idx >= len(player_team)
        enemy_lost = enemy_idx >= len(enemy_team)

        if player_lost and enemy_lost:
            print("\n双方宝可梦全部倒下！平局！")
            break

        elif player_lost:
            print("\n你的宝可梦全部倒下！你输了！")
            break

        elif enemy_lost:
            print("\n电脑的宝可梦全部倒下！你赢了！")
            break

        if player_pokemon.is_fainted():
            print(f"你派出了 {player_team[player_idx].name}！")

        if enemy_pokemon.is_fainted():
            print(f"电脑派出了 {enemy_team[enemy_idx].name}！")
