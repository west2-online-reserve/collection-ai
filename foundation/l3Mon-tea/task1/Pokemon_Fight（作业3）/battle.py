import random
import time
from config import TYPE
from models import Pokemon

class BattleEngine:
    def __init__(self, player, enemy):
        self.player = player
        self.enemy = enemy
    def _calculate_damage(self, attacker: Pokemon, defender: Pokemon, move) -> int:
        if move.multiplier == 0: 
            return 0 
        
        raw_damage = (attacker.current_attack * move.multiplier) - defender.defense # 基础伤害： (攻击力 * 技能倍率) - 防御力
        base_damage = max(0,raw_damage)
        
        # 属性克制与被克制
        multiplier = 1.0
        type_relations = TYPE.get(attacker.p_type) #去config.py里拿属性，拿到克制表 eg{"水":2.0,"火":0.5}
        if defender.p_type in type_relations: #查表：防御方的属性是否在克制表里
            multiplier = type_relations[defender.p_type]    #查询克制表这个字典，通过防御方属性这个键返回攻击倍率这个值
            if multiplier == 2.0: print(" 属性克制！伤害翻倍！")
            elif multiplier == 0.5: print(" 属性被克制！伤害减半！")

        final_damage = int(base_damage * multiplier)

        # 2. 水系被动 (受到伤害 50% 概率减伤 30%)
        if defender.p_type == "水" and random.random() < 0.5:
            final_damage = int(final_damage * 0.7)
            print(" 水系被动触发：减免了 30% 的伤害！")

        # 3. 护盾减伤 
        if defender.has_shield:
            final_damage = int(final_damage * 0.5) #减伤50%
            defender.has_shield = False   #护盾扛伤后碎裂
            print(" 护盾抵挡了 50% 的伤害并碎裂！")

        return max(0, final_damage)
    
    def _choose_move(self, attacker: Pokemon):
        #展示可选的技能
        print(f"\n--- {attacker.name} 的技能 ---")
        count = 1
        for m in attacker.moves:
            print(f"{count}. {m.name}") #打印技能的名字和序号
            count += 1
            
        while True:
            choice = int(input("请选择技能 (输入编号): ")) - 1
            if choice < len(attacker.moves):
                return attacker.moves[choice]
            raise ValueError("输入格式有误")

    def _execute_attack(self, attacker: Pokemon, defender: Pokemon, is_attacker_ai=False, is_counter=False):
        if attacker.is_fainted:
            return
        if is_counter: print(f"闪避成功! {attacker.name} 触发了反击！")

        if attacker.is_paralyzed:
            attacker.is_paralyzed = False
            if random.random() < 0.2:
                print(f" {attacker.name} 处于麻痹状态，无法行动！")
                return
            # 根据 is_attacker_ai 判断是随机还是玩家手选
        if is_attacker_ai or is_counter:
            move = random.choice(attacker.moves)
        else:
            move = self._choose_move(attacker)
            
        print(f" {attacker.name} 使用了 {move.name}!")

        #判断是否闪避了攻击
        if random.random() < defender.evasion:
            print(f" {defender.name} 成功闪避了攻击！")  
            if defender.p_type == "电" and not is_counter:
                print("⚡ 电系被动触发：立即使用一次技能反击！")
                # 电系被动触发自动选一个技能反击
                self._execute_attack(defender, attacker, is_attacker_ai=False, is_counter=True)
            return
        
        def deal_hit():
            damage = self._calculate_damage(attacker, defender, move)
            if damage > 0:
                print(f" 造成了 {damage} 点伤害！")
                defender.take_damage(damage)     #防御者受伤，重新计算血量

            #处理技能的攻击特效
            if move.effect != "none":
                #   小火龙闪焰冲锋反伤
                if move.effect == "recoil":   
                    recoil_damage = int(damage * 0.33) 
                    print(f" 闪焰冲锋的反作用力！{attacker.name} 受到了 {recoil_damage} 点反伤！")
                    attacker.take_damage(recoil_damage)

                    #其他技能
                elif random.random() < move.chance:    #判断技能是否触发
                    if move.effect == "paralyze":
                        defender.is_paralyzed = True
                        print(f" {defender.name} 陷入了麻痹状态！")
                    elif move.effect == "poison_burst":
                        print(f" 触发毒爆！造成 {move.extra_dmg} 点额外伤害！")
                        defender.take_damage(move.extra_dmg)
                    elif move.effect == "burn_burst":
                        print(f" 触发瞬间灼烧！造成 {move.extra_dmg} 点额外伤害！")
                        defender.take_damage(move.extra_dmg)
                    elif move.effect == "drain":
                        print(f" 吸取了 {defender.name} 20 点生命值！")
                        defender.take_damage(20)
                        attacker.heal(20)
                    elif move.effect == "shield":
                        attacker.has_shield = True
                        print(f" {attacker.name} 撑起了护盾！")

        deal_hit()

        if move.effect == "double_hit" and not defender.is_fainted:  #如果触发连击并且对手没死就再打一次
            if random.random() < move.chance:
                print(f" 触发连击！进行第二次攻击！")
                deal_hit()     

            # 火系被动
        if attacker.p_type == "火" and not defender.is_fainted and attacker.fire_buff_stacks < 4:
            attacker.fire_buff_stacks += 1
            print(f" 火系被动触发：攻击力提升 10%！当前层数：{attacker.fire_buff_stacks}/4")

            #  启动战斗
    def start(self):
        print("\n" + "="*40 + "\n 战斗开始！\n" + "="*40)

        while True:
            #    当一方没有活动的宝可梦时游戏结束
            if self.player.active_pokemon is None or self.player.active_pokemon.is_fainted:
                if not self.player.choose_pokemon(): break
            if self.enemy.active_pokemon is None or self.enemy.active_pokemon.is_fainted:
                if not self.enemy.choose_pokemon(): break

            p_poke = self.player.active_pokemon
            e_poke = self.enemy.active_pokemon
            
            print(f"\n--- 当前回合 ---")
            print(f"你的宝可梦: {p_poke} | 敌方: {e_poke}")

            # 玩家回合，玩家选择技能攻击
            self._execute_attack(p_poke, e_poke, is_attacker_ai=False)

            # 电脑玩家回合，自动随机技能攻击
            if not e_poke.is_fainted:
                self._execute_attack(e_poke, p_poke, is_attacker_ai=True)

            # 回合结束结算,草系被动回血
            for p in [p_poke, e_poke]:
                if not p.is_fainted and p.p_type == "草":
                    print(f" {p.name} 触发草系被动：", end="")
                    p.heal(int(p.max_hp * 0.1))

            #   判断一方队伍里是否有能活动的宝可梦
            if not any(not p.is_fainted for p in self.player.team):
                print("\n 你的宝可梦全部昏厥了\n 电脑获得了胜利！")
                break
            elif not any(not p.is_fainted for p in self.enemy.team):
                print("\n 电脑的宝可梦全部昏厥了！\n 你获得了胜利！")
                break
            
            time.sleep(1)


            
    
