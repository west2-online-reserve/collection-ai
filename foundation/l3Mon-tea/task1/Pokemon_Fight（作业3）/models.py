import random

class Move:
    def __init__(self,data:dict):
        self.name = data["name"]
        self.multiplier = data.get("multiplier",1.0) #没有附加效果用get方法给一个默认值
        self.effect = data.get("effect","none")
        self.chance = data.get("chance",0)
        self.extra_dmg = data.get("extra_dmg",0)

class Pokemon:
    def __init__(self,data:dict):
        self.name = data["name"]
        self.p_type = data["type"]
        self.max_hp = data["hp"]
        self.hp = data["hp"]
        self.base_atk = data["atk"]
        self.defense = data["def"]
        self.evasion = data["eva"]

        self.is_paralyzed = False #麻痹状态初始为否
        self.has_shield = False #护盾状态初始为无

        self.fire_buff_stacks = 0 #火系被动初始0层

        self.moves = [Move(m) for m in data["skills"] ]  #从技能列表中获取可进行的行动

        self.is_fainted = False #昏厥状态初始为否
    @property
    def current_attack(self):        #计算当前攻击力
        return int(self.base_atk + 0.1 * self.fire_buff_stacks)
    def take_damage(self,damage:int):        #应用受伤效果
        self.hp -= damage
        if self.hp < 0:
            self.hp = 0
            self.is_fainted = True
            print(f"{self.name}昏厥了!")
    def heal(self,amount:int):          #应用治疗效果
        self.hp = min(self.max_hp,self.hp + amount)
    def __str__(self):     #展示宝可梦状态
        show_status = []
        s = ""
        if self.is_paralyzed:
            show_status.append("麻痹")
        if self.has_shield:
            show_status.append("护盾")
        if show_status:          #如果这个列表里有东西执行以下的操作
            s = "["
            for i in show_status:
                s = s + i + ","
            s = s + "]"
        return f"{self.name} {s} HP:({self.hp}/{self.max_hp})"

class Player:      #出战选择
    def __init__(self,name:str,is_ai=False): #判断玩家还是电脑玩家选择宝可梦，并初始化宝可梦队伍
        self.name = name
        self.is_ai = is_ai
        self.team = []
        self.active_pokemon = None

    def choose_pokemon(self):
        alive = [p for p in self.team if not p.is_fainted ]  #选出没有昏厥的宝可梦
        if not alive:      #如果宝可梦全昏厥了返回false
            return False

        if self.is_ai:   #电脑玩家选择
            self.active_pokemon = random.choice(alive)
            print(f"电脑玩家 {self.name} 派出了 {self.active_pokemon.name}!")
            return True
    
        print(f"\n ---{self.name}--- 的队伍")

        for i in range(len(self.team)):
            p = self.team[i] #用p通过索引把宝可梦拿出来
            print(f"{i + 1}.{p.name} {p.p_type} --{p.hp}/{p.max_hp} {'【昏厥】'if p.is_fainted else ''} ") #编号.宝可梦名字 属性 --血量/最大血量 是否昏厥

        while True:
            choice = int(input("请选择出战宝可梦 (输入编号): ")) - 1
            if choice < len(self.team) and not self.team[choice].is_fainted:   #编号必须小于队里的宝可梦数量，而且不能选昏厥的宝可梦
                self.active_pokemon = self.team[choice]
                print(f" 你派出了 {self.active_pokemon.name}!")
                return True
            else:
                raise ValueError("输入格式有误")
         
