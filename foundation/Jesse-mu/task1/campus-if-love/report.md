本轮写了 campus_if_love作业

拆成了三个python文件以便于代码的编写 debug 运行

遇到的几个问题：
1.talk写好了游戏没打印 因为story_loop没有调用它，补上了self.current_target.talk()
2.GIFT_EFFECTS里奇怪的石头只有"default",直接按角色名查不到 先用if self.name in effects判断，没有就用effects.get("default",0)
