import sys

from game import Game


def main() -> None:
    args = sys.argv[1:]

    if "--selftest" in args:
        import check_my_code
        check_my_code.run()
        return

    if "--auto" in args:
        try:
            total = int(args[args.index("--auto") + 1])
        except (IndexError, ValueError):
            total = 10
        verbose = "-v" in args or "--verbose" in args
        landlord_wins = 0
        for i in range(total):
            g = Game(human=False, verbose=verbose)
            r = g.run()
            landlord_wins += 1 if r["landlord_win"] else 0
            print("第 %2d 局：%s 胜，地主 AI-%d，倍数 x%d，共 %d 手" % (
                i + 1, "地主" if r["landlord_win"] else "农民",
                g.landlord + 1, r["multiplier"], g.steps))
        print("\n统计：%d 局，地主胜 %d 局，农民胜 %d 局" % (
            total, landlord_wins, total - landlord_wins))
        return

    print("斗地主（3 4 5 6 7 8 9 10 J Q K A 2，w小王 W大王）")
    print("手牌按编号显示，输入编号出牌；p 不出，h 提示，q 退出。")
    scores = [0, 0, 0]
    game_no = 0
    try:
        while True:
            game_no += 1
            print("\n############ 第 %d 局 ############" % game_no)
            g = Game(human=True)
            r = g.run()
            for i in range(3):
                scores[i] += r["delta"][i]
            print("累计积分：" + " | ".join(
                "%s %+d" % (p.name, scores[i]) for i, p in enumerate(g.players)))
            again = input("\n再来一局？(y/n)：").strip().lower()
            if again not in ("y", "yes", ""):
                print("已退出，最终积分：" + " | ".join(
                    "%s %+d" % (p.name, scores[i]) for i, p in enumerate(g.players)))
                break
    except (KeyboardInterrupt, EOFError):
        print("\n已退出，下次见。")


if __name__ == "__main__":
    main()
