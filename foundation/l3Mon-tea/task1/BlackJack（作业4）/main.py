from single_round_play import play_single_round

def main():
    print("欢迎来到 21 点赌场！")
    stats = {"win": 0, "lose": 0, "push": 0} #战绩展示

    while True:
        print("\n" + "=" * 15)
        print(f"当前战绩 | 胜: {stats['win']} | 负: {stats['lose']} | 平: {stats['push']}")
        print("=" * 15)

        #玩一局
        result = play_single_round()
        stats[result] += 1
        print("-" * 30)

        #
        while True:
            keep_playing = input("还要再来一局吗？(y/n): ").strip().lower()
            if keep_playing in ["y","n"]:
                break # 输入合法，跳出这个询问循环
            print(" 只能输入 y 或 n !")

        if keep_playing in ["n"]:
            print("\n" + "=" * 30)
            print(f" 最终战绩 | 胜: {stats['win']} | 负: {stats['lose']} | 平: {stats['push']}")
            print("感谢游玩，欢迎下次光临！")
            print("=" * 30)
            break

if __name__ == "__main__":
    main()

