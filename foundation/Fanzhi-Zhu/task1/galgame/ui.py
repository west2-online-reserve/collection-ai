"""终端输入输出的小工具。"""


def ask_choice(prompt: str, valid: list[str]) -> str:
    """不断询问，直到玩家输入 valid 里的选项。"""
    while True:
        choice = input(prompt).strip().upper()
        if choice in valid:
            return choice
        print("无效输入，请重新选择。")


def divider(title: str = "") -> None:
    """打印一条分隔线，可以带标题。"""
    print("\n" + "=" * 46)
    if title:
        print(f"【{title}】")
        print("=" * 46)
