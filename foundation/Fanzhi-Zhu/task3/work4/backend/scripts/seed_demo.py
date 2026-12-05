"""Seed a few friendly demo tasks through the public API.

Usage (with the server running):

    python scripts/seed_demo.py
    python scripts/seed_demo.py --api http://127.0.0.1:8000/api/v1
"""

from __future__ import annotations

import argparse
import sys

import requests

DEMO_TODOS = [
    {
        "title": "读完《人类简史》第三章",
        "description": "重点看认知革命那一节，整理三页读书笔记。",
        "tags": ["学习", "阅读"],
        "completed": False,
    },
    {
        "title": "给下周的分享会做大纲",
        "description": "主题：普通人如何用 AI 搭一个小产品。先列 5 个章节。",
        "tags": ["学习", "紧急"],
        "completed": False,
    },
    {
        "title": "买牛奶、咖啡豆和猫粮",
        "description": "下班路过超市，顺便取快递。",
        "tags": ["生活"],
        "completed": False,
    },
    {
        "title": "预约周六的牙医",
        "description": "上次洗牙是半年前了。",
        "tags": ["生活", "紧急"],
        "completed": True,
    },
    {
        "title": "整理书桌和窗台",
        "description": "把看完的书归位，给绿萝浇水。",
        "tags": ["生活"],
        "completed": True,
    },
    {
        "title": "给妈妈打个电话",
        "description": "问问她最近睡眠有没有好一点。",
        "tags": ["生活"],
        "completed": False,
    },
    {
        "title": "复盘这周的 Vibe Coding",
        "description": "记录三个 Prompt 技巧，删掉无效的试错。",
        "tags": ["学习"],
        "completed": False,
    },
    {
        "title": "傍晚去江边跑 5 公里",
        "description": "不带耳机，慢一点也没关系。",
        "tags": ["生活", "运动"],
        "completed": False,
    },
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Create demo todos through the API")
    parser.add_argument("--api", default="http://127.0.0.1:8000/api/v1")
    args = parser.parse_args()
    api = args.api.rstrip("/")

    for item in DEMO_TODOS:
        response = requests.post(
            f"{api}/todos",
            json={"title": item["title"], "description": item["description"], "tags": item["tags"]},
            timeout=10,
        )
        response.raise_for_status()
        todo = response.json()["data"]
        if item["completed"]:
            done = requests.patch(
                f"{api}/todos/{todo['id']}/completion",
                json={"completed": True},
                timeout=10,
            )
            done.raise_for_status()
        print(f"created #{todo['id']:>2}  {todo['title']}")

    print(f"\nSeeded {len(DEMO_TODOS)} todos into {api}")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
