"""正式作业入口。默认 F5 仅运行离线测试。"""
import argparse
import os
import re
from pathlib import Path

from playwright.sync_api import Error, sync_playwright

from browser import StopCollection
from collector import run_batch, try_question

ROOT = Path(__file__).resolve().parent


# 用途：在无网络的浏览器中检查本地样本或运行自测。
def offline(chromium, source):
    browser = chromium.launch()
    try:
        context = browser.new_context(offline=True, java_script_enabled=False)
        page = context.new_page()
        if source is None:
            from test_project import check
            check(page, browser)
        else:
            paths = {p.stem: p for p in source.glob("*.html") if p.stem.isdecimal()}
            if not paths:
                raise ValueError("需要以问题编号命名的 .html 文件")
            run_batch(page, ROOT / "local_progress", paths)
    finally:
        browser.close()


# 用途：访问恢复后按参数检查单题或执行采集，退出时关闭课程浏览器。
def online(chromium, qid):
    profile = Path(os.environ["LOCALAPPDATA"]) / "xier-zhihu-profile"
    if not profile.is_dir():
        raise ValueError("未找到课程浏览器目录")
    context = chromium.launch_persistent_context(str(profile), headless=False, locale="zh-CN")
    try:
        page = context.new_page()
        page.set_default_timeout(5000)
        if qid:
            log = try_question(page, qid)
            print(log["status"])
            result = log["record"]
            if result:
                print("标题字数、描述字数、有效回答数", len(result["title"]),
                      len(result["description"]), len(result["answers"]))
        else:
            run_batch(page, ROOT / "live_progress")
    finally:
        context.close()


# 用途：选择自检、本地 HTML、单题或批量模式，默认不联网。
def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--samples", type=Path)
    group.add_argument("--live", metavar="问题编号或batch")
    args = parser.parse_args()
    if args.live is not None and not re.fullmatch("[0-9]+|batch", args.live):
        parser.error("请输入数字问题编号或 batch")
    with sync_playwright() as p:
        if args.live:
            online(p.chromium, None if args.live == "batch" else args.live)
        else:
            offline(p.chromium, args.samples)


if __name__ == "__main__":
    try:
        main()
    except (StopCollection, Error, ValueError, OSError) as exc:
        raise SystemExit(f"已停止，未自动重试。{exc}")
