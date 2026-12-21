import argparse
import time
import json
from urllib.parse import urljoin, urlsplit
from local_records import DEVELOPMENT, PRIVATE, ROOT, read_csv, redact_contacts, write_csv


def question_url(link):
    if not isinstance(link, str):
        return ""
    parsed = urlsplit(urljoin("https://www.zhihu.com/", link))
    prefix = "/question/"
    path = parsed.path.rstrip("/")
    if parsed.hostname == "www.zhihu.com" and path.startswith(prefix) and path[len(prefix):].isdecimal():
        return "https://www.zhihu.com" + path
    return ""


def answer_url(link, url):
    if not isinstance(link, str):
        return ""
    parsed = urlsplit(urljoin(url + "/", link))
    prefix = urlsplit(url).path + "/answer/"
    path = parsed.path.rstrip("/")
    if (parsed.hostname == "www.zhihu.com" and path.startswith(prefix)
            and path[len(prefix):].isdecimal()):
        return "https://www.zhihu.com" + path
    return ""


def saved_answers(row, url):
    try:
        answers = json.loads(row.get("回答信息", ""))
    except (TypeError, ValueError):
        return {}
    answer_list = {}
    if isinstance(answers, list):
        for answer in answers:
            if not isinstance(answer, dict):
                continue
            link = answer_url(answer.get("回答链接"), url)
            content = answer.get("正文")
            if link and isinstance(content, str) and content.strip():
                answer_list.setdefault(link, content.strip())
    return answer_list


def read_answer(answer, url, answer_list):
    # 先读取当前回答卡片自己的 ID，避免把正文引用的其他回答算进去。
    try:
        metadata = json.loads(answer.attr("data-zop") or "{}")
        answer_id = metadata.get("itemId") if isinstance(metadata, dict) else None
    except ValueError:
        answer_id = None
    link = answer_url(url + "/answer/" + str(answer_id), url) if str(answer_id).isdecimal() else ""
    if not link:
        source = answer.ele('x:./meta[@itemprop="url"]',timeout=0.5)
        link = answer_url(source.attr("content"), url) if source else ""
    if not link or link in answer_list:
        return "", ""

    expand = 'x:.//*[contains(@class,"RichContent")]//button[contains(normalize-space(.),"展开阅读全文")]'
    button = answer.ele(expand,timeout=0.5)
    if button:
        button.click()
        for _ in range(8):
            time.sleep(0.25)
            if not answer.ele(expand, timeout=0.1):
                break
        else:
            return link, ""
    truncated = answer.ele('x:.//*[contains(@class,"RichContent--unexpand")]',timeout=0.5)
    if truncated:
        return link, ""
    content = answer.ele('x:.//*[contains(@class,"RichContent-inner")]//*[@itemprop="text"]',timeout=1)
    if not content:
        content = answer.ele('x:.//*[contains(@class,"RichContent-inner")]//*[contains(concat(" ",normalize-space(@class)," ")," RichText ")]',timeout=0.5)
    return link, content.text.strip() if content else ""


def read_description(tab):
    header = tab.ele('css:.QuestionHeader-detail',timeout=2)
    if not header:
        return ""
    expand = 'x:.//button[contains(normalize-space(.),"显示全部") or contains(normalize-space(.),"展开描述")]'
    button = header.ele(expand,timeout=0.5)#获取所有问题的详细内容
    if button:
        button.click()
        header = tab.ele('css:.QuestionHeader-detail',timeout=2)
    if not header or header.ele(expand,timeout=0.5):
        return ""
    detail_button = header.ele('css:.QuestionRichText',timeout=2)#获取问题的详细内容
    return detail_button.text.strip() if detail_button else ""


def public_row(row, answer_list):
    return {
        "问题标题": redact_contacts(row["问题标题"]),
        "问题链接": question_url(row["问题链接"]),
        "问题描述": redact_contacts(row["问题描述"]),
        "回答信息": json.dumps([
            {"回答链接": link, "正文": redact_contacts(content)}
            for link, content in list(answer_list.items())[:10]
        ], ensure_ascii=False)
    }


FIELDS = ["问题标题", "问题链接", "问题描述", "回答信息"]
TOPIC = "https://www.zhihu.com/topic/19554298/top-answers"
OUTPUT = ROOT / "zhihu_topic.csv"
CACHE = PRIVATE
PROGRESS = CACHE / "zhihu_verified.csv"


def merge_rows(*sources):
    rows = {}
    for source in sources:
        for row in source:
            url = question_url(row.get("问题链接"))
            if not url:
                continue
            old = rows.setdefault(url, {"问题链接": url, "问题标题": "", "问题描述": "", "answers": {}})
            for field in ("问题标题", "问题描述"):
                old[field] = old[field] or (row.get(field) or "").strip()
            # 旧 CSV 的回答没有可靠分界，保留问题，不能按换行猜回答数。
            for link, text in saved_answers(row, url).items():
                if len(old["answers"]) < 10:
                    old["answers"].setdefault(link, text)
    return rows


def complete(row):
    return bool(row["问题标题"]) and len(row["answers"]) == 10


def report(rows):
    selected = list(rows.values())[:20]
    counts = [len(row["answers"]) for row in selected]
    print(f"达标 {sum(map(complete, selected))}/20 题，可核验回答 {sum(counts)}/200")
    print("按题统计", counts, flush=True)


def validate(records):
    """直接校验正式文件，避免合并断点或截取前十条后掩盖错误。"""
    if len(records) != 20:
        raise ValueError(f"应有 20 行问题，实际 {len(records)} 行")
    questions, answer_ids, texts = set(), set(), set()
    for i, record in enumerate(records, 1):
        url = question_url(record.get("问题链接"))
        if not url or url in questions or not (record.get("问题标题") or "").strip():
            raise ValueError(f"第 {i} 题标题为空、链接无效或问题重复")
        questions.add(url)
        try:
            raw = json.loads(record.get("回答信息") or "")
        except ValueError:
            raise ValueError(f"第 {i} 题缺少结构化回答，请重新采集") from None
        answers = saved_answers(record, url)
        if not isinstance(raw, list) or len(raw) != 10 or len(answers) != 10:
            raise ValueError(f"第 {i} 题需要 10 条带有效链接和正文的不同回答")
        for link, text in answers.items():
            answer_id = link.rsplit("/", 1)[1]
            if answer_id in answer_ids:
                raise ValueError(f"第 {i} 题的回答 ID 与其他题重复")
            answer_ids.add(answer_id)
            texts.add(text)
    print(f"独立问题 {len(questions)}，独立回答 ID {len(answer_ids)}，不同正文 {len(texts)}")


def save_progress(rows):
    write_csv(PROGRESS, FIELDS, [public_row(r, r["answers"]) for r in rows.values()])


def publish(rows):
    selected = list(rows.values())[:20]
    if len(selected) != 20 or not all(map(complete, selected)):
        return False
    result = [public_row(r, r["answers"]) for r in selected]
    validate(result)
    if OUTPUT.exists():
        backup = CACHE / ("zhihu_before_" + time.strftime("%Y%m%d_%H%M%S") + ".csv")
        with backup.open("xb") as file:
            file.write(OUTPUT.read_bytes())
    write_csv(OUTPUT, FIELDS, result)
    print("已导出", OUTPUT)
    return True


def check_page(tab):
    path = urlsplit(tab.url).path
    if path.startswith(("/signin", "/account/unhuman")) or tab.ele(
            "css:.Modal-content .SignContainer", timeout=0.2):
        raise RuntimeError("知乎要求登录或验证。请在浏览器中自行完成后重跑，已保存进度。")


def discover(tab, rows):
    if not tab.get(TOPIC, timeout=25):
        raise RuntimeError("话题页加载失败，请检查网络。")
    for _ in range(25):
        time.sleep(2)
        check_page(tab)
        for question in tab.eles('x://div[@itemprop="zhihu:question"]', timeout=2):
            link = question.ele('x:./meta[@itemprop="url"]', timeout=0.3)
            name = question.ele('x:./meta[@itemprop="name"]', timeout=0.3)
            if not link or not name:
                continue
            url = question_url(link.attr("content"))
            title = name.attr("content")
            if url and title and url not in rows:
                rows[url] = {"问题链接": url, "问题标题": title, "问题描述": "", "answers": {}}
                if len(rows) >= 20:
                    break
        save_progress(rows)
        if len(rows) >= 20:
            return
        tab.scroll.down(1200)


def collect(tab, rows, row):
    from DrissionPage.errors import ElementLostError

    url = row["问题链接"]
    if not tab.get(url, timeout=25):
        print("页面加载超时，保留进度")
        return
    time.sleep(2)
    check_page(tab)
    if question_url(tab.url) != url:
        print("未到达目标问题页，已跳过")
        return
    row["问题描述"] = read_description(tab) or row["问题描述"]
    if not row["问题标题"]:
        title = tab.ele("css:.QuestionHeader-title", timeout=1)
        if title:
            row["问题标题"] = title.text.strip()
    save_progress(rows)
    answers = row["answers"]
    if len(answers) >= 10:
        return
    for step in range(20):
        check_page(tab)
        if question_url(tab.url) != url:
            return
        for card in tab.eles("css:.AnswerItem", timeout=2):
            try:
                link, text = read_answer(card, url, answers)
            except ElementLostError:
                continue  # 动态加载导致卡片失效，下轮重新获取
            if link and text:
                answers[link] = text
                save_progress(rows)
                print(f"  已保存 {len(answers)}/10", flush=True)
                if len(answers) == 10:
                    return
        more = tab.ele('x://a[contains(., "查看全部") and contains(., "回答")]', timeout=0.3)
        if more and question_url(more.attr("href")) == url and step == 0:
            more.click()
        else:
            tab.scroll.down(1200)
        time.sleep(1.5)
    print("回答不足，保留断点，下次继续。")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="只检查正式 CSV 和断点，不打开浏览器")
    parser.add_argument("--login", action="store_true", help="先在浏览器中手动登录")
    args = parser.parse_args()
    original = read_csv(OUTPUT)
    rows = merge_rows(original, read_csv(PROGRESS))
    if args.check:
        print("正式 CSV（旧版连续文本不计入带链接的回答）")
        report(merge_rows(original))
        if rows != merge_rows(original):
            print("合并本地进度后")
            report(rows)
        validate(original)
        return
    CACHE.mkdir(parents=True, exist_ok=True)
    if len(rows) > 20:
        raise RuntimeError("问题清单与断点不一致，已停止以免覆盖额外题目。")
    if len(rows) == 20 and all(map(complete, rows.values())):
        if original != [public_row(r, r["answers"]) for r in list(rows.values())[:20]]:
            publish(rows)
        else:
            validate(original)
        report(rows)
        return

    from DrissionPage import Chromium, ChromiumOptions
    port = 9335 if DEVELOPMENT else 9336
    options = ChromiumOptions().set_local_port(port).set_user_data_path(str(CACHE / "zhihu-browser"))
    browser = Chromium(options)
    tab = browser.new_tab()
    if args.login:
        tab.get("https://www.zhihu.com/")
        input("请在浏览器中完成登录，再返回终端按回车继续。")
    if len(rows) < 20:
        discover(tab, rows)
    selected = list(rows.values())[:20]
    for index, row in enumerate(selected, 1):
        if complete(row):
            continue
        print(f"处理第 {index}/20 题", flush=True)
        collect(tab, rows, row)
        if index < len(selected):
            time.sleep(2)
    report(rows)
    if not publish(rows):
        print("未满 20 题 × 10 条，原 CSV 未修改。可用 --login 登录后继续。")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, KeyboardInterrupt) as exc:
        print(str(exc) or "已停止，已保存的回答可继续使用。")
        raise SystemExit(1)
