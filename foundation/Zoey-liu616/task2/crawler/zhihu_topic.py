from DrissionPage import Chromium, ChromiumOptions
import time
import json
from urllib.parse import urljoin, urlsplit
from local_records import PRIVATE, ROOT, private_csv, read_csv, redact_contacts, write_csv


def question_url(link):
    parsed = urlsplit(urljoin("https://www.zhihu.com/", link or ""))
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
        if answer.ele(expand,timeout=0.5):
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


if __name__ == '__main__':
    fieldnames = ["问题标题","问题链接","问题描述","回答信息"]#存放所有列名的列表
    output = ROOT / "zhihu_topic.csv"
    private_csv(output)
    progress_path = PRIVATE / "zhihu_verified.csv"
    public_rows = {url: row for row in read_csv(output) if (url := question_url(row["问题链接"]))}
    progress = {url: row for row in read_csv(progress_path) if (url := question_url(row["问题链接"]))}
    completed_urls = {url for url, row in public_rows.items() if len(saved_answers(row, url)) == 10}
    for url, row in progress.items():
        previous = public_rows.get(url, {})
        answer_list = saved_answers(previous, url)
        for link, content in saved_answers(row, url).items():
            answer_list.setdefault(link, content)
        if len(answer_list) >= 10 and url not in completed_urls:
            row = {**row, "问题描述": row["问题描述"].strip() or previous.get("问题描述", "")}
            public_rows[url] = public_row(row, answer_list)
            completed_urls.add(url)
            write_csv(output, fieldnames, public_rows.values())

    missing_descriptions = {url for url in completed_urls if not public_rows[url]["问题描述"].strip()}
    if len(completed_urls) < 20 or missing_descriptions:
        options = ChromiumOptions().set_local_port(9335).set_user_data_path(str(PRIVATE / "zhihu-browser"))
        browser = Chromium(options)#连接独立浏览器
        tab = browser.latest_tab#访问网页
        question_list = [{"url": url, "title": row["问题标题"]}
                         for url, row in {**progress, **public_rows}.items()]
        seen_urls = {item["url"] for item in question_list}

        if len(question_list) < 20:
            tab.get('https://www.zhihu.com/topic/19554298/top-answers')
            time.sleep(5)
            print(tab.title)
            for i in range(25):
                questions = tab.eles(
                    'x://div[@itemprop="zhihu:question"]'
                    )#获取所有问题区域

                for question in questions:
                    link = question.ele('x:./meta[@itemprop="url"]',timeout=1)
                    name = question.ele('x:./meta[@itemprop="name"]',timeout=1)
                    if not link or not name:
                        continue
                    url = question_url(link.attr("content"))#问题链接
                    title= name.attr("content")#问题标题

                    if not url or not title or url in seen_urls:
                        continue

                    seen_urls.add(url)

                    question_list.append({
                        "url":url,
                        "title":title
                        })

                print("当前问题数量：",len(question_list))

                if len(question_list)>=20:
                    break

                tab.scroll.down(1200)
                time.sleep(1.5)
        for index,item in enumerate(question_list[:20],start=1):
            url = item["url"]
            title=item["title"]

            if len(completed_urls)>=20 and not missing_descriptions:
                break
            if url in completed_urls and url not in missing_descriptions:
                print("已爬取，跳过",redact_contacts(title))
                continue

            print(f"正在爬取第{index}/20个问题",flush=True)

            if not tab.get(url,timeout=20):
                print("问题页请求失败",url)
                continue
            if question_url(tab.url) != url:
                print("未进入对应的问题页，保留现有记录")
                continue
            time.sleep(2)
            print(redact_contacts(title))

            previous = public_rows.get(url, {})
            checkpoint = progress.get(url, {})
            description = read_description(tab) or checkpoint.get("问题描述", "").strip() or previous.get("问题描述", "").strip()
            answer_list = saved_answers(previous, url)
            for link, content in saved_answers(checkpoint, url).items():
                answer_list.setdefault(link, content)
            for i in range(20):
                if len(answer_list) >= 10:
                    break
                answers = tab.eles(
                    'x://div[contains(concat(" ",normalize-space(@class)," ")," AnswerItem ")]'
                )
                for answer in answers:
                    link, content = read_answer(answer, url, answer_list)
                    if link and content:
                        answer_list.setdefault(link, content)
                    if len(answer_list) == 10:
                        break

                print(f"第{i+1}次检查，当前获取到{len(answer_list)}条可核验回答")
                if len(answer_list) == 10:
                    break
                tab.scroll.down(1200)
                time.sleep(1.5)

            if not answer_list and not description:
                continue
            row = {
                "问题标题":title,
                "问题链接":url,
                "问题描述":description,
                "回答信息":json.dumps([
                    {"回答链接":link,"正文":content} for link, content in answer_list.items()
                ], ensure_ascii=False)
            }
            progress[url] = row
            write_csv(progress_path, fieldnames, progress.values())
            if len(answer_list) < 10:
                if previous and description and not previous["问题描述"].strip():
                    public_rows[url] = {**previous, "问题描述":redact_contacts(description)}
                    write_csv(output, fieldnames, public_rows.values())
                print("回答不足10条，保留现有CSV记录")
                continue

            public_rows[url] = public_row(row, answer_list)
            write_csv(output, fieldnames, public_rows.values())
            completed_urls.add(url)
            if description:
                missing_descriptions.discard(url)
            print(f"已保存问题：{len(completed_urls)}/20")
