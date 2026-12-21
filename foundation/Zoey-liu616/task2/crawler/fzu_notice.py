import argparse
import time
from lxml import etree
from urllib.parse import urljoin#把相对链接转为完整网址
import requests
from urllib.parse import urlparse,parse_qs
from local_records import ROOT, private_csv, read_csv, redact_contacts, write_csv


def clean_text(text):
    text = redact_contacts(text)
    text = text.translate(str.maketrans({mark: " " for mark in "【】〖〗[]（）()"}))
    return " ".join(text.split())


def complete(row):
    attachment_fields = ["附件名称", "附件下载次数", "附件链接"]
    parts = [row[field].split("|") if row[field].strip() else [] for field in attachment_fields]
    return (bool(row["正文"].strip()) and len({len(part) for part in parts}) == 1
            and all(name.strip() for name in parts[0])
            and all(count.isdecimal() for count in parts[1])
            and all(link.strip() for link in parts[2]))


def public_row(row):
    return {key: clean_text(value) if key in ("通知人", "标题", "正文", "附件名称") else value
            for key, value in row.items()}


def get_public(url, headers, params=None):
    time.sleep(1)
    response = requests.get(url, headers=headers, params=params, timeout=10, allow_redirects=False)
    if response.status_code == 429:
        raise SystemExit("网站限制请求频率，已停止采集并保留进度")
    return response


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="采集教务通知")
    parser.add_argument("--older-from", type=int, help="从指定编号的列表页起续采公开通知")
    args = parser.parse_args()
    if args.older_from is not None and args.older_from < 1:
        parser.error("列表页编号必须为正整数")

    fieldnames = ["通知人","标题","发布日期","详细链接","正文","附件名称","附件下载次数","附件链接"]
    output = ROOT / "fzu_notice.csv"
    raw_path = private_csv(output)
    saved_rows = {row["详细链接"]: row for row in read_csv(raw_path)}
    public_rows = {row["详细链接"]: row for row in read_csv(output)}
    for detail_link, row in public_rows.items():
        if detail_link not in saved_rows or (complete(row) and not complete(saved_rows[detail_link])):
            saved_rows[detail_link] = row

    existing_links = {link for link, row in saved_rows.items() if complete(row)}
    pending_rows = [row for row in saved_rows.values() if not complete(row)] if args.older_from is None else []
    total_count = len(existing_links)

    # 原始数据已落盘而提交 CSV 未更新时，从本地记录恢复。
    missing_links = [link for link in saved_rows if link in existing_links
                     and (link not in public_rows or not complete(public_rows[link]))]
    for link in missing_links:
        public_rows[link] = public_row(saved_rows[link])
    if missing_links:
        write_csv(output, fieldnames, public_rows.values())

    url='https://jwch.fzu.edu.cn/jxtz.htm'
    current_url = url if args.older_from is None else urljoin(url,f"jxtz/{args.older_from}.htm")

    headers = {
                'User-Agent':
                'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/157.0.0.0 Safari/537.36 Edg/157.0.0.0'
            }






    while total_count < 500:
        repairing = bool(pending_rows)
        if repairing:
            notice_list = pending_rows
            pending_rows = []
        else:
            try:
                response = get_public(current_url,headers)
                if response.is_redirect:
                    break
                response.raise_for_status()
            except requests.exceptions.RequestException:
                print("列表页请求失败，已保存当前进度")
                break
            response.encoding = response.apparent_encoding
            tree = etree.HTML(response.text)
            if tree is None:
                break
            notice_list = tree.xpath('//ul[@class="list-gl"]/li')

        for li in notice_list:  # 一条一条处理当前页通知
            if repairing:
                person, title, date, detail_link = (li[key] for key in fieldnames[:4])
            else:
                title = li.xpath('normalize-space(string(./a))')
                date = li.xpath('string(./span[@class="doclist_time"])').strip()
                links = li.xpath('./a/@href')
                person_inform = li.xpath('./text()')
                person = " ".join(person_inform).strip()
                if not (title and date and links and person):
                    continue
                detail_link = urljoin(response.url,links[0])#生成完整链接

            if detail_link in existing_links or (args.older_from is not None and detail_link in saved_rows):
                continue
            if urlparse(detail_link).hostname != "jwch.fzu.edu.cn":
                continue

            print(date,clean_text(person),clean_text(title),detail_link)

            try:
                detail_response = get_public(detail_link,headers)
                if detail_response.is_redirect or detail_response.status_code in (401, 403):
                    print("详情页不可公开访问，跳过",detail_link)
                    continue
                detail_response.raise_for_status()
            except requests.exceptions.RequestException:
                print("详情页请求失败",detail_link)
                continue

            detail_response.encoding = detail_response.apparent_encoding
            detail_html = detail_response.text
            print(detail_response.status_code)
            detail_tree = etree.HTML(detail_html)
            if detail_tree is None:
                continue

            content_parts = detail_tree.xpath(
                '//*[@id="vsb_content" or starts-with(@id,"vsb_content_")]//text()'
                '[not(ancestor::style or ancestor::script)]'
            )
            if not content_parts:
                content_parts = detail_tree.xpath(
                    '//*[contains(concat(" ",normalize-space(@class)," ")," v_news_content ")]//text()'
                    '[not(ancestor::style or ancestor::script)]'
                )
            content = " ".join(" ".join(content_parts).split())
            if not content:
                print("详情页未取得正文，保留待补",detail_link)
                continue

            attachment_nodes = detail_tree.xpath('//a[contains(@href,"download.jsp")]')
            attachment_names = [node.xpath('normalize-space(string(.))') or node.get("title", "").strip()
                                for node in attachment_nodes]
            attachment_links = [node.get("href") for node in attachment_nodes]

            full_attachment_links = []
            download_counts = []

            for attachment_link in attachment_links:
                full_link = urljoin(detail_response.url,attachment_link)
                full_attachment_links.append(full_link)

            if attachment_links:
                for attachment_url in full_attachment_links:
                    parsed = urlparse(attachment_url)#把完整网址拆开
                    result = parsed.query#取出问号之后的网址字符串
                    query = parse_qs(result)#字符串转字典

                    ajax_url="https://jwch.fzu.edu.cn/system/resource/code/news/click/clicktimes.jsp"
                    try:
                        owner = query["owner"][0]
                        wbfileid = query["wbfileid"][0]
                        params={
                            "wbnewsid":wbfileid,
                            "owner":owner,
                            "type":"wbnewsfile",
                            "randomid":"nattach"
                        }
                        ajax_response = get_public(ajax_url,headers,params=params)
                        ajax_response.raise_for_status()
                        data = ajax_response.json()
                        download_count = str(data["wbshowtimes"])
                        download_counts.append(download_count)
                    except (requests.exceptions.RequestException, ValueError, KeyError, TypeError):
                        print("附件下载次数请求失败",detail_link)
                        break

            row = {
                "通知人": person,
                "标题":title,
                "发布日期":date,
                "详细链接":detail_link,
                "正文":content,
                "附件名称":"|".join(attachment_names),
                "附件下载次数":"|".join(download_counts),
                "附件链接":"|".join(full_attachment_links)
            }
            if not complete(row):
                print("附件信息不完整，保留待补",detail_link)
                continue
            saved_rows[detail_link] = row
            public_rows[detail_link] = public_row(row)
            write_csv(raw_path, fieldnames, saved_rows.values())
            write_csv(output, fieldnames, public_rows.values())
            existing_links.add(detail_link)

            total_count += 1
            print("当前已爬取通知：",total_count,"条")

            if total_count >= 500:
                break

        if total_count >= 500:
            break
        if repairing:
            continue

        next_page_list = tree.xpath('//a[text()="下页"]/@href')

        if not next_page_list:
            break

        next_page = next_page_list[0]
        next_url = urljoin(response.url,next_page)
        if next_url == current_url or urlparse(next_url).hostname != "jwch.fzu.edu.cn":
            break
        current_url = next_url

        print("下一页地址：",current_url)

    if args.older_from is not None and total_count >= 500:
        write_csv(output, fieldnames, (row for row in public_rows.values() if complete(row)))
    print(f"完整正文：{total_count} 条")
