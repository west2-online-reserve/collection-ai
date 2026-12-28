"""虚构网页只在临时目录中使用。运行 main.py 启动自检。"""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from collector import run_batch, try_question
from questions import unique_question_ids, topic_questions
from answers import collect_question
from browser import check_access, StopCollection


# 用途：构造一张含回答编号和虚构正文的卡片。
def card(qid, aid, text):
    return f'''<div class="AnswerItem">
    <meta itemprop="url" content="/question/{qid}/answer/{aid}">
    <div class="RichContent-inner"><span class="RichText">{text}</span></div></div>'''


# 用途：生成带重复卡片、空白回答和侧栏干扰项的练习网页。
def sample(qid):
    cards = card(qid, 1, "同文") * 2 + card(qid, 2, "同文") + card(qid, 3, "   ")
    cards += card(999, 4, "其他问题")
    cards += card(qid, 5, "预览<button>阅读全文</button>")
    cards += card(qid, 6, '逗号, "引号"<br>第二行')
    cards += "".join(card(qid, i, f"虚构回答{i}") for i in range(7, 16))
    return f'''<div class="PageHeader"><h1 class="QuestionHeader-title">浮栏</h1></div><div class="QuestionHeader"><h1 class="QuestionHeader-title">虚构题{qid}</h1></div>
    <script>document.body.innerHTML='干扰'</script>
    <div class="QuestionRichText"><span class="RichText">补充</span></div>
    <div id="QuestionAnswers-answers">{cards}</div>{card(qid, 98, "侧栏")}'''


# 用途：打印输入、预期和实测，核对限制识别、续采及 CSV 内容。
def check(page, browser):
    results = []

    # 用途：记录并展示一个检查项的结果。
    def compare(label, expected, actual):
        print(label, "预期", repr(expected), "实际", repr(actual))
        results.append(expected == actual)

    compare("题目与回答链接去重", ["1", "2"],
            unique_question_ids(["/question/1", "/question/1/answer/7", "/question/2"]))
    for status, body in [(403, ""), (200, '{"error":{"code":40362}}'),
                         (200, '<div class="SignFlow">登录</div>')]:
        page.set_content(body)
        try:
            check_access(page, status)
        except StopCollection:
            compare(f"HTTP {status} {body[:12]}", "停止", "停止")
        else:
            compare("错误页面", "停止", "放行")
    page.set_content(sample(1))
    record = collect_question(page, "1")
    compare("回答按编号去重并过滤预览", ["同文", "同文", '逗号, "引号"\n第二行'],
            record["answers"][:3])
    compare("拿够就停", "虚构回答13", record["answers"][-1])
    interactive = browser.new_page(offline=True)
    interactive.set_content('''<div class="PageHeader"><h1 class="QuestionHeader-title">浮栏</h1></div><div class="QuestionHeader"><h1 class="QuestionHeader-title">虚构题</h1></div>
        <div id="QuestionAnswers-answers" style="min-height:3000px">'''
        + card(1, 1, '预览<button>阅读全文</button>') + '</div>')
    interactive.evaluate("""extra => {
        const b = document.querySelector('button');
        b.onclick = () => setTimeout(() => b.parentNode.textContent = '完整正文', 100);
        window.onscroll = () => {
            if (window.scrollY < 2000) return;
            document.querySelector('#QuestionAnswers-answers').insertAdjacentHTML('beforeend', extra);
            window.onscroll = null;
        };
    }""", "".join(card(1, n, f"新回答{n}") for n in range(2, 11)))
    answers = collect_question(interactive, "1", live=True)["answers"]
    compare("延迟展开", "完整正文", answers[0])
    compare("滚动后补齐", (10, "新回答10"), (len(answers), answers[-1]))
    interactive.set_content('<div class="QuestionHeader"><h1 class="QuestionHeader-title">题名</h1>'
                            '<div class="QuestionRichText"><span class="RichText">预览</span>'
                            '<button>显示全部</button></div></div>')
    interactive.evaluate("""() => {
        document.querySelector('button').onclick = () => {
            document.querySelector('.QuestionRichText').innerHTML = '<span class="RichText">完整描述</span>';
        };
    }""")
    compare("展开描述", "完整描述", collect_question(interactive, "1", live=True, target=0)["description"])
    # 所有导航均由本地路由返回，浏览器同时保持离线。
    links = "".join(f'<a href="/question/{i}/answer/1">题目{i}</a>' for i in range(1, 31))
    detail = sample(1).replace("<script>document.body.innerHTML='干扰'</script>", "")
    interactive.route("**/*", lambda route: route.fulfill(
        content_type="text/html; charset=utf-8",
        body=f"<main>{links}</main>" if "/topic/" in route.request.url else detail))
    ids = topic_questions(interactive)
    compare("话题页首批编号", (30, "1", "30"), (len(ids), ids[0], ids[-1]))
    compare("模拟单题导航", "达标", try_question(interactive, "1")["status"])
    interactive.close()
    with TemporaryDirectory() as tmp:
        folder = Path(tmp) / "out"
        one = Path(tmp) / "101.html"
        one.write_text('<div class="PageHeader"><h1 class="QuestionHeader-title">浮栏</h1></div><div class="QuestionHeader"><h1 class="QuestionHeader-title">借阅</h1></div><div id="QuestionAnswers-answers">'
                       + card(101, 1, "可以") + '</div>', encoding="utf-8")
        compare("未达标状态", "还差 9 条", try_question(page, "101", samples={"101": one})["status"])
        paths = {}
        for i in range(1, 11):
            path = Path(tmp) / f"{i}.html"
            path.write_text(sample(i), encoding="utf-8")
            paths[str(i)] = path
        run_batch(page, folder, dict(list(paths.items())[:9]))
        output = folder / "answers.csv"
        compare("9 题进度与最终文件", (9, False), (len(list(folder.glob("*.json"))), output.exists()))
        run_batch(page, folder, paths)
        with output.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            rows = list(reader)
            compare("表头", ["问题名", "问题具体内容", "回答信息"], reader.fieldnames)
        compare("续采后题数和行数", (10, 100), (len({r["问题名"] for r in rows}), len(rows)))
        compare("换行读回", '逗号, "引号"\n第二行', rows[2]["回答信息"])
        before = output.stat().st_mtime_ns
        run_batch(page, folder, paths)
        compare("再次运行保留文件", before, output.stat().st_mtime_ns)
    print(f"离线测试已通过 {sum(results)}/{len(results)}")
    if not all(results):
        raise SystemExit(1)
