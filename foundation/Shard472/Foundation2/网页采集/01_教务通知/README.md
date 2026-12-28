# 教务通知

[异步程序](async_notices.py) · [同步程序](notices.py) · [虚构通知样例](example.csv)

在本目录运行。默认使用模拟响应及临时 CSV，只有最后一条命令访问网站。已有同格式输出会续采，测速时请使用新文件。

```sh
python -m pip install requests lxml httpx
python async_notices.py
python async_notices.py --live --start https://jwch.fzu.edu.cn/jxtz.htm --workers 3 --limit 500 --output new.csv
```

异步版按页查重、分批并发读取详情和附件下载次数，再按原顺序写入。中断后从首页跳过已保存的网址。段落为空时退回到正文容器取文字，排除脚本与样式。附件信息存入 attachments 列的 JSON 数组，未下载附件文件。

采集结果按前 25 页顺序整理，500 个唯一网址，409 个附件。首次异步采集后补入 4 条表格正文，保留前 500 条。

## 小样本测速

同一入口、各用新文件、同样的请求前等待，使用 perf_counter 计入翻页、详情、附件计数和写入。取同一批 6 条记录，六列逐项一致。同步版 16.441 秒，异步版并发上限 3，用时 5.362 秒。加速比约为 3.07。客户端和连接复用也会影响耗时。未对全部 500 条进行双版本计时。
