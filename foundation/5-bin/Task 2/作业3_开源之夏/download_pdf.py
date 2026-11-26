from crawl import post_with_retry
from crawl import CSV_PATH
from pathlib import Path
import requests
import csv
import time

PDF_URL = "https://summer.ospp.ac.cn/api/publicApplication"
PDF_DIR = Path(__file__).parent / "pdf"


def looks_complete(data):
    return data.startswith(b"%PDF-") and b"%%EOF" in data[-1024:]


def is_complete(path):
    if not path.exists():
        return False
    data = path.read_bytes()
    return looks_complete(data)


def download_pdf(pro_id, program_code):
    payload = {"proId": str(pro_id)}
    response = post_with_retry(PDF_URL, payload, f"下载 {program_code} PDF")
    content = response.content

    if not content:
        return "无申请书（空响应）"

    if not looks_complete(content):
        return content[:200].decode("utf-8", errors="replace")

    PDF_DIR.mkdir(parents=True, exist_ok=True)
    part_path = PDF_DIR / f"{program_code}.pdf.part"
    pdf_path = PDF_DIR / f"{program_code}.pdf"
    part_path.write_bytes(content)
    part_path.replace(pdf_path)
    print(pdf_path, len(content))
    return None  # 成功


def main():
    with open(CSV_PATH, "r", newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile)
        rows = list(reader)

    todo = [
        row for row in rows if not is_complete(PDF_DIR / f"{row['programCode']}.pdf")
    ]
    print(f"已完成 {len(rows) - len(todo)} 个，待下载 {len(todo)} 个")
    batch = todo
    success_count = 0
    failures = []
    failure_fieldnames = ["program_code", "program_name", "reason"]
    for n, row in enumerate(batch, start=1):
        time.sleep(1)

        try:
            result = download_pdf(row["proId"], row["programCode"])
        except requests.RequestException as error:
            result = f"{type(error).__name__}: {error}"

        if result is not None:
            print(f"{n} / {len(batch)} 下载失败: {row['programName']}, 错误: {result}")
            failures.append(
                {
                    "program_code": row["programCode"],
                    "program_name": row["programName"],
                    "reason": result,
                }
            )
        else:
            success_count += 1
            print(f"{n} / {len(batch)} 下载成功: {row['programName']}")

    failure_csv_path = Path(__file__).parent / "data" / "ospp_pdf_failures.csv"
    with open(failure_csv_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=failure_fieldnames)
        writer.writeheader()
        writer.writerows(failures)

    print(f"成功: {success_count}, 失败: {len(failures)}")


if __name__ == "__main__":
    main()
