import csv
import re
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile


TASK_DIR = Path(__file__).resolve().parents[1]
# 开发版数据在上一级，提交版数据与 crawler 同级。
DEVELOPMENT = TASK_DIR.name == "fountation2"
ROOT = TASK_DIR.parent if DEVELOPMENT else TASK_DIR
PRIVATE = ROOT / ".foundation2-private" if DEVELOPMENT else Path.home() / ".foundation2-private" / "task2"

CONTACT_PATTERNS = (
    (re.compile(r"(?i)[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"), "[邮箱已脱敏]"),
    (re.compile(r"(?<!\d)(?:(?:\+?86)[ -]?)?1[3-9]\d(?:[ -]?\d){8}(?!\d)"), "[电话已脱敏]"),
    (re.compile(r"(?<!\d)0\d{2,3}[ -]\d{7,8}(?!\d)|\(0\d{2,3}\)\s*\d{7,8}(?!\d)"), "[电话已脱敏]"),
    (
        re.compile(r"((?:联系|咨询|办公|值班|座机)?电话|手机号(?:码)?)(\s*[：:]?\s*)(?:0\d{2,3})?[2-9]\d{6,7}(?!\d)"),
        r"\1\2[电话已脱敏]",
    ),
    (
        re.compile(r"(?i)((?:QQ群(?:号)?|QQ(?:号码|号)?|微信(?:号码|号)?)[：:\s]+)[A-Z0-9_][A-Z0-9_-]{4,19}\b"),
        r"\1[联系方式已脱敏]",
    ),
)


def redact_contacts(text):
    for pattern, replacement in CONTACT_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def private_csv(public_path):
    PRIVATE.mkdir(parents=True, exist_ok=True)
    private_path = PRIVATE / public_path.name
    if public_path.exists() and not private_path.exists():
        with NamedTemporaryFile(dir=PRIVATE, delete=False) as file:
            temporary = Path(file.name)
        try:
            copyfile(public_path, temporary)
            temporary.replace(private_path)
        finally:
            temporary.unlink(missing_ok=True)
    return private_path


def read_csv(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, fieldnames, records):
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        with temporary.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
