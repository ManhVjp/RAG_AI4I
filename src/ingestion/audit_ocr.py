"""src/ingestion/audit_ocr.py — Kiểm toán chất lượng OCR Tầng 2 (v2.2)."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import re
import sys
import unicodedata

RAW_OCR_PATH = Path("data/processed/raw_ocr.md")
CLEAN_OCR_PATH = Path("data/processed/clean_ocr.md")
REPORT_PATH = Path("logs/ocr_audit_report.md")

PAGE_RE = re.compile(r"^<!--\s*PAGE:\s*(\d+)\s*-->$")
HEADER_FOOTER_RE = re.compile(
    r"^(Mạng truyền thông công nghiệp|\d{1,3})$",
    re.IGNORECASE,
)
CONFUSION_PATTERNS = [
    ("O_vs_0", re.compile(r"\b\d+[O]\d*\b|\b[O],\d+\b")),
    (
        "l_or_I_vs_1",
        re.compile(r"\b[lI]\d+\s*(?:m|km|ms|us|μs|kbps|Mbps|kbit/s|Mbit/s|bit|byte)\b"),
    ),
    ("broken_unit", re.compile(r"\b\d+\s*(?:ps|Q)\b")),
]
OBJECT_PATTERNS = {
    "Bang": re.compile(r"\b(?:Bảng|BẢNG)\s+\d+(?:\.\d+)?"),
    "Hinh": re.compile(r"\b(?:Hình|HÌNH|Sơ đồ|SƠ ĐỒ)\s+\d+(?:\.\d+)?"),
    "CongThuc": re.compile(r"\$\$|\(\d+\.\d+\)\s*$"),
}


def _is_near_page_edge(lines: list[str], line_idx_0: int) -> bool:
    """Chỉ kiểm tra header/footer trong phạm vi 2 dòng không rỗng sát thẻ <!-- PAGE: X -->."""
    # Kiểm tra ngược lên tối đa 2 dòng không rỗng
    non_empty = 0
    for k in range(line_idx_0 - 1, -1, -1):
        s = lines[k].strip()
        if PAGE_RE.match(s):
            return True
        if s:
            non_empty += 1
            if non_empty >= 2:
                break
    # Kiểm tra xuôi xuống tối đa 2 dòng không rỗng
    non_empty = 0
    for k in range(line_idx_0 + 1, len(lines)):
        s = lines[k].strip()
        if PAGE_RE.match(s):
            return True
        if s:
            non_empty += 1
            if non_empty >= 2:
                break
    return False


def audit_and_clean(
    input_path: Path,
    write_clean: bool,
    clean_output_path: Path = CLEAN_OCR_PATH,
    report_path: Path = REPORT_PATH,
) -> dict[str, int]:
    text = unicodedata.normalize("NFC", input_path.read_text(encoding="utf-8"))
    lines = text.splitlines()

    cleaned_lines: list[str] = []
    flagged: dict[int, list[str]] = defaultdict(list)
    objects: dict[str, list[tuple[int, str]]] = defaultdict(list)

    current_page = 0
    table_pipe_count: int | None = None
    total_tables = 0
    broken_tables = 0

    for idx, line in enumerate(lines, start=1):
        m_page = PAGE_RE.match(line.strip())
        if m_page:
            current_page = int(m_page.group(1))
            table_pipe_count = None
            cleaned_lines.append(line)
            continue

        stripped = line.strip()
        if _is_near_page_edge(lines, idx - 1) and HEADER_FOOTER_RE.match(stripped):
            continue

        cleaned_lines.append(line)

        if stripped.startswith("|") and stripped.endswith("|"):
            pipes = stripped.count("|")
            if table_pipe_count is None:
                table_pipe_count = pipes
                total_tables += 1
            elif pipes != table_pipe_count:
                broken_tables += 1
                flagged[current_page].append(
                    f"Dòng {idx}: Lệch cột bảng (kỳ vọng {table_pipe_count} dấu '|', thấy {pipes}): `{stripped[:60]}`"
                )
        else:
            table_pipe_count = None

        for err_name, pat in CONFUSION_PATTERNS:
            for match in pat.finditer(stripped):
                flagged[current_page].append(
                    f"Dòng {idx} [{err_name}]: `{match.group(0)}` trong `{stripped[:70]}`"
                )

        for obj_type, pat in OBJECT_PATTERNS.items():
            for match in pat.finditer(stripped):
                objects[obj_type].append((current_page, stripped[:80]))

    if write_clean:
        clean_output_path.parent.mkdir(parents=True, exist_ok=True)
        clean_output_path.write_text("\n".join(cleaned_lines) + "\n", encoding="utf-8")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = [
        "# BÁO CÁO KIỂM TOÁN OCR (PARSE AUDIT REPORT)",
        f"- **Tệp nguồn kiểm toán:** `{input_path}`",
        f"- **Tổng số trang đã quét:** {current_page}",
        f"- **Số bảng phát hiện (Table Coverage):** {total_tables} (Số dòng lệch cột: {broken_tables})",
        f"- **Số Hình / Sơ đồ phát hiện (Figure Coverage):** {len(objects['Hinh'])}",
        f"- **Số Công thức / Khối toán phát hiện:** {len(objects['CongThuc'])}",
        f"- **Số trang bị cờ đỏ (Flagged Pages):** {len(flagged)}",
        "",
        "## Danh sách Hình vẽ / Sơ đồ cần văn bản hóa ở Tầng 3",
    ]
    for pg, desc in objects["Hinh"]:
        report.append(f"- Trang {pg}: `{desc}`")

    report.append("\n## Chi tiết các trang bị cờ đỏ")
    for pg in sorted(flagged):
        report.append(f"### Trang {pg}")
        for issue in flagged[pg]:
            report.append(f"- {issue}")

    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Audit hoàn tất ({input_path}): {report_path} | Flagged Pages: {len(flagged)} | Broken Tables: {broken_tables}")
    return {
        "total_pages": current_page,
        "total_tables": total_tables,
        "broken_tables": broken_tables,
        "flagged_pages": len(flagged),
    }


def main() -> int:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description="Kiểm toán OCR Tầng 2.")
    parser.add_argument("--input", type=Path, default=None, help="Đường dẫn file đầu vào tùy chọn.")
    parser.add_argument("--from-raw", action="store_true", help="Ép đọc lại từ raw_ocr.md.")
    parser.add_argument("--force", action="store_true", help="Cho phép ghi đè clean_ocr.md.")
    args = parser.parse_args()

    if args.input is not None:
        target = args.input
        write_clean = args.force
    elif CLEAN_OCR_PATH.exists() and not args.from_raw:
        target = CLEAN_OCR_PATH
        write_clean = False
    else:
        target = RAW_OCR_PATH
        write_clean = (not CLEAN_OCR_PATH.exists()) or args.force

    if not target.exists():
        print(f"ERROR: Không tìm thấy file đầu vào: {target}", file=sys.stderr)
        return 1

    audit_and_clean(target, write_clean)
    return 0


if __name__ == "__main__":
    sys.exit(main())
