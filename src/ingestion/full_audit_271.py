"""src/ingestion/full_audit_271.py — Tổng kiểm toán bằng chứng thật cả 271 trang (mất chữ vắt trang, kiểm kê đủ hình 1.1-5.3, sai vị trí mục)."""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

CLEAN_OCR = Path("data/processed/clean_ocr.md")
RAW_OCR = Path("data/processed/raw_ocr.md")
CHUNKS_JSONL = Path("data/processed/chunks.jsonl")
OUT_REPORT = Path("logs/full_audit_271_report.md")

PAGE_RE = re.compile(r"^<!--\s*PAGE:\s*(\d+)\s*-->$", re.MULTILINE)
# Danh sách đầy đủ số hình trong sách (từ Danh mục hình vẽ Trang 12-15)
EXPECTED_FIGURES: list[tuple[str, int]] = [
    # (Số hiệu hình, Trang in sách -> Trang PDF = trang_sach + 15)
    ("1.1", 3), ("1.2", 5),
    ("2.1", 11), ("2.2", 14), ("2.3", 16), ("2.4", 17), ("2.5", 21), ("2.6", 22),
    ("2.7", 23), ("2.8", 28), ("2.9", 30), ("2.10", 31), ("2.11", 31), ("2.12", 32),
    ("2.13", 33), ("2.14", 35), ("2.15", 39), ("2.16", 41), ("2.17", 47), ("2.18", 49),
    ("2.19", 56), ("2.20", 57), ("2.21", 58), ("2.22", 59), ("2.23", 60), ("2.24", 62),
    ("2.25", 63), ("2.26", 65), ("2.27", 78), ("2.28", 79), ("2.29", 80), ("2.30", 82),
    ("2.31", 83), ("2.32", 84), ("2.33", 84), ("2.34", 85), ("2.35", 86), ("2.36", 88),
    ("2.37", 89), ("2.38", 90), ("2.39", 92), ("2.40", 93), ("2.41", 93), ("2.42", 94),
    ("2.43", 95), ("2.44", 96), ("2.45", 97),
    ("3.1", 103), ("3.2", 104), ("3.3", 105), ("3.4", 106), ("3.5", 106), ("3.6", 107),
    ("3.7", 108), ("3.8", 109), ("3.9", 110), ("3.10", 113), ("3.11", 114), ("3.12", 116),
    ("3.13", 116), ("3.14", 117), ("3.15", 117), ("3.16", 119), ("3.17", 120), ("3.18", 121),
    ("3.19", 121), ("3.20", 122), ("3.21", 122), ("3.22", 123), ("3.23", 127), ("3.24", 128),
    ("3.25", 129), ("3.26", 130), ("3.27", 131), ("3.28", 132),
    ("4.1", 135), ("4.2", 139), ("4.3", 141), ("4.4", 143), ("4.5", 144), ("4.6", 148),
    ("4.7", 154), ("4.8", 156), ("4.9", 158), ("4.10", 162), ("4.11", 165), ("4.12", 167),
    ("4.13", 168), ("4.14", 176), ("4.15", 177), ("4.16", 184), ("4.17", 186), ("4.18", 187),
    ("4.19", 191), ("4.20", 194), ("4.21", 195), ("4.22", 197), ("4.23", 198), ("4.24", 199),
    ("4.25", 200), ("4.26", 204), ("4.27", 205), ("4.28", 206), ("4.29", 208), ("4.30", 208),
    ("4.31", 209), ("4.32", 213), ("4.33", 214), ("4.34", 215), ("4.35", 217), ("4.36", 218),
    ("4.37", 218), ("4.38", 220), ("4.39", 222), ("4.40", 223), ("4.41", 224), ("4.42", 226),
    ("4.43", 228), ("4.44", 231), ("4.45", 232), ("4.46", 235), ("4.47", 236),
    ("5.1", 247), ("5.2", 251), ("5.3", 252),
]

END_PUNCT = (".", ":", "?", "!", ")", "”", '"', "…", ";", "]", "|", "*", "$")


def split_pages(path: Path) -> dict[int, str]:
    if not path.exists():
        return {}
    text = unicodedata.normalize("NFC", path.read_text(encoding="utf-8"))
    matches = list(PAGE_RE.finditer(text))
    pages: dict[int, str] = {}
    for i, m in enumerate(matches):
        pno = int(m.group(1))
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        pages[pno] = text[start:end].strip()
    return pages


def strip_fig_and_comments(body: str) -> list[str]:
    cleaned = re.sub(r"<!-- TIER3B2?_FIG_START: \d+ -->.*?<!-- TIER3B2?_FIG_END: \d+ -->", "", body, flags=re.S)
    cleaned = re.sub(r"\[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA\].*?(?=\n\n|\Z)", "", cleaned, flags=re.S)
    cleaned = re.sub(r"<!--.*?-->", "", cleaned)
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    # Bỏ chú thích chân trang ở cuối trang để lấy đúng dòng văn bản cuối cùng
    while lines and (re.match(r"^[¹²³⁴⁵⁶⁷⁸⁹\d]+\s", lines[-1]) or lines[-1].startswith("<sup>")):
        lines.pop()
    return lines


def detect_truncated_boundaries(pages: dict[int, str], raw_pages: dict[int, str]) -> list[dict]:
    """Phát hiện mọi trang p mà câu cuối bị cụt nhưng trang p+1 lại mở đầu bằng tiêu đề mới."""
    suspects: list[dict] = []
    for p in range(16, 271):
        lines_p = strip_fig_and_comments(pages.get(p, ""))
        lines_next = strip_fig_and_comments(pages.get(p + 1, ""))
        if not lines_p or not lines_next:
            continue
        last_ln = lines_p[-1]
        first_next = lines_next[0]

        # Bỏ qua nếu cuối trang là bảng, tiêu đề, công thức hoặc đã kết thúc bằng dấu câu
        if last_ln.startswith(("|", "#", "[", "```", "$$")) or last_ln.rstrip("*").endswith(END_PUNCT):
            continue
        # Cảnh báo mạnh nếu đầu trang sau mở ngay bằng tiêu đề (#/##) hoặc bắt đầu câu mới viết hoa (không nối tiếp)
        is_next_heading = first_next.startswith("#") or re.match(r"^\*\*\d+\.\d+", first_next)
        if is_next_heading:
            raw_head = ""
            if raw_pages.get(p + 1):
                raw_head = " | ".join(raw_pages[p + 1].splitlines()[:5])[:200]
            suspects.append({
                "page_end": p,
                "page_next": p + 1,
                "last_line": last_ln[-110:],
                "next_first_line": first_next[:110],
                "raw_next_head": raw_head,
            })
    return suspects


def audit_all_figures(pages: dict[int, str]) -> list[dict]:
    """Kiểm kê trạng thái 100% các hình từ 1.1 đến 5.3 theo đúng vị trí trang PDF = trang_sach + 15."""
    rows: list[dict] = []
    for fig_no, book_p in EXPECTED_FIGURES:
        pdf_p = book_p + 15
        # Tìm quanh phạm vi [pdf_p - 1, pdf_p + 1]
        found_4part: list[int] = []
        found_old_tag: list[int] = []
        found_caption: list[int] = []

        pat_4part = re.compile(rf"1\.\s*Định danh & Vị trí:\s*Hình\s+{re.escape(fig_no)}\b", re.I)
        pat_old = re.compile(rf"\[[\*]*HÌNH VẼ[^\]]*Hình\s+{re.escape(fig_no)}\b|\[[\*]*Hình\s+{re.escape(fig_no)}\b", re.I)
        pat_cap = re.compile(rf"^(?:#+\s*|\*\*)?Hình\s+{re.escape(fig_no)}\b", re.I | re.M)

        for p in range(max(16, pdf_p - 2), min(271, pdf_p + 2) + 1):
            body = pages.get(p, "")
            if pat_4part.search(body):
                found_4part.append(p)
            if pat_old.search(body):
                found_old_tag.append(p)
            if pat_cap.search(body):
                found_caption.append(p)

        if found_4part and found_old_tag:
            status = "TRUNG_LAP (vừa có 4 phần vừa sót tag cũ)"
        elif found_4part:
            status = "OK_4PHAN"
        elif found_old_tag:
            status = "CHUA_4PHAN (chỉ có tag [HÌNH VẼ] sơ sài)"
        elif found_caption:
            status = "NHAM_BANG_HOAC_TEXT (chỉ có chú thích/bảng)"
        else:
            status = "MAT_HINH (không thấy mô tả)"

        rows.append({
            "fig": f"Hình {fig_no}",
            "expected_pdf_page": pdf_p,
            "book_page": book_p,
            "status": status,
            "found_4part": found_4part,
            "found_old": found_old_tag,
            "found_cap": found_caption,
        })
    return rows


def check_figure_chunks_bleed() -> list[str]:
    """Bắt lỗi chunk figure nuốt nhầm văn bản trang kế tiếp (như sec_2_3_3_p46_fig03)."""
    bleeds: list[str] = []
    if not CHUNKS_JSONL.exists():
        return bleeds
    for line in CHUNKS_JSONL.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        c = json.loads(line)
        if c["chunk_type"] == "figure" and c["page_start"] != c["page_end"]:
            bleeds.append(f"{c['chunk_id']} (Trang {c['page_start']}->{c['page_end']})")
    return bleeds


def main() -> int:
    pages = split_pages(CLEAN_OCR)
    raw_pages = split_pages(RAW_OCR)

    truncs = detect_truncated_boundaries(pages, raw_pages)
    figs = audit_all_figures(pages)
    bleeds = check_figure_chunks_bleed()

    ok_figs = [f for f in figs if f["status"] == "OK_4PHAN"]
    bad_figs = [f for f in figs if f["status"] != "OK_4PHAN"]

    lines = [
        "# BÁO CÁO TỔNG KIỂM TOÁN BẰNG CHỨNG THẬT — CẢ 271 TRANG",
        "",
        "## 1. Tóm tắt bức tranh thực tế (KHÔNG che lỗi)",
        f"- Tổng số hình theo Danh mục hình vẽ (Hình 1.1 → 5.3): **{len(figs)}**",
        f"  - Đạt chuẩn 4 phần sạch (`OK_4PHAN`): **{len(ok_figs)}**",
        f"  - Chưa chuẩn / Sơ sài / Nhận nhầm bảng-text / Trùng / Mất: **{len(bad_figs)}**",
        f"- Số ranh giới chuyển trang nghi **MẤT ĐOẠN VĂN BẢN** (câu cuối cụt → đầu trang sau nhảy tiêu đề): **{len(truncs)}**",
        f"- Số chunk `figure` nghi **NUỐT NHẦM VĂN BẢN TRANG SAU**: **{len(bleeds)}**",
        "",
        "## 2. Danh sách ranh giới trang bị CỤT CÂU / MẤT VĂN BẢN (cần đối chiếu PDF gốc)",
    ]
    for t in truncs:
        lines.append(f"- **Trang {t['page_end']} → {t['page_next']}** (sách {t['page_end']-15} → {t['page_next']-15}):")
        lines.append(f"  - Cuối Tr.{t['page_end']}: `...{t['last_line']}`")
        lines.append(f"  - Đầu Tr.{t['page_next']}: `{t['next_first_line']}`")
        if t["raw_next_head"]:
            lines.append(f"  - Đầu Tr.{t['page_next']} trong `raw_ocr.md`: `{t['raw_next_head']}`")

    lines.append("")
    lines.append("## 3. Danh sách chunk `figure` nuốt nhầm văn bản trang kế tiếp")
    lines.extend([f"- `{b}`" for b in bleeds] or ["- Không có."])

    lines.append("")
    lines.append(f"## 4. Kiểm kê toàn bộ {len(bad_figs)} hình CHƯA ĐẠT CHUẨN 4 PHẦN (trên tổng {len(figs)} hình)")
    lines.append("| Hình | Trang PDF (Sách) | Trạng thái | Vị trí thấy trong clean_ocr |")
    lines.append("| :--- | :---: | :--- | :--- |")
    for f in bad_figs:
        locs = sorted(set(f["found_4part"] + f["found_old"] + f["found_cap"]))
        lines.append(f"| {f['fig']} | {f['expected_pdf_page']} ({f['book_page']}) | {f['status']} | {locs} |")

    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("=" * 76)
    print("FULL_AUDIT_271 HOÀN TẤT")
    print(f"  - Tổng hình kiểm kê      : {len(figs)} (OK_4PHAN={len(ok_figs)}, CẦN_SỬA={len(bad_figs)})")
    print(f"  - Ranh giới nghi mất chữ : {len(truncs)}")
    print(f"  - Figure nuốt văn trang  : {len(bleeds)}")
    print(f"  - Báo cáo đầy đủ tại     : {OUT_REPORT}")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    sys.exit(main())