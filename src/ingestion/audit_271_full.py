"""src/ingestion/audit_271_full.py — Đối soát chéo 100% 271 trang (Chữ + Bảng + Hình vẽ) & xuất ảnh Tầng 3.

Chức năng:
1. Kiểm tra tính toàn vẹn 271 trang của data/processed/clean_ocr.md (NFC, thẻ PAGE 1..271).
2. Đối soát chéo với data/raw/Data-AI4I-Hackathon.pdf:
   - Nếu PDF có lớp chữ nhúng: so sánh tỉ lệ ký tự & số liệu (cờ nếu mất > 40%).
   - Nếu PDF là bản scan thuần (không có text layer): đo mật độ nét mực trên trang ảnh PDF + kiểm tra
     tính liên tục của chuỗi Hình X.Y / Bảng X.Y đối chiếu với Danh mục hình vẽ (trang 12-15) để phát hiện
     trang hỏng nặng, cụt, lặp token, hoặc rớt chú thích.
3. Xuất báo cáo logs/tier3_todo.md chia rõ 3 nhóm:
   - Nhóm A (Rổ ĐỎ): Trang hỏng nặng / lặp token / cụt / mất dữ liệu.
   - Nhóm B: Toàn bộ Hình vẽ / Sơ đồ cần văn bản hóa Tầng 3 (phân loại HIGH_PRIORITY vs LOW_PRIORITY).
   - Nhóm C: Cảnh báo nhẹ (lệch cột bảng, O/0, l/1, đơn vị đo, và toàn bộ dòng chứa "dài mạng").
4. Kết xuất ảnh PNG (220 DPI) vào logs/review_pages/ cho đúng các trang Nhóm A + Nhóm B (NEED_FIGURE_TEXT + HIGH_PRIORITY).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import re
import sys
import unicodedata

import pypdfium2 as pdfium

from src.ingestion.audit_ocr import CONFUSION_PATTERNS
from src.ingestion.clean_vlm_ocr import split_pages

CLEAN_OCR_PATH = Path("data/processed/clean_ocr.md")
PDF_PATH = Path("data/raw/Data-AI4I-Hackathon.pdf")
TODO_REPORT_PATH = Path("logs/tier3_todo.md")
REVIEW_PAGES_DIR = Path("logs/review_pages")

NEED_FIG_RE = re.compile(r"<!--\s*NEED_FIGURE_TEXT:\s*PAGE\s*(\d+)(?:\s*\|\s*(.*?))?\s*-->")
FIG_CAPTION_RE = re.compile(r"\b(?:Hình|HÌNH|Sơ đồ|SƠ ĐỒ)\s+(\d+\.\d+)\b([^\n]*)")
TABLE_CAPTION_RE = re.compile(r"\b(?:Bảng|BẢNG)\s+(\d+\.\d+)\b([^\n]*)")
EMPTY_PIPE_ROW_RE = re.compile(r"^\|\s*(?:\|\s*)+$")
DAI_MANG_RE = re.compile(r"dài\s+mạng", re.IGNORECASE)

# Phát hiện cụm từ/ký hiệu lặp liên tiếp >= 5 lần (ví dụ "N+, N-, N+, N-, N+,")
REPEAT_CHUNK_RE = re.compile(r"(.{2,30}?)\1{4,}")

LOW_PRIORITY_FIG_HINTS = (
    "hình ảnh chụp",
    "đồng 1 euro",
    "sản phẩm của hãng",
    "bộ nối profibus",
    "card giao diện profibus cp5412",
    "cáp đôi dây xoắn stp (siemens)",
    "cáp sợi thủy tinh công nghiệp loại duplex",
    "sơ đồ bề mặt các module",
    "mạng thực tế",
)

HIGH_PRIORITY_FIG_HINTS = (
    "khung",
    "bức điện",
    "kiến trúc",
    "giao thức",
    "mô hình",
    "osi",
    "epa",
    "truy nhập",
    "mã hóa",
    "phân chia",
    "cấu trúc",
    "ghép nối",
    "chu trình",
    "nguyên tắc",
    "xử lý sự cố",
    "đồ thị",
    "hiệu suất",
    "suy giảm",
    "truyền dẫn",
    "dịch vụ",
    "tín hiệu",
    "trạng thái logic",
    "tải đơn vị",
    "chặn đầu cuối",
    "giắc cắm",
    "rs-232",
    "rs-485",
    "profibus",
    "can",
    "devicenet",
    "modbus",
    "interbus",
    "as-i",
    "foundation fieldbus",
    "ethernet",
    "opc",
    "iec",
)


def _classify_figure_priority(caption_text: str) -> str:
    low = caption_text.lower()
    if any(hint in low for hint in LOW_PRIORITY_FIG_HINTS):
        return "LOW_PRIORITY"
    if any(hint in low for hint in HIGH_PRIORITY_FIG_HINTS):
        return "HIGH_PRIORITY"
    return "HIGH_PRIORITY"


def _has_structured_figure_description(page_text: str, fig_id: str) -> bool:
    """Kiểm tra trang có khối mô tả chi tiết cho Hình fig_id hay chưa."""
    if f"NEED_FIGURE_TEXT" in page_text and re.search(rf"Hình\s+{re.escape(fig_id)}\b", page_text):
        # Nếu ngay gần caption có NEED_FIGURE_TEXT thì chắc chắn thiếu mô tả
        pass
    lines = page_text.splitlines()
    for i, ln in enumerate(lines):
        if re.search(rf"(?:Hình|Sơ đồ)\s+{re.escape(fig_id)}\b", ln, re.IGNORECASE):
            window = "\n".join(lines[max(0, i - 14):min(len(lines), i + 15)])
            if "NEED_FIGURE_TEXT" in window:
                return False
            has_block = (
                "[HÌNH VẼ" in window
                or "Thành phần/nhãn trong hình" in window
                or "Kết nối/ý nghĩa:" in window
                or window.count("- **") >= 3
                or (window.count("| ") >= 4 and "---" in window)
            )
            if has_block:
                return True
    return False


def _detect_group_a_issues(
    page_num: int,
    page_text: str,
    pdf_embedded_text: str,
    pdf_ink_ratio: float,
) -> list[str]:
    issues: list[str] = []
    lines = page_text.splitlines()
    stripped = page_text.strip()

    # 1. Lặp dòng bảng trống | | | | (>= 5 dòng)
    consec_empty_pipes = 0
    max_empty_pipes = 0
    for ln in lines:
        s = ln.strip()
        if EMPTY_PIPE_ROW_RE.match(s) or s == "|":
            consec_empty_pipes += 1
            max_empty_pipes = max(max_empty_pipes, consec_empty_pipes)
        else:
            consec_empty_pipes = 0
    if max_empty_pipes >= 5:
        issues.append(f"Lặp {max_empty_pipes} dòng bảng trống `| | |` liên tiếp (nghi vòng lặp VLM)")

    # 2. Lặp chuỗi/cụm token liên tiếp (>= 5 lần)
    for ln in lines:
        m = REPEAT_CHUNK_RE.search(ln)
        if m:
            token = m.group(1).strip()
            if token and len(token) >= 2 and not set(token) <= {"-", "=", " ", "|", "."}:
                issues.append(f"Lặp chuỗi `{token}` liên tiếp >= 5 lần (nghi vòng lặp VLM)")
                break

    # 3. Cụt token / dài bất thường / kết thúc lửng giữa bảng hoặc giữa token
    if "```" in stripped:
        fence_lines = sum(1 for ln in lines if ln.strip().startswith("```"))
        if fence_lines % 2 == 1:
            issues.append("Thẻ code block ``` chưa đóng (nghi cắt cụt)")
    if len(stripped) >= 5000:
        issues.append(f"Độ dài trang bất thường ({len(stripped)} ký tự — nghi chạm trần token)")
    if lines:
        last_non_empty = next((ln.strip() for ln in reversed(lines) if ln.strip()), "")
        if last_non_empty == "|" or (
            last_non_empty.startswith("|") and not last_non_empty.endswith("|")
        ):
            issues.append(f"Bảng bị cắt cụt ở cuối trang: `{last_non_empty[:60]}`")
        elif last_non_empty.endswith(",") and len(stripped) > 2500:
            issues.append(f"Kết thúc lửng ở dấu phẩy sau nội dung dài (`{last_non_empty[-40:]}`)")

    # 4. Đối soát lớp chữ PDF (nếu có) hoặc mật độ nét mực PDF bản scan
    if len(pdf_embedded_text.strip()) > 50:
        ratio = len(stripped) / max(1, len(pdf_embedded_text.strip()))
        if ratio < 0.60:
            issues.append(
                f"Mất >40% ký tự so với lớp chữ PDF ({len(stripped)} vs {len(pdf_embedded_text.strip())})"
            )
        pdf_nums = set(re.findall(r"\b\d+(?:[.,]\d+)?\b", pdf_embedded_text))
        ocr_nums = set(re.findall(r"\b\d+(?:[.,]\d+)?\b", stripped))
        if len(pdf_nums) >= 5 and len(ocr_nums & pdf_nums) / len(pdf_nums) < 0.60:
            issues.append("Mất >40% số liệu so với lớp chữ PDF")
    else:
        if page_num >= 4 and pdf_ink_ratio > 0.025 and len(stripped) < 180:
            issues.append(
                f"Trang PDF có nội dung dày (ink={pdf_ink_ratio:.3f}) nhưng OCR chỉ có {len(stripped)} ký tự"
            )

    # 5. Kiểm tra riêng trang 13 (bị VLM bịa sang nội dung RS-232 DB-9/DB-25 giữa phần Danh mục hình vẽ)
    if page_num == 13 and "Hình 2.27" not in stripped and "Hình 3." not in stripped:
        issues.append("Trang Danh mục hình vẽ (nối tiếp trang 12 -> 14) bị sai nội dung sang RS-232 DB-9/DB-25")

    return issues


def _compute_pdf_page_stats(pdf: pdfium.PdfDocument, page_idx_0: int) -> tuple[str, float]:
    page = pdf[page_idx_0]
    tp = page.get_textpage()
    embedded = tp.get_text_range() or ""
    tp.close()

    # Render nhanh 36 DPI grayscale để đo tỷ lệ pixel mực (không tốn RAM)
    bitmap = page.render(scale=0.5)
    pil_gray = bitmap.to_pil().convert("L")
    hist = pil_gray.histogram()
    total_px = max(1, sum(hist))
    dark_px = sum(hist[:210])
    ink_ratio = dark_px / total_px
    bitmap.close()
    page.close()
    return embedded, ink_ratio


def _render_review_pngs(pdf: pdfium.PdfDocument, pages: list[int], out_dir: Path, dpi: int = 220) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    scale = float(dpi) / 72.0
    written: list[Path] = []
    for p in sorted(set(pages)):
        out_file = out_dir / f"page_{p:03d}.png"
        page = pdf[p - 1]
        bitmap = page.render(scale=scale)
        pil_img = bitmap.to_pil().convert("RGB")
        pil_img.save(out_file, format="PNG")
        bitmap.close()
        page.close()
        written.append(out_file)
    return written


def run_full_audit(
    clean_path: Path = CLEAN_OCR_PATH,
    pdf_path: Path = PDF_PATH,
    report_path: Path = TODO_REPORT_PATH,
    review_dir: Path = REVIEW_PAGES_DIR,
    dpi: int = 220,
) -> dict[str, object]:
    if not clean_path.exists():
        raise FileNotFoundError(f"Không tìm thấy {clean_path}")
    if not pdf_path.exists():
        raise FileNotFoundError(f"Không tìm thấy {pdf_path}")

    text = unicodedata.normalize("NFC", clean_path.read_text(encoding="utf-8"))
    pages = split_pages(text)
    page_map = {p: body for p, body in pages}

    pdf = pdfium.PdfDocument(str(pdf_path))
    total_pdf_pages = len(pdf)
    if len(pages) != total_pdf_pages:
        raise ValueError(f"Số trang clean_ocr ({len(pages)}) != PDF ({total_pdf_pages})")

    embedded_text_pages = 0
    group_a: dict[int, list[str]] = defaultdict(list)
    group_b_need_marker: list[tuple[int, str]] = []
    group_b_missing_desc: list[tuple[int, str, str, str]] = []  # (page, fig_id, priority, caption)
    group_c_tables: list[tuple[int, int, str]] = []
    group_c_confusions: list[tuple[int, int, str, str]] = []
    group_c_dai_mang: list[tuple[int, int, str]] = []

    seen_figures_body: set[str] = set()
    seen_tables_body: set[str] = set()
    toc_figures: list[str] = []

    for page_num in range(1, total_pdf_pages + 1):
        body = page_map[page_num]
        emb_text, ink_ratio = _compute_pdf_page_stats(pdf, page_num - 1)
        if len(emb_text.strip()) > 20:
            embedded_text_pages += 1

        # Nhóm A
        a_issues = _detect_group_a_issues(page_num, body, emb_text, ink_ratio)
        if a_issues:
            group_a[page_num].extend(a_issues)

        # Thu thập Danh mục hình vẽ (trang 12..15)
        if 12 <= page_num <= 15:
            for m in FIG_CAPTION_RE.finditer(body):
                toc_figures.append(m.group(1))

        # Nhóm B: NEED_FIGURE_TEXT
        for m in NEED_FIG_RE.finditer(body):
            alt = (m.group(2) or "").strip()
            group_b_need_marker.append((page_num, alt or "(không có alt-text)"))

        # Nhóm B: Hình X.Y / Sơ đồ X.Y ở phần thân sách (trang >= 16)
        if page_num >= 16:
            seen_figs_on_page: set[str] = set()
            for ln in body.splitlines():
                s = ln.strip()
                # Chỉ xét dòng chú thích hình (đầu dòng hoặc trong [HÌNH VẼ...], tránh đếm trùng câu trích dẫn "như Hình 2.1 minh họa")
                is_caption_line = bool(
                    re.match(r"^(?:#{1,6}\s*)?(?:\*\*)?(?:\[?HÌNH VẼ\s*:\s*)?(?:Hình|HÌNH|Sơ đồ|SƠ ĐỒ)\s+\d+\.\d+", s)
                )
                if not is_caption_line:
                    continue
                m_fig = FIG_CAPTION_RE.search(s)
                if not m_fig:
                    continue
                fig_id = m_fig.group(1)
                seen_figures_body.add(fig_id)
                if fig_id in seen_figs_on_page:
                    continue
                seen_figs_on_page.add(fig_id)

                if not _has_structured_figure_description(body, fig_id):
                    prio = _classify_figure_priority(s)
                    group_b_missing_desc.append((page_num, fig_id, prio, s[:100]))

            for m_tbl in TABLE_CAPTION_RE.finditer(body):
                seen_tables_body.add(m_tbl.group(1))

        # Nhóm C: Lệch cột bảng, O/0, l/1, đơn vị, "dài mạng"
        table_pipes: int | None = None
        for ln_no, ln in enumerate(body.splitlines(), start=1):
            s = ln.strip()
            if s.startswith("|") and s.endswith("|"):
                pipes = s.count("|")
                if table_pipes is None:
                    table_pipes = pipes
                elif pipes != table_pipes:
                    group_c_tables.append((page_num, ln_no, f"kỳ vọng {table_pipes} '|', thấy {pipes}: `{s[:60]}`"))
            else:
                table_pipes = None

            for err_name, pat in CONFUSION_PATTERNS:
                for m in pat.finditer(s):
                    group_c_confusions.append((page_num, ln_no, err_name, f"`{m.group(0)}` trong `{s[:70]}`"))

            if DAI_MANG_RE.search(s):
                group_c_dai_mang.append((page_num, ln_no, s[:100]))

    # Kiểm tra Hình X.Y có trong Danh mục (trang 12-15) nhưng bị rớt hoàn toàn trong thân sách
    missing_toc_figs = [fid for fid in dict.fromkeys(toc_figures) if fid not in seen_figures_body]

    # Xuất ảnh PNG (220 DPI) cho đúng các trang Nhóm A + Nhóm B (NEED_FIGURE_TEXT + HIGH_PRIORITY thiếu mô tả)
    pages_need_png: set[int] = set(group_a.keys())
    pages_need_png.update(p for p, _ in group_b_need_marker)
    pages_need_png.update(p for p, _, prio, _ in group_b_missing_desc if prio == "HIGH_PRIORITY")

    rendered_pngs = _render_review_pngs(pdf, sorted(pages_need_png), review_dir, dpi=dpi)
    pdf.close()

    # Ghi báo cáo logs/tier3_todo.md
    high_b = [item for item in group_b_missing_desc if item[2] == "HIGH_PRIORITY"]
    low_b = [item for item in group_b_missing_desc if item[2] == "LOW_PRIORITY"]

    lines_out: list[str] = [
        "# BÁO CÁO KIỂM TOÁN TOÀN DIỆN 271 TRANG & KẾ HOẠCH TẦNG 3 (`logs/tier3_todo.md`)",
        "",
        f"- **Tệp nguồn:** `{clean_path}` ({len(pages)} trang, UTF-8 NFC)",
        f"- **PDF đối soát:** `{pdf_path}` ({total_pdf_pages} trang | Trang có lớp chữ nhúng: {embedded_text_pages}/{total_pdf_pages})",
        f"- **Nhóm A (Rổ ĐỎ — Trang hỏng nặng / lặp / cụt):** {len(group_a)} trang ({sorted(group_a.keys())})",
        f"- **Nhóm B1 (`NEED_FIGURE_TEXT` từ link ảnh giả):** {len(group_b_need_marker)} vị trí",
        f"- **Nhóm B2 (Chú thích `Hình/Sơ đồ` thiếu mô tả chi tiết):** {len(group_b_missing_desc)} hình (`HIGH_PRIORITY`: {len(high_b)}, `LOW_PRIORITY`: {len(low_b)})",
        f"- **Nhóm C — Dòng bảng lệch cột:** {len(group_c_tables)} | **Lỗi O/0, l/1, đơn vị:** {len(group_c_confusions)} | **Dòng chứa `dài mạng`:** {len(group_c_dai_mang)}",
        f"- **Ảnh PNG đã kết xuất (`{review_dir}`, {dpi} DPI):** {len(rendered_pngs)} ảnh",
        "",
        "---",
        "",
        "## NHÓM A — RỔ ĐỎ (TRANG HỎNG NẶNG / LẶP TOKEN / CỤT)",
    ]
    if not group_a:
        lines_out.append("- Không phát hiện trang hỏng nặng.")
    else:
        for p in sorted(group_a):
            lines_out.append(f"### Trang {p} (`{review_dir}/page_{p:03d}.png`)")
            for iss in group_a[p]:
                lines_out.append(f"- {iss}")

    lines_out.extend([
        "",
        "---",
        "",
        "## NHÓM B — HÌNH VẼ / SƠ ĐỒ CẦN VĂN BẢN HÓA TẦNG 3",
        "",
        "### B1. Vị trí có thẻ `<!-- NEED_FIGURE_TEXT -->` (từ link ảnh giả)",
    ])
    for p, alt in group_b_need_marker:
        lines_out.append(f"- Trang {p} (`page_{p:03d}.png`): `{alt}`")

    lines_out.extend([
        "",
        f"### B2. Hình/Sơ đồ thiếu mô tả chi tiết — `HIGH_PRIORITY` ({len(high_b)} hình)",
    ])
    for p, fid, _, cap in high_b:
        lines_out.append(f"- Trang {p} (`page_{p:03d}.png`) | Hình {fid}: `{cap}`")

    lines_out.extend([
        "",
        f"### B3. Hình/Sơ đồ thiếu mô tả chi tiết — `LOW_PRIORITY` ({len(low_b)} hình)",
    ])
    for p, fid, _, cap in low_b:
        lines_out.append(f"- Trang {p} | Hình {fid}: `{cap}`")

    if missing_toc_figs:
        lines_out.extend([
            "",
            "### B4. Hình có trong Danh mục (trang 12-15) nhưng không thấy chú thích ở thân sách",
            f"- Các mã hình: {', '.join(missing_toc_figs)}",
        ])

    lines_out.extend([
        "",
        "---",
        "",
        "## NHÓM C — CẢNH BÁO NHẸ & CỤM `dài mạng` CẦN KIỂM TRA BẰNG MẮT",
        "",
        f"### C1. Dòng chứa `dài mạng` ({len(group_c_dai_mang)} dòng — KHÔNG tự động sửa để tránh hỏng 'chiều dài mạng')",
    ])
    for p, ln_no, txt in group_c_dai_mang:
        lines_out.append(f"- Trang {p}, dòng {ln_no}: `{txt}`")

    lines_out.extend([
        "",
        f"### C2. Dòng bảng lệch số cột `|` ({len(group_c_tables)} dòng)",
    ])
    for p, ln_no, desc in group_c_tables:
        lines_out.append(f"- Trang {p}, dòng {ln_no}: {desc}")

    lines_out.extend([
        "",
        f"### C3. Nghi ngờ nhầm ký tự `O/0`, `l/1`, đơn vị đo ({len(group_c_confusions)} dòng)",
    ])
    for p, ln_no, kind, desc in group_c_confusions:
        lines_out.append(f"- Trang {p}, dòng {ln_no} [{kind}]: {desc}")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines_out) + "\n", encoding="utf-8")

    return {
        "total_pages": len(pages),
        "embedded_text_pages": embedded_text_pages,
        "group_a_pages": sorted(group_a.keys()),
        "group_b_need_marker_count": len(group_b_need_marker),
        "group_b_need_marker_pages": sorted({p for p, _ in group_b_need_marker}),
        "group_b_high_count": len(high_b),
        "group_b_low_count": len(low_b),
        "group_c_tables": len(group_c_tables),
        "group_c_confusions": len(group_c_confusions),
        "group_c_dai_mang": len(group_c_dai_mang),
        "rendered_png_count": len(rendered_pngs),
        "rendered_png_pages": sorted(pages_need_png),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Kiểm toán toàn diện 271 trang và xuất ảnh review Tầng 3.")
    parser.add_argument("--clean", type=Path, default=CLEAN_OCR_PATH)
    parser.add_argument("--pdf", type=Path, default=PDF_PATH)
    parser.add_argument("--report", type=Path, default=TODO_REPORT_PATH)
    parser.add_argument("--review-dir", type=Path, default=REVIEW_PAGES_DIR)
    parser.add_argument("--dpi", type=int, default=220)
    args = parser.parse_args()

    summary = run_full_audit(
        clean_path=args.clean,
        pdf_path=args.pdf,
        report_path=args.report,
        review_dir=args.review_dir,
        dpi=args.dpi,
    )
    print(f"AUDIT_271_FULL OK -> {args.report}")
    print(f"  Group A (Red)        : {len(summary['group_a_pages'])} pages -> {summary['group_a_pages']}")
    print(f"  Group B NEED_FIGURE  : {summary['group_b_need_marker_count']} markers on {summary['group_b_need_marker_pages']}")
    print(f"  Group B Missing Desc : HIGH={summary['group_b_high_count']}, LOW={summary['group_b_low_count']}")
    print(f"  Group C              : tables={summary['group_c_tables']}, confusions={summary['group_c_confusions']}, dai_mang={summary['group_c_dai_mang']}")
    print(f"  Rendered PNGs        : {summary['rendered_png_count']} files in {args.review_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
