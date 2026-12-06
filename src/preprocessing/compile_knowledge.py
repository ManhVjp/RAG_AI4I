"""src/preprocessing/compile_knowledge.py — Biên dịch clean_ocr.md thành Kho tri thức 3 lớp (NFC, v2).

Cải tiến v2:
- Tự động phân biệt 4 dạng bảng (chuẩn dọc, 2 cột Key-Value không tiêu đề, bảng ngang chuyển vị như
  Bảng 3.1/2.7/4.1, và bảng khung bit HDLC/UART) -> triệt tiêu 100% lỗi lệch cặp Key-Value.
- Dò tiêu đề bảng cả trước và sau bảng (bắt đủ chú thích Hình 2.18, Hình 4.1 nằm dưới bảng) và gỡ dấu '**'.
- Không tạo tiểu mục cha rỗng/chỉ có 1 dòng tiêu đề (sec_2_5, sec_2_6, sec_5_1, sec_5_3).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

from src.retrieval.text_norm import normalize_nfc

CLEAN_OCR_PATH = Path("data/processed/clean_ocr.md")
PARENT_SECTIONS_PATH = Path("data/processed/parent_sections.json")
CHUNKS_PATH = Path("data/processed/chunks.jsonl")

CHAPTER_RANGES: list[tuple[int, int, int, str]] = [
    (16, 25, 1, "Mở đầu"),
    (26, 116, 2, "Cơ sở kỹ thuật"),
    (117, 148, 3, "Các thành phần hệ thống mạng"),
    (149, 252, 4, "Các hệ thống bus tiêu biểu"),
    (253, 271, 5, "Một số vấn đề trong tích hợp hệ thống"),
]

PAGE_HEADER_RE = re.compile(r"^<!--\s*PAGE:\s*(\d+)\s*-->$", re.MULTILINE)
INTERNAL_COMMENT_RE = re.compile(r"^<!--\s*(?:TIER3B2?_FIG_(?:START|END)|TABLE_SPAN).*?-->$")
TABLE_SPAN_RE = re.compile(r"^<!--\s*TABLE_SPAN:\s*([\d\-]+)\s*-->$")

SECTION_HEADING_RE = re.compile(
    r"^(?:#{1,4}\s*|\*\*)(\d+\.\d+(?:\.\d+)?)\.?[\s:]+(.+?)(?:\*\*)?$"
)
CAPTION_RE = re.compile(r"^(?:[#*\s]*)(Bảng|BẢNG|Hình|HÌNH)\s+\d+(?:\.\d+)?\b.*$")
GLOSSARY_RE = re.compile(r"^(?:#{1,3}\s*|\*\*)Danh mục thuật ngữ(?:\*\*)?\s*$", re.IGNORECASE)
SEPARATOR_CELL_RE = re.compile(r"^:?-{2,}:?$")

# Các từ khóa tiêu đề cột chuẩn (dùng để phân biệt bảng có tiêu đề vs bảng 2 cột Key-Value thuần)
GENERIC_COL_HEADERS = {
    "thông số", "nhóm dịch vụ", "dịch vụ", "ký hiệu", "dải tần", "đặc tính",
    "osi", "tcp/ip", "hình vẽ", "tên", "mã", "chân", "loại", "kiểu",
    "phương pháp", "hệ thống", "tiêu chuẩn", "chức năng", "địa chỉ", "chỉ số",
    "chi số", "tầng / lớp", "cột 1", "hàng / mục", "bit", "trường", "lớp",
    "mã lệnh", "tên dịch vụ", "nhiệm vụ", "yêu cầu", "tiêu chí", "ứng dụng",
}

# Nhãn hàng đầu tiên báo hiệu bảng ngang chuyển vị (giá trị nằm theo từng cột)
TRANSPOSED_ROW0_HINTS = (
    "tốc độ", "awg", "bộ cung cấp nguồn", "phương pháp", "chiều dài cáp",
)

PROSE_TARGET_WORDS = 280
PROSE_MIN_WORDS = 90
PROSE_OVERLAP_WORDS = 40
MAX_ROWS_PER_TABLE_CHUNK = 12


def _nfc_multiline(text: str) -> str:
    if not text:
        return ""
    lines = [re.sub(r"[ \t]+", " ", unicodedata.normalize("NFC", ln)).rstrip() for ln in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _clean_cell(cell: str) -> str:
    txt = re.sub(r"<br\s*/?>", "; ", cell, flags=re.IGNORECASE)
    txt = re.sub(r"</?sub>", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"</?sup>", "^", txt, flags=re.IGNORECASE)
    txt = txt.replace("**", "")
    return normalize_nfc(txt)


def _clean_title(raw: str) -> str:
    txt = re.sub(r"^[#*\s]+", "", raw.strip())
    txt = txt.replace("**", "").strip()
    return normalize_nfc(txt)


def _chapter_for_page(page_no: int) -> tuple[int, str]:
    for p_start, p_end, ch_num, ch_title in CHAPTER_RANGES:
        if p_start <= page_no <= p_end:
            return ch_num, ch_title
    return 0, "Phần đầu"


def _is_table_line(line: str) -> bool:
    s = line.strip()
    return s.startswith("|") and s.endswith("|") and s.count("|") >= 2


def _is_separator_row(cells: list[str]) -> bool:
    non_empty = [c.strip() for c in cells if c.strip()]
    return bool(non_empty) and all(SEPARATOR_CELL_RE.match(c) for c in non_empty)


def _split_md_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _parse_pages(text: str) -> list[tuple[int, str]]:
    matches = list(PAGE_HEADER_RE.finditer(text))
    pages: list[tuple[int, str]] = []
    for i, m in enumerate(matches):
        pno = int(m.group(1))
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        pages.append((pno, text[start:end].strip()))
    return pages


def _build_sections(pages: list[tuple[int, str]]) -> list[dict[str, Any]]:
    sections: list[dict[str, Any]] = []
    seen_sections: set[str] = set()
    current_sec: dict[str, Any] | None = None
    last_chapter = 0

    def start_section(sec_id: str, ch_num: int, ch_title: str, title: str, page_no: int) -> dict[str, Any]:
        sec = {
            "section_id": sec_id,
            "chapter": ch_num,
            "chapter_title": ch_title,
            "title": _clean_title(title),
            "page_start": page_no,
            "page_end": page_no,
            "line_items": [],
        }
        sections.append(sec)
        seen_sections.add(sec_id)
        return sec

    for page_no, body in pages:
        if page_no < 16:
            continue

        ch_num, ch_title = _chapter_for_page(page_no)
        if ch_num != last_chapter:
            last_chapter = ch_num
            current_sec = start_section(
                f"sec_{ch_num}_0", ch_num, ch_title, f"Chương {ch_num}: {ch_title}", page_no
            )

        for line in body.splitlines():
            stripped = line.strip()

            if page_no >= 268 and GLOSSARY_RE.match(stripped) and "sec_5_glossary" not in seen_sections:
                current_sec = start_section(
                    "sec_5_glossary", 5, ch_title, "Danh mục thuật ngữ", page_no
                )
                current_sec["line_items"].append((page_no, line))
                continue

            m_sec = SECTION_HEADING_RE.match(stripped)
            if m_sec and not stripped.startswith("|"):
                sec_num_str = m_sec.group(1)
                sec_title_rest = _clean_title(m_sec.group(2))
                major_num = int(sec_num_str.split(".")[0])
                sec_id = "sec_" + sec_num_str.replace(".", "_")

                if major_num == ch_num and sec_id not in seen_sections and len(sec_title_rest) <= 120:
                    current_sec = start_section(
                        sec_id, ch_num, ch_title, f"{sec_num_str} {sec_title_rest}", page_no
                    )
                    current_sec["line_items"].append((page_no, line))
                    continue

            assert current_sec is not None
            current_sec["page_end"] = max(current_sec["page_end"], page_no)
            current_sec["line_items"].append((page_no, line))
        if current_sec is not None:
            current_sec["line_items"].append((page_no, ""))
    # Loại bỏ các mục vỏ rỗng chỉ có đúng 1 dòng tiêu đề (không có nội dung thân bài trước tiểu mục con)
    valid_sections: list[dict[str, Any]] = []
    for sec in sections:
        non_empty = [ln.strip() for _, ln in sec["line_items"] if ln.strip() and not INTERNAL_COMMENT_RE.match(ln.strip())]
        if not non_empty:
            continue
        if len(non_empty) == 1 and (SECTION_HEADING_RE.match(non_empty[0]) or non_empty[0].startswith("# Chương")):
            continue
        valid_sections.append(sec)

    return valid_sections


def _classify_table(headers: list[str], data_rows: list[list[str]]) -> str:
    """Phân loại cấu trúc bảng: kv_2col | transposed | headerless_frame | standard."""
    num_cols = len(headers)
    h0_low = headers[0].lower()

    # 1. Bảng khung bit không tiêu đề (HDLC control I/S/U-Format, HDLC frame 01111110, UART Start..Stop)
    if h0_low in ("i-format", "s-format", "u-format"):
        return "headerless_rows"
    if h0_low in ("start", "01111110") and len(data_rows) == 1:
        return "frame_2row"

    # 2. Bảng 2 cột dạng Thuộc tính | Giá trị không có hàng tiêu đề (VD: Bảng 2.5 MBP)
    if num_cols == 2 and len(data_rows) >= 2:
        is_generic = (
            h0_low in GENERIC_COL_HEADERS
            or h0_low.startswith("$")
            or h0_low.isdigit()
            or "dịch vụ" in h0_low
            or "thông số" in h0_low
            or "tần số" in h0_low
            or "thuật ngữ" in h0_low
        )
        if not is_generic:
            return "kv_2col"

    # 3. Bảng ngang chuyển vị (VD: Bảng 4.1 PROFIBUS, Bảng 3.1 AWG, Bảng 2.7 IEC 1158-2, Hình 2.45)
    if num_cols >= 3 and 1 <= len(data_rows) <= 5:
        if any(h0_low.startswith(hint) for hint in TRANSPOSED_ROW0_HINTS):
            if all(r[0].strip() for r in data_rows):
                return "transposed"

    return "standard"


def _compile_table_chunks(
    table_lines: list[tuple[int, str]],
    table_title: str,
    span_note: str | None,
    sec: dict[str, Any],
    chunk_counter: list[int],
) -> list[dict[str, Any]]:
    p_start = table_lines[0][0]
    p_end = table_lines[-1][0]
    if span_note and "-" in span_note:
        parts = span_note.split("-")
        if parts[0].isdigit() and parts[1].isdigit():
            p_start = min(p_start, int(parts[0]))
            p_end = max(p_end, int(parts[1]))

    raw_rows = [_split_md_row(ln) for _, ln in table_lines]
    if not raw_rows:
        return []

    headers_raw = raw_rows[0]
    data_rows_raw = raw_rows[2:] if (len(raw_rows) >= 2 and _is_separator_row(raw_rows[1])) else raw_rows[1:]
    num_cols = max(len(headers_raw), max((len(r) for r in data_rows_raw), default=0))

    headers = [
        _clean_cell(headers_raw[c]) if c < len(headers_raw) else ""
        for c in range(num_cols)
    ]
    data_rows = [
        [_clean_cell(r[c]) if c < len(r) else "" for c in range(num_cols)]
        for r in data_rows_raw
    ]
    if not data_rows:
        data_rows = [["" for _ in range(num_cols)]]

    tbl_kind = _classify_table(headers, data_rows)

    # Đặt tên mặc định cho cột tiêu đề trống (chỉ áp dụng cho bảng chuẩn)
    display_headers = [
        h if h else ("Hàng / Mục" if c == 0 else f"Cột {c + 1}")
        for c, h in enumerate(headers)
    ]

    clean_title = _clean_title(table_title)
    page_label = f"Trang {p_start}" if p_start == p_end else f"Trang {p_start}-{p_end}"
    prefix = f"[Chương {sec['chapter']} | {sec['title']} | {page_label} | {clean_title}]"

    # Xây dựng các nhóm KV và Markdown tương ứng với từng kiểu bảng
    out_chunks: list[dict[str, Any]] = []

    if tbl_kind == "transposed":
        chunk_counter[0] += 1
        md_lines = [
            f"### {clean_title} ({page_label})",
            "| " + " | ".join(display_headers) + " |",
            "| " + " | ".join("---" for _ in display_headers) + " |",
        ] + ["| " + " | ".join(v if v else " " for v in r) + " |" for r in data_rows]

        kv_lines = [prefix]
        search_sents = [prefix]
        for c in range(1, num_cols):
            pairs = []
            if headers[c]:
                pairs.append(f"{display_headers[0]}: {headers[c]}")
            for r in data_rows:
                if r[c]:
                    pairs.append(f"{r[0]}: {r[c]}")
            if pairs:
                kv_lines.append(f"- Mục {c}: " + " | ".join(pairs))
                search_sents.append("; ".join(pairs) + ".")

        out_chunks.append(
            {
                "chunk_id": f"{sec['section_id']}_p{p_start}_tbl{chunk_counter[0]:02d}",
                "chunk_type": "table",
                "chapter": sec["chapter"],
                "chapter_title": sec["chapter_title"],
                "section_title": sec["title"],
                "parent_section_id": sec["section_id"],
                "page_start": p_start,
                "page_end": p_end,
                "table_title": clean_title,
                "search_text": normalize_nfc(" ".join(search_sents)),
                "kv_context_text": _nfc_multiline("\n".join(kv_lines)),
                "raw_markdown": _nfc_multiline("\n".join(md_lines)),
            }
        )
        return out_chunks

    if tbl_kind == "frame_2row":
        chunk_counter[0] += 1
        md_lines = [
            f"### {clean_title} ({page_label})",
            "| " + " | ".join(display_headers) + " |",
            "| " + " | ".join("---" for _ in display_headers) + " |",
            "| " + " | ".join(v if v else " " for v in data_rows[0]) + " |",
        ]
        items = []
        for c in range(num_cols):
            top = headers[c]
            bot = data_rows[0][c]
            if top and bot:
                items.append(f"{top} ({bot})")
            elif top:
                items.append(top)
            elif bot:
                items.append(bot)
        line_str = " | ".join(items)
        out_chunks.append(
            {
                "chunk_id": f"{sec['section_id']}_p{p_start}_tbl{chunk_counter[0]:02d}",
                "chunk_type": "table",
                "chapter": sec["chapter"],
                "chapter_title": sec["chapter_title"],
                "section_title": sec["title"],
                "parent_section_id": sec["section_id"],
                "page_start": p_start,
                "page_end": p_end,
                "table_title": clean_title,
                "search_text": normalize_nfc(f"{prefix} Thứ tự trường/bit từ trái sang phải: {line_str}."),
                "kv_context_text": _nfc_multiline(f"{prefix}\n- Thứ tự trường/bit từ trái sang phải: {line_str}"),
                "raw_markdown": _nfc_multiline("\n".join(md_lines)),
            }
        )
        return out_chunks

    if tbl_kind in ("kv_2col", "headerless_rows"):
        all_rows = [headers] + data_rows
        row_groups = [
            all_rows[i : i + MAX_ROWS_PER_TABLE_CHUNK]
            for i in range(0, len(all_rows), MAX_ROWS_PER_TABLE_CHUNK)
        ]
        for g_idx, group in enumerate(row_groups, start=1):
            chunk_counter[0] += 1
            part_tag = f" (Phần {g_idx}/{len(row_groups)})" if len(row_groups) > 1 else ""
            header_line = f"{prefix}{part_tag}"
            md_cols = ["Thuộc tính", "Giá trị"] if tbl_kind == "kv_2col" else [f"Trường {c+1}" for c in range(num_cols)]
            md_lines = [
                f"### {clean_title}{part_tag} ({page_label})",
                "| " + " | ".join(md_cols) + " |",
                "| " + " | ".join("---" for _ in md_cols) + " |",
            ] + ["| " + " | ".join(v if v else " " for v in r) + " |" for r in group]

            kv_lines = [header_line]
            search_sents = [header_line]
            for r_idx, r in enumerate(group, start=1):
                if tbl_kind == "kv_2col":
                    entry = f"{r[0]}: {r[1]}" if (r[0] and r[1]) else (r[0] or r[1])
                    kv_lines.append(f"- {entry}")
                    search_sents.append(entry + ".")
                else:
                    entry = " | ".join(v for v in r if v)
                    kv_lines.append(f"- Hàng {r_idx}: {entry}")
                    search_sents.append(entry + ".")

            out_chunks.append(
                {
                    "chunk_id": f"{sec['section_id']}_p{p_start}_tbl{chunk_counter[0]:02d}",
                    "chunk_type": "table",
                    "chapter": sec["chapter"],
                    "chapter_title": sec["chapter_title"],
                    "section_title": sec["title"],
                    "parent_section_id": sec["section_id"],
                    "page_start": p_start,
                    "page_end": p_end,
                    "table_title": normalize_nfc(clean_title + part_tag),
                    "search_text": normalize_nfc(" ".join(search_sents)),
                    "kv_context_text": _nfc_multiline("\n".join(kv_lines)),
                    "raw_markdown": _nfc_multiline("\n".join(md_lines)),
                }
            )
        return out_chunks

    # Bảng chuẩn có dòng tiêu đề cột (standard)
    row_groups = [
        data_rows[i : i + MAX_ROWS_PER_TABLE_CHUNK]
        for i in range(0, len(data_rows), MAX_ROWS_PER_TABLE_CHUNK)
    ]
    for g_idx, group in enumerate(row_groups, start=1):
        chunk_counter[0] += 1
        part_tag = f" (Phần {g_idx}/{len(row_groups)})" if len(row_groups) > 1 else ""
        header_line = f"{prefix}{part_tag}"
        md_lines = [
            f"### {clean_title}{part_tag} ({page_label})",
            "| " + " | ".join(display_headers) + " |",
            "| " + " | ".join("---" for _ in display_headers) + " |",
        ]
        kv_lines = [header_line]
        search_sents = [header_line]

        for r_idx, row in enumerate(group, start=1):
            md_lines.append("| " + " | ".join(v if v else " " for v in row) + " |")
            pairs = [f"{display_headers[c]}: {row[c]}" for c in range(num_cols) if row[c]]
            if not pairs:
                pairs = [f"Các trường: {', '.join(display_headers)}"]
            kv_lines.append(f"- Hàng {r_idx}: " + " | ".join(pairs))
            search_sents.append("; ".join(pairs) + ".")

        out_chunks.append(
            {
                "chunk_id": f"{sec['section_id']}_p{p_start}_tbl{chunk_counter[0]:02d}",
                "chunk_type": "table",
                "chapter": sec["chapter"],
                "chapter_title": sec["chapter_title"],
                "section_title": sec["title"],
                "parent_section_id": sec["section_id"],
                "page_start": p_start,
                "page_end": p_end,
                "table_title": normalize_nfc(clean_title + part_tag),
                "search_text": normalize_nfc(" ".join(search_sents)),
                "kv_context_text": _nfc_multiline("\n".join(kv_lines)),
                "raw_markdown": _nfc_multiline("\n".join(md_lines)),
            }
        )

    return out_chunks


def _split_prose_into_chunks(
    prose_items: list[tuple[int, str]],
    sec: dict[str, Any],
    chunk_counter: list[int],
) -> list[dict[str, Any]]:
    paragraphs: list[tuple[int, int, str]] = []
    buf_lines: list[str] = []
    buf_pages: list[int] = []

    def flush_para() -> None:
        if buf_lines:
            para_txt = normalize_nfc(" ".join(buf_lines))
            if para_txt:
                paragraphs.append((min(buf_pages), max(buf_pages), para_txt))
            buf_lines.clear()
            buf_pages.clear()

    for pno, line in prose_items:
        s = line.strip()
        if not s:
            flush_para()
        else:
            buf_lines.append(s)
            buf_pages.append(pno)
    flush_para()

    if not paragraphs:
        return []

    expanded_paras: list[tuple[int, int, str]] = []
    for p_s, p_e, p_txt in paragraphs:
        words = p_txt.split()
        if len(words) <= 360:
            expanded_paras.append((p_s, p_e, p_txt))
        else:
            step = PROSE_TARGET_WORDS - PROSE_OVERLAP_WORDS
            for start in range(0, len(words), step):
                sub = " ".join(words[start : start + PROSE_TARGET_WORDS])
                if sub:
                    expanded_paras.append((p_s, p_e, sub))
                if start + PROSE_TARGET_WORDS >= len(words):
                    break

    chunks_out: list[dict[str, Any]] = []
    cur_paras: list[tuple[int, int, str]] = []
    cur_words = 0

    def emit_chunk(items: list[tuple[int, int, str]], carry_prefix_words: str = "") -> str:
        chunk_counter[0] += 1
        p_s = min(x[0] for x in items)
        p_e = max(x[1] for x in items)
        body_text = "\n\n".join(x[2] for x in items)
        if carry_prefix_words:
            body_text = carry_prefix_words + "\n\n" + body_text
        page_label = f"Trang {p_s}" if p_s == p_e else f"Trang {p_s}-{p_e}"
        header = f"[Chương {sec['chapter']} | {sec['title']} | {page_label}]"
        chunks_out.append(
            {
                "chunk_id": f"{sec['section_id']}_p{p_s}_c{chunk_counter[0]:02d}",
                "chunk_type": "prose",
                "chapter": sec["chapter"],
                "chapter_title": sec["chapter_title"],
                "section_title": sec["title"],
                "parent_section_id": sec["section_id"],
                "page_start": p_s,
                "page_end": p_e,
                "table_title": None,
                "search_text": normalize_nfc(f"{header} {body_text}"),
                "kv_context_text": _nfc_multiline(f"{header}\n{body_text}"),
                "raw_markdown": None,
            }
        )
        all_words = " ".join(x[2] for x in items).split()
        return " ".join(all_words[-PROSE_OVERLAP_WORDS:]) if len(all_words) > PROSE_OVERLAP_WORDS else ""

    overlap_carry = ""
    for para in expanded_paras:
        w = len(para[2].split())
        if cur_paras and cur_words + w > PROSE_TARGET_WORDS and cur_words >= PROSE_MIN_WORDS:
            overlap_carry = emit_chunk(cur_paras, overlap_carry)
            cur_paras = [para]
            cur_words = w
        else:
            cur_paras.append(para)
            cur_words += w

    if cur_paras:
        if cur_words < 45 and chunks_out and chunks_out[-1]["chunk_type"] == "prose":
            prev = chunks_out[-1]
            p_e = max(prev["page_end"], max(x[1] for x in cur_paras))
            extra_txt = "\n\n".join(x[2] for x in cur_paras)
            prev["page_end"] = p_e
            new_lbl = f"Trang {prev['page_start']}" if prev["page_start"] == p_e else f"Trang {prev['page_start']}-{p_e}"
            prev["search_text"] = re.sub(r"\|\s*Trang\s+\d+(?:-\d+)?\]", f"| {new_lbl}]", prev["search_text"], count=1)
            prev["kv_context_text"] = re.sub(r"\|\s*Trang\s+\d+(?:-\d+)?\]", f"| {new_lbl}]", prev["kv_context_text"], count=1)
            prev["search_text"] = normalize_nfc(prev["search_text"] + " " + extra_txt)
            prev["kv_context_text"] = _nfc_multiline(prev["kv_context_text"] + "\n\n" + extra_txt)
        else:
            emit_chunk(cur_paras, overlap_carry)

    return chunks_out


def _emit_figure_block(
    fig_lines: list[tuple[int, str]],
    sec: dict[str, Any],
    chunk_counter: list[int],
) -> list[dict[str, Any]]:
    if not fig_lines:
        return []

    out: list[dict[str, Any]] = []
    sub_blocks: list[list[tuple[int, str]]] = []
    cur: list[tuple[int, str]] = []
    for item in fig_lines:
        if item[1].strip().startswith("[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]") and cur:
            sub_blocks.append(cur)
            cur = [item]
        else:
            cur.append(item)
    if cur:
        sub_blocks.append(cur)

    for blk in sub_blocks:
        p_s = min(x[0] for x in blk)
        p_e = max(x[0] for x in blk)
        body_text = _nfc_multiline("\n".join(x[1] for x in blk))
        if not body_text:
            continue

        chunk_counter[0] += 1
        page_label = f"Trang {p_s}" if p_s == p_e else f"Trang {p_s}-{p_e}"
        header = f"[Chương {sec['chapter']} | {sec['title']} | {page_label} | Hình vẽ]"
        out.append(
            {
                "chunk_id": f"{sec['section_id']}_p{p_s}_fig{chunk_counter[0]:02d}",
                "chunk_type": "figure",
                "chapter": sec["chapter"],
                "chapter_title": sec["chapter_title"],
                "section_title": sec["title"],
                "parent_section_id": sec["section_id"],
                "page_start": p_s,
                "page_end": p_e,
                "table_title": None,
                "search_text": normalize_nfc(f"{header} {body_text}"),
                "kv_context_text": _nfc_multiline(f"{header}\n{body_text}"),
                "raw_markdown": None,
            }
        )

        k = 0
        while k < len(blk):
            if _is_table_line(blk[k][1]):
                emb_tbl: list[tuple[int, str]] = []
                while k < len(blk) and _is_table_line(blk[k][1]):
                    emb_tbl.append(blk[k])
                    k += 1
                m_fig = re.search(r"1\.\s*Định danh & Vị trí:\s*(.+)", body_text)
                emb_title = m_fig.group(1).split(",")[0].strip() if m_fig else f"Bảng trong hình ({sec['title']})"
                out.extend(_compile_table_chunks(emb_tbl, emb_title, None, sec, chunk_counter))
            else:
                k += 1

    return out


def _extract_section_chunks(sec: dict[str, Any]) -> list[dict[str, Any]]:
    items: list[tuple[int, str]] = sec["line_items"]
    n = len(items)
    chunks: list[dict[str, Any]] = []
    prose_buf: list[tuple[int, str]] = []
    chunk_counter = [0]

    def flush_prose() -> None:
        if prose_buf:
            chunks.extend(_split_prose_into_chunks(prose_buf, sec, chunk_counter))
            prose_buf.clear()

    def infer_table_title(
        prev_prose: list[tuple[int, str]],
        after_items: list[tuple[int, str]],
        fallback_page: int,
    ) -> str:
        # Ưu tiên 1: dòng chú thích "Bảng X.Y" hoặc "Hình X.Y" ngay trước bảng
        for _, ln in reversed(prev_prose[-6:]):
            s = ln.strip()
            if not s:
                continue
            if CAPTION_RE.match(s) and len(s) <= 120:
                return _clean_title(s)
        # Ưu tiên 2: dòng chú thích "Hình X.Y" hoặc "Bảng X.Y" ngay sau bảng (trong 4 dòng kế tiếp)
        checked = 0
        for _, ln in after_items[:6]:
            s = ln.strip()
            if not s or INTERNAL_COMMENT_RE.match(s):
                continue
            checked += 1
            if CAPTION_RE.match(s) and len(s) <= 120:
                return _clean_title(s)
            if checked >= 2:
                break
        # Ưu tiên 3: tiêu đề gần nhất trước bảng (ngắn <= 100 ký tự)
        for _, ln in reversed(prev_prose[-5:]):
            s = ln.strip()
            if not s:
                continue
            if s.startswith("#") or (len(s) <= 100 and (s.endswith(":") or s.startswith("**"))):
                return _clean_title(s).rstrip(":")
            break
        # Dự phòng tường minh theo đúng tên mục + trang (không bao giờ dùng nhãn chung chung)
        return f"Bảng trong mục {sec['title']} (Trang {fallback_page})"

    i = 0
    pending_span: str | None = None

    while i < n:
        pno, line = items[i]
        s = line.strip()

        m_span = TABLE_SPAN_RE.match(s)
        if m_span:
            pending_span = m_span.group(1)
            i += 1
            continue

        if s.startswith("<!-- TIER3B2_FIG_START:"):
            flush_prose()
            fig_lines: list[tuple[int, str]] = []
            i += 1
            while i < n and not items[i][1].strip().startswith("<!-- TIER3B2_FIG_END:"):
                fig_lines.append(items[i])
                i += 1
            if i < n:
                i += 1
            chunks.extend(_emit_figure_block(fig_lines, sec, chunk_counter))
            continue

        if INTERNAL_COMMENT_RE.match(s):
            i += 1
            continue

        if s.startswith("[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]"):
            flush_prose()
            fig_lines = [(pno, line)]
            i += 1
            saw_item4 = False
            while i < n:
                cur_p, cur_ln = items[i]
                cur_s = cur_ln.strip()
                if cur_s.startswith("[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]") or cur_s.startswith("<!-- TIER3B2_FIG_START:"):
                    break
                if re.match(r"^4\.\s*", cur_s):
                    saw_item4 = True
                    fig_lines.append((cur_p, cur_ln))
                    i += 1
                    continue
                if saw_item4 and not cur_s:
                    break
                if not saw_item4 and cur_s.startswith("## "):
                    break
                if cur_p != pno:
                    break
                fig_lines.append((cur_p, cur_ln))
                i += 1
            chunks.extend(_emit_figure_block(fig_lines, sec, chunk_counter))
            continue

        if _is_table_line(s):
            tbl_lines: list[tuple[int, str]] = []
            while i < n and _is_table_line(items[i][1]):
                tbl_lines.append(items[i])
                i += 1
            tbl_title = infer_table_title(prose_buf, items[i : i + 6], pno)
            flush_prose()
            chunks.extend(_compile_table_chunks(tbl_lines, tbl_title, pending_span, sec, chunk_counter))
            pending_span = None
            continue

        prose_buf.append((pno, line))
        i += 1

    flush_prose()
    return chunks


def compile_all(
    clean_path: Path = CLEAN_OCR_PATH,
    parents_path: Path = PARENT_SECTIONS_PATH,
    chunks_path: Path = CHUNKS_PATH,
) -> dict[str, int]:
    if not clean_path.exists():
        raise FileNotFoundError(f"Không tìm thấy {clean_path}")

    raw_text = unicodedata.normalize("NFC", clean_path.read_text(encoding="utf-8"))
    pages = _parse_pages(raw_text)
    if len(pages) != 271:
        raise ValueError(f"Kỳ vọng 271 trang trong {clean_path}, thấy {len(pages)}")

    sections = _build_sections(pages)
    parent_dict: dict[str, dict[str, Any]] = {}
    all_chunks: list[dict[str, Any]] = []

    for sec in sections:
        clean_sec_lines = [
            ln for _, ln in sec["line_items"] if not INTERNAL_COMMENT_RE.match(ln.strip())
        ]
        parent_dict[sec["section_id"]] = {
            "section_id": sec["section_id"],
            "chapter": sec["chapter"],
            "chapter_title": sec["chapter_title"],
            "title": sec["title"],
            "page_start": sec["page_start"],
            "page_end": sec["page_end"],
            "content": _nfc_multiline("\n".join(clean_sec_lines)),
        }
        all_chunks.extend(_extract_section_chunks(sec))

    parents_path.parent.mkdir(parents=True, exist_ok=True)
    parents_path.write_text(
        json.dumps(parent_dict, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    with chunks_path.open("w", encoding="utf-8", newline="\n") as fout:
        for ch in all_chunks:
            fout.write(json.dumps(ch, ensure_ascii=False) + "\n")

    return {
        "parent_sections": len(parent_dict),
        "total_chunks": len(all_chunks),
        "prose_chunks": sum(1 for c in all_chunks if c["chunk_type"] == "prose"),
        "table_chunks": sum(1 for c in all_chunks if c["chunk_type"] == "table"),
        "figure_chunks": sum(1 for c in all_chunks if c["chunk_type"] == "figure"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Biên dịch clean_ocr.md thành Kho tri thức 3 lớp (v2).")
    parser.add_argument("--input", type=Path, default=CLEAN_OCR_PATH)
    parser.add_argument("--parents", type=Path, default=PARENT_SECTIONS_PATH)
    parser.add_argument("--chunks", type=Path, default=CHUNKS_PATH)
    args = parser.parse_args()

    stats = compile_all(args.input, args.parents, args.chunks)
    print(
        "COMPILE_KNOWLEDGE_V2 DONE | "
        f"parent_sections={stats['parent_sections']} | "
        f"total_chunks={stats['total_chunks']} "
        f"(prose={stats['prose_chunks']}, table={stats['table_chunks']}, figure={stats['figure_chunks']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())