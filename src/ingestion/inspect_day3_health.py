"""src/ingestion/inspect_day3_health.py — Chụp X-quang toàn diện dữ liệu Ngày 1-3 để người tự kiểm chứng."""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

CLEAN_OCR = Path("data/processed/clean_ocr.md")
PARENTS_JSON = Path("data/processed/parent_sections.json")
CHUNKS_JSONL = Path("data/processed/chunks.jsonl")
MATRIX_MD = Path("data/processed/master_bus_matrix.md")
CARDS_JSON = Path("data/processed/knowledge_cards.json")
SYNONYMS_JSON = Path("data/processed/synonyms.json")

REPORT_MAIN = Path("logs/day3_human_review.md")
REPORT_FIGS_45 = Path("logs/day3_ch4_5_figures_review.md")

PAGE_RE = re.compile(r"^<!--\s*PAGE:\s*(\d+)\s*-->$", re.MULTILINE)
TIER3B2_BLOCK_RE = re.compile(
    r"<!-- TIER3B2_FIG_START: (\d+) -->\s*(.*?)\s*<!-- TIER3B2_FIG_END: \1 -->",
    re.DOTALL,
)

# Các lỗi OCR tiếng Việt hay gặp trong sách 2006 (đặc biệt quét kỹ nửa sau trang 170-271)
SUSPECT_TYPOS = [
    ("tram_to_sai", re.compile(r"\btrạm\s+(?:tơ|tới|tử|tổ)\b", re.IGNORECASE)),
    ("bo_lap_sai", re.compile(r"\bbộ\s+lập\b", re.IGNORECASE)),
    ("dai_mang_sai", re.compile(r"\b(?:dài|dải)\s+mạng\b|\btín\s+hiệu\s+mạng\b", re.IGNORECASE)),
    ("chan_le_sai", re.compile(r"\b(?:chắn|chặn)\s+lẻ\b", re.IGNORECASE)),
    ("nhieu_sai", re.compile(r"\btác\s+động\s+của\s+nhiều\b|\bnhiều\s+bên\s+ngoài\b", re.IGNORECASE)),
    ("O_in_number", re.compile(r"\b\d+[O]\d*\b")),
]


def split_pages(text: str) -> dict[int, str]:
    matches = list(PAGE_RE.finditer(text))
    pages: dict[int, str] = {}
    for i, m in enumerate(matches):
        pno = int(m.group(1))
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        pages[pno] = text[start:end].strip()
    return pages


def main() -> int:
    for p in (CLEAN_OCR, PARENTS_JSON, CHUNKS_JSONL, MATRIX_MD, CARDS_JSON, SYNONYMS_JSON):
        if not p.exists():
            print(f"THIẾU TỆP: {p}", file=sys.stderr)
            return 1

    clean_text = unicodedata.normalize("NFC", CLEAN_OCR.read_text(encoding="utf-8"))
    pages = split_pages(clean_text)
    parents: dict[str, dict] = json.loads(PARENTS_JSON.read_text(encoding="utf-8"))
    chunks: list[dict] = [
        json.loads(ln) for ln in CHUNKS_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    cards: list[dict] = json.loads(CARDS_JSON.read_text(encoding="utf-8"))
    synonyms: dict[str, list[str]] = json.loads(SYNONYMS_JSON.read_text(encoding="utf-8"))

    # 1. Kiểm tra parent_sections.json
    sec_by_ch = Counter(s["chapter"] for s in parents.values())
    suspicious_secs = []
    for sid, s in parents.items():
        w = len(s["content"].split())
        if w < 35 or s["page_start"] > s["page_end"]:
            suspicious_secs.append((sid, s["chapter"], s["page_start"], s["page_end"], w, s["title"]))

    # 2. Kiểm tra 39 khối hình Chương 4-5 từ Kaggle
    fig45_blocks = TIER3B2_BLOCK_RE.findall(clean_text)
    fig45_warnings: list[tuple[int, int, list[str]]] = []
    fig45_report_lines = [
        "# ĐỐI CHIẾU 39 KHỐI HÌNH VẼ CHƯƠNG 4–5 (TỪ KAGGLE VLM)",
        f"- Tổng số trang được chèn từ `figures_tier3b.json`: **{len(fig45_blocks)}**",
        "- Hướng dẫn soi nhanh: chỉ cần ưu tiên đọc các trang bị gắn nhãn `[CẢNH BÁO]` và các khung truyền quan trọng (PROFIBUS, CAN, Modbus, INTERBUS, AS-i, FF, Ethernet).",
        "",
    ]
    for p_str, content in fig45_blocks:
        pno = int(p_str)
        warns: list[str] = []
        if len(content) < 220:
            warns.append(f"QUÁ NGẮN ({len(content)} chars)")
        if len(content) > 2600:
            warns.append(f"QUÁ DÀI/NGHI LẶP ({len(content)} chars)")
        for req in ("1.", "2.", "3.", "4."):
            if req not in content:
                warns.append(f"THIẾU MỤC {req}")
        if "NO_FIGURE" in content or "FIG_ERR" in content:
            warns.append("CHỨA NO_FIGURE/ERR")
        if warns:
            fig45_warnings.append((pno, len(content), warns))

        tag = f" [CẢNH BÁO: {', '.join(warns)}]" if warns else " [OK CẤU TRÚC]"
        fig45_report_lines.append(f"## Trang {pno}{tag}")
        fig45_report_lines.append(content.strip())
        fig45_report_lines.append("")

    REPORT_FIGS_45.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FIGS_45.write_text("\n".join(fig45_report_lines) + "\n", encoding="utf-8")

    # 3. Kiểm tra 3 trang AS-i (218, 220, 221) không có trong list 77 trang Kaggle
    asi_check = {}
    for pno in (218, 220, 221):
        txt = pages.get(pno, "")
        asi_check[pno] = {
            "chars": len(txt),
            "has_fig_block": ("[HÌNH VẼ" in txt),
            "preview": txt[:260].replace("\n", " "),
        }

    # 4. Kiểm tra chéo 20 thẻ knowledge_cards.json với chính trang PDF trong clean_ocr.md
    card_audit: list[tuple[str, int, int, list[int], str]] = []
    for c in cards:
        p_claimed = int(c["page"])
        page_low = pages.get(p_claimed, "").lower()
        hits_on_claimed = sum(1 for tr in c["triggers"] if tr.lower() in page_low)

        # Tìm top 3 trang trong sách có nhiều trigger khớp nhất
        best_pages: list[tuple[int, int]] = []
        for pno in range(16, 272):
            pl = pages.get(pno, "").lower()
            h = sum(1 for tr in c["triggers"] if tr.lower() in pl)
            if h > 0:
                best_pages.append((h, pno))
        best_pages.sort(key=lambda x: (-x[0], x[1]))
        top3 = [p for _, p in best_pages[:3]]
        status = "KHỚP" if hits_on_claimed >= 2 else ("KHỚP YẾU" if hits_on_claimed == 1 else "LỆCH TRANG?")
        card_audit.append((c["card_id"], p_claimed, hits_on_claimed, top3, status))

    # 5. Quét lỗi chính tả OCR còn sót trên toàn bộ sách (tách riêng Ch 1-3 vs Ch 4-5)
    typo_hits_ch13: list[tuple[int, str, str]] = []
    typo_hits_ch45: list[tuple[int, str, str]] = []
    for pno in range(16, 272):
        for line in pages.get(pno, "").splitlines():
            for tname, pat in SUSPECT_TYPOS:
                m = pat.search(line)
                if m:
                    item = (pno, tname, f"`{m.group(0)}` -> {line.strip()[:90]}")
                    if pno < 149:
                        typo_hits_ch13.append(item)
                    else:
                        typo_hits_ch45.append(item)

    # 6. Tổng hợp báo cáo chính dễ đọc cho người dùng
    tbl_chunks = [c for c in chunks if c["chunk_type"] == "table"]
    fig_chunks = [c for c in chunks if c["chunk_type"] == "figure"]
    prose_chunks = [c for c in chunks if c["chunk_type"] == "prose"]
    generic_tbls = [c for c in tbl_chunks if (c.get("table_title") or "").startswith("Bảng thông số")]

    lines = [
        "# BÁO CÁO TỰ KIỂM CHỨNG TOÀN BỘ DỮ LIỆU NGÀY 1–3 (`logs/day3_human_review.md`)",
        "",
        "## 1. Bức tranh số liệu hiện tại",
        f"- `clean_ocr.md`: **{len(pages)}** trang (nội dung chính từ Trang 16 → 271).",
        f"- `parent_sections.json`: **{len(parents)}** tiểu mục (Ch1={sec_by_ch[1]}, Ch2={sec_by_ch[2]}, Ch3={sec_by_ch[3]}, Ch4={sec_by_ch[4]}, Ch5={sec_by_ch[5]}) | Nghi bị cắt quá ngắn (<35 từ): **{len(suspicious_secs)}**.",
        f"- `chunks.jsonl`: **{len(chunks)}** mảnh (`prose={len(prose_chunks)}`, `table={len(tbl_chunks)}`, `figure={len(fig_chunks)}`).",
        f"- Hình Chương 4–5 từ Kaggle: **{len(fig45_blocks)}** trang | Có cảnh báo cấu trúc: **{len(fig45_warnings)}** trang (xem chi tiết trong `logs/day3_ch4_5_figures_review.md`).",
        f"- Tài sản 0B: `master_bus_matrix.md` ({MATRIX_MD.stat().st_size} bytes), `knowledge_cards.json` ({len(cards)} thẻ), `synonyms.json` ({len(synonyms)} cặp).",
        f"- Nghi lỗi chính tả OCR còn sót: Ch 1–3 = **{len(typo_hits_ch13)}** chỗ | Ch 4–5 = **{len(typo_hits_ch45)}** chỗ.",
        "",
        "## 2. Kiểm tra chéo 20 thẻ `knowledge_cards.json` với số trang thật trong `clean_ocr.md`",
        "| Card ID | Trang ghi trong thẻ | Số trigger khớp tại trang đó | Top 3 trang khớp nhiều nhất trong sách | Đánh giá |",
        "| :--- | :---: | :---: | :--- | :--- |",
    ]
    for cid, p_cl, hits, top3, st in card_audit:
        lines.append(f"| `{cid}` | {p_cl} | {hits} | {top3} | **{st}** |")

    lines.extend([
        "",
        "## 3. Kiểm tra các khối hình Chương 4–5 bị cảnh báo & 3 trang AS-i (218, 220, 221)",
    ])
    if fig45_warnings:
        for pno, length, ws in fig45_warnings:
            lines.append(f"- **Trang {pno}** ({length} chars): {', '.join(ws)}")
    else:
        lines.append("- Tất cả 39 khối hình Chương 4–5 đều đủ cấu trúc 4 phần và độ dài hợp lý (vẫn nên mở `logs/day3_ch4_5_figures_review.md` soi nhanh nội dung kỹ thuật).")

    lines.append("\nKiểm tra 3 trang AS-i (`218, 220, 221`):")
    for pno, info in asi_check.items():
        lines.append(f"- **Trang {pno}** ({info['chars']} chars, có khối `[HÌNH VẼ]`={info['has_fig_block']}): `{info['preview']}...`")

    lines.extend([
        "",
        f"## 4. Các tiểu mục trong `parent_sections.json` nghi bị tách quá ngắn ({len(suspicious_secs)} mục)",
    ])
    for sid, ch, ps, pe, w, title in suspicious_secs:
        lines.append(f"- `{sid}` (Ch{ch}, tr.{ps}-{pe}, {w} từ): {title}")

    lines.extend([
        "",
        f"## 5. Lỗi chính tả OCR nghi còn sót ở Chương 4–5 ({len(typo_hits_ch45)} chỗ) & Chương 1–3 ({len(typo_hits_ch13)} chỗ)",
    ])
    for pno, tname, detail in (typo_hits_ch45 + typo_hits_ch13)[:40]:
        lines.append(f"- Trang {pno} [`{tname}`]: {detail}")
    if len(typo_hits_ch45) + len(typo_hits_ch13) > 40:
        lines.append(f"- *(Còn thêm {len(typo_hits_ch45) + len(typo_hits_ch13) - 40} dòng khác)*")

    lines.extend([
        "",
        "## 6. Xem tận mắt 2 mẫu Chunk thực tế AI sẽ đọc khi đi thi",
        "### Mẫu A — 1 Bảng biểu 3 phiên bản (tìm Bảng 4.1 PROFIBUS hoặc bảng đầu tiên ở Ch 4)",
    ])
    sample_tbl = next((c for c in tbl_chunks if "4.1" in (c.get("table_title") or "")), tbl_chunks[0])
    lines.extend([
        f"- `chunk_id`: `{sample_tbl['chunk_id']}` | `Trang`: {sample_tbl['page_start']}-{sample_tbl['page_end']} | `table_title`: {sample_tbl['table_title']}",
        "- **Bản 1 (`search_text` — đưa vào Embedding & BM25 để tìm kiếm):**",
        f"  > {sample_tbl['search_text'][:500]}",
        "- **Bản 2 (`kv_context_text` — đưa cho Qwen3-4B đọc chống trượt cột):**",
        "```text",
        sample_tbl["kv_context_text"][:900],
        "```",
        "- **Bản 3 (`raw_markdown` — hiển thị lên Web UI cho người kiểm chứng):**",
        "```markdown",
        (sample_tbl["raw_markdown"] or "")[:700],
        "```",
        "",
        "### Mẫu B — 1 Hình vẽ đã văn bản hóa ở Chương 4",
    ])
    sample_fig = next((c for c in fig_chunks if c["chapter"] == 4), fig_chunks[0])
    lines.extend([
        f"- `chunk_id`: `{sample_fig['chunk_id']}` | `Trang`: {sample_fig['page_start']}",
        "```text",
        sample_fig["kv_context_text"][:1000],
        "```",
        "",
        f"## 7. Danh sách đầy đủ {len(parents)} tiểu mục trong `parent_sections.json` (để lướt kiểm tra cấu trúc sách)",
    ])
    for sid, s in parents.items():
        lines.append(f"- `{sid}` | Ch{s['chapter']} | tr.{s['page_start']}-{s['page_end']} | {len(s['content'].split())} từ | {s['title']}")

    REPORT_MAIN.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # In tóm tắt ngắn gọn ra Terminal
    bad_cards = [x for x in card_audit if x[4] != "KHỚP"]
    print("=" * 72)
    print(f"X-QUANG DỮ LIỆU NGÀY 1-3 HOÀN TẤT")
    print(f"  - Tiểu mục (parent_sections) : {len(parents)} (nghi quá ngắn <35 từ: {len(suspicious_secs)})")
    print(f"  - Mảnh (chunks.jsonl)        : {len(chunks)} (prose={len(prose_chunks)}, table={len(tbl_chunks)}, figure={len(fig_chunks)})")
    print(f"  - Bảng thiếu tên tiêu đề     : {len(generic_tbls)} / {len(tbl_chunks)}")
    print(f"  - Hình Ch4-5 có cảnh báo     : {len(fig45_warnings)} / {len(fig45_blocks)}")
    print(f"  - Thẻ 0B cần kiểm trang      : {len(bad_cards)} / {len(cards)}")
    print(f"  - Chính tả nghi sót (Ch4-5)  : {len(typo_hits_ch45)} | (Ch1-3): {len(typo_hits_ch13)}")
    print(f"Báo cáo chính   : {REPORT_MAIN}")
    print(f"39 hình Ch 4-5  : {REPORT_FIGS_45}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())