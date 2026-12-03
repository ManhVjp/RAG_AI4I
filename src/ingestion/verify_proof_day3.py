"""src/ingestion/verify_proof_day3.py — Xuất bằng chứng đối chiếu thực tế giữa các file Ngày 1-3."""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

CLEAN_OCR = Path("data/processed/clean_ocr.md")
PARENTS_JSON = Path("data/processed/parent_sections.json")
CHUNKS_JSONL = Path("data/processed/chunks.jsonl")
MATRIX_MD = Path("data/processed/master_bus_matrix.md")
CARDS_JSON = Path("data/processed/knowledge_cards.json")
SYNONYMS_JSON = Path("data/processed/synonyms.json")
OUT_PROOF = Path("logs/day3_proof_samples.md")

PAGE_RE = re.compile(r"^<!--\s*PAGE:\s*(\d+)\s*-->$", re.MULTILINE)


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
    missing = [str(p) for p in (CLEAN_OCR, PARENTS_JSON, CHUNKS_JSONL, MATRIX_MD, CARDS_JSON, SYNONYMS_JSON) if not p.exists()]
    if missing:
        print("THIẾU FILE:", ", ".join(missing), file=sys.stderr)
        return 1

    clean_text = unicodedata.normalize("NFC", CLEAN_OCR.read_text(encoding="utf-8"))
    pages = split_pages(clean_text)
    parents = json.loads(PARENTS_JSON.read_text(encoding="utf-8"))
    chunks = [json.loads(line) for line in CHUNKS_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
    cards = json.loads(CARDS_JSON.read_text(encoding="utf-8"))
    synonyms = json.loads(SYNONYMS_JSON.read_text(encoding="utf-8"))

    # 1. Kiểm tra chéo 100% chunk -> parent_section và khoảng trang
    out_of_range = []
    orphan_parent = []
    empty_chunks = []
    for c in chunks:
        pid = c.get("parent_section_id")
        if pid not in parents:
            orphan_parent.append(c.get("chunk_id"))
        else:
            p_sec = parents[pid]
            if not (p_sec["page_start"] <= c["page_start"] and c["page_end"] <= p_sec["page_end"]):
                out_of_range.append((c["chunk_id"], c["page_start"], c["page_end"], pid, p_sec["page_start"], p_sec["page_end"]))
        if not (c.get("search_text") or "").strip() or not (c.get("kv_context_text") or "").strip():
            empty_chunks.append(c.get("chunk_id"))

    # 2. Lấy 6 mẫu đối chiếu cụ thể (2 prose, 2 table đủ 3 bản, 2 figure)
    prose_samples = [c for c in chunks if c["chunk_type"] == "prose"][:2]
    table_samples = [c for c in chunks if c["chunk_type"] == "table"][:2]
    figure_samples = [c for c in chunks if c["chunk_type"] == "figure"][:2]

    lines = [
        "# BẰNG CHỨNG ĐỐI CHIẾU THỰC TẾ DỮ LIỆU NGÀY 1–3",
        "",
        "## 1. Kiểm tra tính nhất quán toàn bộ dữ liệu",
        f"- Tổng số trang trong `clean_ocr.md`: **{len(pages)}** (từ trang {min(pages)} đến {max(pages)})",
        f"- Tổng số parent sections: **{len(parents)}**",
        f"- Tổng số chunks: **{len(chunks)}**",
        f"- Chunk mất parent_section: **{len(orphan_parent)}**",
        f"- Chunk có số trang vượt ngoài khoảng của parent_section: **{len(out_of_range)}**",
        f"- Chunk rỗng search_text/kv_context_text: **{len(empty_chunks)}**",
        f"- Số knowledge cards: **{len(cards)}** | Số cặp synonyms: **{len(synonyms)}**",
        "",
    ]

    if out_of_range:
        lines.append("### Danh sách chunk lệch khoảng trang so với parent_section")
        for item in out_of_range[:20]:
            lines.append(f"- `{item[0]}`: chunk tr.{item[1]}-{item[2]} vs parent `{item[3]}` tr.{item[4]}-{item[5]}")
        lines.append("")

    lines.append("## 2. Đối chiếu mẫu CHUNK PROSE với trang gốc trong clean_ocr.md")
    for c in prose_samples:
        pno = c["page_start"]
        lines.append(f"### Chunk `{c['chunk_id']}` (Trang {c['page_start']}-{c['page_end']}, Parent `{c['parent_section_id']}`)")
        lines.append("**search_text:**")
        lines.append(f"> {c['search_text']}")
        lines.append(f"**Trích đoạn đầu trang {pno} trong clean_ocr.md để đối chiếu:**")
        lines.append("```text")
        lines.append(pages.get(pno, "")[:500])
        lines.append("```")
        lines.append("")

    lines.append("## 3. Đối chiếu mẫu CHUNK TABLE (3 phiên bản: search_text / kv_context_text / raw_markdown)")
    for t in table_samples:
        lines.append(f"### Bảng `{t['chunk_id']}` — {t.get('table_title')} (Trang {t['page_start']}-{t['page_end']})")
        lines.append(f"- **search_text:** {t['search_text']}")
        lines.append("- **kv_context_text:**")
        lines.append("```text")
        lines.append(t["kv_context_text"])
        lines.append("```")
        lines.append("- **raw_markdown:**")
        lines.append("```markdown")
        lines.append(t.get("raw_markdown") or "")
        lines.append("```")
        lines.append("")

    lines.append("## 4. Đối chiếu mẫu CHUNK FIGURE (4 phần)")
    for f in figure_samples:
        lines.append(f"### Hình `{f['chunk_id']}` (Trang {f['page_start']}, Parent `{f['parent_section_id']}`)")
        lines.append("```text")
        lines.append(f["kv_context_text"])
        lines.append("```")
        lines.append("")

    OUT_PROOF.parent.mkdir(parents=True, exist_ok=True)
    OUT_PROOF.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("=" * 72)
    print("VERIFY_PROOF_DAY3 HOÀN TẤT")
    print(f"  - Chunk lệch parent      : {len(orphan_parent)}")
    print(f"  - Chunk lệch khoảng trang: {len(out_of_range)}")
    print(f"  - Chunk rỗng             : {len(empty_chunks)}")
    print(f"  - File bằng chứng mẫu    : {OUT_PROOF}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())