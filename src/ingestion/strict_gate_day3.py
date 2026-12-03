"""src/ingestion/strict_gate_day3.py — Cổng kiểm định 7 nhóm tiêu chí bắt buộc 100% PASS trước Ngày 4."""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

from src.config_loader import load_config

CLEAN_OCR = Path("data/processed/clean_ocr.md")
PARENTS_JSON = Path("data/processed/parent_sections.json")
CHUNKS_JSONL = Path("data/processed/chunks.jsonl")
MATRIX_MD = Path("data/processed/master_bus_matrix.md")
CARDS_JSON = Path("data/processed/knowledge_cards.json")
SYNONYMS_JSON = Path("data/processed/synonyms.json")
CONFIG_YAML = Path("configs/config.yaml")
DOCKERIGNORE = Path(".dockerignore")

DOUBLE_DOLLAR = "$" + "$"
PAGE_RE = re.compile(r"^<!--\s*PAGE:\s*(\d+)\s*-->$", re.MULTILINE)
FOREIGN_RE = re.compile(r"[\u0400-\u04FF\u4E00-\u9FFF]")
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\t]")
VLM_JUNK_RE = re.compile(
    r"Xin lỗi|không thể xem|tôi không thể|NO_FIGURE|FIG_ERR|"
    r"I'm sorry|cannot see|as an AI|example\.com|imgur\.com",
    re.IGNORECASE,
)
EMPTY_TBL_ROW_RE = re.compile(r"^\|\s*(?:\|\s*)+$")
STANDALONE_NUM_RE = re.compile(r"^(?:#{1,3}\s*|\*\*)?(?:Trang\s*)?\d{1,3}(?:\*\*)?$", re.IGNORECASE)


def split_pages(text: str) -> dict[int, str]:
    matches = list(PAGE_RE.finditer(text))
    pages: dict[int, str] = {}
    for i, m in enumerate(matches):
        pno = int(m.group(1))
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        pages[pno] = text[start:end].strip()
    return pages


def check_clean_ocr_core(text: str, pages: dict[int, str]) -> list[str]:
    errs: list[str] = []
    if len(pages) != 271 or sorted(pages.keys()) != list(range(1, 272)):
        errs.append(f"Sai số lượng/thứ tự thẻ PAGE: {len(pages)}")
    if text != unicodedata.normalize("NFC", text):
        errs.append("clean_ocr.md chưa đạt chuẩn UTF-8 NFC")
    if FOREIGN_RE.search(text):
        errs.append(f"Còn ký tự Cyrillic/CJK: {len(FOREIGN_RE.findall(text))}")
    if CTRL_RE.search(text):
        errs.append(f"Còn ký tự điều khiển/TAB: {len(CTRL_RE.findall(text))}")
    if "NEED_FIGURE_TEXT" in text:
        errs.append(f"Còn thẻ NEED_FIGURE_TEXT: {text.count('NEED_FIGURE_TEXT')}")
    if "```markdown" in text.lower():
        errs.append("Còn vỏ bọc ```markdown")
    return errs


def check_vlm_junk(pages: dict[int, str]) -> list[str]:
    errs: list[str] = []
    for pno, body in sorted(pages.items()):
        for m in VLM_JUNK_RE.finditer(body):
            snippet = body[max(0, m.start() - 25) : m.end() + 45].replace("\n", " ")
            errs.append(f"Trang {pno} [{m.group(0)}]: {snippet}")
    return errs


def check_tables_and_fences(pages: dict[int, str]) -> list[str]:
    errs: list[str] = []
    for pno in range(16, 272):
        body = pages[pno]
        lines = body.splitlines()

        expected_pipes: int | None = None
        for idx, ln in enumerate(lines, start=1):
            s = ln.strip()
            if EMPTY_TBL_ROW_RE.match(s):
                errs.append(f"Trang {pno} dòng {idx}: Dòng bảng rỗng '{s}'")
            if s.startswith("|") and s.endswith("|"):
                pipes = s.count("|")
                if expected_pipes is None:
                    expected_pipes = pipes
                elif pipes != expected_pipes:
                    errs.append(f"Trang {pno} dòng {idx}: Lệch cột bảng (kỳ vọng {expected_pipes}, thấy {pipes})")
            else:
                expected_pipes = None

        fences = sum(1 for ln in lines if ln.strip().startswith("```"))
        if fences % 2 == 1:
            errs.append(f"Trang {pno}: Thiếu thẻ đóng ``` (tổng {fences})")

        ddollar = body.count(DOUBLE_DOLLAR)
        if ddollar % 2 == 1:
            errs.append(f"Trang {pno}: Thiếu dấu đóng khối LaTeX (tổng {ddollar})")

        in_fence = False
        for idx, ln in enumerate(lines, start=1):
            s = ln.strip()
            if s.startswith("```"):
                in_fence = not in_fence
                continue
            if not in_fence and not s.startswith("|") and STANDALONE_NUM_RE.match(s):
                errs.append(f"Trang {pno} dòng {idx}: Nghi số trang rời còn sót '{s}'")

    return errs


def check_figure_chunks(chunks: list[dict]) -> list[str]:
    errs: list[str] = []
    figs = [c for c in chunks if c["chunk_type"] == "figure"]
    for f in figs:
        txt = f["kv_context_text"]
        pno = f["page_start"]
        cid = f["chunk_id"]
        for num in ("1.", "2.", "3.", "4."):
            m = re.search(rf"(?m)^{re.escape(num)}\s*(.*)$", txt)
            if not m:
                errs.append(f"Trang {pno} ({cid}): Thiếu mục {num}")
            elif num == "4.":
                after_4 = txt[m.start() + 2 :].strip()
                if len(after_4) < 12:
                    errs.append(f"Trang {pno} ({cid}): Mục 4 bị cắt cụt ('{after_4}')")
        if len(txt) < 220:
            errs.append(f"Trang {pno} ({cid}): Khối hình quá ngắn ({len(txt)} chars)")
    return errs


def check_sections_and_chunks(parents: dict[str, dict], chunks: list[dict]) -> list[str]:
    errs: list[str] = []

    sec_261 = parents.get("sec_2_6_1", {}).get("content", "")
    if "100.000.000" in sec_261 or "Qui định mức ưu tiên" in sec_261:
        errs.append("sec_2_6_1 vẫn còn dính nội dung CSMA/CA từ lỗi đảo trang 81")

    sec_256 = parents.get("sec_2_5_6", {}).get("content", "")
    if "100.000.000" not in sec_256:
        errs.append("sec_2_5_6 (CSMA/CA) bị thiếu công thức lv < 100.000.000")

    required_secs = [
        "sec_1_3", "sec_2_4_6", "sec_3_1_3", "sec_3_3", "sec_3_3_1",
        "sec_3_4", "sec_3_4_1", "sec_4_1_2", "sec_4_2_2", "sec_4_5",
        "sec_4_5_1", "sec_4_5_3", "sec_5_1_2", "sec_5_glossary",
    ]
    missing_secs = [s for s in required_secs if s not in parents]
    if missing_secs:
        errs.append(f"Thiếu tiểu mục bắt buộc trong parent_sections.json: {missing_secs}")

    for sid, s in parents.items():
        w = len(s["content"].split())
        if w < 35:
            errs.append(f"Tiểu mục quá ngắn ({w} từ): {sid} ({s['title']})")
        if s["page_start"] > s["page_end"]:
            errs.append(f"Sai khoảng trang ở {sid}: {s['page_start']} > {s['page_end']}")

    for c in chunks:
        if c["parent_section_id"] not in parents:
            errs.append(f"Chunk {c['chunk_id']} trỏ tới parent không tồn tại: {c['parent_section_id']}")
        if c["chunk_type"] == "table":
            title = c.get("table_title") or ""
            if "**" in title or title.startswith("Bảng thông số (Trang"):
                errs.append(f"Chunk bảng {c['chunk_id']} có tên chưa sạch: '{title}'")
            if not (c.get("search_text") and c.get("kv_context_text") and c.get("raw_markdown")):
                errs.append(f"Chunk bảng {c['chunk_id']} thiếu 1 trong 3 phiên bản")

    return errs


def check_0b_assets(pages: dict[int, str]) -> list[str]:
    errs: list[str] = []
    for p in (MATRIX_MD, CARDS_JSON, SYNONYMS_JSON):
        if not p.exists() or p.stat().st_size == 0:
            errs.append(f"Thiếu hoặc rỗng tệp 0B: {p}")
            continue
        raw = p.read_text(encoding="utf-8")
        if raw != unicodedata.normalize("NFC", raw):
            errs.append(f"Tệp 0B chưa chuẩn NFC: {p}")

    cards = json.loads(CARDS_JSON.read_text(encoding="utf-8"))
    for c in cards:
        p_txt = pages.get(int(c["page"]), "").lower()
        hits = sum(1 for tr in c["triggers"] if tr.lower() in p_txt)
        if hits < 2:
            errs.append(f"Thẻ 0B {c['card_id']} khớp yếu tại Trang {c['page']} (chỉ {hits} trigger)")
    return errs


def check_config_and_dockerignore() -> list[str]:
    errs: list[str] = []
    cfg_raw = CONFIG_YAML.read_text(encoding="utf-8").lower()
    if "fp8" in cfg_raw or "float8" in cfg_raw:
        errs.append("configs/config.yaml chứa chuỗi cấm fp8/float8")
    for mode in ("prod", "kaggle", "local"):
        cfg = load_config(CONFIG_YAML, env_mode=mode)
        if cfg["runtime"]["vectors_save_dtype"] != "bfloat16":
            errs.append(f"ENV_MODE={mode} không khóa vectors_save_dtype=bfloat16")

    if not DOCKERIGNORE.exists():
        errs.append("Thiếu tệp .dockerignore")
    else:
        di_lines = {ln.strip() for ln in DOCKERIGNORE.read_text(encoding="utf-8").splitlines() if ln.strip()}
        required_ignores = [
            "data/raw/",
            "data/processed/raw_ocr.md",
            "data/processed/clean_ocr.md",
            "src/ingestion/",
            "src/preprocessing/",
            "src/indexing/",
            "data/processed/*.bak",
            "data/processed/figures_tier3b*.json",
        ]
        missing_di = [r for r in required_ignores if r not in di_lines]
        if missing_di:
            errs.append(f".dockerignore còn thiếu dòng chặn Luồng A: {missing_di}")
    return errs


def main() -> int:
    clean_text = CLEAN_OCR.read_text(encoding="utf-8")
    pages = split_pages(clean_text)
    parents = json.loads(PARENTS_JSON.read_text(encoding="utf-8"))
    chunks = [json.loads(l) for l in CHUNKS_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]

    checks = [
        ("1. Toàn vẹn clean_ocr.md (271 trang, NFC, 0 ngoại lai)", check_clean_ocr_core(clean_text, pages)),
        ("2. Rác từ chối / lỗi VLM trên cả 271 trang", check_vlm_junk(pages)),
        ("3. Bảng, code fence, LaTeX & số trang rời", check_tables_and_fences(pages)),
        ("4. Cấu trúc đủ 4 mục (không cụt) cho toàn bộ khối Hình vẽ", check_figure_chunks(chunks)),
        ("5. Cấu trúc parent_sections.json & chunks.jsonl (3 phiên bản)", check_sections_and_chunks(parents, chunks)),
        ("6. Tài sản 0B (matrix, 20 cards, 67 synonyms)", check_0b_assets(pages)),
        ("7. configs/config.yaml, config_loader & .dockerignore", check_config_and_dockerignore()),
    ]

    total_issues = 0
    print("=" * 76)
    print("CỔNG KIỂM ĐỊNH 100% NGÀY 1–3 (STRICT GATE)")
    print("=" * 76)
    for name, errs in checks:
        status = "PASS" if not errs else f"FAIL ({len(errs)} lỗi)"
        print(f"[{status:13s}] {name}")
        for e in errs[:25]:
            print(f"    -> {e}")
        if len(errs) > 25:
            print(f"    -> ... còn {len(errs) - 25} lỗi khác")
        total_issues += len(errs)

    print("=" * 76)
    if total_issues == 0:
        print("STRICT_GATE_DAY3: 100% PASS (0 lỗi — ĐỦ ĐIỀU KIỆN SANG NGÀY 4)")
        return 0
    print(f"STRICT_GATE_DAY3: CHƯA ĐẠT (còn tổng {total_issues} lỗi cần vá sạch trước khi sang Ngày 4)")
    return 1


if __name__ == "__main__":
    sys.exit(main())