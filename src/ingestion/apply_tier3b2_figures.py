"""src/ingestion/apply_tier3b2_figures.py — Vá lỗi escape 3B-1 & chỉ chèn Hình vẽ Chương 4-5 (page >= 149)."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import unicodedata
from pathlib import Path

PAGE_HEADER_RE = re.compile(r"^<!--\s*PAGE:\s*(\d+)\s*-->$", re.MULTILINE)
NEED_FIG_RE = re.compile(r"^<!--\s*NEED_FIGURE_TEXT:.*?-->$", re.MULTILINE)
APPLIED_BLOCK_RE = re.compile(
    r"\n*<!-- TIER3B2_FIG_START: (\d+) -->.*?<!-- TIER3B2_FIG_END: \1 -->\n*",
    re.DOTALL,
)
FOREIGN_CHAR_RE = re.compile(r"[\u0400-\u04FF\u4E00-\u9FFF]")
CTRL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def split_pages(text: str) -> dict[int, str]:
    matches = list(PAGE_HEADER_RE.finditer(text))
    pages: dict[int, str] = {}
    for i, m in enumerate(matches):
        pno = int(m.group(1))
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        pages[pno] = text[start:end].strip()
    return pages


def fix_tier3b1_escape_bugs(text: str) -> tuple[str, int]:
    """Khôi phục chuỗi LaTeX bị lỗi escape (\t -> \text/\times, \x0b -> \varphi) và dọn ký tự điều khiển."""
    fixes = 0
    replacements = [
        ("\t" + "ext{", r"\text{"),
        ("\t" + "imes", r"\times"),
        ("\x0b" + "arphi", r"\varphi"),
    ]
    out = text
    for bad, good in replacements:
        cnt = out.count(bad)
        if cnt:
            out = out.replace(bad, good)
            fixes += cnt

    # Vá dự phòng nếu \x0b đã bị đổi thành khoảng trắng trước 'arphi'
    out, n_arphi = re.subn(r"(?<!\\)\barphi\b", r"\\varphi", out)
    fixes += n_arphi

    out = out.replace("\r\n", "\n").replace("\r", "\n")
    ctrl_cnt = len(CTRL_CHAR_RE.findall(out))
    if ctrl_cnt:
        out = CTRL_CHAR_RE.sub("", out)
        fixes += ctrl_cnt
    tab_cnt = out.count("\t")
    if tab_cnt:
        out = out.replace("\t", " ")
        fixes += tab_cnt
    return out, fixes


def _neutralize_broken_tables(lines: list[str]) -> list[str]:
    """Nếu VLM sinh khối '|' lệch cột trong mô tả hình, đổi sang gạch đầu dòng để giữ Broken Tables = 0."""
    out: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        s = lines[i].strip()
        if s.startswith("|") and s.endswith("|"):
            j = i
            block: list[str] = []
            while j < n and lines[j].strip().startswith("|") and lines[j].strip().endswith("|"):
                block.append(lines[j].strip())
                j += 1
            pipe_counts = {row.count("|") for row in block}
            if len(pipe_counts) > 1 or min(pipe_counts) < 3:
                for row in block:
                    cells = [c.strip() for c in row.strip("|").split("|") if c.strip()]
                    if cells and not all(set(c) <= {"-", ":", " "} for c in cells):
                        out.append("- " + " | ".join(cells))
            else:
                out.extend(block)
            i = j
        else:
            out.append(lines[i])
            i += 1
    return out


def sanitize_figure_block(raw_block: str, page_no: int) -> str:
    txt = unicodedata.normalize("NFC", raw_block).strip()
    txt = txt.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
    txt = CTRL_CHAR_RE.sub("", txt)
    txt = re.sub(r"!\[[^\]]*\]\(https?://[^)]+\)", "", txt)
    txt = FOREIGN_CHAR_RE.sub("", txt)

    if "[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]" not in txt:
        txt = "[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]\n" + txt

    lines = _neutralize_broken_tables(txt.splitlines())
    body = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return (
        f"<!-- TIER3B2_FIG_START: {page_no} -->\n"
        f"{body}\n"
        f"<!-- TIER3B2_FIG_END: {page_no} -->"
    )


def inject_figures_into_page(page_body: str, page_no: int, fig_text: str) -> str:
    body = APPLIED_BLOCK_RE.sub("\n\n", page_body).strip()
    wrapped = sanitize_figure_block(fig_text, page_no)

    need_matches = list(NEED_FIG_RE.finditer(body))
    if need_matches:
        first = need_matches[0]
        replaced = body[: first.start()] + wrapped + body[first.end() :]
        replaced = NEED_FIG_RE.sub("", replaced)
        return re.sub(r"\n{3,}", "\n\n", replaced).strip()

    return (body + "\n\n" + wrapped).strip()


def main() -> int:
    parser = argparse.ArgumentParser(description="Vá lỗi escape 3B-1 và chèn Hình vẽ Chương 4-5.")
    parser.add_argument("--clean", type=Path, default=Path("data/processed/clean_ocr.md"))
    parser.add_argument("--figures", type=Path, default=Path("data/processed/figures_tier3b.json"))
    parser.add_argument("--min-page", type=int, default=149, help="Bỏ qua trang < min-page (giữ nguyên Ch 1-3).")
    args = parser.parse_args()

    if not args.clean.exists():
        print(f"LỖI: Không tìm thấy {args.clean}", file=sys.stderr)
        return 1
    if not args.figures.exists():
        print(
            f"LỖI: Không tìm thấy {args.figures}. Hãy tải từ Kaggle về đúng đường dẫn này trước.",
            file=sys.stderr,
        )
        return 1

    backup = args.clean.with_suffix(".pre3b2.md.bak")
    if not backup.exists():
        shutil.copy2(args.clean, backup)
        print(f"Đã sao lưu trước Đợt 3B-2 tại: {backup}")

    raw_text = unicodedata.normalize("NFC", args.clean.read_text(encoding="utf-8"))
    fixed_text, num_escape_fixes = fix_tier3b1_escape_bugs(raw_text)

    pages = split_pages(fixed_text)
    assert len(pages) == 271, f"Kỳ vọng 271 trang, thấy {len(pages)}"

    figures_map: dict[str, str] = json.loads(args.figures.read_text(encoding="utf-8"))
    skipped_ch1_3 = 0
    injected_ch4_5 = 0
    for p_str, fig_text in sorted(figures_map.items(), key=lambda kv: int(kv[0])):
        pno = int(p_str)
        if pno < args.min_page:
            skipped_ch1_3 += 1
            continue
        if pno in pages and fig_text.strip():
            pages[pno] = inject_figures_into_page(pages[pno], pno, fig_text)
            injected_ch4_5 += 1

    rebuilt = "".join(
        f"\n<!-- PAGE: {pno} -->\n\n{pages[pno].strip()}\n" for pno in range(1, 272)
    )
    final_text = unicodedata.normalize("NFC", rebuilt)
    args.clean.write_text(final_text, encoding="utf-8", newline="\n")

    print(f"Đã vá lỗi escape/control-char từ 3B-1 : {num_escape_fixes} vị trí")
    print(f"Bỏ qua trang Ch 1-3 (< {args.min_page})         : {skipped_ch1_3} trang (giữ nguyên bản sạch)")
    print(f"Đã chèn khối hình Ch 4-5 (>= {args.min_page})    : {injected_ch4_5} trang")
    print(f"Tổng khối [HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]  : {final_text.count('[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]')}")
    print(f"Thẻ NEED_FIGURE_TEXT còn lại          : {final_text.count('NEED_FIGURE_TEXT')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())