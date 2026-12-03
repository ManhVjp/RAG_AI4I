"""src/ingestion/clean_vlm_ocr.py — Làm sạch an toàn bản OCR VLM (Tầng 2).

Nguyên tắc bất biến (Playbook v2.3 & AGENT_RULES_PATCH.md #4):
- Không sửa đè lên data/processed/raw_ocr.md.
- Xuất sang data/processed/clean_ocr.md; chỉ ghi đè khi truyền --force để bảo vệ sửa tay Tầng 3.
- Bóc vỏ bọc ```markdown / ``` (kể cả trang bị cụt chưa đóng thẻ).
- Thay link ảnh giả của VLM bằng <!-- NEED_FIGURE_TEXT: PAGE X --> (không xóa mất dấu).
- Chuẩn hóa \\[...\\] -> $$...$$ và \\(...\\) -> $...$.
- Chỉ xóa header "Mạng truyền thông công nghiệp" (từ trang 16 trở đi) hoặc số trang đứng một mình
  (^\\d{1,3}$) trong phạm vi 2 dòng không rỗng sát thẻ <!-- PAGE: X -->; tuyệt đối giữ Chương X.
- Chỉ sửa chính tả các cụm không mơ hồ (bộ lập, chắn lẻ/chặn lẻ, trạm tử/tổ, dài cơ sở);
  CẤM thay mù "dài mạng".
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
import unicodedata

DEFAULT_RAW_PATH = Path("data/processed/raw_ocr.md")
DEFAULT_CLEAN_PATH = Path("data/processed/clean_ocr.md")

PAGE_SPLIT_RE = re.compile(r"^<!--\s*PAGE:\s*(\d+)\s*-->$", re.MULTILINE)
RUNNING_HEADER_RE = re.compile(
    r"^(?:#{1,6}\s*)?(?:\*\*)?Mạng truyền thông công nghiệp(?:\*\*)?$",
    re.IGNORECASE,
)
PAGE_NUM_ONLY_RE = re.compile(r"^\d{1,3}$")

# Link ảnh Markdown (cả dạng lồng [![alt](url)](url) lẫn ![alt](url))
NESTED_IMAGE_RE = re.compile(
    r"\[\s*!\[([^\]]*)\]\(([^)]+)\)\s*\]\(([^)]+)\)"
)
PLAIN_IMAGE_RE = re.compile(
    r"!\[([^\]]*)\]\(([^)]+)\)"
)

# Chuẩn hóa LaTeX delimiters \[...\] -> $$...$$ và \(...\) -> $...$
DISPLAY_MATH_RE = re.compile(r"(?<!\\)\\\[(.*?)(?<!\\)\\\]", re.DOTALL)
INLINE_MATH_RE = re.compile(r"(?<!\\)\\\((.*?)(?<!\\)\\\)")


def _preserve_case_replace(original: str, target_lower: str) -> str:
    if original.isupper():
        return target_lower.upper()
    if original[0].isupper():
        return target_lower[0].upper() + target_lower[1:]
    return target_lower


SAFE_SPELLING_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?<!\w)(bộ\s+lập)(?!\w)", re.IGNORECASE), "bộ lặp"),
    (re.compile(r"(?<!\w)(ch[ắặ]n\s+lẻ)(?!\w)", re.IGNORECASE), "chẵn lẻ"),
    (re.compile(r"(?<!\w)(trạm\s+(?:tử|tổ))(?!\w)", re.IGNORECASE), "trạm tớ"),
    (re.compile(r"(?<!\w)(dài\s+cơ\s+sở)(?!\w)", re.IGNORECASE), "dải cơ sở"),
]


def _strip_markdown_wrappers(text: str) -> str:
    """Bóc thẻ mở/đóng ```markdown và ``` ở đầu/cuối trang, kể cả khi bị cụt thẻ đóng."""
    lines = text.strip().splitlines()
    if not lines:
        return ""
    if lines[0].strip().startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _replace_fake_images(text: str, page_num: int) -> tuple[str, int]:
    """Thay mọi link ảnh markdown do VLM bịa bằng thẻ <!-- NEED_FIGURE_TEXT: PAGE X -->."""
    count = 0

    def _make_marker(alt: str) -> str:
        nonlocal count
        count += 1
        clean_alt = " ".join(alt.split()).strip()
        if clean_alt:
            return f"<!-- NEED_FIGURE_TEXT: PAGE {page_num} | {clean_alt} -->"
        return f"<!-- NEED_FIGURE_TEXT: PAGE {page_num} -->"

    text = NESTED_IMAGE_RE.sub(lambda m: _make_marker(m.group(1)), text)
    text = PLAIN_IMAGE_RE.sub(lambda m: _make_marker(m.group(1)), text)
    return text, count


def _normalize_latex_delimiters(text: str) -> str:
    """Chuyển \\[...\\] -> $$...$$ và \\(...\\) -> $...$."""
    def _disp(m: re.Match[str]) -> str:
        inner = m.group(1).strip()
        return f"$$\n{inner}\n$$" if "\n" in inner else f"$$ {inner} $$"

    def _inl(m: re.Match[str]) -> str:
        inner = m.group(1).strip()
        return f"${inner}$"

    text = DISPLAY_MATH_RE.sub(_disp, text)
    text = INLINE_MATH_RE.sub(_inl, text)
    return text


def _remove_edge_headers_and_page_nums(text: str, page_num: int) -> tuple[str, int]:
    """Chỉ xóa header/số trang đứng một mình trong 2 dòng không rỗng sát mép trên/dưới trang."""
    lines = text.splitlines()
    non_empty_indices = [i for i, ln in enumerate(lines) if ln.strip()]
    if not non_empty_indices:
        return text, 0

    edge_indices = set(non_empty_indices[:2] + non_empty_indices[-2:])
    kept: list[str] = []
    removed = 0

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if idx in edge_indices:
            if PAGE_NUM_ONLY_RE.match(stripped):
                removed += 1
                continue
            # Trang 1-3 là trang bìa sách chứa tên sách; chỉ xóa running header từ trang >= 16
            if page_num >= 16 and RUNNING_HEADER_RE.match(stripped):
                removed += 1
                continue
        kept.append(line)

    return "\n".join(kept).strip(), removed


def _apply_safe_spelling_fixes(text: str) -> tuple[str, int]:
    total = 0
    for pattern, target in SAFE_SPELLING_RULES:
        def _repl(m: re.Match[str], tgt: str = target) -> str:
            nonlocal total
            total += 1
            return _preserve_case_replace(m.group(1), tgt)

        text = pattern.sub(_repl, text)
    return text, total


def split_pages(raw_text: str) -> list[tuple[int, str]]:
    """Tách văn bản theo thẻ <!-- PAGE: X --> giữ nguyên thứ tự."""
    matches = list(PAGE_SPLIT_RE.finditer(raw_text))
    pages: list[tuple[int, str]] = []
    for idx, m in enumerate(matches):
        page_num = int(m.group(1))
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_text)
        pages.append((page_num, raw_text[start:end]))
    return pages


def clean_raw_ocr(
    raw_path: Path = DEFAULT_RAW_PATH,
    clean_path: Path = DEFAULT_CLEAN_PATH,
    force: bool = False,
) -> dict[str, int]:
    if not raw_path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp nguồn: {raw_path}")
    if clean_path.exists() and not force:
        raise FileExistsError(
            f"Tệp {clean_path} đã tồn tại. Truyền --force nếu thực sự muốn ghi đè."
        )

    raw_text = unicodedata.normalize("NFC", raw_path.read_text(encoding="utf-8"))
    pages = split_pages(raw_text)
    if not pages:
        raise ValueError(f"Không tìm thấy thẻ <!-- PAGE: X --> trong {raw_path}")

    out_chunks: list[str] = []
    stats = {
        "total_pages": len(pages),
        "fences_stripped": 0,
        "fake_images_marked": 0,
        "headers_removed": 0,
        "spelling_fixes": 0,
    }

    for page_num, body in pages:
        cleaned = body.strip()
        if cleaned.startswith("```") or cleaned.endswith("```"):
            after_fence = _strip_markdown_wrappers(cleaned)
            if after_fence != cleaned:
                stats["fences_stripped"] += 1
            cleaned = after_fence

        cleaned, n_img = _replace_fake_images(cleaned, page_num)
        stats["fake_images_marked"] += n_img

        cleaned = _normalize_latex_delimiters(cleaned)

        cleaned, n_hdr = _remove_edge_headers_and_page_nums(cleaned, page_num)
        stats["headers_removed"] += n_hdr

        cleaned, n_sp = _apply_safe_spelling_fixes(cleaned)
        stats["spelling_fixes"] += n_sp

        out_chunks.append(f"\n<!-- PAGE: {page_num} -->\n\n{cleaned}\n" if cleaned else f"\n<!-- PAGE: {page_num} -->\n")

    final_text = unicodedata.normalize("NFC", "".join(out_chunks).lstrip("\n"))
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    clean_path.write_text(final_text, encoding="utf-8", newline="\n")
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Làm sạch an toàn raw_ocr.md -> clean_ocr.md (Tầng 2).")
    parser.add_argument("--input", type=Path, default=DEFAULT_RAW_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_CLEAN_PATH)
    parser.add_argument("--force", action="store_true", help="Cho phép ghi đè clean_ocr.md đã tồn tại.")
    args = parser.parse_args()

    try:
        stats = clean_raw_ocr(args.input, args.output, force=args.force)
    except FileExistsError as exc:
        print(f"SKIP: {exc}", file=sys.stderr)
        return 1

    print(
        f"CLEAN_VLM_OCR OK -> {args.output} | pages={stats['total_pages']} | "
        f"fences={stats['fences_stripped']} | need_figure={stats['fake_images_marked']} | "
        f"headers_removed={stats['headers_removed']} | safe_spelling={stats['spelling_fixes']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
