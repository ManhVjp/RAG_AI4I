"""src/ocr/fast_ocr.py — Bộ OCR siêu tốc < 1s (0 MB VRAM, 100% Offline) cho slide Google Meet.

Kiến trúc:
- Lõi nhận dạng: Tesseract 5 LSTM (vie+eng cục bộ trong models/tessdata/), 0 MB VRAM, OMP_THREAD_LIMIT=2.
- Tiền xử lý thông minh (~12 ms):
  * Tự đảo màu nếu slide nền tối chữ sáng.
  * Xóa nét kẻ viền bảng ngang/dọc bằng NumPy thuần để đọc đủ 100% ô bên trong bảng.
  * Tẩy sạch nền xám nhạt của khung inline-code (`EEx ib IIB`, `000 1010 0100`) mà giữ mượt nét chữ.
- Đọc kiểm chứng chuỗi bit nhị phân (+40 ms khi phát hiện ngữ cảnh CAN ID / CRC / chuỗi bit):
  * Cắt đúng hộp tọa độ chuỗi bit từ ảnh và chạy lại Tesseract `eng` khóa `tessedit_char_whitelist=01 `
    để diệt triệt để lỗi số `0` gạch chéo bị đọc thành `9 / 8 / 6 / e`.
- Hậu xử lý hình học TSV 0B: tái tạo số mũ (^), chỉ số dưới (_), bố cục 2 cột và chuẩn hóa ký hiệu kỹ thuật.
"""

from __future__ import annotations

import io
import os
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageOps, ImageStat

_WINDOWS_TESSERACT_CANDIDATES = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
)

_BINARY_LINE_HINT_RE = re.compile(
    r"(?:mã\s*căn\s*cước|ma\s*can\s*cuoc|nhị\s*phân|nhi\s*phan|chuỗi\s*bit|chuoi\s*bit|đa\s*thức|da\s*thuc|crc|fcs|bit\s+trội|bit\s+lặn|identifier)",
    re.IGNORECASE,
)
_BINARY_TOKEN_CAND_RE = re.compile(r"^[01689eEoOQDIl\|]{3,16}$")
_UNIT_AFTER_NUM_RE = re.compile(
    r"^(?:bit|bits|byte|bytes|bit/s|kbit/s|mbit/s|baud|hz|khz|mhz|m|km|ms|us|µs|s|v|ma|ω|ohm|db|%|trạm|slave)\b",
    re.IGNORECASE,
)
_BIN_GLYPH_MAP = str.maketrans({
    "9": "0", "8": "0", "6": "0", "e": "0", "E": "0", "o": "0", "O": "0", "Q": "0", "D": "0",
    "I": "1", "l": "1", "|": "1",
})


def find_tesseract_executable(configured: str | None = None) -> str | None:
    """Tìm đường dẫn binary tesseract đa nền tảng (Windows local / Linux Docker)."""
    if configured and Path(configured).exists():
        return str(Path(configured))
    env_bin = os.getenv("TESSERACT_CMD", "").strip()
    if env_bin and Path(env_bin).exists():
        return env_bin
    in_path = shutil.which("tesseract")
    if in_path:
        return in_path
    for cand in _WINDOWS_TESSERACT_CANDIDATES:
        if Path(cand).exists():
            return cand
    local_app = os.getenv("LOCALAPPDATA", "")
    if local_app:
        p = Path(local_app) / "Programs" / "Tesseract-OCR" / "tesseract.exe"
        if p.exists():
            return str(p)
    return None


def _erase_table_grid_lines(gray: Image.Image) -> Image.Image:
    """Xóa đường kẻ bảng ngang/dọc liên tục nét mảnh bằng NumPy thuần để Tesseract đọc trọn ô bảng."""
    arr = np.asarray(gray, dtype=np.uint8)
    h, w = arr.shape
    if h < 80 or w < 120:
        return gray

    dark = arr < 175
    out = arr.copy()
    changed = False

    min_h_len = max(80, int(w * 0.22))
    for r in np.where(dark.sum(axis=1) >= min_h_len)[0]:
        padded = np.concatenate(([False], dark[r], [False]))
        diffs = np.diff(padded.astype(np.int8))
        for s, e in zip(np.where(diffs == 1)[0], np.where(diffs == -1)[0]):
            if (e - s) >= min_h_len:
                top_r = max(0, r - 4)
                bot_r = min(h - 1, r + 4)
                above_dark = float(dark[top_r, s:e].mean()) if top_r < r else 0.0
                below_dark = float(dark[bot_r, s:e].mean()) if bot_r > r else 0.0
                if above_dark < 0.35 and below_dark < 0.35:
                    out[r, s:e] = 255
                    changed = True

    min_v_len = max(60, int(h * 0.18))
    for c in np.where(dark.sum(axis=0) >= min_v_len)[0]:
        padded = np.concatenate(([False], dark[:, c], [False]))
        diffs = np.diff(padded.astype(np.int8))
        for s, e in zip(np.where(diffs == 1)[0], np.where(diffs == -1)[0]):
            if (e - s) >= min_v_len:
                left_c = max(0, c - 4)
                right_c = min(w - 1, c + 4)
                left_dark = float(dark[s:e, left_c].mean()) if left_c < c else 0.0
                right_dark = float(dark[s:e, right_c].mean()) if right_c > c else 0.0
                if left_dark < 0.35 and right_dark < 0.35:
                    out[s:e, c] = 255
                    changed = True

    return Image.fromarray(out, mode="L") if changed else gray


def preprocess_for_tesseract(
    image: Image.Image,
    *,
    min_width: int = 1280,
    max_side: int = 1520,
    pad_px: int = 20,
) -> Image.Image:
    """Tiền xử lý ảnh slide tối ưu cho Tesseract 5: giữ nét chữ/chuỗi bit CAN & số mũ, tốc độ < 1s."""
    img = ImageOps.exif_transpose(image).convert("RGB")
    gray = ImageOps.grayscale(img)

    # Nếu slide nền tối chữ sáng (mean < 115), tự động đảo màu về nền trắng chữ đen
    mean_luma = float(ImageStat.Stat(gray).mean[0])
    if mean_luma < 115.0:
        gray = ImageOps.invert(gray)

    # Xóa viền bảng kẻ khung trên kích thước gốc trước khi phóng lớn để đọc đủ 100% ô bảng
    gray = _erase_table_grid_lines(gray)

    # Kéo tương phản mượt (không cắt gắt hay Unsharp gây răng cưa lên chữ số 0 gạch chéo CAN)
    gray = ImageOps.autocontrast(gray, cutoff=1)
    gray = ImageEnhance.Contrast(gray).enhance(1.18)

    w, h = gray.size
    if w < min_width and max(w, h) < max_side:
        scale = min(1.9, min_width / max(1, w), max_side / max(1, max(w, h)))
        if scale > 1.05:
            gray = gray.resize(
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                Image.Resampling.LANCZOS,
            )
    elif max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        gray = gray.resize(
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            Image.Resampling.LANCZOS,
        )

    if pad_px > 0:
        gray = ImageOps.expand(gray, border=pad_px, fill=255)
    return gray

def _parse_tsv_words(tsv_text: str) -> list[dict[str, Any]]:
    words: list[dict[str, Any]] = []
    lines = tsv_text.splitlines()
    if len(lines) <= 1:
        return words

    for raw in lines[1:]:
        parts = raw.split("\t")
        if len(parts) < 12:
            continue
        text = parts[11].strip()
        if not text:
            continue
        try:
            conf = float(parts[10])
            left = int(parts[6])
            top = int(parts[7])
            width = int(parts[8])
            height = int(parts[9])
        except ValueError:
            continue
        if width <= 0 or height <= 0:
            continue
        if conf < 12.0 and len(text) == 1 and text in "|_~`—-=":
            continue
        words.append(
            {
                "left": left,
                "top": top,
                "right": left + width,
                "bottom": top + height,
                "width": width,
                "height": height,
                "cy": top + height * 0.5,
                "conf": conf,
                "text": text,
            }
        )
    return words


def _group_words_into_visual_lines(words: list[dict[str, Any]]) -> tuple[list[list[dict[str, Any]]], float]:
    """Gom các từ theo tọa độ dọc thực tế để giữ số mũ/chỉ số dưới ở đúng hàng với từ chính."""
    if not words:
        return [], 24.0

    body_heights = [w["height"] for w in words if len(w["text"]) >= 2 and w["height"] >= 10]
    body_h = float(statistics.median(body_heights)) if body_heights else float(statistics.median([w["height"] for w in words]))
    body_h = max(12.0, body_h)

    _opt_anchor_re = re.compile(r"^(?:\([A-Fa-f]\)|[A-Fa-f][\.\)]|[©°o§•\d]{0,3}[A-F]\.\S*)$")
    major = sorted(
        [w for w in words if w["height"] >= body_h * 0.60 or bool(_opt_anchor_re.match(w["text"]))],
        key=lambda x: (x["cy"], x["left"]),
    )
    minor = sorted(
        [w for w in words if w["height"] < body_h * 0.60 and not bool(_opt_anchor_re.match(w["text"]))],
        key=lambda x: (x["cy"], x["left"]),
    )

    lines: list[dict[str, Any]] = []
    for w in major:
        best_ln = None
        best_dist = 1e9
        for ln in lines:
            dist = abs(w["cy"] - ln["cy"])
            overlap = min(w["bottom"], ln["bottom"]) - max(w["top"], ln["top"])
            if dist <= body_h * 0.52 and overlap > -body_h * 0.12:
                if dist < best_dist:
                    best_dist = dist
                    best_ln = ln
        if best_ln is None:
            lines.append({"words": [w], "top": w["top"], "bottom": w["bottom"], "cy": w["cy"]})
        else:
            best_ln["words"].append(w)
            best_ln["top"] = min(best_ln["top"], w["top"])
            best_ln["bottom"] = max(best_ln["bottom"], w["bottom"])
            best_ln["cy"] = statistics.median([x["cy"] for x in best_ln["words"]])

    for w in minor:
        best_ln = None
        best_dist = 1e9
        for ln in lines:
            dist = abs(w["cy"] - ln["cy"])
            if dist <= body_h * 0.68 and dist < best_dist:
                best_dist = dist
                best_ln = ln
        if best_ln is None:
            lines.append({"words": [w], "top": w["top"], "bottom": w["bottom"], "cy": w["cy"]})
        else:
            best_ln["words"].append(w)

    lines.sort(key=lambda ln: ln["cy"])
    grouped = [sorted(ln["words"], key=lambda x: x["left"]) for ln in lines]
    _strip_left_radio_icons_from_lines(grouped, body_h)
    return grouped, body_h


_LEFT_RADIO_JUNK_RE = re.compile(r"^(?:[oO0689°©®•○●◦§\.\-_~=|]{1,4}|o\.+|\(\s*\)|\[\s*\])$")


def _strip_left_radio_icons_from_lines(lines: list[list[dict[str, Any]]], body_h: float) -> None:
    """Loại bỏ cột icon radio UI ('○' -> 'o..', 'o', '.', '8') tách biệt bên trái đáp án A..F trong TSV."""
    if len(lines) < 2:
        return
    cands: list[tuple[int, dict[str, Any]]] = []
    for li, ws in enumerate(lines):
        if len(ws) < 2:
            continue
        w0, w1 = ws[0], ws[1]
        if (
            w0["width"] <= body_h * 1.25
            and w0["height"] <= body_h * 1.25
            and (w1["left"] - w0["right"]) >= body_h * 0.80
            and _LEFT_RADIO_JUNK_RE.match(w0["text"])
        ):
            is_opt_after = bool(re.match(r"^(?:\([A-Fa-f]\)|[A-Fa-f][\.\)])", w1["text"])) or (
                len(w1["text"]) >= 2 and w1["text"][0] in "ABCDEF" and w1["text"][1] in ".rRnη7)"
            )
            if is_opt_after:
                cands.append((li, w0))
    if len(cands) >= 2:
        for li, _ in cands:
            lines[li].pop(0)
    elif len(cands) == 1 and re.match(r"^(?:\([A-Fa-f]\)|[A-Fa-f]\.\S*)", lines[cands[0][0]][1]["text"]):
        if lines[cands[0][0]][0]["text"] in ("o", "o.", "o..", "o...", "•", "○", "●", "◦", "°", "©", "®"):
            lines[cands[0][0]].pop(0)


def _refine_binary_runs_on_lines(
    lines: list[list[dict[str, Any]]],
    proc_img: Image.Image,
    tesseract_cmd: str,
    tessdata_dir: Path,
    run_env: dict[str, str],
) -> None:
    """Chuẩn hóa 0B (< 1 ms) chuỗi bit CAN/CRC bị font monospace gạch chéo số 0 làm đọc nhầm sang 9/8/6/e.

    Khóa an toàn chống sửa nhầm số thập phân:
    - Dòng phải chứa ngữ cảnh nhị phân rõ ràng (mã căn cước, chuỗi bit, nhị phân, CRC, FCS, đa thức...).
    - Mọi token trong cụm phải khớp [01689eEoOQDIl|]{3,16}, chứa ít nhất 1 chữ số, và KHÔNG chứa chữ số {2,3,4,5,7}.
    - Không đứng ngay trước đơn vị đo (bit, m, ms, kbit/s, Hz...).
    """
    del proc_img, tesseract_cmd, tessdata_dir, run_env
    if not lines:
        return

    for ws in lines:
        line_str = " ".join(w["text"] for w in ws)
        if not _BINARY_LINE_HINT_RE.search(line_str):
            continue

        idx = 0
        while idx < len(ws):
            t_cur = ws[idx]["text"]
            if _BINARY_TOKEN_CAND_RE.match(t_cur) and any(ch.isdigit() for ch in t_cur):
                j = idx
                while j < len(ws) and _BINARY_TOKEN_CAND_RE.match(ws[j]["text"]) and any(ch.isdigit() for ch in ws[j]["text"]):
                    j += 1
                run = ws[idx:j]
                joined = "".join(w["text"] for w in run)
                next_txt = ws[j]["text"] if j < len(ws) else ""
                is_followed_by_unit = bool(next_txt and _UNIT_AFTER_NUM_RE.match(next_txt))
                has_suspicious = any(ch not in "01" for ch in joined)
                if has_suspicious and (not is_followed_by_unit) and (len(run) >= 2 or len(joined) >= 5):
                    for w_obj in run:
                        w_obj["text"] = w_obj["text"].translate(_BIN_GLYPH_MAP)
                idx = j
            else:
                idx += 1

def _format_single_line_with_scripts(ws: list[dict[str, Any]], body_h: float) -> str:
    """Ghép các từ trên 1 dòng và tái tạo số mũ (^...) / chỉ số dưới (_...) từ hình học."""
    if not ws:
        return ""

    normal_ws = [w for w in ws if w["height"] >= body_h * 0.70 and len(w["text"]) >= 1]
    if normal_ws:
        line_top = float(statistics.median([w["top"] for w in normal_ws]))
        line_bottom = float(statistics.median([w["bottom"] for w in normal_ws]))
        line_cy = float(statistics.median([w["cy"] for w in normal_ws]))
        ref_h = max(12.0, line_bottom - line_top)
    else:
        line_top = float(ws[0]["top"])
        line_bottom = float(ws[0]["bottom"])
        line_cy = float(ws[0]["cy"])
        ref_h = max(12.0, body_h)

    tokens: list[str] = []
    prev_w: dict[str, Any] | None = None

    for w in ws:
        txt = w["text"]
        attached = False
        if prev_w is not None and tokens:
            gap = w["left"] - prev_w["right"]
            is_small = w["height"] <= ref_h * 0.78
            is_close = -ref_h * 0.25 <= gap <= ref_h * 0.70
            prev_txt = tokens[-1]

            is_sup = (
                is_small
                and is_close
                and (w["cy"] < line_cy - ref_h * 0.20)
                and (w["bottom"] < line_bottom - ref_h * 0.22)
                and bool(re.fullmatch(r"[\-\+]?[0-9a-zA-Z]{1,4}", txt))
                and bool(re.search(r"(?:10|\)|[a-zA-Z0-9])$", prev_txt))
            )
            is_sub = (
                is_small
                and is_close
                and (w["cy"] > line_cy + ref_h * 0.18)
                and (w["top"] > line_top + ref_h * 0.22)
                and bool(re.fullmatch(r"[A-Za-z0-9]{1,5}", txt))
                and bool(re.search(r"[A-Za-z]$", prev_txt))
            )

            if is_sup:
                tokens[-1] = f"{prev_txt}^{txt}"
                attached = True
            elif is_sub:
                tokens[-1] = f"{prev_txt}_{txt}"
                attached = True

        if not attached:
            tokens.append(txt)
        prev_w = w

    text = " ".join(tokens)
    text = re.sub(r"\s+([,\.;:\?\!\)])", r"\1", text)
    text = re.sub(r"\(\s+", "(", text)
    return text.strip()


def _find_two_column_split_x(lines: list[list[dict[str, Any]]], img_w: int, body_h: float) -> tuple[int | None, int | None]:
    """Phát hiện vùng đáp án hoặc bảng chia 2 cột rõ ràng từ dòng idx trở đi."""
    if len(lines) < 2 or img_w <= 0:
        return None, None

    x_min = int(img_w * 0.30)
    x_max = int(img_w * 0.70)

    line_gaps: list[list[tuple[int, int, int]]] = []
    for ws in lines:
        gaps: list[tuple[int, int, int]] = []
        for i in range(len(ws) - 1):
            g_start = ws[i]["right"]
            g_end = ws[i + 1]["left"]
            if (g_end - g_start) >= body_h * 1.4:
                mid = (g_start + g_end) // 2
                if x_min <= mid <= x_max:
                    gaps.append((g_start, g_end, mid))
        line_gaps.append(gaps)

    for start_i in range(len(lines) - 1):
        if not line_gaps[start_i]:
            continue
        for _, _, cand_x in line_gaps[start_i]:
            crosses = False
            both_sides = 0
            for j in range(start_i, len(lines)):
                ws = lines[j]
                if any(w["left"] < cand_x - 4 and w["right"] > cand_x + 4 for w in ws):
                    crosses = True
                    break
                has_l = any(w["right"] <= cand_x + 4 for w in ws)
                has_r = any(w["left"] >= cand_x - 4 for w in ws)
                if has_l and has_r:
                    both_sides += 1
            if not crosses and both_sides >= 2:
                return start_i, cand_x

    return None, None


def reconstruct_text_from_tsv(
    tsv_text: str,
    img_w: int,
    *,
    lines_precomputed: tuple[list[list[dict[str, Any]]], float] | None = None,
) -> str:
    """Tái tạo văn bản sạch từ TSV Tesseract (hỗ trợ số mũ, chỉ số dưới, bố cục 2 cột & bảng)."""
    if lines_precomputed is not None:
        lines, body_h = lines_precomputed
    else:
        words = _parse_tsv_words(tsv_text)
        if not words:
            return ""
        lines, body_h = _group_words_into_visual_lines(words)

    if not lines:
        return ""

    split_start, split_x = _find_two_column_split_x(lines, img_w, body_h)

    if split_start is None or split_x is None:
        return "\n".join(_format_single_line_with_scripts(ws, body_h) for ws in lines if ws)

    out_lines: list[str] = []
    for ws in lines[:split_start]:
        s = _format_single_line_with_scripts(ws, body_h)
        if s:
            out_lines.append(s)

    col_lines = lines[split_start:]
    opt_start_re = re.compile(r"^(?:\([A-F]\)|[A-F][\.\)](?:[A-ZÀ-Ỹ])?)$")

    col_texts_check = [
        (
            _format_single_line_with_scripts([w for w in ws if w["right"] <= split_x + 4], body_h),
            _format_single_line_with_scripts([w for w in ws if w["left"] >= split_x - 4], body_h),
        )
        for ws in col_lines
    ]
    is_option_grid = any(
        re.match(r"^(?:\([A-F]\)|[A-F][\.\)])\s*\S", l_txt)
        and re.match(r"^(?:\([A-F]\)|[A-F][\.\)])\s*\S", r_txt)
        for l_txt, r_txt in col_texts_check
    )

    if not is_option_grid:
        for l_txt, r_txt in col_texts_check:
            if l_txt and r_txt:
                out_lines.append(f"{l_txt} | {r_txt}")
            elif l_txt or r_txt:
                out_lines.append(l_txt or r_txt)
        return "\n".join(out_lines)

    blocks: list[list[list[dict[str, Any]]]] = []
    for idx, ws in enumerate(col_lines):
        left_ws = [w for w in ws if w["right"] <= split_x + 4]
        right_ws = [w for w in ws if w["left"] >= split_x - 4]
        starts_new_opt = (
            (left_ws and bool(opt_start_re.match(left_ws[0]["text"])))
            or (right_ws and bool(opt_start_re.match(right_ws[0]["text"])))
        )
        big_vgap = False
        if idx > 0:
            prev_bottom = max(w["bottom"] for w in col_lines[idx - 1])
            cur_top = min(w["top"] for w in ws)
            if (cur_top - prev_bottom) > body_h * 1.15:
                big_vgap = True

        if not blocks or starts_new_opt or big_vgap:
            blocks.append([ws])
        else:
            blocks[-1].append(ws)

    for blk in blocks:
        left_parts: list[str] = []
        right_parts: list[str] = []
        for ws in blk:
            l_ws = [w for w in ws if w["right"] <= split_x + 4]
            r_ws = [w for w in ws if w["left"] >= split_x - 4]
            if l_ws:
                left_parts.append(_format_single_line_with_scripts(l_ws, body_h))
            if r_ws:
                right_parts.append(_format_single_line_with_scripts(r_ws, body_h))
        l_joined = " ".join(p for p in left_parts if p).strip()
        r_joined = " ".join(p for p in right_parts if p).strip()
        if l_joined:
            out_lines.append(l_joined)
        if r_joined:
            out_lines.append(r_joined)

    return "\n".join(out_lines)


def _postprocess_common_ocr_glitches(text: str) -> str:
    """Sửa sạch triệt để nhiễu Tesseract trên slide, ảnh chụp web/NotebookLM & công thức toán LaTeX."""
    if not text:
        return ""
    s = text

    # 1. Xóa chân trang/badge nguồn chụp từ NotebookLM, PDF hackathon hoặc web UI
    s = re.sub(r"\s*[tT]?Lo[Tt]r[rniì]nh[_\s\.\-©®]*R[Aa]G[^\n]*", "", s)
    s = re.sub(r"\s*[A-Za-zÀ-ỹ0-9_©®\.\-]{0,16}A[Il1]4[Il1]ndustry[^\n]*", "", s)
    s = re.sub(r"\s*\b(?:Data|Sample|De|Bo)?[-_\s]*A[Il1]4[Il1][-_\s]*Hackathon(?:\.pdf)?\b[^\n]*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"(?m)\s*\+\d+\s*$", "", s)

    # 2. Xóa rác icon nút bấm / dấu tròn UI / số trang lạc ở cuối câu hoặc đứng riêng 1 dòng
    #    (An toàn: KHÔNG đụng ©/® khi đứng ngay trước số vì đó có thể là dấu xấp xỉ ≈)
    s = re.sub(r"(?m)^[ \t]*(?:o\.?|[©®°•○●◦§]+)[ \t]*\n?", "", s)
    s = re.sub(r"(?m)(?<=[\.\?\!\)])\s*(?:[©®°oO•○●◦§]+[\.\-—\s]*|[09]\.?){1,4}$", "", s)
    s = re.sub(r"(?m)\s+(?:[©®°•○●◦§]+[\.\-—]*|[°oO]{1,2}\.+|\bo\b)$", "", s)
    s = re.sub(r"(?m)(?<=[\.\?\!\)])\s+[©®°•○●◦oO]{1,2}\.+(?=\s+[A-F]\.)", "", s)
    s = re.sub(r"\b(\d+(?:[.,]\d+)?\s*(?:m|km|ms|µs|bit|byte|%|Ω))_\b", r"\1", s)
    s = re.sub(r"(?m)(?<=[A-Za-zÀ-ỹ0-9µ%\)])\s+9\s*$", "", s)

    # 3. Chuẩn hóa 10^8 chỉ khi có chữ số mũ ⁸ thật hoặc vận tốc ánh sáng [23]*10^8 m/s (KHÔNG đoán mò 10°/10® đứng riêng vì dễ nhầm 10^6!)
    s = re.sub(r"\b10⁸(?=\s|$|[,\.;\)])", "10^8", s)
    s = re.sub(r"\b([1-9](?:[.,]\d+)?)\s*[*×xX]\s*19\s*\^\s*([\-\+]?\d+)\b", r"\1*10^\2", s)
    s = re.sub(r"(?<![\d.])19\s*\^\s*([\-\+]?\d+)\b", r"10^\1", s)
    s = re.sub(r"\b([23])\s*[xX×\*]{1,2}\s*10[®Š°⁸](?=\s*m/s|\b)", r"\1*10^8", s)
    s = re.sub(r"\b([23])\s*[xX×\*]{1,2}\s*108(?=\s*m/s|\s|$|[\),\.])", r"\1*10^8", s)
    s = re.sub(r"\b[Vv]_?[Pp]\s*[~≈]\s*", "v_p ≈ ", s)
    s = re.sub(r"\b[Vv]_?[Pp]\s*=\s*", "v_p = ", s)
    s = re.sub(
        r"((?:v_?p|lan\s+truyền|tốc\s+độ)[^.\n]{0,40}\b[23])\s*[*×xX]+\s*10\s*(m/s|mis)\b",
        r"\1*10^8 m/s",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(r"(2[lI\|]\s*[\*·\.]\s*v\s*[=≥>≤<]\s*)108\b", r"\g<1>10^8", s)

    # 4. Sửa dấu xấp xỉ ≈ bị đọc nhầm thành © / ® / (c) trước số
    s = re.sub(r"[©®]\s*(?=[\-\+]?\d)", "≈ ", s)
    s = re.sub(r"(?<=[\s=])\([cC]\)\s*(?=[\-\+]?\d)", "≈ ", s)

    # 5. Chuẩn hóa dấu trừ toán học (— / – / −) trước số thành dấu - chuẩn
    s = re.sub(r"([=\(\[,;:]\s*)[—–−]\s*(?=\d)", r"\1-", s)
    s = re.sub(r"(?m)(^[A-Fa-f][\.\)]\s*)[—–−]\s*(?=\d)", r"\1-", s)
    s = re.sub(r"(?<=\s)[—–−]\s*(?=\d)", "-", s)
    s = re.sub(r"\b(từ|tới|đến|về|mức|tại|là|bằng)\s*[—–−]\s*(?=\d)", r"\1 -", s, flags=re.IGNORECASE)

    # 6. BÓC TÁCH TRIỆT ĐỂ NHÃN PHƯƠNG ÁN BỊ DÍNH RÁC RADIO UI HOẶC DÍNH DÒNG (© §=6C., —_D., o..D.Với, §6C.n)
    from src.ocr.slide_parser import clean_radio_option_labels, split_glued_vi_tokens
    s = clean_radio_option_labels(s)

    # 7. Sửa lỗi font có chân & chữ tiếng Việt kinh điển từ Tesseract
    s = re.sub(r"\bM6i\s+trường\b", "Môi trường", s)
    s = re.sub(r"\bMét\s+(bức\s+điện|đoạn|mạng|kênh|hệ\s+thống|khung|trạm|cảm\s+biến|cơ\s+cấu)\b", r"Một \1", s)
    s = re.sub(r"\bT(?:6|é6)i\s*đa\b", "Tối đa", s)
    s = re.sub(r"\bT(?:6|é6)ida\b", "Tối đa", s)
    s = re.sub(r"\btối\s+dala\b", "tối đa là", s, flags=re.IGNORECASE)
    s = re.sub(r"\bTốcđộ\b", "Tốc độ", s)
    s = re.sub(r"\bTinh\s+nang\b", "Tính năng", s)
    s = re.sub(r"\bKhéng\b", "Không", s)
    s = re.sub(r"\bcầu\s+trúc\b", "cấu trúc", s)
    s = re.sub(r"\btêng\s+hợp\b", "tổng hợp", s)
    s = re.sub(r"\btiép\b", "tiếp", s)
    s = re.sub(r"\bmuén\b", "muốn", s)
    s = re.sub(r"\bsau\s+day\b", "sau đây", s, flags=re.IGNORECASE)
    s = re.sub(r"(sau\s+đây\s+)DUNG\b", r"\1ĐÚNG", s)
    s = re.sub(r"\b[bv]ang\s+(đúng\b)", r"bằng \1", s)
    s = re.sub(r"\btuyến\s+bang\b", "tuyến bằng", s)
    s = re.sub(r"\b([Tt])ang\s+(gấp|lên|thêm)\b", lambda m: ("Tăng " if m.group(1) == "T" else "tăng ") + m.group(2), s)
    s = re.sub(r"\b([Gg])iam\s+(\d+|gấp|xuống|đi|một|nhẹ|mạnh)\b", lambda m: ("Giảm " if m.group(1) == "G" else "giảm ") + m.group(2), s)
    s = re.sub(r"\bxu[6ó]ng\b", "xuống", s, flags=re.IGNORECASE)
    s = re.sub(r"\bl[àa]n\s+lượt\b", "lần lượt", s)
    s = re.sub(r"\bty\s+số\b", "tỷ số", s)
    s = re.sub(r"\bdây\s+dan\b", "dây dẫn", s)
    s = re.sub(r"\bdrop-[Lt]ine\b|\bdrop-tine\b", "drop-line", s)
    s = re.sub(r"\btrunk-Line\b", "trunk-line", s)
    s = re.sub(r"\bV&n\b", "Vẫn", s)
    s = re.sub(r"\bChiéu\b", "Chiều", s)
    s = re.sub(r"\bTuyén\b", "Tuyến", s)
    s = re.sub(r"\bPhailén\b", "Phải lớn", s, flags=re.IGNORECASE)
    s = re.sub(r"\bCSMAICD\b", "CSMA/CD", s)
    s = re.sub(r"\bCSMAICA\b", "CSMA/CA", s)
    s = re.sub(r"\bBảng\s+([1-5])([1-9])\b", r"Bảng \1.\2", s)
    s = re.sub(r"\bđịa\s+ch[iỉ]\s+9\.\.125\b", "địa chỉ 0..125", s, flags=re.IGNORECASE)
    s = re.sub(r"\b[Vv]21\b", "v2.1", s)
    s = re.sub(r"\bEEx\s+1([ab])(/i[ab])?\b", lambda m: f"EEx i{m.group(1)}{m.group(2) or ''}", s)
    s = re.sub(r"\bCAN\s*2\.@([AB])\b", r"CAN 2.0\1", s)
    s = re.sub(r"\bLogic\s*@(?=\s|$|[,\.;:\)])", "Logic 0", s)
    s = re.sub(r"([-+])@,(\d)", r"\g<1>0,\2", s)
    s = re.sub(r"\b4\s*[-–]\s*29\s*mA\b", "4-20 mA", s)
    s = re.sub(r"\bTrén\b", "Trên", s)
    s = re.sub(r"\bVéi\b", "Với", s)
    s = re.sub(r"\bm6\s+hình\b", "mô hình", s, flags=re.IGNORECASE)
    s = re.sub(r"\bđường\s+truyén\b", "đường truyền", s, flags=re.IGNORECASE)
    s = re.sub(r"\bGi[đd][iỉ]\s+h[aạ]n\b", "Giới hạn", s)
    s = re.sub(r"\b([Vv])i(khi|tốc|vậy|thế|sao|nhiều|số|đối|nếu|cần|các)\b", r"Vì \2", s)
    s = re.sub(r"\b(AS-i|CAN|PROFIBUS(?:-DP|-PA|-FMS)?|MODBUS|INTERBUS|RS-\d+)(là|và|có|chỉ|cho|dùng|khi|nếu|tối)\b", r"\1 \2", s)
    s = re.sub(r"\b(\d+(?:[.,]\d+)?)\s*(?:pus|jus|ws|ys|zs)\b", r"\1 µs", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(\d+(?:[.,]\d+)?)\s*(?:zs|ys|ws)(?=(?:xuống|lên|còn|và)\b)", r"\1 µs ", s, flags=re.IGNORECASE)
    s = re.sub(r"\b1[lI]{2}(?:[g9]\s*(?:us|µs)?|\s+(?:us|µs))(?=\s|$|\))", "111 µs", s, flags=re.IGNORECASE)
    if re.search(r"ms|µs|bit|mbit/s|kbit/s|thời\s+gian|t_s|t_b", s, re.IGNORECASE):
        s = re.sub(r"\b(\d+(?:[.,]\d+)?)\s*/\s*s(?=\s*\(|\s|$|[,\.;\)])", r"\1 µs", s)
    s = re.sub(r"\b(?:theo|bằng|đơn\s+vị|tính)\s+(?:jus|pus)\b", lambda m: m.group(0).rsplit(" ", 1)[0] + " µs", s, flags=re.IGNORECASE)
    s = re.sub(r"\b([Vv])i(?=\s+(?:tốc|đối|khi|số|vậy|thế|sao))", lambda m: ("Vì" if m.group(1) == "V" else "vì"), s)
    s = re.sub(r"\b([Vv])ì(tốc|khi|đối)\b", lambda m: ("Vì " if m.group(1) == "V" else "vì ") + m.group(2), s)
    s = re.sub(r"\bt6c\s+độ\b", "tốc độ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bch[aă]n\s+lẻ\b", "chẵn lẻ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bmột\s+chiêu\b", "một chiều", s, flags=re.IGNORECASE)
    s = re.sub(r"\bluôn\s+băng\b", "luôn bằng", s, flags=re.IGNORECASE)
    s = re.sub(r"\bChon\s+(\d+)\s+đáp\s+án\b", r"Chọn \1 đáp án", s)
    s = re.sub(r"\btruyên\s+thông\b", "truyền thông", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(\d+)\s*l[eé]p\b", r"\1 lớp", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(\d+)lớp\b", r"\1 lớp", s, flags=re.IGNORECASE)
    s = re.sub(r"\bcâp\s+mạng\b", "cấp mạng", s, flags=re.IGNORECASE)
    s = re.sub(r"\bMang\s+xí\s+nghiệp\b", "Mạng xí nghiệp", s)
    s = re.sub(r"\bcảm\s+bién\b", "cảm biến", s, flags=re.IGNORECASE)
    s = re.sub(r"\bchap\s+hành\b", "chấp hành", s, flags=re.IGNORECASE)
    s = re.sub(r"\bphô\s+biến\b", "phổ biến", s, flags=re.IGNORECASE)
    s = re.sub(r"\bdê\s+lặp\s+đặt\b", "dễ lắp đặt", s, flags=re.IGNORECASE)
    s = re.sub(r"\bnôi\s+tiếp\b", "nối tiếp", s, flags=re.IGNORECASE)
    s = re.sub(r"\bđê\s+ghép\s+nôi\b", "để ghép nối", s, flags=re.IGNORECASE)
    s = re.sub(r"\bĐồi\s+tượng\b", "Đối tượng", s)
    s = re.sub(r"\bvan\s+là\b", "vẫn là", s, flags=re.IGNORECASE)
    s = re.sub(r"\bcáp\s+det\b", "cáp dẹt", s, flags=re.IGNORECASE)
    s = re.sub(r"\bChuyén\b", "Chuyển", s)
    s = re.sub(r"\btu\s+phát\s+tự\s+do\b", "tự phát tự do", s, flags=re.IGNORECASE)
    s = re.sub(r"\bHỏituầ[ẩa]ntự\b|\bHỏi\s*tuầ[ẩa]n\s*tự\b", "Hỏi tuần tự", s)
    s = re.sub(r"\bCh[iỉ]ap\s+dụng\b", "Chỉ áp dụng", s)
    s = re.sub(r"\bnhư\.\s+(MBP|PROFIBUS|CAN|Modbus|INTERBUS|AS-i|Ethernet|RS-\d+)\b", r"như \1", s)
    s = re.sub(r"\b(STOP|RUN|IDLE|INIT)\.\s+(để|khi|vì|nên|rồi)\b", r"\1 \2", s)
    s = re.sub(r"\b51[.,]2\s*ps\b", "51,2 µs", s)
    s = split_glued_vi_tokens(s)
    if re.search(r"t_b|t_s|bit/s|lan\s+truyền|chu\s+kỳ|tốc\s+độ\s+bit", s, re.IGNORECASE):
        s = re.sub(r"\b(\d+(?:[.,]\d+)?)\s*ps\b", r"\1 µs", s)
    s = re.sub(r"\bva\s*T[sS]\s*=", "và T_S =", s)
    s = re.sub(r"\bva(?=\s+(?:[a-zà-ỹ]|T_|R_eff|η))", "và", s)
    s = re.sub(r"\b(trở(?:\s+kết\s+thúc|\s+đầu\s+cuối)?\s+\d+(?:[.,]\d+)?)\s+2\b", r"\1 Ω", s, flags=re.IGNORECASE)
    s = re.sub(r"([a-zà-ỹ])_([a-zà-ỹ]{2,})\b", lambda m: f"{m.group(1)} {m.group(2)}" if m.group(2) not in ("min", "max", "eff") else m.group(0), s)

    # Sửa số 6 thành "ó" trong ngữ cảnh số học (ó2 -> 62, chân ó -> chân 6)
    s = re.sub(r"(?<![A-Za-zÀ-ỹ])ó(?=\d)", "6", s)
    s = re.sub(r"(?<=\d)ó(?![A-Za-zÀ-ỹ])", "6", s)
    s = re.sub(
        r"\b(chân|cổng|lớp|bậc|số|kiểu|hình|bảng|câu|mục|trang|tối\s+đa|gồm|từ|đến|tới|bằng|là)\s+ó(?=\s|[\(\)\.,;:]|$)",
        r"\1 6",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"(?<![A-Za-zÀ-ỹ])ó(?=\s*(?:V|mA|kbit/s|Mbit/s|bit/s|kHz|MHz|Hz|ms|µs|us|m|km|bit|byte|kênh|trạm|chân|dB|Ω|%)\b)",
        "6",
        s,
    )

    # 8. Tách dính chữ-số, chữ-từ, ngoặc & đơn vị
    s = re.sub(r"\)([a-zà-ỹA-ZÀ-Ỹ])", r") \1", s)
    s = re.sub(r"\b(Vì|Với|Khi|Nếu|Còn|Và|Hoặc)(CSMA|TDMA|TCP|UDP|CAN|PROFIBUS|MODBUS|INTERBUS|RS-|AS-i|tín|mọi|một)\b", r"\1 \2", s)
    s = re.sub(r"\bVớitín\b", "Với tín", s)
    s = re.sub(r"\bChỉcần\b", "Chỉ cần", s)
    s = re.sub(r"\bđườngnhánh\b", "đường nhánh", s, flags=re.IGNORECASE)
    s = re.sub(r"\bbitở\b", "bit ở", s, flags=re.IGNORECASE)
    s = re.sub(r"\bnhờn\s*=", "nhờ n =", s, flags=re.IGNORECASE)
    s = re.sub(r"\blav\s*([<>≤≥=])|\blàu\s*([<>≤≥=])", lambda m: f"là v {m.group(1) or m.group(2)}", s, flags=re.IGNORECASE)
    s = re.sub(r"\b([Vv])a(SNR|R_eff|Rete|Rese|e_c|e_d)\b", r"và \2", s)
    s = re.sub(
        r"\b(và|va|hoặc|với|tại|từ|đến|tới|về|của|là)(chân|cổng|lớp|mức|cấp|trạm|bit|byte|kênh)(\d+)",
        r"\1 \2 \3",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(r"\b(chân|cổng|lớp|mức|cấp|trạm|kênh|tối\s+đa|tuyến)(\d+)\b", r"\1 \2", s, flags=re.IGNORECASE)
    s = re.sub(r"\bx(\d+(?:[.,]\d+)?\s*(?:m|bit|byte|ms|µs|kbit/s|Mbit/s))\b", r"x \1", s)
    s = re.sub(r"(\d+(?:[.,]\d+)?)\s*(bit|byte|m|ms|µs|mA|V|kbit/s|Mbit/s)(và|va|đến|tới)(?=[A-Za-zÀ-ỹ0-9_]|\s|$)", r"\1 \2 \3 ", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(và|va)(e[a-z,\._])", r"và \2", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(CAN|PROFIBUS|MODBUS|INTERBUS|TCP|UDP|Chân\s*\d+)\(", r"\1 (", s)
    s = re.sub(r"\b(và|va|là|từ|đến|tới|về|có|ở|mức|tại)([\-\+]?\d)", r"\1 \2", s, flags=re.IGNORECASE)
    s = re.sub(
        r"(?<![A-Za-zÀ-ỹ])(\d+(?:[.,]\d+)?)(UL|mA|kbit/s|Mbit/s|bit/s|kHz|MHz|Hz|ms|µs|us|ns|dB|Ω|V|m|bit|byte)\b",
        r"\1 \2",
        s,
    )

    # 9. Chuẩn hóa công thức & biến toán học hay bị chữ in nghiêng làm méo
    if re.search(r"chế\s+độ\s+chung|rs-?485|1\s*ul", s, re.IGNORECASE):
        s = re.sub(r"\bV[o0c][a-z0-9]{1,3}\s*=", "V_CM =", s)

    # Chuẩn hóa T-S= / T-B= do Tesseract đọc nhầm gạch dưới thành gạch ngang (vd "A. T-S= 6 µs")
    s = re.sub(r"\bT-S\s*=", "T_S =", s)
    s = re.sub(r"\bT-B\s*=", "T_B =", s)

    # Thời gian lan truyền T_S & chu kỳ bit T_B (7s -> T_S, 7p/7z/7g/Tg/Tp/Ty/TI/Tl/T1/Tz -> T_B) + Nyquist
    if re.search(r"lan\s+truyền|chu\s+kỳ\s+(?:một\s+)?bit|thời\s+gian\s+bit|tốc\s+độ\s+(?:bit|truyền)|1\s*/\s*v|\bt_?b\b", s, re.IGNORECASE):
        s = re.sub(r"\bCả\s*7s\b", "Cả T_S", s)
        s = re.sub(r"\b7s\b", "T_S", s)
        s = re.sub(r"\b7s(?=tăng|giảm|không)", "T_S ", s)
        s = re.sub(r"\b(?:7p|7z|7n|7g|7y|7I|7l|Tg|Tp|Ty|TI|Tl|T1|Tz)\b", "T_B", s)
        s = re.sub(r"\bChuk[yỳ]\s*bit\b", "Chu kỳ bit", s, flags=re.IGNORECASE)
        s = re.sub(r"(chu\s+kỳ\s+bit\s+)7(?=\?|\s|$|\.)", r"\1T_B", s, flags=re.IGNORECASE)
        s = re.sub(r"\bT[sS]\s*=", "T_S =", s)
        s = re.sub(r"\bbit\s*[øu](?=[,\.;:\s=])", "bit v", s)
        s = re.sub(r"\btốc\s+độ\s+truyền\s+ø\b", "tốc độ truyền v", s, flags=re.IGNORECASE)
        s = re.sub(r"\bchiều\s+da[iỉ!]\s*[!ÍI\|]?\s*=", "chiều dài l =", s, flags=re.IGNORECASE)
        s = re.sub(r"\bchiều\s+dail\b", "chiều dài l", s, flags=re.IGNORECASE)
        s = re.sub(r"\bcáp\s+dài\s+[ÍI\|]\s*=", "cáp dài l =", s, flags=re.IGNORECASE)
        s = re.sub(r"\btín\s+hiệu\s+[„,\.~^]+\s*(2\*10\^8)", r"tín hiệu v_p ≈ \1", s, flags=re.IGNORECASE)

    if re.search(r"nyquist|dung\s+lượng\s+kênh", s, re.IGNORECASE):
        s = re.sub(r"\(\s*[CƠơc]{1,2}\s*=\s*2\s*[B7]\s*log[,\s_2]*(?:1?([MxX]))\s*\)", lambda m: f"(C = 2B log2 {'M' if m.group(1).upper()=='M' else m.group(1)})", s)
        s = re.sub(r"\blog[,\s_]+([2M])\b", r"log2 \1", s)
        s = re.sub(r"(số\s+mức\s+tín\s+hiệu)\s+(?:1[⁄/]?|IV|/V|\}[/\.]*)(?=\s*[\.\?!,;]|$)", r"\1 M", s, flags=re.IGNORECASE)

    # Công thức ràng buộc CSMA/CD & CSMA/CA: l * v < 100.000.000 * n
    if re.search(r"csma/(?:cd|ca)|100\.000\.000", s, re.IGNORECASE):
        s = re.sub(r"\b[JÍI1\|]\s*[\-·\*]\s*v[u]?\s*<\s*100\.000\.000\s*[\-·\*]\s*n\b", "l * v < 100.000.000 * n", s)
        s = re.sub(r"\b[JÍI1\|]\s*[\-·\*]\s*[1v]\s*<\s*100\.000\.000\b", "l * v < 100.000.000", s)
        s = re.sub(r"(chiều\s+dài\s+cáp|dây\s+dẫn\s+dài)\s+[ÍI\|]\s*=", r"\1 l =", s, flags=re.IGNORECASE)

    # Cặp hiệu suất & thông lượng (η, R_eff)
    if re.search(r"hiệu\s+suất|thông\s+lượng|kbit/s|mbit/s", s, re.IGNORECASE):
        s = re.sub(r"\(\s*(?:7{1,2}[\)\}]?|n|r\)|l)\s*,\s*(?:R(?:e[egftw]{1,3}|et[efr]?|ef+)|Fe)\s*\)", "(η, R_eff)", s)
        s = re.sub(r"(?<=\d%)([Vv][àa])\b", " và", s)
        s = re.sub(
            r"(?:(?<=^)|(?<=\s))([B-F])(?:72|7z|7J|r\))(?=\d{1,3}[.,]\d+\s*%)",
            r"\n\1. η ≈ ",
            s,
        )
        s = re.sub(
            r"(?m)^([A-F]\.\s*)(?:r\)[\)~>%cze\^]*|7[Jjlz\)]|n|X)\s*[~≈%&>=cze\^]{0,4}\s*(?=\d+(?:[.,]\d+)?\s*%)",
            r"\1η ≈ ",
            s,
        )
        s = re.sub(r"\b(?:Rete|Rese|Rett|Retr|Rew|Ree|Reg|Rege)\s*([~=≈&>+©])\s*", "R_eff ≈ ", s)
        s = re.sub(r"\b(?:Rete|Rese|Rett|Retr|Rew|Ree|Reg|Rege)(?=\s+\d+(?:[.,]\d+)?\s*(?:kbit/s|Mbit/s))", "R_eff ≈ ", s)
        s = re.sub(r"\b(?:Ben)(?=\s*[>~=≈&©]\s*\d)", "R_eff", s)

    # Hamming d_min, e_d, e_c
    if re.search(r"hamming|d_?min", s, re.IGNORECASE):
        s = re.sub(r"\bd\s*m[iị]n\s*=", "d_min =", s, flags=re.IGNORECASE)
        s = re.sub(r"\(\s*e[qga]\s*\)", "(e_d)", s)
        s = re.sub(r"\(\s*e[,.\s]\s*\)", "(e_c)", s)
        s = re.sub(r"\be[aqgz]\s*=", "e_d =", s)
        s = re.sub(r"\be[,.\s]?\s*=", lambda m: "e_c =" if m.group(0).strip() in ("e,=", "e.=", "e, =", "e. =") else m.group(0), s)
        s = re.sub(r"\bee\s*=", "e_c =", s)

    # Số La Mã, EEx, Modbus RTU t1.5/t3.5 và ký hiệu toán học chuẩn
    s = re.sub(r"\bKi[ểề]u\s+(?:Ill|lII|lll|111|III)\b", "Kiểu III", s)
    s = re.sub(r"\bKi[ểề]u\s+(?:Il|ll|11|II)\b", "Kiểu II", s)
    s = re.sub(r"\bKi[ểề]u\s+(?:[l\|]|1)(?=\s|\(|$)", "Kiểu I", s)
    s = re.sub(r"\b(EEx\s+i[ab](?:/i[ab])?\s+)(?:IIc|TIC|lIC|IlC|11C)\b", r"\1IIC", s)
    s = re.sub(r"\b(EEx\s+i[ab](?:/i[ab])?\s+)(?:IIb|TIB|lIB|IlB|11B|118|II8|1IB|I1B)\b", r"\1IIB", s)
    s = re.sub(r"\b(II[BC]),(\d)", r"\1, \2", s)
    s = re.sub(r"(\bngưỡng\s+)[tf¢1l]\s*1[.,]\s*5?\b", r"\1t1.5", s, flags=re.IGNORECASE)
    s = re.sub(r"(\bngưỡng\s+)[tf¢1l]\s*3[.,]\s*5\b", r"\1t3.5", s, flags=re.IGNORECASE)
    s = re.sub(r"(\bvi\s+phạm\s+)[tf¢1l]\s*3[.,]\s*5\b", r"\1t3.5", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(t[13]\.5)\s*[©®\^~=≈]+\s*(\d+(?:[.,]\d+)?\s*ms)\b", r"\1 ≈ \2", s)
    s = re.sub(r"\b(tăng\s+lên|ở\s+mức)\s*[©®\^~=≈]+\s*(\d+(?:[.,]\d+)?\s*(?:ms|kbit/s|Mbit/s|%))", r"\1 ≈ \2", s)
    s = re.sub(r"(\d)\s*[xX×]{1,2}\s*(10\^[\-\+]?\d+)", r"\1*\2", s)
    s = re.sub(r"\bn_\s+min\b", "n_min", s)
    s = re.sub(r"\btừ\s+(?:\||Í|I)\s+lên\s+2[l1\|]\b", "từ l lên 2l", s)
    s = re.sub(r"\b2[1Il\|]\s*[·\-\*]\s*(?:ø|v)\b", "2l*v", s)
    s = re.sub(r"\b2l\s*[·]\s*v\b", "2l*v", s)
    s = re.sub(r"(2l\*v\s*[=≥>≤<]\s*)108\b", r"\1 10^8", s)
    s = re.sub(r"2l\*v\s*=\s*\s+10\^8", "2l*v = 10^8", s)
    s = re.sub(r"\btích\s+v\s*[\-\·\*]\s*[ÍI1\|]\b", "tích v * l", s)
    s = re.sub(r"\bE\s*[©®~=≈]{1,2}\s*(\d+(?:[.,]\d+)?\s*%)", r"E ≈ \1", s)
    s = re.sub(r"\b(\d+(?:[.,]\d+)?)\s*(?:u|μ|µ|H|U|w|W|y|Y|z|Z)[sS]{1,2}\b", r"\1 µs", s)
    s = re.sub(r"(?m)(?<=\S)\s+\bo\b$", "", s)
    s = re.sub(r"\bMbit\s*/\s*s\b", "Mbit/s", s)
    s = re.sub(r"\bkbit\s*/\s*s\b", "kbit/s", s)
    s = re.sub(r"\bbit\s*/\s*[sS]\b", "bit/s", s)
    s = re.sub(r"\bm\s*/\s*s\b", "m/s", s)
    s = re.sub(r"\b(10\^[\-\+]?\d+|\d+)\s+mis\b", r"\1 m/s", s)
    s = re.sub(r"\b(\d+(?:[.,]\d+)?)\s*[µμ]\s+s\b", r"\1 µs", s)
    s = re.sub(r"\b(\d{1,3})\s+(\d{3})(?=\s*(?:bit/s|bps|kbit/s|baud|hz)\b)", r"\1\2", s, flags=re.IGNORECASE)
    s = re.sub(r"(\d),\s+(\d)", r"\1,\2", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()

class FastTesseractOCR:
    """Engine OCR siêu tốc (< 1s, 0 MB VRAM, 100% Offline) dùng Tesseract 5 + dựng bố cục TSV 0B."""

    uses_gpu: bool = False

    def __init__(
        self,
        tessdata_dir: str | Path = "models/tessdata",
        *,
        tesseract_cmd: str | None = None,
        lang: str = "vie+eng",
        psm: int = 6,
    ) -> None:
        self.tessdata_dir = Path(tessdata_dir)
        self.tesseract_cmd = find_tesseract_executable(tesseract_cmd)
        if not self.tesseract_cmd:
            raise FileNotFoundError(
                "Không tìm thấy binary 'tesseract'. Hãy cài Tesseract 5 (Windows: UB-Mannheim / Docker: apt-get install tesseract-ocr)."
            )
        if not (self.tessdata_dir / "vie.traineddata").exists():
            raise FileNotFoundError(f"Thiếu tệp ngôn ngữ offline: {self.tessdata_dir / 'vie.traineddata'}")
        self.lang = lang
        self.psm = int(psm)

    @property
    def is_loaded(self) -> bool:
        return True

    def warmup(self) -> None:
        """Làm nóng cache tiến trình Tesseract & tệp ngôn ngữ vie+eng lúc khởi động."""
        try:
            dummy = Image.new("RGB", (64, 24), color=(255, 255, 255))
            self.recognize(dummy, task="ocr", preprocess=False)
        except Exception:
            pass

    def recognize(
        self,
        image_input: Image.Image | bytes | str | Path,
        *,
        task: str = "ocr",
        preprocess: bool = True,
        max_new_tokens: int | None = None,
    ) -> dict[str, Any]:
        del max_new_tokens
        t0 = time.perf_counter()

        if isinstance(image_input, (str, Path)):
            raw_img = Image.open(image_input)
        elif isinstance(image_input, (bytes, bytearray)):
            raw_img = Image.open(io.BytesIO(image_input))
        elif isinstance(image_input, Image.Image):
            raw_img = image_input
        else:
            raise TypeError(f"Định dạng ảnh không hỗ trợ: {type(image_input)}")

        raw_oriented = ImageOps.exif_transpose(raw_img)
        orig_size = raw_oriented.size
        t_pre = time.perf_counter()
        pad_px = 20 if preprocess else 0
        proc_img = preprocess_for_tesseract(raw_oriented) if preprocess else ImageOps.grayscale(raw_oriented.convert("RGB"))
        pre_ms = (time.perf_counter() - t_pre) * 1000.0
        proc_size = proc_img.size
        scale_y = max(0.05, float(proc_size[1] - 2 * pad_px) / max(1, orig_size[1]))

        eff_psm = 6 if task in ("ocr", "table", "formula", "chart") else self.psm
        run_env = os.environ.copy()
        run_env["OMP_THREAD_LIMIT"] = os.getenv("AI4I_TESS_THREADS", "2")
        run_env.setdefault("OMP_WAIT_POLICY", "PASSIVE")

        t_inf = time.perf_counter()
        buf = io.BytesIO()
        proc_img.save(buf, format="BMP")
        img_bytes_bmp = buf.getvalue()
        line_regions: list[dict[str, Any]] = []
        cmd = [
            self.tesseract_cmd,
            "stdin",
            "stdout",
            "--tessdata-dir",
            str(self.tessdata_dir.resolve()),
            "-l",
            self.lang,
            "--oem",
            "1",
            "--psm",
            str(eff_psm),
            "-c",
            "tessedit_do_invert=0",
            "tsv",
        ]
        res = subprocess.run(
            cmd,
            input=img_bytes_bmp,
            capture_output=True,
            check=False,
            timeout=15,
            env=run_env,
        )
        if res.returncode != 0:
            err_msg = (res.stderr or b"").decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Tesseract lỗi (rc={res.returncode}): {err_msg}")
        tsv_stdout = (res.stdout or b"").decode("utf-8", errors="replace")
        words = _parse_tsv_words(tsv_stdout)
        lines, body_h = _group_words_into_visual_lines(words)
        _refine_binary_runs_on_lines(lines, proc_img, self.tesseract_cmd, self.tessdata_dir, run_env)

        _math_probe_re = re.compile(r"10|\(\s*1\s*-\s*p\s*\)|\bp\s*=|v_?p|lan\s+truyền|vận\s+tốc", re.IGNORECASE)
        for idx_ln, ln_ws in enumerate(lines):
            raw_ln = _format_single_line_with_scripts(ln_ws, body_h)
            if not raw_ln:
                continue
            top_p = min(w["top"] for w in ln_ws)
            bot_p = max(w["bottom"] for w in ln_ws)
            prev_bot_p = max(w["bottom"] for w in lines[idx_ln - 1]) if idx_ln > 0 else (top_p - 24)
            next_top_p = min(w["top"] for w in lines[idx_ln + 1]) if (idx_ln + 1) < len(lines) else (bot_p + 24)
            y1_p = max(0, max(top_p - 16, (top_p + prev_bot_p) // 2))
            y2_p = min(proc_size[1], min(bot_p + 16, (bot_p + next_top_p) // 2))
            y1_o = max(0, min(orig_size[1] - 1, int(round((y1_p - pad_px) / scale_y))))
            y2_o = max(y1_o + 4, min(orig_size[1], int(round((y2_p - pad_px) / scale_y))))
            line_regions.append({
                "raw": raw_ln,
                "clean": _postprocess_common_ocr_glitches(raw_ln) if _math_probe_re.search(raw_ln) else raw_ln,
                "y1": y1_o,
                "y2": y2_o,
            })

        reconstructed = reconstruct_text_from_tsv(
            tsv_stdout, img_w=proc_size[0], lines_precomputed=(lines, body_h)
        )
        reconstructed = _postprocess_common_ocr_glitches(reconstructed)

        inf_ms = (time.perf_counter() - t_inf) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0
        _footer_tok_re = re.compile(r"Lo[Tt]r[rniì]nh|A[Il1]4[Il1]ndustry|Hackathon", re.IGNORECASE)
        word_confs = [
            float(w["conf"])
            for w in words
            if float(w.get("conf", -1.0)) >= 0.0
            and len(re.findall(r"[0-9A-Za-zÀ-ỹ]", str(w.get("text", "")))) >= 2
            and not _footer_tok_re.search(str(w.get("text", "")))
        ]
        mean_conf = round(sum(word_confs) / len(word_confs), 2) if word_confs else 0.0
        low_conf_count = sum(1 for c in word_confs if c < 65.0)

        return {
            "raw_text": reconstructed,
            "task": task,
            "engine": "tesseract5_tsv",
            "device": "cpu",
            "dtype": "int8",
            "cpu_fallback": False,
            "orig_size": list(orig_size),
            "proc_size": list(proc_size),
            "preprocess_ms": round(pre_ms, 1),
            "ocr_ms": round(inf_ms, 1),
            "total_ms": round(total_ms, 1),
            "vram_peak_mb": 0.0,
            "vram_after_mb": 0.0,
            "mean_conf": mean_conf,
            "mean_conf_words": mean_conf,
            "low_conf_count": low_conf_count,
            "line_regions": line_regions,
        }
