"""src/generation/router.py — Bộ Định tuyến câu hỏi 0B theo luật (< 1 ms) và bộ tách đề tốc chiến."""
from __future__ import annotations

import re
import time
from typing import Any

from src.retrieval.text_norm import normalize_nfc

NEGATION_PATTERNS = [
    re.compile(r"\b(?:không|chưa)\s+(?:đúng|chính\s+xác|phải|thuộc|có|sử\s+dụng|hỗ\s+trợ|cho\s+phép|nằm\s+trong|hợp\s+lệ)\b"),
    re.compile(r"\b(?:phát\s+biểu|nhận\s+định|khẳng\s+định|kết\s+luận|nội\s+dung|thông\s+tin|câu|ý|mệnh\s+đề|đặc\s+điểm|phương\s+án|đáp\s+án|lựa\s+chọn)\s+nào\s+(?:sau\s+đây\s+)?(?:là\s+)?sai\b"),
    re.compile(r"\b(?:chọn|tìm|chỉ\s+ra)\s+(?:câu|ý|phát\s+biểu|nhận\s+định|khẳng\s+định|mệnh\s+đề|đáp\s+án|phương\s+án|lựa\s+chọn)\s+(?:là\s+)?sai\b"),
    re.compile(r"\bngoại\s+trừ\b"),
    re.compile(r"\btrừ\s+(?:trường\s+hợp|phương\s+án|đáp\s+án|yếu\s+tố)\b"),
    re.compile(r"\bsai\s*(?:\?|:|$)"),
]

MULTI_CHOICE_PATTERNS = [
    re.compile(r"\bchọn\s+(?:tất\s+cả(?:\s+(?:các|những))?|nhiều|các)\s+(?:đáp\s+án|phương\s+án|phát\s+biểu|nhận\s+định|ý|câu)\b"),
    re.compile(r"\btất\s+cả\s+(?:các\s+)?(?:ý|đáp\s+án|phương\s+án|phát\s+biểu|nhận\s+định)\s+(?:đúng|sai)\b"),
    re.compile(r"\bchọn\s+nhiều\b"),
    re.compile(r"\bnhững\s+(?:phát\s+biểu|nhận\s+định|đặc\s+điểm|phương\s+án|đáp\s+án|câu|ý)\s+nào\b"),
    re.compile(r"\bcác\s+(?:phát\s+biểu|nhận\s+định|yếu\s+tố|đáp\s+án|đặc\s+điểm|ý)\s+nào\b"),
    re.compile(r"\b(?:chọn|có|từ)\s+(?:2|3|hai|ba|nhiều|nhiều\s+hơn\s+một)\s+(?:đáp\s+án|phương\s+án|ý|lựa\s+chọn)\b"),
    re.compile(r"\bmultiple[\s_-]*choice\b"),
]

TRUE_FALSE_PATTERNS = [
    re.compile(r"\bđúng\s+hay\s+sai\b"),
    re.compile(r"\bđúng\s*/\s*sai\b"),
    re.compile(r"\bphát\s+biểu\s+sau\s+(?:là\s+)?đúng\s+hay\s+sai\b"),
    re.compile(r"\btrue\s*/\s*false\b"),
    re.compile(r"\bnhận\s+định\s+sau\s+có\s+đúng\s+không\b"),
]

# Từ khóa tính toán mạnh (luôn hướng về calculation)
STRONG_CALC_PATTERNS = [
    re.compile(r"\b(?:hãy\s+)?tính(?:\s+toán)?\b"),
    re.compile(r"\bxác\s+định\s+giá\s+trị\b"),
    re.compile(r"\b(?:nyquist|shannon)\b"),
    re.compile(r"\bdung\s+lượng\s+kênh\b"),
    re.compile(r"\b(?:snr|tỷ\s+số\s+tín\s+hiệu\s+trên\s+nhiễu)\b"),
    re.compile(r"\b(?:thời\s+gian\s+(?:1\s*bit|truyền\s+(?:một\s+|1\s+)?khung|trễ\s+lan\s+truyền)|trễ\s+lan\s+truyền)\b"),
    re.compile(r"\bchiều\s+dài\s+(?:vật\s+lý\s+)?(?:của\s+)?(?:1|một)\s*bit\b"),
    re.compile(r"\b(?:hiệu\s+suất\s+(?:truyền|khung)|thông\s+lượng\s+hữu\s+ích)\b"),
    re.compile(r"\b(?:khoảng\s+cách\s+hamming|d_min|số\s+lỗi\s+tối\s+đa\s+(?:phát\s+hiện|sửa))\b"),
    re.compile(r"\b(?:chia\s+đa\s+thức|chuỗi\s+dư\s+crc|fcs\s+của\s+chuỗi|đa\s+thức\s+sinh)\b"),
    re.compile(r"\b(?:bit\s+nhồi|stuff\s*bit|tổng\s+(?:số\s+)?bit\s+(?:của\s+)?(?:khung|bức\s+điện|ký\s+tự\s+uart))\b"),
    re.compile(r"\b(?:khoảng\s+lặng\s+t[_\s]?3[.,]5|t[_\s]?1[.,]5|t3\.5|t1\.5)\b"),
    re.compile(r"\b(?:slot\s*time|kích\s+thước\s+khung\s+tối\s+thiểu)\b"),
    re.compile(r"\bchu\s+kỳ\s+(?:quét|bus)(?:\s+tối\s+đa)?\s+(?:của\s+.{0,35})?(?:là|bằng|khoảng)\s+bao\s+nhiêu\b"),
    re.compile(r"\b(?:điện\s+trở\s+tương\s+đương|mắc\s+song\s+song|suy\s+hao\s+(?:tổng|tín\s+hiệu))\b"),
    re.compile(r"\b(?:1/[248]\s*(?:tải\s+đơn\s+vị|ul)|tải\s+đơn\s+vị\s+1/[248])\b"),
    re.compile(r"\b(?:mã\s+hóa\s+manchester.{0,45}tốc\s+độ\s+baud|tốc\s+độ\s+baud.{0,45}manchester)\b"),
    re.compile(r"\btốc\s+độ\s+baud\s+(?:trên\s+đường\s+truyền\s+)?(?:là|bằng)\s+bao\s+nhiêu\b"),
    re.compile(r"\b(?:tổng\s+chiều\s+dài|chiều\s+dài\s+khung)\s+bao\s+nhiêu\s+bit\b"),
    re.compile(r"\b(?:quy\s+đổi|đổi\s+từ|đổi\s+sang|bằng\s+bao\s+nhiêu\s+(?:bit|byte|µs|us|ms|s|baud|kbaud|mbaud|kbit/s|mbit/s|db|ω|ohm))\b"),
]

# Các câu tra bảng chuẩn tĩnh (không phải bài toán tự tính nếu không có động từ tính toán mạnh)
TABLE_LOOKUP_GUARD = [
    re.compile(r"\b(?:theo\s+bảng|trong\s+bảng|bảng\s+\d+\.\d+|theo\s+đồ\s+thị|theo\s+hình|hình\s+\d+\.\d+)\b"),
    re.compile(r"\b(?:chiều\s+dài|độ\s+dài|khoảng\s+cách)(?:\s+(?:dây\s+dẫn|cáp|truyền))?\s+tối\s+đa\b"),
    re.compile(r"\b(?:mức\s+an\s+toàn\s+riêng|bộ\s+nguồn\s+kiểu|dòng\s+dự\s+trữ\s+fde)\b"),
    re.compile(r"\btốc\s+độ\s+truyền(?:\s+dữ\s+liệu)?(?:\s+(?:chuẩn|tối\s+đa|cố\s+định))?\s+(?:là|bằng)\s+bao\s+nhiêu\b"),
]

NUMBER_UNIT_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*(?:bit/s|bps|kbit/s|kbps|mbit/s|mbps|gbit/s|baud|bd|hz|khz|mhz|ghz|db|µs|us|ms|ns|s|m|km|byte|bytes|bit|bits|ω|ohm|kω|ma|v|slave|trạm|khung|ul)\b",
    re.IGNORECASE,
)

# Bảng ánh xạ nhanh từ khóa -> formula_id gợi ý cho Prompt 3
FORMULA_HINTS: list[tuple[str, tuple[str, ...]]] = [
    ("calc_bit_rate_from_baud", ("baud", "ký hiệu", "mức tín hiệu", "log2")),
    ("calc_nyquist_capacity", ("nyquist", "không nhiễu", "băng thông")),
    ("calc_shannon_capacity", ("shannon", "nhiễu trắng", "dung lượng kênh", "snr")),
    ("calc_snr_db_to_linear", ("snr", "db", "tuyến tính", "tín hiệu trên nhiễu")),
    ("calc_bit_duration", ("thời gian 1 bit", "thời gian một bit", "chu kỳ bit", "tb")),
    ("calc_bit_length_on_wire", ("chiều dài 1 bit", "chiều dài một bit", "chiều dài vật lý", "bit trên cáp")),
    ("calc_propagation_delay", ("trễ lan truyền", "lan truyền", "vận tốc truyền sóng")),
    ("calc_frame_tx_time", ("thời gian truyền", "truyền khung", "bức điện")),
    ("calc_uart_char_bits", ("uart", "start bit", "stop bit", "parity", "ký tự")),
    ("calc_modbus_rtu_t35_t15", ("modbus", "rtu", "3.5", "3,5", "1.5", "1,5", "khoảng lặng")),
    ("calc_frame_efficiency", ("hiệu suất", "overhead", "dữ liệu hữu ích")),
    ("calc_effective_throughput", ("thông lượng", "hiệu suất")),
    ("calc_hamming_error_detect", ("hamming", "phát hiện lỗi", "d_min")),
    ("calc_hamming_error_correct", ("hamming", "sửa lỗi", "d_min")),
    ("calc_crc_remainder", ("crc", "đa thức sinh", "modulo-2", "fcs", "chuỗi dư")),
    ("calc_can_stuff_bits_worst", ("bit nhồi", "stuff bit")),
    ("calc_can_frame_total_bits", ("khung can", "can 2.0", "chiều dài khung can")),
    ("calc_can_bus_cycle", ("chu kỳ", "khung can", "thời gian truyền")),
    ("calc_profibus_uart_frame_bits", ("11 bit", "bức điện profibus", "khung uart")),
    ("calc_profibus_dp_cycle_time", ("profibus-dp", "chu kỳ", "slave", "tsdi", "tid")),
    ("calc_asi_cycle_time", ("as-i", "asi", "chu kỳ quét", "156")),
    ("calc_csma_cd_min_frame", ("csma/cd", "khung tối thiểu", "kích thước khung tối thiểu")),
    ("calc_rs485_unit_load", ("tải đơn vị", "unit load", "1/2 ul", "1/4 ul", "1/8 ul")),
    ("calc_rs485_parallel_resistance", ("song song", "điện trở đầu cuối", "điện trở tương đương")),
    ("calc_cable_attenuation_db", ("suy hao", "db/100m", "100m")),
    ("calc_manchester_baud_rate", ("manchester", "baud", "tốc độ baud")),
    ("calc_ethernet_slot_time", ("slot time", "512 bit")),
    ("convert_data_units", ("quy đổi", "đổi sang", "đổi từ")),
]

# Bộ tách phương án đa định dạng: A. / B. / C. / D. hoặc a) / b) / c) / d)
OPTION_SPLIT_RE = re.compile(r"(?:^|[\n\r]+|\s{2,})([A-Da-d])\s*[\.\):]\s+")
INLINE_OPTION_RE = re.compile(r"(?:^|\s)([A-Da-d])\s*[\.\):]\s+")


def parse_raw_question(raw_text: str) -> dict[str, Any]:
    """Tách nhanh chuỗi đầu vào (Copy-Paste A./a) hoặc gõ tốc ký ` / `) thành stem + options."""
    text = (raw_text or "").strip()
    if not text:
        return {"stem": "", "options": {}}

    # 1. Cú pháp gõ tốc ký 1 dòng (" // " luôn tách; " / " chỉ tách khi không phải câu hỏi có gạch chéo thường)
    if " // " in text:
        parts = [normalize_nfc(p) for p in text.split(" // ") if normalize_nfc(p)]
        if len(parts) >= 3:
            stem = parts[0]
            labels = ["A", "B", "C", "D"]
            opts = {labels[i]: parts[i + 1] for i in range(min(4, len(parts) - 1))}
            return {"stem": stem, "options": opts}

    if " / " in text and not re.search(r"(?:^|\s)[A-Da-d][\.\)]\s+", text):
        parts = [normalize_nfc(p) for p in text.split(" / ") if normalize_nfc(p)]
        if (
            len(parts) >= 3
            and not parts[-1].endswith("?")
            and (len(parts) in (4, 5) or parts[0].endswith(("?", ":")))
        ):
            stem = parts[0]
            labels = ["A", "B", "C", "D"]
            opts = {labels[i]: parts[i + 1] for i in range(min(4, len(parts) - 1))}
            return {"stem": stem, "options": opts}

    # 2. Định dạng chuẩn A. B. C. D. hoặc a) b) c) d) (nhiều dòng hoặc 1 dòng)
    matches = list(OPTION_SPLIT_RE.finditer(text))
    if len(matches) < 2 or not any(m.group(1).upper() == "A" for m in matches):
        # Thử tách inline dạng "a) 10BASE-T b) 10BASE2 c) 10BASE5 d) Token Ring" hoặc "? A: ...  B: ..."
        cand = list(INLINE_OPTION_RE.finditer(text))
        seen_seq = [m.group(1).upper() for m in cand]
        if len(cand) >= 2 and "A" in seen_seq:
            first_a = seen_seq.index("A")
            if first_a + 1 < len(seen_seq) and seen_seq[first_a + 1] == "B":
                matches = cand[first_a:]

    if len(matches) >= 2:
        # Chỉ nhận chuỗi nhãn bắt đầu bằng A và không trùng
        filtered = []
        seen: set[str] = set()
        for m in matches:
            lbl = m.group(1).upper()
            if not filtered and lbl != "A":
                continue
            if lbl not in seen:
                filtered.append(m)
                seen.add(lbl)
        if len(filtered) >= 2:
            stem = normalize_nfc(text[: filtered[0].start()])
            opts: dict[str, str] = {}
            for i, m in enumerate(filtered):
                lbl = m.group(1).upper()
                start = m.end()
                end = filtered[i + 1].start() if i + 1 < len(filtered) else len(text)
                opts[lbl] = normalize_nfc(text[start:end])
            return {"stem": stem, "options": opts}

    return {"stem": normalize_nfc(text), "options": {}}


def _normalize_options(options: list[str] | dict[str, str] | None) -> dict[str, str]:
    if not options:
        return {}
    if isinstance(options, dict):
        return {str(k).strip().upper(): normalize_nfc(str(v)) for k, v in options.items() if str(v).strip()}
    labels = ["A", "B", "C", "D", "E", "F"]
    out: dict[str, str] = {}
    for i, item in enumerate(options):
        s = normalize_nfc(str(item))
        if not s:
            continue
        m = re.match(r"^([A-Fa-f])\s*[\.\)]\s*(.+)$", s)
        if m:
            out[m.group(1).upper()] = normalize_nfc(m.group(2))
        elif i < len(labels):
            out[labels[i]] = s
    return out


_TF_PHRASE_RE = re.compile(r"\bđúng\s*(?:hay|/)\s*sai\b")
_TECH_NEG_ALLOW_RE = re.compile(
    r"\b(?:không|chưa)\s+(?:có\s+(?:thành\s+phần\s+một\s+chiều|dc|nhiễu)|sử\s+dụng\s+(?:cơ\s+chế\s+)?chuyển\s+thẻ\s+bài)\b"
)
_CALC_VERB_RE = re.compile(r"\b(?:tính|xác\s+định\s+giá\s+trị|quy\s+đổi|đổi\s+(?:từ|sang)|chia\s+đa\s+thức)\b")
_CALC_ASK_RE = re.compile(r"(?:bao\s+nhiêu|bằng|tối\s+đa\s+là\s*[\?:]?$|\blà\s*[\?:]$)")


def route_question(
    stem: str,
    options: list[str] | dict[str, str] | None = None,
    explicit_type: str | None = None,
) -> dict[str, Any]:
    """Định tuyến câu hỏi siêu tốc 0B (< 1 ms) sang 4 dạng chuẩn + cờ phủ định & công thức gợi ý."""
    t0 = time.perf_counter()
    norm_stem = normalize_nfc(stem)
    norm_opts = _normalize_options(options)
    full_low = (norm_stem + " " + " ".join(norm_opts.values())).lower()
    stem_low = norm_stem.lower()

    stem_for_neg = _TF_PHRASE_RE.sub("", stem_low)
    stem_for_neg = _TECH_NEG_ALLOW_RE.sub("", stem_for_neg)
    is_negation = any(p.search(stem_for_neg) for p in NEGATION_PATTERNS)
    is_table_guard = any(p.search(stem_low) for p in TABLE_LOOKUP_GUARD)

    strong_calc_hits = [p.pattern for p in STRONG_CALC_PATTERNS if p.search(stem_low)]
    num_unit_hits = NUMBER_UNIT_RE.findall(stem_low)

    # Gợi ý công thức phù hợp nhất trong 28 hàm catalog
    scored_formulas: list[tuple[int, str]] = []
    for fid, kws in FORMULA_HINTS:
        hits = sum(1 for kw in kws if kw in full_low)
        if hits > 0:
            scored_formulas.append((hits, fid))
    scored_formulas.sort(key=lambda x: (-x[0], x[1]))
    candidate_formulas = [fid for _, fid in scored_formulas[:6]]

    # Kiểm tra True/False từ nội dung phương án (2 lựa chọn Đúng/Sai)
    opt_vals_low = {v.lower().strip(". ") for v in norm_opts.values()}
    opts_are_tf = len(norm_opts) == 2 and opt_vals_low.issubset({"đúng", "sai", "true", "false", "có", "không"})

    # Phân định thực sự có phải bài toán tính toán hay không
    has_explicit_calc_verb = bool(_CALC_VERB_RE.search(stem_low))
    has_nyquist_params = ("băng thông" in stem_low and "mức" in stem_low and len(num_unit_hits) >= 1)
    is_calculation = bool(
        (strong_calc_hits and (has_explicit_calc_verb or not is_table_guard))
        or (
            (len(num_unit_hits) >= 2 or has_nyquist_params)
            and bool(candidate_formulas)
            and not is_table_guard
            and bool(_CALC_ASK_RE.search(stem_low))
        )
    )

    valid_explicit = {"single_choice", "multi_choice", "true_false", "calculation"}
    if explicit_type in valid_explicit:
        q_type = explicit_type
        if q_type == "calculation":
            is_calculation = True
    else:
        if is_calculation:
            q_type = "calculation"
        elif any(p.search(stem_low) for p in TRUE_FALSE_PATTERNS) or opts_are_tf:
            q_type = "true_false"
        elif any(p.search(stem_low) for p in MULTI_CHOICE_PATTERNS):
            q_type = "multi_choice"
        elif len(norm_opts) >= 2:
            q_type = "single_choice"
        else:
            # Câu tra cứu mở (ví dụ Stem-Only Shift+Enter hoặc câu hỏi ngắn không kèm A/B/C/D)
            q_type = "single_choice" if not is_calculation else "calculation"

    # Luồng khuyến nghị ban đầu: calculation đi thẳng Deep-Path; các câu còn lại đi Fast-Path trước
    initial_path = "deep" if q_type == "calculation" else "fast"
    route_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "question_type": q_type,
        "initial_path": initial_path,
        "is_negation": is_negation,
        "is_calculation": is_calculation,
        "has_options": len(norm_opts) >= 2,
        "options_normalized": norm_opts,
        "candidate_formulas": candidate_formulas,
        "route_ms": round(route_ms, 3),
    }