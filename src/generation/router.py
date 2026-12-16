"""src/generation/router.py — Bộ Định tuyến câu hỏi 0B theo luật (< 1 ms) và bộ tách đề tốc chiến."""
from __future__ import annotations

import re
import time
from typing import Any

from src.generation.formulas_catalog import _clean_latex_units
from src.retrieval.text_norm import normalize_nfc, normalize_query_typos, strip_vi_accents

NEGATION_PATTERNS = [
    # 1. Từ khóa phủ định chân trị tường minh ('không đúng', 'không chính xác', 'không phải', 'ngoại trừ', '... nào sai')
    re.compile(r"\b(?:không|chưa)\s+(?:đúng|chính\s+xác|phải)\b"),
    re.compile(r"\b(?:phát\s+biểu|nhận\s+định|khẳng\s+định|kết\s+luận|nội\s+dung|thông\s+tin|câu|ý|mệnh\s+đề|đặc\s+điểm|phương\s+án|đáp\s+án|lựa\s+chọn)\s+nào\s+(?:sau\s+đây\s+)?(?:là\s+)?sai\b"),
    re.compile(r"\b(?:chọn|tìm|chỉ\s+ra)\s+(?:các\s+|những\s+|1\s+|một\s+)?(?:câu|ý|phát\s+biểu|nhận\s+định|khẳng\s+định|mệnh\s+đề|đáp\s+án|phương\s+án|lựa\s+chọn)\s+(?:là\s+|bị\s+)?sai\b"),
    re.compile(r"\bngoại\s+trừ\b"),
    re.compile(r"\btrừ\s+(?:trường\s+hợp|phương\s+án|đáp\s+án|yếu\s+tố)\b"),
    re.compile(r"\b(?:là|bị)\s+sai\s*(?:\?|:|$)"),
    # 2. Phủ định gắn trực tiếp với từ để hỏi ('... nào KHÔNG thuộc/sử dụng/có', 'KHÔNG bao gồm ... nào') — tránh bắt nhầm mệnh đề khẳng định chứa 'không ...'
    re.compile(
        r"\b(?:nào|gì)(?:\s+sau\s+đây)?(?:\s+(?:mà|lại|vẫn))?\s+(?:là\s+)?(?:không|chưa)\s+"
        r"(?:thuộc|có|sử\s+dụng|dùng|bao\s+gồm|hỗ\s+trợ|cho\s+phép|nằm\s+trong|hợp\s+lệ|thể|được|tồn\s+tại|định\s+nghĩa|quy\s+định|qui\s+định)\b"
    ),
    re.compile(
        r"\b(?:không|chưa)\s+(?:thuộc|bao\s+gồm|sử\s+dụng|dùng|hỗ\s+trợ|cho\s+phép|nằm\s+trong)\s+(?:[a-zà-ỹ0-9/_-]+\s+){0,4}?(?:nào|gì)\b"
    ),
    re.compile(
        r"^(?:hãy\s+)?(?:chọn|tìm|chỉ\s+ra)\s+(?:tất\s+cả\s+)?(?:các|những)\s+(?:[a-zà-ỹ0-9/_-]+\s+){1,7}?(?:không|chưa)\s+(?:có\s+(?:trong|ở)|thuộc|bao\s+gồm|sử\s+dụng|dùng|hỗ\s+trợ|cho\s+phép|nằm\s+trong)\b"
    ),
]

MULTI_CHOICE_PATTERNS = [
    re.compile(r"\bchọn\s+tất\s+cả\s+(?:các|những)\b"),
    re.compile(r"\bchọn\s+(?:tất\s+cả(?:\s+(?:các|những))?|nhiều|các)\s+(?:đáp\s+án|phương\s+án|phát\s+biểu|nhận\s+định|ý|câu)\b"),
    re.compile(r"\btất\s+cả\s+(?:các\s+)?(?:ý|đáp\s+án|phương\s+án|phát\s+biểu|nhận\s+định)\s+(?:đúng|sai)\b"),
    re.compile(r"\b(?:có\s+thể\s+)?chọn\s+nhiều(?:\s+(?:đáp\s+án|phương\s+án|ý|lựa\s+chọn))?\b"),
    re.compile(r"[\(\[]\s*(?:chọn\s+)?nhiều(?:\s+(?:đáp\s+án|phương\s+án|lựa\s+chọn|đ/a|đa))?\s*[\)\]]"),
    re.compile(r"\bnhiều\s+(?:đáp\s+án|phương\s+án|lựa\s+chọn)\s*(?:đúng|sai|sau|:|\)|\]|$)"),
    re.compile(
        r"(?<!một trong )(?<!sử dụng )(?<!cấu thành từ )(?<!bao gồm )(?<!gồm )(?<!từ )\bnhững\s+(?:[a-zà-ỹ0-9/_-]+\s+){0,2}?(?:phát\s+biểu|nhận\s+định|khẳng\s+định|mô\s+tả|đặc\s+điểm|tính\s+chất|phương\s+án|đáp\s+án|câu|ý|"
        r"hệ\s+thống|giao\s+thức|chuẩn|mạng|bus|thiết\s+bị|lớp|dịch\s+vụ|phương\s+pháp|kỹ\s+thuật|loại|chức\s+năng|ưu\s+điểm|nhược\s+điểm|lợi\s+ích|"
        r"ánh\s+xạ|thông\s+số|kết\s+quả|trường|lệnh|cặp|quy\s+tắc|điều\s+kiện|cơ\s+chế|chế\s+độ|biến\s+thể|tính\s+năng|suy\s+luận|phân\s+bố)(?:\s+[a-zà-ỹ0-9/_-]+){0,3}\s+nào\b"
    ),
    re.compile(
        r"(?<!một trong )(?<!sử dụng )(?<!cấu thành từ )(?<!bao gồm )(?<!gồm )(?<!từ )\bcác\s+(?:phát\s+biểu|nhận\s+định|khẳng\s+định|mô\s+tả|yếu\s+tố|đáp\s+án|phương\s+án|đặc\s+điểm|tính\s+chất|ý|"
        r"hệ\s+thống|giao\s+thức|chuẩn|thiết\s+bị|dịch\s+vụ|phương\s+pháp|chức\s+năng|ưu\s+điểm|nhược\s+điểm|lợi\s+ích|"
        r"ánh\s+xạ|thông\s+số|kết\s+quả|trường|lệnh|cặp|quy\s+tắc|điều\s+kiện|cơ\s+chế|chế\s+độ|biến\s+thể|tính\s+năng|phân\s+bố)(?:\s+[a-zà-ỹ0-9/_-]+){0,3}\s+nào\b"
    ),
    re.compile(
        r"(?<!một trong )(?<!sử dụng )(?<!bao gồm )(?<!gồm )\bnhững\s+(?:[a-zà-ỹ0-9/_-]+\s+){1,4}?nào\s+(?:sau\s+đây\b|[^?]{0,90}?\blà\s+(?:đúng|chính\s+xác|sai|hợp\s+lệ)\b)"
    ),
    re.compile(
        r"^(?!.*\b(?:(?:phát\s+biểu|nhận\s+định|khẳng\s+định|câu|ý|đáp\s+án|phương\s+án|yếu\s+tố|thiết\s+bị|giao\s+thức)\s+nào|ngoại\s+trừ)\b)"
        r".*\b(?:các|những)\s+(?:[a-zà-ỹ0-9/_-]+\s+){0,2}?(?:phát\s+biểu|nhận\s+định|khẳng\s+định|mô\s+tả|đặc\s+điểm|tính\s+chất|"
        r"ưu\s+điểm|nhược\s+điểm|hạn\s+chế|lợi\s+ích|vai\s+trò|yếu\s+tố|thành\s+phần|chức\s+năng|nguyên\s+lý|"
        r"ánh\s+xạ|thông\s+số|kết\s+quả|trường|lệnh|cặp|quy\s+tắc|điều\s+kiện|cơ\s+chế|chế\s+độ|biến\s+thể|tính\s+năng|"
        r"giao\s+thức|hệ\s+thống|chuẩn|phương\s+án|đáp\s+án|ý)(?:\s+[a-zà-ỹ0-9/_-]+){0,6}\s+(?:là\s+)?(?:đúng|chính\s+xác|sai|phù\s+hợp|bao\s+gồm|gồm)\b"
    ),
    re.compile(r"\b(?:chọn|có|từ|lấy|gồm)\s+(?:2|3|4|hai|ba|bốn|nhiều|nhiều\s+hơn\s+(?:một|1))\s+(?:đáp\s+án|phương\s+án|ý|lựa\s+chọn)\b"),
    re.compile(r"\bmultiple[\s_-]*choice\b"),
]

TRUE_FALSE_PATTERNS = [
    re.compile(r"\bđúng\s+hay\s+sai\b"),
    re.compile(r"\bđúng\s*/\s*sai\b"),
    re.compile(r"\bphát\s+biểu\s+sau\s+(?:là\s+)?đúng\s+hay\s+sai\b"),
    re.compile(r"\btrue\s*/\s*false\b"),
    re.compile(r"\bnhận\s+định\s+sau\s+có\s+đúng\s+không\b"),
]

# Các cụm danh từ ghép chứa 'tính' hoặc 'tính theo <đơn vị>' (không phải động từ tính toán số học)
_NON_CALC_TINH_NOUNS = (
    r"(?:thời\s+gian\s+thực|xác\s+định|tiền\s+định|bất\s+định|năng|chất|tương\s+thích|"
    r"linh\s+hoạt|ổn\s+định|toàn\s+vẹn|tin\s+cậy|an\s+toàn|kinh\s+tế|mở|đối\s+xứng|"
    r"độc\s+lập|sẵn\s+sàng|đơn\s+giản|khả\s+thi|chính\s+xác|kịp\s+thời|tuần\s+hoàn|"
    r"chu\s+kỳ|đồng\s+bộ|khả\s+dụng|bảo\s+mật|công\s+nghiệp|ưu\s+việt|phổ\s+biến|"
    r"tương\s+tự|liên\s+tục|tức\s+thời|phân\s+tán|từ\s+(?:dưới|trên|trái|phải|ngoài|trong)|theo\s+thứ\s+tự|"
    r"theo\s+(?:bit|bits|byte|bytes|octet|m|km|cm|mm|s|ms|µs|μs|us|ns|hz|khz|mhz|ghz|db|phần\s+trăm|đơn\s+vị))"
)

# Từ khóa tính toán mạnh (luôn hướng về calculation)
_NON_CALC_TINH_PREFIX = r"(?<!đặc\s)(?<!máy\s)(?<!thuộc\s)(?<!kích\sthước\s)(?<!chiều\sdài\s)(?<!độ\sdài\s)"
STRONG_CALC_PATTERNS = [
    re.compile(rf"{_NON_CALC_TINH_PREFIX}\b(?:hãy\s+)?tính(?:\s+toán)?\b(?!\s+(?:{_NON_CALC_TINH_NOUNS}\b|theo\s*%))"),
    re.compile(r"\bxác\s+định\s+giá\s+trị\b"),
    re.compile(r"\b(?:nyquist|shannon)\b"),
    re.compile(r"\bdung\s+lượng\s+kênh\b"),
    re.compile(r"\b(?:snr|tỷ\s+số\s+tín\s+hiệu\s+trên\s+nhiễu)\b"),
    re.compile(r"\b(?:thời\s+gian\s+(?:1\s*bit|truyền\s+(?:một\s+|1\s+)?khung|trễ\s+lan\s+truyền)|trễ\s+lan\s+truyền)\b"),
    re.compile(r"\bchiều\s+dài\s+(?:vật\s+lý\s+)?(?:của\s+)?(?:1|một)\s*bit\b"),
    re.compile(r"\b(?:hiệu\s+suất\s+(?:truyền|khung)|thông\s+lượng\s+hữu\s+ích)\b"),
    re.compile(
        r"\b(?:(?:khoảng\s+cách\s+hamming|hd|d_min)\s*(?:=|bằng)\s*\d+|"
        r"số\s+lỗi\s+tối\s+đa\s+(?:phát\s+hiện|sửa)|"
        r"(?:phát\s+hiện|sửa)(?:\s+chắc\s+chắn|\s+được)?\s+tối\s+đa\s+bao\s+nhiêu\s+(?:bit\s+)?lỗi)\b"
    ),
    re.compile(r"\b(?:chia\s+đa\s+thức|chuỗi\s+dư\s+crc|fcs\s+của\s+chuỗi|đa\s+thức\s+sinh|khung\s+bit\s+hoàn\s+chỉnh)\b"),
    re.compile(r"\b(?:bit\s+nhồi|nhồi\s+bit|stuff\s*bit|chèn\s+thêm\s+(?:một\s+|1\s+)?bit\s+0|tổng\s+(?:số\s+)?bit\s+(?:của\s+)?(?:khung|bức\s+điện|ký\s+tự\s+uart))\b"),
    re.compile(r"\b(?:vlsm|chia\s+mạng\s+\d+\.\d+\.\d+\.\d+/\d+|địa\s+chỉ\s+broadcast\s+của\s+subnet)\b"),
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
    re.compile(r"\b(?:chiều\s+dài|độ\s+dài|khoảng\s+cách)(?:\s+(?:dây\s+dẫn|cáp|truyền(?:\s+dẫn)?))?\s+(?:tối\s+đa|cho\s+phép)\b"),
    re.compile(r"\bsố\s+(?:trạm|thiết\s+bị|tải\s+đơn\s+vị|nút)\s+tối\s+đa\b"),
    re.compile(r"\b(?:mức\s+an\s+toàn\s+riêng|bộ\s+nguồn\s+kiểu|dòng\s+dự\s+trữ\s+fde)\b"),
    re.compile(r"\btốc\s+độ\s+truyền(?:\s+dữ\s+liệu)?(?:\s+(?:chuẩn|tối\s+đa|cố\s+định))?\s+(?:là|bằng)\s+bao\s+nhiêu\b"),
]

NUMBER_UNIT_RE = re.compile(
    r"(?<![A-Za-zÀ-ỹ0-9])[\+\-−]?\d+(?:[.,]\d+)?\s*(?:bit/s|bps|kbit/s|kbps|mbit/s|mbps|gbit/s|baud|bd|hz|khz|mhz|ghz|db|µs|us|ms|ns|s|m|km|byte|bytes|bit|bits|ω|ohm|kω|ma|v|slave|trạm|khung|ul)\b",
    re.IGNORECASE,
)

# Bảng ánh xạ nhanh từ khóa -> formula_id gợi ý cho Prompt 3
FORMULA_HINTS: list[tuple[str, tuple[str, ...]]] = [
    ("calc_bit_rate_from_baud", ("baud", "ký hiệu", "mức tín hiệu", "log2")),
    ("calc_nyquist_capacity", ("nyquist", "không nhiễu", "băng thông")),
    ("calc_shannon_capacity", ("shannon", "nhiễu trắng", "dung lượng kênh", "snr")),
    ("calc_snr_db_to_linear", ("snr", "db", "tỷ số tuyến tính", "tỉ số tuyến tính", "tín hiệu trên nhiễu")),
    ("calc_bit_duration", ("thời gian 1 bit", "thời gian một bit", "thời gian truyền 1 bit", "thời gian truyền một bit", "chu kỳ bit", "t_b", "tb")),
    ("calc_bit_length_on_wire", ("chiều dài 1 bit", "chiều dài một bit", "chiều dài vật lý", "bit trên cáp")),
    ("calc_propagation_delay", ("trễ lan truyền", "lan truyền", "vận tốc truyền sóng", "polyethylen", "điện môi")),
    ("calc_ts_tb_ratio", ("tỷ số", "tỉ số", "ts", "tb", "lan truyền", "chu kỳ của một bit", "polyethylen")),
    ("calc_frame_tx_time", ("thời gian truyền", "thời gian truyền xong", "truyền khung", "bức điện", "micro-giây", "mili-giây")),
    ("calc_uart_char_bits", ("uart", "start bit", "stop bit", "parity", "ký tự", "bit khởi đầu", "bit kết thúc", "bit chẵn lẻ")),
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
    ("calc_asi_cycle_time", ("as-i", "asi", "chu kỳ quét", "chu kỳ bus", "156", "33 bức điện", "31 trạm")),
    ("calc_csma_cd_min_frame", ("csma/cd", "csma/ca", "khung tối thiểu", "kích thước khung tối thiểu", "ràng buộc", "2*t_s", "2ts", "1/v")),
    ("calc_rs485_unit_load", ("tải đơn vị", "unit load", "1/2 ul", "1/4 ul", "1/8 ul")),
    ("calc_rs485_parallel_resistance", ("song song", "điện trở đầu cuối", "điện trở tương đương")),
    ("calc_cable_attenuation_db", ("suy hao", "db/100m", "100m")),
    ("calc_manchester_baud_rate", ("manchester", "baud", "tốc độ baud")),
    ("calc_ethernet_slot_time", ("slot time", "thời gian khe", "512 bit", "fast ethernet")),
    ("convert_data_units", ("quy đổi", "đổi sang", "đổi từ")),
]

# Bộ tách phương án đa định dạng: A. / a) / (A) / [A] / - A. / A - / A.100m / "A 100 m"
OPTION_SPLIT_RE = re.compile(
    r"(?:^|[\n\r]+[ \t]*(?:[-•*][ \t]+)?|[ \t]{2,})(?:[\(\[]([A-Da-d])[\)\]][ \t]*|([A-Da-d])(?:[ \t]*[\.\):][ \t]*|[ \t]+[-–—][ \t]+))"
)
INLINE_OPTION_RE = re.compile(
    r"(?:^|\s)(?:[\(\[]([A-Da-d])[\)\]][ \t]*|([A-Da-d])[ \t]*[\.\):][ \t]*)"
)
STUCK_OPTION_RE = re.compile(
    r"(?:(?<=[\s?:.!$)\]])([A-Da-d])|(?<![A-Za-z0-9À-ỹ])([A-D]))[ \t]*[\.\):][ \t]*"
)
LINE_SPACE_OPTION_RE = re.compile(r"(?:^|[\n\r]+)[ \t]*([A-Da-d])[ \t]+(?=\S)")
INLINE_SPACE_OPTION_RE = re.compile(r"(?:^|(?<=[\s?:.!)\]]))[ \t]*([A-Da-d])[ \t]+(?=\S)")


def _pick_last_option_sequence(matches: list[re.Match[str]]) -> list[re.Match[str]]:
    """Chọn chuỗi nhãn liên tục A -> B [-> C [-> D]] hợp lệ CUỐI CÙNG để tránh bắt nhầm 'loại A:' nằm trong thân đề."""
    order = ["A", "B", "C", "D"]
    labels = [(m.group(1) or (m.group(2) if m.lastindex and m.lastindex >= 2 else "")).upper() for m in matches]
    best: list[re.Match[str]] = []
    for i, lbl in enumerate(labels):
        if lbl != "A":
            continue
        seq = [matches[i]]
        want = 1
        for j in range(i + 1, len(labels)):
            if want < len(order) and labels[j] == order[want]:
                seq.append(matches[j])
                want += 1
            elif labels[j] == "A":
                # Chuỗi A.. mới bắt đầu phía sau -> dừng chuỗi cũ
                break
        if len(seq) >= 2:
            # Ưu tiên chuỗi dài hơn, hoặc chuỗi xuất hiện sau (gần cuối đề hơn) nếu bằng độ dài
            if len(seq) >= len(best):
                best = seq
    return best


def parse_raw_question(raw_text: str) -> dict[str, Any]:
    """Tách nhanh chuỗi đầu vào (Copy-Paste A./a)/(A)/A - hoặc gõ tốc ký ` / `) thành stem + options."""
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

    # 2. Định dạng chuẩn nhiều dòng / có dấu phân cách (A. B. C. D. | a) | (A) | - A. | A - ...)
    filtered = _pick_last_option_sequence(list(OPTION_SPLIT_RE.finditer(text)))
    if len(filtered) < 2:
        # Thử tách inline dạng "a) 10BASE-T b) 10BASE2" hoặc dính sát "A.100m B.400m C.1000m D.1200m"
        filtered = _pick_last_option_sequence(list(INLINE_OPTION_RE.finditer(text)))
    if len(filtered) < 2:
        # Thử tách trường hợp copy-paste từ PDF/Word/LaTeX bị dính sát không có khoảng trắng: "?A. $320$B. $440$C. $220$D. $880$"
        filtered = _pick_last_option_sequence(list(STUCK_OPTION_RE.finditer(text)))
    elif len(filtered) in (2, 3):
        # Nếu OPTION_SPLIT/INLINE chỉ bắt được 2-3 nhãn vì 1 nhãn bị dính sát (?A. / $B. / bit.C.), ưu tiên STUCK nếu bắt đủ 4 nhãn
        stuck_try = _pick_last_option_sequence(list(STUCK_OPTION_RE.finditer(text)))
        if len(stuck_try) > len(filtered):
            filtered = stuck_try
    if len(filtered) < 2:
        # Thử tách gõ siêu nhanh không cần dấu chấm trên từng dòng: "\nA 100 m\nB 400 m\nC 1000 m\nD 1200 m"
        cand_sp = _pick_last_option_sequence(list(LINE_SPACE_OPTION_RE.finditer(text)))
        if len(cand_sp) >= 2 and cand_sp[0].start() > 0:
            filtered = cand_sp
    if len(filtered) < 2:
        # Thử tách gõ 1 dòng không dấu chấm, hoa/thường lẫn lộn: "...? a 7 lop b 4 lop C 5 lop d 3 lop" hoặc "... a dung b sai"
        cand_in_sp = _pick_last_option_sequence(list(INLINE_SPACE_OPTION_RE.finditer(text)))
        if len(cand_in_sp) == 4 and cand_in_sp[0].start() > 0:
            filtered = cand_in_sp
        elif len(cand_in_sp) == 2 and cand_in_sp[0].start() > 0:
            v0 = text[cand_in_sp[0].end() : cand_in_sp[1].start()].strip(" .!?:;").lower()
            v1 = text[cand_in_sp[1].end() :].strip(" .!?:;").lower()
            if {v0, v1}.issubset({"đúng", "sai", "dung", "true", "false", "có", "không", "co", "khong"}):
                filtered = cand_in_sp

    if len(filtered) >= 2:
        stem = normalize_nfc(text[: filtered[0].start()])
        opts: dict[str, str] = {}
        for i, m in enumerate(filtered):
            lbl = (m.group(1) or (m.group(2) if m.lastindex and m.lastindex >= 2 else "")).upper()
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
    r"\b(?:không|chưa)\s+(?:"
    r"có\s+(?:thành\s+phần\s+(?:dòng\s+)?một\s+chiều|dc|nhiễu|xung\s+đột|lỗi|trở\s+đầu\s+cuối|vỏ\s+bọc|dây\s+đất)|"
    r"sử\s+dụng\s+(?:cơ\s+chế\s+)?(?:chuyển\s+thẻ\s+bài|bộ\s+lặp|lớp\s+3|tín\s+hiệu\s+mang)|"
    r"cần\s+(?:trở\s+đầu\s+cuối|điện\s+trở\s+đầu\s+cuối|bộ\s+lặp|điều\s+chế|nguồn|dây\s+đất)|"
    r"lỗi|nhiễu|tuần\s+hoàn|đồng\s+bộ|phá\s+hủy|xác\s+nhận|định\s+nghĩa\s+lớp\s+[3-7]|"
    r"đối\s+xứng|bọc\s+kim|che\s+chắn|dây|kết\s+nối|liên\s+kết|phân\s+cực|trễ|điều\s+chế"
    r")\b"
    r"|\b(?:khoảng\s+)?(?:giá\s+trị|khung|địa\s+chỉ|trạng\s+thái)\s+không\s+hợp\s+lệ\b"
)
# Mệnh đề phụ điều kiện/tương phản ('mà không...', 'khi không...', 'nếu không...') mô tả thuộc tính khẳng định, không phải câu hỏi phủ định
_SUBORDINATE_NEG_CLAUSE_RE = re.compile(
    r"\b(?:mà|nhưng|khi|nếu|trong\s+khi|trường\s+hợp)\s+(?:không|chưa)\b[^?;.]*"
)
# Nếu đề tường minh hỏi tìm câu/phát biểu ĐÚNG (không có 'không đúng'/'sai'), cụm 'không ...' bên trong chỉ là mô tả đặc tính kỹ thuật!
_EXPLICIT_POSITIVE_ASK_RE = re.compile(
    r"(?:"
    r"\b(?:phát\s+biểu|nhận\s+định|khẳng\s+định|đặc\s+điểm|phương\s+án|đáp\s+án|câu|ý|mệnh\s+đề)\s+nào\s+(?:sau\s+đây\s+)?(?:là\s+)?(?:đúng|chính\s+xác)\b|"
    r"\b(?:chọn|tìm)\s+(?:tất\s+cả\s+)?(?:các\s+|những\s+)?(?:phát\s+biểu|nhận\s+định|đặc\s+điểm|phương\s+án|đáp\s+án|phương\s+pháp|giao\s+thức|hệ\s+thống|ý|câu)\s+(?:sau\s+đây\s+)?(?:là\s+)?(?:đúng|chính\s+xác)\b|"
    r"\bnhững\s+(?:[a-zà-ỹ0-9/_-]+\s+){1,4}?nào(?:\s+[^?]{0,80}?)?\s+(?:là\s+)?(?:đúng|chính\s+xác)\b"
    r")"
)
_EXPLICIT_NEG_ASK_RE = re.compile(
    r"(?:\b(?:không|chưa)\s+(?:đúng|chính\s+xác|phải|thuộc|hợp\s+lệ)\b|\bsai\b|\bngoại\s+trừ\b)"
)
_STRICT_FALSITY_NEG_RE = re.compile(
    r"(?:\b(?:không|chưa)\s+(?:đúng|chính\s+xác|phải|hợp\s+lệ)\b|\bsai\b|\bngoại\s+trừ\b|\btrừ\s+(?:trường\s+hợp|phương\s+án|đáp\s+án|yếu\s+tố)\b)"
)
_COMPOUND_POS_CONJUNCT_RE = re.compile(
    r"\b(?:không|chưa)\b[^?;.]*?\bvà\s+(?:có|sở\s+hữu|tích\s+hợp|hỗ\s+trợ|sử\s+dụng|dùng|cho\s+phép|hoạt\s+động|mang|gồm|bao\s+gồm|đạt|cung\s+cấp)\b"
)
_CALC_VERB_RE = re.compile(
    rf"(?:{_NON_CALC_TINH_PREFIX}\btính(?:\s+toán)?\b(?!\s+(?:{_NON_CALC_TINH_NOUNS}\b|theo\s*%))|"
    r"\b(?:xác\s+định\s+giá\s+trị|quy\s+đổi|đổi\s+(?:từ|sang)|chia\s+đa\s+thức)\b)"
)
_CALC_ASK_RE = re.compile(
    r"(?:\bbao\s+nhiêu\b|\bbằng\s+mấy\b|\blà\s+mấy\b|\btính\s+bằng\b|\b(?:nhỏ|lớn)\s+hơn\s+giá\s+trị\s+nào\b|\bgiá\s+trị\s+nào\b|\btối\s+đa\s+là\s*[\?:]?$|\b(?:bằng|là)\s*[\?:]$)"
)

# Bộ luật không dấu dự phòng (hỗ trợ cả khi thí sinh gõ không dấu hoặc pha lẫn từ viết tắt đã bung dấu)
_UNACC_NEG_RE = re.compile(
    r"\b(?:khong|chua)\s+(?:dung|chinh\s+xac|phai)\b"
    r"|\bnao(?:\s+sau\s+day)?\s+(?:khong|chua)\s+(?:thuoc|bao\s+gom|su\s+dung|dung|ho\s+tro|cho\s+phep|nam\s+trong|hop\s+le|co)\b"
    r"|\b(?:khong|chua)\s+(?:thuoc|bao\s+gom|su\s+dung|dung|ho\s+tro|cho\s+phep|nam\s+trong)\s+(?:[a-z0-9/_-]+\s+){0,4}?(?:nao|gi)\b"
    r"|\bngoai\s+tru\b|\b(?:la|bi)\s+sai\s*(?:\?|:|$)|\bnao\s+(?:sau\s+day\s+)?(?:la\s+)?sai\b"
)
_UNACC_MULTI_RE = re.compile(
    r"\bchon\s+tat\s+ca\b|\bchon\s+nhieu\b|\bnhieu\s+(?:dap\s+an|phuong\s+an|lua\s+chon)\b"
    r"|\b(?<!su dung )nhung\s+(?:phat\s+bieu|nhan\s+dinh|khang\s+dinh|dac\s+diem|phuong\s+an|he\s+thong|giao\s+thuc|chuan|thiet\s+bi|dich\s+vu|lop|thong\s+so|anh\s+xa|ket\s+qua|lenh|truong|bien\s+the|suy\s+luan)(?:\s+[a-z0-9/_-]+){0,3}\s+nao\b"
)
_UNACC_TF_RE = re.compile(r"\bdung\s*(?:hay|/)\s*sai\b|\btrue\s*/\s*false\b")
_UNACC_CALC_RE = re.compile(
    r"\btinh(?:\s+toan)?\b(?!\s+(?:thoi\s+gian\s+thuc|xac\s+dinh|tien\s+dinh|nang|chat|mo|tin\s+cay)\b)|"
    r"\b(?:thoi\s+gian\s+(?:truyen\s+)?(?:1|mot)\s*bit|tre\s+lan\s+truyen|khoang\s+lang|"
    r"(?:khoang\s+cach\s+hamming|hd|d_min)\s*(?:=|bang)\s*\d+|so\s+loi\s+toi\s+da|"
    r"nyquist|shannon|slot\s*time|tai\s+don\s+vi|quy\s+doi)\b"
)


# Loại trừ số nằm trong nhãn câu hỏi, tiêu chuẩn, lớp OSI, bảng/hình, parity 1D/2D để kiểm tra đề có thật sự cho tham số tính toán không
_NON_INPUT_NUM_RE = re.compile(
    r"(?:"
    r"\bcâu\s+\d+\b|\bchọn\s+\d+\s+đáp\s+án\b|\bbảng\s+\d+(?:\.\d+)*\b|\bhình\s+\d+(?:\.\d+)*\b|"
    r"\bchương\s+\d+\b|\bmục\s+\d+(?:\.\d+)*\b|\blớp\s+[1-7]\b|\b[12]d\b|\b[12]\s+chiều\b|"
    r"\brs[-\s]?(?:232|422|485)\b|\bieee\s*802(?:\.\d+[a-z]?)?\b|\biec\s*\d+(?:-\d+)*\b|"
    r"\biso\s*\d+\b|\bcan\s*2\.0[ab]?\b|\bprofibus[-\s]?(?:dp|pa|fms)\b|\b(?:19|20)\d{2}\b|"
    r"\bt[_\s]?3[.,]5\b|\bt[_\s]?1[.,]5\b|\bcrc[-\s]?(?:8|15|16|32)\b|\b(?:10|100)base[-\w]*\b"
    r")",
    re.IGNORECASE,
)
_SYMBOLIC_EQ_OPT_RE = re.compile(r"^[A-Za-zÀ-ỹ][A-Za-z0-9_]*\s*=\s*.*[A-Za-zÀ-ỹ]")
_ASSIGNED_NUM_OPT_RE = re.compile(
    r"^[A-Za-zÀ-ỹ][A-Za-z0-9_]*\s*=\s*-?\d+(?:[.,]\d+)?(?:\s*[×x*]\s*10\^?-?\d+)?"
    r"(?:\s+(?:bit/s|kbit/s|mbit/s|gbit/s|bps|kbps|mbps|gbps|baud|bd|hz|khz|mhz|ghz|"
    r"ns|µs|μs|us|ms|s|mm|cm|m|km|bit|byte|b|kb|mb|db|ω|ohm|v|mv|ma|a|ul|lỗi|trạm|thiết\s+bị|khung|gói)|%)?"
    r"(?:\s*(?:và|,|;|\(|$))",
    re.IGNORECASE,
)
_OPTION_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d+(?:[.,]\d+)?(?![A-Za-z])")


_PROSE_EXPLAIN_OPT_RE = re.compile(
    r"\b(?:vì|bởi\s+vì|nên|do\s+đó|miễn\s+là|khiến|buộc|giúp|không\s+tương\s+thích|bắt\s+buộc|tự\s+động)\b",
    re.IGNORECASE,
)
_UNIT_WORDS_SKIP = {
    "bit", "bits", "byte", "bytes", "octet", "bps", "kbit", "mbit", "gbit", "kbps", "mbps",
    "baud", "kbaud", "hz", "khz", "mhz", "ghz", "db", "ms", "us", "ns", "km", "mm", "ohm",
    "ma", "vdc", "vac", "ul", "và", "va", "hoặc", "hay", "là", "từ", "đến", "xấp", "xỉ", "khoảng",
}


def _options_support_numeric_calc(norm_opts: dict[str, str]) -> bool:
    """Trả False nếu các phương án là câu văn xuôi suy luận/giải thích hoặc công thức ký hiệu thay vì giá trị số."""
    if len(norm_opts) < 2:
        return True
    eq_cnt = 0
    num_cnt = 0
    prose_cnt = 0
    for val in norm_opts.values():
        s = _clean_latex_units(val).strip()
        if _SYMBOLIC_EQ_OPT_RE.match(s) and not _ASSIGNED_NUM_OPT_RE.match(s):
            eq_cnt += 1
        words = [w.lower() for w in re.findall(r"[a-zA-ZÀ-ỹ]{2,}", s)]
        non_unit_words = [w for w in words if w not in _UNIT_WORDS_SKIP]
        if len(non_unit_words) >= 10 or (len(non_unit_words) >= 6 and _PROSE_EXPLAIN_OPT_RE.search(s)):
            prose_cnt += 1
            continue
        cleaned = _NON_INPUT_NUM_RE.sub(" ", s)
        if _OPTION_NUM_RE.search(cleaned):
            num_cnt += 1
    if eq_cnt >= 2 or prose_cnt >= 2:
        return False
    return num_cnt >= 2


def _has_calc_numeric_input(stem_low: str, num_unit_hits: list[str]) -> bool:
    """Kiểm tra thân câu hỏi có thực sự cung cấp tham số số học đầu vào cho phép tính không (chặn bẫy lý thuyết như Câu 7)."""
    if num_unit_hits:
        return True
    if re.search(r"\b[01]{4,}\b", stem_low) or re.search(r"\b1/[248]\b", stem_low):
        return True
    cleaned = _NON_INPUT_NUM_RE.sub(" ", stem_low)
    if re.search(r"(?:=|bằng|gồm|dài|có|với|là|ở)\s*-?\d", cleaned):
        return True
    # Số độc lập bất kỳ còn lại sau khi đã bỏ nhãn chuẩn/bảng/lớp/câu
    return bool(re.search(r"(?<![a-zà-ỹ0-9_])\d+(?:[.,]\d+)?(?![a-zà-ỹ0-9_])", cleaned))


def route_question(
    stem: str,
    options: list[str] | dict[str, str] | None = None,
    explicit_type: str | None = None,
) -> dict[str, Any]:
    """Định tuyến câu hỏi siêu tốc 0B (< 1 ms) sang 4 dạng chuẩn + cờ phủ định & công thức gợi ý."""
    t0 = time.perf_counter()
    clean_stem = _clean_latex_units(stem)
    norm_stem = normalize_query_typos(normalize_nfc(clean_stem))
    norm_opts = _normalize_options(options)
    clean_opts_vals = [_clean_latex_units(v) for v in norm_opts.values()]
    full_low = (norm_stem + " " + " ".join(clean_opts_vals)).lower()
    stem_low = norm_stem.lower()
    stem_asc = strip_vi_accents(stem_low)
    full_asc = strip_vi_accents(full_low)
    raw_stem_low = normalize_nfc(clean_stem).lower()
    is_unaccented_stem = (strip_vi_accents(raw_stem_low) == raw_stem_low) or (stem_asc == stem_low)

    stem_for_neg = _TF_PHRASE_RE.sub("", stem_low)
    stem_for_neg = _TECH_NEG_ALLOW_RE.sub("", stem_for_neg)
    stem_for_neg = _SUBORDINATE_NEG_CLAUSE_RE.sub("", stem_for_neg)
    if _EXPLICIT_POSITIVE_ASK_RE.search(stem_for_neg) and not _EXPLICIT_NEG_ASK_RE.search(stem_for_neg):
        is_negation = False
    else:
        is_negation = any(p.search(stem_for_neg) for p in NEGATION_PATTERNS)
        if (not is_negation) and is_unaccented_stem:
            is_negation = bool(_UNACC_NEG_RE.search(stem_asc))
    # Chốt chặn De Morgan & phương án gộp ("Cả X và Y"):
    # Nếu đề hỏi đặc tính kết hợp dạng "nào không có X và sở hữu Y" (không phải hỏi phát biểu sai/ngoại trừ)
    # hoặc có phương án "Cả ...", phép khử 'không' + lấy 1 - P(Y) sẽ vi phạm luật De Morgan => chấm trực tiếp không đảo dấu.
    if is_negation and not _STRICT_FALSITY_NEG_RE.search(stem_for_neg):
        has_meta_both_opt = any(
            re.match(r"^(?:cả\s+|tất\s+cả\s+)", _clean_latex_units(v).strip(), re.IGNORECASE)
            for v in norm_opts.values()
        )
        if _COMPOUND_POS_CONJUNCT_RE.search(stem_for_neg) or has_meta_both_opt:
            is_negation = False
    _EXPLICIT_FIG_TBL_REF_RE = re.compile(
        r"\b(?:theo\s+bảng|trong\s+bảng|bảng\s+\d+\.\d+|theo\s+đồ\s+thị|theo\s+hình|hình\s+\d+\.\d+)\b"
    )
    _DERIVED_CALC_OVERRIDE_RE = re.compile(
        r"\b(?:1/[248]\s*(?:tải\s+đơn\s+vị|ul)|tải\s+đơn\s+vị\s+1/[248]|"
        r"điện\s+trở\s+tương\s+đương|mắc\s+song\s+song|suy\s+hao\s+tổng|hiệu\s+suất\s+(?:truyền|khung))\b"
    )
    _QUANT_INTERP_CALC_RE = re.compile(
        r"\b(?:nội\s+suy|tuyến\s+t[ií]nh|giữ\s+không\s+đổi|không\s+đổi|độ\s+dốc|"
        r"t[ỷỉ]\s+lệ\s+(?:thuận|nghịch|phần\s+trăm)|tiêu\s+tốn|hao\s+phí|"
        r"giảm\s+tuyến\s+t[ií]nh|tăng\s+tuyến\s+t[ií]nh|tích\s+[a-z0-9_\s\*·\-\.]{1,14}không\s+đổi)\b",
        re.IGNORECASE,
    )
    is_table_guard = any(p.search(stem_low) for p in TABLE_LOOKUP_GUARD)
    if is_table_guard and _DERIVED_CALC_OVERRIDE_RE.search(stem_low) and not _EXPLICIT_FIG_TBL_REF_RE.search(stem_low):
        is_table_guard = False

    strong_calc_hits = [p.pattern for p in STRONG_CALC_PATTERNS if p.search(stem_low)]
    if (not strong_calc_hits) and is_unaccented_stem and _UNACC_CALC_RE.search(stem_asc):
        strong_calc_hits.append("unaccented_calc")
    num_unit_hits = NUMBER_UNIT_RE.findall(stem_low)

    # Gợi ý công thức phù hợp nhất trong 28 hàm catalog (hỗ trợ cả gõ không dấu)
    scored_formulas: list[tuple[int, str]] = []
    for fid, kws in FORMULA_HINTS:
        if is_unaccented_stem:
            hits = sum(1 for kw in kws if (kw in full_low) or (strip_vi_accents(kw) in full_asc))
        else:
            hits = sum(1 for kw in kws if kw in full_low)
        if hits > 0:
            scored_formulas.append((hits, fid))
    scored_formulas.sort(key=lambda x: (-x[0], x[1]))
    candidate_formulas = [fid for _, fid in scored_formulas[:8]]

    # Kiểm tra True/False từ nội dung phương án (2 lựa chọn Đúng/Sai)
    opt_vals_low = {v.lower().strip(". ") for v in norm_opts.values()}
    opts_are_tf = len(norm_opts) == 2 and opt_vals_low.issubset({"đúng", "sai", "true", "false", "có", "không", "dung", "khong"})

    # Phân định thực sự có phải bài toán tính toán hay không (chốt chặn 2 bất biến: có tham số số học + phương án là giá trị số)
    has_explicit_calc_verb = bool(_CALC_VERB_RE.search(stem_low)) or (is_unaccented_stem and bool(re.search(r"\btinh\b|\bquy\s+doi\b", stem_asc)))
    has_nyquist_params = ("băng thông" in stem_low and "mức" in stem_low and len(num_unit_hits) >= 1)
    has_csma_bound_params = bool(
        re.search(r"csma\s*/\s*c[ad]", stem_low)
        and len(num_unit_hits) >= 1
        and re.search(r"tốc\s+độ\s+truyền|chiều\s+dài|khung\s+tối\s+thiểu|thời\s+gian\s+lan\s+truyền", stem_low)
    )
    has_single_param_calc = bool(
        (
            "manchester" in stem_low
            and re.search(r"baud|tốc\s+độ\s+điều\s+biến|tốc\s+độ\s+bit", stem_low)
            and len(num_unit_hits) >= 1
        )
        or (
            re.search(r"baud|tốc\s+độ\s+điều\s+biến", stem_low)
            and re.search(r"mức|trạng\s+thái|\bm\s*=", stem_low)
            and len(num_unit_hits) >= 1
        )
        or (
            re.search(r"thời\s+gian\s+(?:truyền\s+)?(?:1|một)\s*bit|chiều\s+dài\s+(?:vật\s+lý\s+)?(?:của\s+)?(?:1|một)\s*bit", stem_low)
            and len(num_unit_hits) >= 1
        )
        or (
            re.search(r"hamming|\bd_?min\b|\bhd\b", stem_low)
            and re.search(r"phát\s+hiện|sửa\s+(?:được|tối\s+đa)", stem_low)
            and _has_calc_numeric_input(stem_low, num_unit_hits)
        )
    )
    is_calc_neg_theory = is_negation and not has_explicit_calc_verb and bool(re.search(r"\b(?:phát\s+biểu|nhận\s+định|khẳng\s+định|câu)\s+nào\b", stem_low))
    opts_numeric_ok = _options_support_numeric_calc(norm_opts)
    has_numeric_in = _has_calc_numeric_input(stem_low, num_unit_hits)
    has_quant_interp_calc = bool(
        opts_numeric_ok
        and len(num_unit_hits) >= 3
        and bool(_QUANT_INTERP_CALC_RE.search(stem_low))
        and (bool(_CALC_ASK_RE.search(stem_low)) or has_explicit_calc_verb or (is_unaccented_stem and bool(re.search(r"bao\s+nhieu|bang", stem_asc))))
    )
    if has_quant_interp_calc:
        is_table_guard = False
    is_calculation = bool(
        (not is_calc_neg_theory)
        and opts_numeric_ok
        and (
            has_quant_interp_calc
            or (strong_calc_hits and (has_explicit_calc_verb or (has_numeric_in and not is_table_guard)))
            or (
                (len(num_unit_hits) >= 2 or has_nyquist_params or has_csma_bound_params or has_single_param_calc)
                and bool(candidate_formulas)
                and not is_table_guard
                and (bool(_CALC_ASK_RE.search(stem_low)) or bool(re.search(r"lần\s+lượt\s+là|tương\s+ứng\s+là", stem_low)) or (is_unaccented_stem and bool(re.search(r"bao\s+nhieu|bang|lan\s+luot\s+la", stem_asc))))
            )
        )
    )

    is_tf = any(p.search(stem_low) for p in TRUE_FALSE_PATTERNS) or opts_are_tf or (is_unaccented_stem and bool(_UNACC_TF_RE.search(stem_asc)))
    is_multi = any(p.search(stem_low) for p in MULTI_CHOICE_PATTERNS) or (is_unaccented_stem and bool(_UNACC_MULTI_RE.search(stem_asc)))
    valid_explicit = {"single_choice", "multi_choice", "true_false", "calculation"}
    if explicit_type in valid_explicit:
        q_type = explicit_type
        if q_type == "calculation":
            is_calculation = True
        elif q_type in ("multi_choice", "true_false"):
            is_calculation = False
    else:
        if is_tf:
            q_type = "true_false"
            is_calculation = False
        elif is_multi:
            q_type = "multi_choice"
            is_calculation = False
        elif is_calculation:
            q_type = "calculation"
        elif len(norm_opts) >= 2:
            q_type = "single_choice"
        else:
            # Câu tra cứu mở (ví dụ Stem-Only Shift+Enter hoặc câu hỏi ngắn không kèm A/B/C/D)
            q_type = "single_choice"

    if q_type in ("true_false", "calculation"):
        is_negation = False

    # Luồng khuyến nghị ban đầu: calculation (hoặc single_choice tính toán) đi thẳng Deep-Path; các câu còn lại đi Fast-Path trước
    initial_path = "deep" if (q_type == "calculation" or (q_type == "single_choice" and is_calculation)) else "fast"
    min_multi_choices = 2 if (q_type == "multi_choice" and len(norm_opts) >= 2) else 1
    route_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "question_type": q_type,
        "explicit_type": explicit_type,
        "min_multi_choices": min_multi_choices,
        "initial_path": initial_path,
        "is_negation": is_negation,
        "is_calculation": is_calculation,
        "has_options": len(norm_opts) >= 2,
        "options_normalized": norm_opts,
        "candidate_formulas": candidate_formulas,
        "route_ms": round(route_ms, 3),
    }