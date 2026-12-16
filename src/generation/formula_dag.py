"""src/generation/formula_dag.py — Đồ thị Công thức Lan truyền Tiến theo Thứ nguyên SI (0B, < 2 ms)."""
from __future__ import annotations

import math
import re
from typing import Any

from src.generation.formulas_catalog import _clean_latex_units, _normalize_decimal_spaces, _normalize_vn_thousands

# Hệ số quy đổi mọi đơn vị về chuẩn SI theo từng thứ nguyên:
# rate=bit/s, time=s, bits=bit, length=m, speed=m/s, freq=Hz, ratio=1, db=dB, ohm=Ohm, count=1
UNIT_DIM_SCALE: dict[str, tuple[str, float]] = {
    # rate
    "bit/s": ("rate", 1.0),
    "bits/s": ("rate", 1.0),
    "bps": ("rate", 1.0),
    "b/s": ("rate", 1.0),
    "kbit/s": ("rate", 1e3),
    "kbps": ("rate", 1e3),
    "kb/s": ("rate", 1e3),
    "mbit/s": ("rate", 1e6),
    "mbps": ("rate", 1e6),
    "mb/s": ("rate", 1e6),
    "gbit/s": ("rate", 1e9),
    "gbps": ("rate", 1e9),
    "gb/s": ("rate", 1e9),
    "baud": ("baud", 1.0),
    "bd": ("baud", 1.0),
    "kbaud": ("baud", 1e3),
    "kbd": ("baud", 1e3),
    "mbaud": ("baud", 1e6),
    "mbd": ("baud", 1e6),
    # time
    "s": ("time", 1.0),
    "sec": ("time", 1.0),
    "giây": ("time", 1.0),
    "ms": ("time", 1e-3),
    "µs": ("time", 1e-6),
    "μs": ("time", 1e-6),
    "us": ("time", 1e-6),
    "ns": ("time", 1e-9),
    "min": ("time", 60.0),
    "phút": ("time", 60.0),
    "h": ("time", 3600.0),
    "giờ": ("time", 3600.0),
    "ngày": ("time", 86400.0),
    "năm": ("time", 31536000.0),
    # length
    "m": ("length", 1.0),
    "mét": ("length", 1.0),
    "km": ("length", 1e3),
    "cm": ("length", 1e-2),
    "mm": ("length", 1e-3),
    # speed
    "m/s": ("speed", 1.0),
    # freq
    "hz": ("freq", 1.0),
    "khz": ("freq", 1e3),
    "mhz": ("freq", 1e6),
    "ghz": ("freq", 1e9),
    # bits / data volume (cơ số nhị phân cho kbit/MB theo giáo trình 2006)
    "bit": ("bits", 1.0),
    "bits": ("bits", 1.0),
    "byte": ("bits", 8.0),
    "bytes": ("bits", 8.0),
    "octet": ("bits", 8.0),
    "kbit": ("bits", 1024.0),
    "kbyte": ("bits", 8.0 * 1024.0),
    "mbit": ("bits", float(1024**2)),
    "mbyte": ("bits", float(8 * 1024**2)),
    # ratio / db / ohm / power
    "%": ("ratio", 0.01),
    "dbm": ("power_dbm", 1.0),
    "db": ("db", 1.0),
    "w": ("power", 1.0),
    "mw": ("power", 1e-3),
    "µw": ("power", 1e-6),
    "μw": ("power", 1e-6),
    "uw": ("power", 1e-6),
    "kw": ("power", 1e3),
    "ohm": ("ohm", 1.0),
    "ω": ("ohm", 1.0),
    "kω": ("ohm", 1e3),
    "kohm": ("ohm", 1e3),
    "a": ("current", 1.0),
    "ma": ("current", 1e-3),
    "µa": ("current", 1e-6),
    "μa": ("current", 1e-6),
    "ua": ("current", 1e-6),
    "v": ("volt", 1.0),
    "mv": ("volt", 1e-3),
}

_DAG_UNIT_RE = (
    r"gbit/s|mbit/s|kbit/s|bit/s|gbps|mbps|kbps|bps|gb/s|mb/s|kb/s|b/s|"
    r"mbaud|kbaud|baud|mbd|kbd|bd|"
    r"µs|μs|us|ms|ns|giây|sec|phút|giờ|ngày|năm|min|"
    r"kw|mw|µw|μw|uw|dbm|ma|µa|μa|ua|mv|"
    r"m/s|km|cm|mm|mét|"
    r"ghz|mhz|khz|hz|"
    r"bytes?|bits?|kbit|mbit|kbyte|mbyte|octet|"
    r"kω|kohm|ohm|ω|dB|db|%|(?-i:[AVW])|m|s"
)

_NUM_PAT = r"(?:\d{1,3}(?:\.\d{3}){2,}|-?\d+(?:[.,]\d+)?(?:e[+-]?\d+)?)"


def _to_power_watts(val: float, raw_unit: str) -> float | None:
    """Quy đổi giá trị công suất (W, mW, µW, kW, dBm) về Watt chuẩn SI."""
    u = raw_unit.strip().lower()
    if u == "dbm":
        return 10.0 ** ((val - 30.0) / 10.0)
    info = UNIT_DIM_SCALE.get(u)
    if info and info[0] == "power":
        return val * info[1]
    return None


def _normalize_calc_text(text: str) -> str:
    s = _clean_latex_units(text)
    s = _normalize_vn_thousands(s)
    s = re.sub(r"\b(\d+(?:[.,]\d+)?)\s*[µμ]\s+s\b", r"\1 µs", s)
    s = re.sub(
        r"\b(\d{1,3})\s+(\d{3})(?=\s*(?:bit/s|bps|kbit/s|baud|hz|bit|byte)\b)",
        r"\1\2",
        s,
        flags=re.IGNORECASE,
    )
    return _normalize_decimal_spaces(s)


def _to_float_clean(raw: str) -> float:
    st = raw.strip().replace(" ", "")
    if re.fullmatch(r"\d{1,3}(?:\.\d{3}){2,}", st):
        return float(st.replace(".", ""))
    return float(st.replace(",", "."))


_OPT_VAR_TAG_TO_DAG: dict[str, set[str]] = {
    "t_s": {"T_prop", "T_prop_1", "T_prop_2", "T_prop_csmacd"},
    "ts": {"T_prop", "T_prop_1", "T_prop_2", "T_prop_csmacd"},
    "t_prop": {"T_prop", "T_prop_1", "T_prop_2", "T_prop_csmacd"},
    "τ_prop": {"T_prop", "T_prop_1", "T_prop_2", "T_prop_csmacd"},
    "2τ_prop": {"T_rtt"},
    "twotprop": {"T_rtt"},
    "tonefive": {"t_1_5"},
    "tthreefive": {"t_3_5"},
    "d_max": {"l_max_csmacd", "l_max_csmaca", "l_max_profibus_a", "l_max_devicenet"},
    "dmax": {"l_max_csmacd", "l_max_csmaca", "l_max_profibus_a", "l_max_devicenet"},
    "l_min": {"n_min_csmacd"},
    "lmin": {"n_min_csmacd"},
    "t_1": {"T_1", "T_scan_1"},
    "t_2": {"T_2", "T_scan_2"},
    "t_cycle": {"T_scan_cycle", "T_asi_cycle"},
    "tcycle": {"T_scan_cycle", "T_asi_cycle"},
    "t_b": {"T_bit"},
    "tb": {"T_bit"},
    "t_bit": {"T_bit"},
    "tstb": {"a_ts_tb"},
    "t15": {"t_1_5"},
    "t35": {"t_3_5"},
    "e_d": {"e_d"},
    "ed": {"e_d"},
    "e_c": {"e_c"},
    "ec": {"e_c"},
    "r_eff": {"R_eff", "R_eff_ber"},
    "reff": {"R_eff", "R_eff_ber"},
    "r_eq": {"R_term_eq"},
    "req": {"R_term_eq"},
    "r_td": {"R_term_eq"},
    "i_term": {"I_term"},
    "iterm": {"I_term"},
    "n_min": {"n_min_csmacd"},
    "nmin": {"n_min_csmacd"},
    "eta": {"eta", "eta_ber", "eta_uart"},
    "η": {"eta", "eta_ber", "eta_uart"},
    "e": {"eta_ber", "eta", "eta_uart"},
    "c": {"C_shannon", "C_nyquist", "C_real_min"},
    "c_shannon": {"C_shannon"},
    "c_nyquist": {"C_nyquist"},
    "m": {"M_nyquist_pow2", "M_nyquist", "M_nyquist_exact"},
    "m_min": {"M_nyquist_pow2", "M_nyquist", "M_nyquist_exact"},
    "f": {"f_update"},
    "f_update": {"f_update"},
    "t_th": {"T_TH"},
    "tth": {"T_TH"},
    "l_bit": {"l_bit"},
    "l_b": {"l_bit"},
    "r_s": {"R_baud"},
    "rs": {"R_baud"},
    "r_b": {"R"},
    "rb": {"R"},
    "v": {"R"},
    "snr": {"SNR_dB", "SNR_lin", "SNR_dB_req", "SNR_lin_req"},
}

_STEM_VAR_ORDER_PATTERNS: dict[str, str] = {
    "T_prop": r"lan\s+truyền|\bt_?s\b",
    "T_bit": r"chu\s+kỳ\s+(?:của\s+)?(?:1|một)\s*bit|thời\s+gian\s+(?:truyền\s+)?(?:1|một)\s*bit|\bt_?b\b",
    "e_d": r"phát\s+hiện|\be_?d\b",
    "e_c": r"sửa(?:\s+lỗi|\s+được|\s+tối\s+đa)?|\be_?c\b",
    "t_1_5": r"t_?1[.,]5|1[.,]5\s*ký\s*tự",
    "t_3_5": r"t_?3[.,]5|3[.,]5\s*ký\s*tự",
    "T_asi_cycle": r"chu\s+kỳ\s+quét",
    "T_margin_asi": r"dự\s+trữ|còn\s+lại|so\s+với\s+trần",
    "T_scan_cycle": r"chu\s+kỳ\s+quét",
    "T_margin_scan": r"dự\s+trữ|còn\s+lại|so\s+với\s+trần",
    "f_update": r"tần\s+số\s+cập\s+nhật",
    "l_bit": r"chiều\s+dài(?:\s+vật\s+lý)?\s+(?:của\s+)?(?:1|một)\s*bit|\bl_?b\b",
    "d_cable": r"chiều\s+dài\s+(?:cáp|tuyến|đoạn)",
    "eta": r"hiệu\s+suất|\bη\b",
    "eta_ber": r"hiệu\s+suất|\be\b|\bη\b",
    "overhead_ratio": r"mào\s+đầu|overhead",
    "R_eff": r"thông\s+lượng|\br_?eff\b",
    "n_min_csmacd": r"chiều\s+dài\s+(?:tối\s+thiểu|bức\s+điện|khung)|\bn_?min\b",
    "T_min_csmacd": r"thời\s+gian\s+truyền",
    "C_shannon": r"dung\s+lượng|shannon",
    "M_nyquist_pow2": r"mức\s+tín\s+hiệu|nyquist",
    "N_max_rs485": r"số\s+thiết\s+bị",
    "R_term_eq": r"điện\s+trở\s+tương\s+đương|\br_?eq\b",
    "I_term": r"dòng\s+điện|\bi_?term\b",
    "loss_dB": r"suy\s+hao",
    "l_max_profibus_a": r"chiều\s+dài(?:\s+đoạn)?(?:\s+cáp)?",
    "l_max_devicenet": r"chiều\s+dài(?:\s+đoạn)?(?:\s+cáp)?",
}


def parse_quantities_with_labels(text: str) -> list[tuple[float, str, str, str]]:
    """Trích xuất mọi đại lượng số kèm đơn vị SI và nhãn biến gắn liền `(si_val, dim, raw_unit, var_tag)`."""
    s = _normalize_calc_text(text)
    s = re.sub(r"\bT-S\s*=", "T_S =", s)
    s = re.sub(r"\bT-B\s*=", "T_B =", s)
    # Bảo toàn nhãn biến có chữ số hoặc dạng tỷ số (T_S/T_B, t_1.5, t_3.5, 2τ_prop) bằng placeholder THUẦN CHỮ CÁI
    s = re.sub(r"\bT_?S\s*/\s*T_?B\b", " __VAR_tstb__ ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bt_?1[.,]5\b", " __VAR_tonefive__ ", s, flags=re.IGNORECASE)
    s = re.sub(r"\bt_?3[.,]5\b", " __VAR_tthreefive__ ", s, flags=re.IGNORECASE)
    s = re.sub(r"\b2\s*[τt]_?(?:prop|s)\b", " __VAR_twotprop__ ", s, flags=re.IGNORECASE)
    # Gỡ các chỉ số dưới có chữ số khác (T_10, E_1, n_2) để không bắt nhầm chỉ số thành số liệu độc lập
    s = re.sub(r"\b[A-Za-zÀ-ỹηµ]+_(?:\{\s*[A-Za-z0-9.,_]+\s*\}|[A-Za-z0-9.,_]*\d+[A-Za-z0-9.,_]*)\b", " ", s)
    s = re.sub(
        r"(\d),\s+(\d{1,4}(?=\s*(?:%|kbit/s|mbit/s|gbit/s|bit/s|kbps|mbps|bps|kbaud|baud|µs|μs|us|ms|ns|s|giây|phút|giờ|ngày|năm|km|m|dB|ω|Ω|ohm|\*10\^|×10\^)\b|%|\*10\^|×10\^))",
        r"\1,\2",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(r"([=≈~<>≤≥]\s*-?\d+),\s+(\d{1,4}\b)", r"\1,\2", s)
    s = s.replace(",", ".")
    s = re.sub(r"(-?\d+(?:\.\d+)?)\s*(?:\*|×|x|X)\s*10\s*\^\s*\{?\s*([+-]?\d+)\s*\}?", r"\1e\2", s)
    s = re.sub(r"(?<![\d\.eE])10\s*\^\s*\{?\s*([+-]?\d+)\s*\}?", r"1e\1", s)

    pat = re.compile(
        rf"(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*(?:({_DAG_UNIT_RE})(?![a-zA-ZÀ-ỹ0-9_/]))?",
        re.IGNORECASE,
    )
    lhs_re = re.compile(r"(?:^|[\s\(,;])(__VAR_[a-z0-9]+__|[A-Za-zη]+(?:_[A-Za-z0-9]+)?)\s*(?:=|≈|~)\s*$")
    out: list[tuple[float, str, str, str]] = []
    for m in pat.finditer(s):
        # Bỏ qua mẫu số kiểu dB/100m
        if m.start() > 0 and s[m.start() - 1] == "/":
            before_sl = s[: m.start()].rstrip()
            if before_sl.endswith("dB/") or before_sl.endswith("db/"):
                continue
        prefix = s[max(0, m.start() - 28) : m.start()]
        m_lhs = lhs_re.search(prefix)
        var_tag = ""
        if m_lhs:
            raw_lhs = m_lhs.group(1).strip().lower()
            if raw_lhs.startswith("__var_") and raw_lhs.endswith("__"):
                raw_lhs = raw_lhs[6:-2]
            var_tag = raw_lhs
        raw_u = (m.group(2) or "").strip()
        val = float(m.group(1))
        if raw_u:
            pw = _to_power_watts(val, raw_u)
            if pw is not None:
                out.append((pw, "power", raw_u, var_tag))
                continue
            info = UNIT_DIM_SCALE.get(raw_u.lower())
            if info:
                dim, scale = info
                out.append((val * scale, dim, raw_u, var_tag))
                continue
        out.append((val, "unitless", "", var_tag))
    return out


def parse_quantities(text: str) -> list[tuple[float, str, str]]:
    """Trích xuất mọi đại lượng số kèm đơn vị SI `(si_val, dim, raw_unit)` từ một đoạn văn bản."""
    return [(v, d, u) for v, d, u, _ in parse_quantities_with_labels(text)]


def extract_problem_state(stem: str) -> dict[str, tuple[float, str]]:
    """Trích xuất tập biến đầu vào SI từ thân câu hỏi."""
    s = _normalize_calc_text(stem)
    low = s.lower()
    state: dict[str, tuple[float, str]] = {}

    def _f(x: str) -> float:
        return _to_float_clean(x)

    # 1. Tốc độ truyền bit R (bit/s) — hỗ trợ 2 chế độ (R1, R2) — hoặc tốc độ điều chế Baud R_s + số mức M
    rate_vals: list[float] = []
    for m_rate in re.finditer(rf"({_NUM_PAT})\s*(gbit/s|mbit/s|kbit/s|bit/s|gbps|mbps|kbps|bps)\b", s, re.IGNORECASE):
        u_info = UNIT_DIM_SCALE.get(m_rate.group(2).lower())
        if u_info:
            rv = _f(m_rate.group(1)) * u_info[1]
            if not any(abs(rv - x) / max(abs(x), 1e-12) < 1e-6 for x in rate_vals):
                rate_vals.append(rv)
    if rate_vals:
        state["R"] = (rate_vals[0], "rate")
        if len(rate_vals) >= 2:
            state["R1"] = (rate_vals[0], "rate")
            state["R2"] = (rate_vals[1], "rate")
    m_baud = re.search(rf"({_NUM_PAT})\s*(mbaud|kbaud|baud|mbd|kbd|bd)\b", s, re.IGNORECASE)
    if m_baud:
        u_info = UNIT_DIM_SCALE.get(m_baud.group(2).lower())
        if u_info:
            state["R_baud"] = (_f(m_baud.group(1)) * u_info[1], "baud")
    # Công thức nền tảng Tr. 34: v = f * n (tần số nhịp f × số bit trong mỗi nhịp n)
    m_fstep = re.search(rf"(?:tần\s+số\s+nhịp(?:\s+f)?|\bf)\s*(?:=|là|bằng)\s*({_NUM_PAT})\s*(ghz|mhz|khz|hz)\b", low)
    m_nstep = re.search(rf"(?:n\s*=\s*({_NUM_PAT})\s*bit(?:\s*(?:/|trong\s+mỗi|mỗi)\s*nhịp)?|({_NUM_PAT})\s*bit\s*(?:/|trong\s+mỗi|mỗi)\s*nhịp)", low)
    if m_fstep and m_nstep:
        u_fs = UNIT_DIM_SCALE.get(m_fstep.group(2).lower())
        if u_fs:
            fs_val = _f(m_fstep.group(1)) * u_fs[1]
            ns_val = _f(m_nstep.group(1) or m_nstep.group(2))
            if fs_val > 0 and ns_val > 0:
                state["f_step"] = (fs_val, "freq")
                state["bits_per_step"] = (ns_val, "bits")
    m_tb = re.search(rf"(?:\bt_?b\b|chu\s+kỳ\s+(?:của\s+)?(?:1\s*)?bit)\s*(?:=|≈|bằng|là)?\s*({_NUM_PAT})\s*(ns|µs|μs|us|ms|s)\b", low)
    if m_tb:
        u_tb = UNIT_DIM_SCALE.get(m_tb.group(2).lower())
        if u_tb:
            tb_val = _f(m_tb.group(1)) * u_tb[1]
            if tb_val > 0:
                state["T_bit"] = (tb_val, "time")
    m_lv = re.search(r"(?:[mx]\s*=\s*|có\s+)?(\d+)\s*(?:mức|trạng\s*thái)", low) or re.search(r"\b[mx]\s*=\s*(\d+)\b", low)
    if m_lv and 2 <= int(m_lv.group(1)) <= 4096:
        state["M"] = (float(int(m_lv.group(1))), "count")
    elif re.search(r"tín\s+hiệu\s+nhị\s+phân|nhị\s+phân\s*\(\s*x\s*=\s*2", low):
        state["M"] = (2.0, "count")

    # 2. Kích thước khung truyền: N_data (bit/byte hữu ích), N_oh (bit/byte mào đầu), N_total, UART bits_per_byte, k_frames
    m_data_bit = re.search(
        rf"(?:m\s*=\s*({_NUM_PAT})\s*bit|({_NUM_PAT})\s*bit\s*(?:dữ\s+liệu(?:\s+hữu\s+ích)?|hữu\s+ích))",
        s,
        re.IGNORECASE,
    )
    if m_data_bit:
        state["N_data"] = (_f(m_data_bit.group(1) or m_data_bit.group(2)), "bits")
    m_oh_bit = re.search(
        rf"({_NUM_PAT})\s*bit\s*(?:phần\s+)?(?:mào\s+đầu|overhead|phụ\s+trợ|điều\s+khiển|kết\s+thúc)",
        low,
    )
    if m_oh_bit:
        state["N_oh"] = (_f(m_oh_bit.group(1)), "bits")

    # Dạng byte dữ liệu + byte mào đầu hoặc khung byte tổng
    m_d_bytes = re.search(
        rf"({_NUM_PAT})\s*byte\s*(?:dữ\s+liệu(?:\s+người\s+dùng|\s+hữu\s+ích)?|tải|du\b)"
        rf"|(?:dữ\s+liệu(?:\s+người\s+dùng|\s+hữu\s+ích)?|trường\s+du|\bdu\b)[^.\n]{{0,18}}?(?:dài|gồm|=|là)\s*({_NUM_PAT})\s*byte\b",
        low,
    )
    if m_d_bytes:
        db = _f(m_d_bytes.group(1) or m_d_bytes.group(2))
        state["data_bytes"] = (db, "bytes")
        if "N_data" not in state and ("uart" not in low or "hiệu suất" in low):
            state["N_data"] = (db * 8.0, "bits")
    m_o_bytes = re.search(
        rf"({_NUM_PAT})\s*byte\s*(?:phần\s+)?(?:mào\s+đầu|overhead|điều\s+khiển|kết\s+thúc)"
        rf"|(?:mào\s+đầu|overhead|kết\s+thúc)[^.\n]{{0,28}}?(?:gồm|dài|=|là)\s*({_NUM_PAT})\s*byte\b",
        low,
    )
    if m_o_bytes:
        state["oh_bytes"] = (_f(m_o_bytes.group(1) or m_o_bytes.group(2)), "bytes")

    # Thời gian rỗi đồng bộ bắt buộc trước khung yêu cầu PROFIBUS (33 bit — Hoàng Minh Sơn 2006, Tr. 143 / PDF 158)
    m_idle_bits = re.search(r"(\d+)\s*bit\s*(?:rỗi|đồng\s+bộ|nghỉ)", low)
    if m_idle_bits:
        state["idle_sync_bits"] = (float(int(m_idle_bits.group(1))), "bits")
    elif "profibus" in low and re.search(
        r"rỗi\s+đồng\s+bộ|thời\s+gian\s+rỗi[^.\n]{0,35}(?:trước\s+khung\s+yêu\s+cầu|đồng\s+bộ|bắt\s+buộc)|sync\s+time",
        low,
    ):
        state["idle_sync_bits"] = (33.0, "bits")

    # UART framing (1 start + 8 data + P parity + 1/2 stop) hoặc "X bit/byte" hoặc mô tả tiếng Việt
    m_st_sp = re.search(r"(\d+)\s*start\s*\+\s*(\d+)\s*data(?:\s*\+\s*(\d+)\s*parity)?\s*\+\s*(\d+(?:[.,]5)?)\s*stop", low)
    m_no_par = re.search(r"(?:không(?:\s+dùng)?|tắt|bỏ)[^.,;\n]{0,22}(?:chẵn\s+lẻ|parity)", low)
    m_bpb = re.search(r"(\d+)\s*bit(?:\s*/\s*(?:byte|ký\s*tự)|\b[^.\n]{0,20}uart)", low)
    m_vi_start = re.search(r"(\d+)\s*bit\s*(?:khởi\s+đầu|bắt\s+đầu|start)", low)
    m_vi_data = re.search(r"(\d+)\s*bit\s*dữ\s+liệu", low)
    m_vi_par = re.search(r"(\d+)\s*bit\s*(?:chẵn\s+lẻ|kiểm\s+tra\s+chẵn\s+lẻ|parity)", low)
    m_vi_stop = re.search(r"(\d+(?:[.,]5)?)\s*bit\s*(?:kết\s+thúc|dừng|stop)", low)
    if m_st_sp:
        st_b = int(m_st_sp.group(1))
        d_b = int(m_st_sp.group(2))
        p_b = int(m_st_sp.group(3) or 0)
        sp_b = _f(m_st_sp.group(4))
        state["bits_per_byte"] = (float(st_b + d_b + p_b + sp_b), "bits")
        state["uart_data_bits"] = (float(d_b), "bits")
    elif m_vi_data and (m_vi_start or m_vi_stop) and ("uart" in low or "không đồng bộ" in low or "ký tự" in low):
        st_b = int(m_vi_start.group(1)) if m_vi_start else 1
        d_b = int(m_vi_data.group(1))
        p_b = 0 if m_no_par else (int(m_vi_par.group(1)) if m_vi_par else (1 if re.search(r"chẵn\s+lẻ|parity", low) else 0))
        sp_b = _f(m_vi_stop.group(1)) if m_vi_stop else 1.0
        state["bits_per_byte"] = (float(st_b + d_b + p_b + sp_b), "bits")
        state["uart_data_bits"] = (float(d_b), "bits")
        if "frame_bytes" not in state and not re.search(r"\d+\s*byte\b", low):
            # Câu hỏi cấu tạo 1 ký tự UART -> không để "2 bit kết thúc" bị hiểu nhầm thành mào đầu khung N_oh = 2
            state.pop("N_oh", None)
            state["uart_char_query"] = (1.0, "count")
    elif m_bpb:
        state["bits_per_byte"] = (float(int(m_bpb.group(1))), "bits")
        state["uart_data_bits"] = (8.0, "bits")
    elif m_no_par and ("uart" in low or "modbus" in low):
        sp_b = _f(m_vi_stop.group(1)) if m_vi_stop else 1.0
        state["bits_per_byte"] = (float(9.0 + sp_b), "bits")
        state["uart_data_bits"] = (8.0, "bits")
    elif "uart" in low or ("profibus" in low and "byte" in low) or ("modbus" in low and "rtu" in low):
        state["bits_per_byte"] = (11.0, "bits")
        state["uart_data_bits"] = (8.0, "bits")

    # Phần nhồi bit CAN (nhồi bit dài L_stuff + phần còn lại dài N_un_stuffed)
    m_stf = re.search(rf"nhồi\s+bit\s+(?:dài\s+)?({_NUM_PAT})\s*bit\b", low)
    m_unstf = re.search(rf"(?:phần\s+)?còn\s+lại(?:\s+của\s+khung)?[^.\n]{{0,35}}?(?:dài\s+)?({_NUM_PAT})\s*bit\b", low)
    if m_stf:
        state["L_stuff"] = (_f(m_stf.group(1)), "bits")
        if m_unstf:
            state["N_unstuffed"] = (_f(m_unstf.group(1)), "bits")

    # Tổng chiều dài khung (n = ... bit, Slot Time = ... bit hoặc gói X byte)
    if "L_stuff" not in state:
        m_ntot_bit = re.search(
            rf"(?:chiều\s+dài\s+(?:tổng\s+cộng|khung|bức\s+điện)?[^.\n]{{0,20}}?\bn\s*=|mỗi\s+khung\s+có\s+chiều\s+dài\s+(?:tổng\s+cộng\s+)?|(?:slot\s*time|thời\s+gian\s+khe|khe\s+thời\s+gian|kích\s+thước\s+khung\s+tối\s+thiểu[^.\n]{{0,22}}?\bl_?min\s*=|\bl_?min\s*=)\s*(?:=|bằng|là)?\s*|\bn\s*=)\s*({_NUM_PAT})\s*bit\b",
            s,
            re.IGNORECASE,
        )
        if m_ntot_bit:
            state["N_total"] = (_f(m_ntot_bit.group(1)), "bits")
        else:
            m_pkt = re.search(
                rf"(?:gói\s*tin|bức\s+điện|khung(?:\s+(?:dữ\s+liệu|thông\s+báo|yêu\s+cầu|trả\s+lời|truyền))?)\s+(?:có\s+)?(?:chiều\s+dài|kích\s+thước|tổng\s+cộng|dài)\s*({_NUM_PAT})\s*(byte|bit)\b(?!\s*/)",
                low,
            ) or re.search(
                rf"(?:gói\s*tin|bức\s+điện|khung(?:\s+(?:dữ\s+liệu|thông\s+báo|yêu\s+cầu|trả\s+lời|truyền))?)\s*({_NUM_PAT})\s*(byte|bit)\b(?!\s*/)",
                low,
            )
            if m_pkt:
                raw_v = _f(m_pkt.group(1))
                if m_pkt.group(2) == "byte":
                    state["frame_bytes"] = (raw_v, "bytes")
                else:
                    state["N_total"] = (raw_v, "bits")
            elif "N_data" not in state and "N_oh" not in state:
                m_plain_by = re.search(rf"({_NUM_PAT})\s*byte\b", low)
                if m_plain_by and "dữ liệu" not in m_plain_by.group(0):
                    state["frame_bytes"] = (_f(m_plain_by.group(1)), "bytes")

    # Số khung truyền liên tiếp k_frames (vd "truyền liên tiếp 10 khung", "gửi 5 khung")
    m_kf = re.search(r"(?:truyền|gửi|liên\s+tiếp)\s*(?:xong\s*)?(\d+)\s*(?:khung|bức\s+điện|gói)\b", low) or re.search(
        r"\b(\d+)\s*khung\s+như\s+vậy\b", low
    )
    if m_kf:
        state["k_frames"] = (float(int(m_kf.group(1))), "count")

    # 3. Xác suất lỗi bit p / BER / R_err
    m_p_sci = re.search(r"\bp\s*=\s*(?:(\d+(?:[.,]\d+)?)\s*(?:[*×x]\s*)?)?10\s*\^\s*\{?\s*([\-\+]?\d+)\s*\}?", s, re.IGNORECASE)
    m_p_dec = re.search(r"\bp\s*=\s*(0[.,]\d+)\b", s, re.IGNORECASE)
    if m_p_sci:
        coef = _f(m_p_sci.group(1)) if m_p_sci.group(1) else 1.0
        state["p"] = (coef * (10.0 ** int(m_p_sci.group(2))), "ratio")
    elif m_p_dec:
        state["p"] = (_f(m_p_dec.group(1)), "ratio")

    m_rerr = re.search(r"\bR\s*=\s*(?:(\d+(?:[.,]\d+)?)\s*(?:[*×x]\s*)?)?10\s*\^\s*\{?\s*([\-\+]?\d+)\s*\}?", s)
    if m_rerr:
        coef = _f(m_rerr.group(1)) if m_rerr.group(1) else 1.0
        state["R_err"] = (coef * (10.0 ** int(m_rerr.group(2))), "ratio")

    # 4. Băng thông H (hỗ trợ 2 băng thông H1, H2 khi đề đổi băng thông) & SNR_dB & suy hao tuyến cáp
    bw_vals: list[float] = []
    for m_bw in re.finditer(rf"({_NUM_PAT})\s*(ghz|mhz|khz|hz)\b", s, re.IGNORECASE):
        u_info = UNIT_DIM_SCALE.get(m_bw.group(2).lower())
        if u_info:
            hv = _f(m_bw.group(1)) * u_info[1]
            if hv > 0 and not any(abs(hv - x) / max(abs(x), 1e-12) < 1e-6 for x in bw_vals):
                bw_vals.append(hv)
    if bw_vals:
        state["H"] = (bw_vals[0], "freq")
        if len(bw_vals) >= 2:
            state["H1"] = (bw_vals[0], "freq")
            state["H2"] = (bw_vals[1], "freq")

    m_alpha = re.search(rf"({_NUM_PAT})\s*db\s*/\s*(?:(\d+(?:[.,]\d+)?)\s*)?(km|m)\b", s, re.IGNORECASE)
    if m_alpha:
        alpha = _f(m_alpha.group(1))
        ref_n = _f(m_alpha.group(2)) if m_alpha.group(2) else 1.0
        ref_m = ref_n * (1000.0 if m_alpha.group(3).lower() == "km" else 1.0)
        if ref_m > 0:
            state["alpha_db_per_m"] = (alpha / ref_m, "db_per_m")

    # Chiều dài cáp l (tránh bắt phần "/100 m") — hỗ trợ 2 đoạn (l1, l2)
    s_no_alpha = (s[: m_alpha.start()] + " " + s[m_alpha.end() :]) if m_alpha else s
    len_vals: list[float] = []
    for m_len in re.finditer(rf"({_NUM_PAT})\s*(km|m)\b(?!\s*/)", s_no_alpha, re.IGNORECASE):
        l_scale = 1000.0 if m_len.group(2).lower() == "km" else 1.0
        lv = _f(m_len.group(1)) * l_scale
        if not any(abs(lv - x) / max(abs(x), 1e-12) < 1e-6 for x in len_vals):
            len_vals.append(lv)
    if len_vals:
        state["l"] = (len_vals[0], "length")
        if len(len_vals) >= 2:
            state["l1"] = (len_vals[0], "length")
            state["l2"] = (len_vals[1], "length")

    m_snr_rx = re.search(
        r"(?:còn(?:\s+lại)?|tại\s+đầu\s+thu)[^.\n]{0,24}?\bsnr\s*(?:=|là|bằng)\s*(-?\d+(?:[.,]\d+)?)\s*db\b"
        r"|\bsnr\s+(?:tại\s+đầu\s+thu|đầu\s+thu|còn\s+lại)\s*(?:=|là|bằng)\s*(-?\d+(?:[.,]\d+)?)\s*db\b",
        low,
    )
    m_snr_tx = re.search(rf"(?:mức\s+)?({_NUM_PAT})\s*db\s*ban\s*đầu", low)
    m_dsnr = re.search(rf"(?:snr|tỷ\s+số\s+tín\s+hiệu)[^.\n]{{0,24}}?giảm\s+(?:mất\s+)?({_NUM_PAT})\s*db\b", low)
    m_snr_any = re.search(rf"(?:snr\.?|s/n|tỷ\s+số\s+tín\s+hiệu)[^0-9\-]{{0,12}}(-?\d+(?:[.,]\d+)?)\s*db\b", low)
    if m_snr_rx:
        snr_v = m_snr_rx.group(1) or m_snr_rx.group(2)
        state["SNR_dB"] = (float(snr_v.replace(",", ".")), "db")
    elif m_snr_tx:
        state["SNR_tx_dB"] = (_f(m_snr_tx.group(1)), "db")
        if m_dsnr:
            state["delta_snr_dB"] = (_f(m_dsnr.group(1)), "db")
    elif m_snr_any and not m_alpha:
        state["SNR_dB"] = (float(m_snr_any.group(1).replace(",", ".")), "db")
    elif not m_alpha:
        m_db = re.search(rf"(-?\d+(?:[.,]\d+)?)\s*db\b", low)
        if m_db:
            state["SNR_dB"] = (float(m_db.group(1).replace(",", ".")), "db")

    # 4b. Công suất tín hiệu P_signal & công suất nhiễu P_noise (W, mW, µW, kW, dBm)
    m_ps = re.search(
        rf"(?:công\s+suất\s+tín\s+hiệu[^0-9\-]{{0,20}}|\bP_?s\s*=|\bS\s*=)\s*({_NUM_PAT})\s*(kw|mw|µw|μw|uw|dbm|w)\b",
        s,
        re.IGNORECASE,
    )
    if m_ps:
        pw_s = _to_power_watts(_f(m_ps.group(1)), m_ps.group(2))
        if pw_s is not None and pw_s > 0:
            state["P_signal"] = (pw_s, "power")
    m_pn = re.search(
        rf"(?:công\s+suất\s+nhiễu[^0-9\-]{{0,20}}|\bP_?n\s*=|\bN\s*=)\s*({_NUM_PAT})\s*(kw|mw|µw|μw|uw|dbm|w)\b",
        s,
        re.IGNORECASE,
    )
    if m_pn:
        pw_n = _to_power_watts(_f(m_pn.group(1)), m_pn.group(2))
        if pw_n is not None and pw_n > 0:
            state["P_noise"] = (pw_n, "power")

    # 5. Vận tốc lan truyền v_p & hệ số lan truyền
    m_vp = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:[*×x]\s*10\^?\s*([+-]?\d+)|e([+-]?\d+))\s*m\s*/\s*s\b", s, re.IGNORECASE)
    if m_vp:
        state["v_p"] = (_f(m_vp.group(1)) * (10.0 ** int(m_vp.group(2) or m_vp.group(3))), "speed")
    elif "l" in state and re.search(r"lan\s+truyền|cáp|csma", low):
        m_eps = re.search(rf"(?:epsilon|ε|điện\s+môi)\s*(?:=|≈|bằng|là)?\s*({_NUM_PAT})", low)
        if m_eps:
            eps_v = _f(m_eps.group(1))
            state["v_p"] = (2e8 if abs(eps_v - 2.3) <= 0.05 else 3e8 / math.sqrt(eps_v), "speed")
        else:
            state["v_p"] = (2e8, "speed")

    m_mult_tb = re.search(rf"(?:bằng|bang)(?:\s+đúng)?\s+({_NUM_PAT})\s*lần\s*(?:chu\s+kỳ|thời\s+gian)\s*(?:1\s*)?bit", low)
    if m_mult_tb:
        state["k_mult_tb"] = (_f(m_mult_tb.group(1)), "count")

    # 6. Hamming / AS-i / Master-Slave Scan Cycle / RS-485
    m_hd = re.search(r"(?:d_?min|khoảng\s+cách\s+hamming|\bhd\b)\s*(?:=|bằng|là|:)?\s*(\d+)", low)
    if m_hd:
        state["d_min"] = (float(int(m_hd.group(1))), "count")

    # Trích số trạm tớ N_slave cho mọi bus Master-Slave (PROFIBUS-DP, Modbus, AS-i, ...)
    m_sl_gen = re.search(r"(?:n_?slave\s*=\s*|gồm\s+(?:1\s+trạm\s+chủ\s+và\s+)?|có\s+)?(\d+)\s*(?:trạm\s*tớ|slave)\b", low)
    if re.search(r"\bas-?i\b", low) and "chu kỳ" in low:
        m_sl_asi = m_sl_gen or re.search(r"(?:có\s+)?(\d+)\s*thiết\s*bị\b", low)
        if m_sl_asi:
            n_asi = int(m_sl_asi.group(1))
            state["N_slave"] = (float(n_asi), "count")
            m_asi_us = re.search(rf"({_NUM_PAT})\s*(?:µs|μs|us)\b", s, re.IGNORECASE)
            if m_asi_us:
                state["asi_slot_time"] = (_f(m_asi_us.group(1)) * 1e-6, "time")
                state["asi_add_k"] = (1.0 if re.search(r"n_?slave\s*\+\s*1|\bn\s*\+\s*1", low) else 2.0, "count")
            else:
                # Chuẩn giáo trình Hoàng Minh Sơn (2006) Tr. 225-226: 150 µs/khe, chuẩn (N+2), v2.1 mở rộng >31 slave (N+4)
                state["asi_slot_time"] = (150e-6, "time")
                is_v21_ext = bool(re.search(r"v\s*2[.,]1|mở\s+rộng", low))
                if re.search(r"n_?slave\s*\+\s*1|\bn\s*\+\s*1", low):
                    state["asi_add_k"] = (1.0, "count")
                elif is_v21_ext and n_asi > 31:
                    state["asi_add_k"] = (4.0, "count")
                else:
                    state["asi_add_k"] = (2.0, "count")
    elif m_sl_gen:
        state["N_slave"] = (float(int(m_sl_gen.group(1))), "count")

    # Ngưỡng / trần chu kỳ tối đa (vd "trần chu kỳ tối đa 10 ms", "so với trần 10 ms") để tính thời gian dự trữ còn lại
    m_tlim = re.search(
        rf"(?:trần(?:\s+chu\s+kỳ(?:\s+tối\s+đa)?)?|giới\s+hạn(?:\s+chu\s+kỳ)?(?:\s+tối\s+đa)?|ngưỡng(?:\s+tối\s+đa)?|so\s+với\s+(?:mức\s+)?trần)[^.\n]{{0,18}}?({_NUM_PAT})\s*(ns|µs|μs|us|ms|s)\b",
        s,
        re.IGNORECASE,
    )
    if m_tlim:
        u_lim = UNIT_DIM_SCALE.get(m_tlim.group(2).lower())
        if u_lim:
            lim_v = _f(m_tlim.group(1)) * u_lim[1]
            if lim_v > 0:
                state["T_limit"] = (lim_v, "time")

    # Token Passing: T_TR (thời gian quay vòng đích) & T_RR (thời gian quay vòng thực tế) -> T_TH = T_TR - T_RR
    m_ttr = re.search(rf"(?:\bt_?tr\b|quay\s+vòng\s+đích)[^0-9]{{0,12}}({_NUM_PAT})\s*(ns|µs|μs|us|ms|s)\b", low)
    m_trr = re.search(rf"(?:\bt_?rr\b|quay\s+vòng\s+thực\s+tế)[^0-9]{{0,12}}({_NUM_PAT})\s*(ns|µs|μs|us|ms|s)\b", low)
    if m_ttr and m_trr:
        u_tr = UNIT_DIM_SCALE.get(m_ttr.group(2).lower())
        u_rr = UNIT_DIM_SCALE.get(m_trr.group(2).lower())
        if u_tr and u_rr:
            state["T_TR"] = (_f(m_ttr.group(1)) * u_tr[1], "time")
            state["T_RR"] = (_f(m_trr.group(1)) * u_rr[1], "time")

    # Các thời gian thành phần trên mỗi trạm tớ (T_tx, T_SDI, T_ID, T_wait, T_resp, T_proc, T_poll...)
    if "asi_add_k" not in state and ("N_slave" in state or re.search(r"chu\s+kỳ\s+quét|lượt\s+hỏi|mỗi\s+trạm\s*tớ|tần\s+số\s+cập\s+nhật", low)):
        t_comp_map: list[tuple[str, float]] = []
        for m_tc in re.finditer(
            rf"\bT_?([A-Za-z][A-Za-z0-9]{{0,7}})\s*(?:=|≈|bằng|là)\s*({_NUM_PAT})\s*(ns|µs|μs|us|ms|s)\b",
            s,
            re.IGNORECASE,
        ):
            t_tag = m_tc.group(1).lower()
            if t_tag in ("b", "bit", "s", "prop", "cycle", "tr", "rr", "th"):
                continue
            u_tc = UNIT_DIM_SCALE.get(m_tc.group(3).lower())
            if u_tc:
                tv = _f(m_tc.group(2)) * u_tc[1]
                if tv > 0:
                    t_comp_map.append((t_tag, tv))
        t_comp_vals = [v for _, v in t_comp_map]
        # Phát hiện kịch bản thay đổi 1 thành phần (vd "T_tx giảm xuống còn 0,22 ms" -> tính đồng thời T_1, T_2)
        m_tx_new = re.search(
            rf"\b[Tt]_([A-Za-z][A-Za-z0-9]{{0,7}})[^.\n]{{0,24}}?(?:giảm(?:\s+xuống)?\s+còn|tăng(?:\s+lên)?\s+(?:thành\s+)?|đổi\s+thành)\s*({_NUM_PAT})\s*(ns|µs|μs|us|ms|s)\b",
            s,
        )
        if m_tx_new and len(t_comp_map) >= 2:
            chg_tag = m_tx_new.group(1).lower()
            u_new = UNIT_DIM_SCALE.get(m_tx_new.group(3).lower())
            old_match = [v for tg, v in t_comp_map if tg == chg_tag]
            if u_new and old_match:
                v_new = _f(m_tx_new.group(2)) * u_new[1]
                s1 = sum(t_comp_vals)
                s2 = s1 - old_match[0] + v_new
                if s1 > 0 and s2 > 0:
                    state["slave_time_sum_1"] = (s1, "time")
                    state["slave_time_sum_2"] = (s2, "time")
        if "slave_time_sum_1" not in state:
            if len(t_comp_vals) >= 2:
                state["slave_time_sum"] = (sum(t_comp_vals), "time")
            elif len(t_comp_vals) == 1 and "N_slave" in state and "chu kỳ" in low:
                state["slave_time_sum"] = (t_comp_vals[0], "time")
            elif not t_comp_vals and "N_slave" in state and "R" in state and "bits_per_byte" in state:
                # Quét Master/Slave UART: tổng số ký tự hỏi + đáp mỗi lượt + thời gian trễ turnaround/xử lý
                char_hits = [
                    _f(m_ch.group(1))
                    for m_ch in re.finditer(
                        rf"(?:hỏi|đáp|yêu\s+cầu|trả\s+lời|bức\s+điện|khung)[^.\n,]{{0,24}}?dài\s*({_NUM_PAT})\s*(?:ký\s*tự|byte)\b",
                        low,
                    )
                ]
                if char_hits:
                    state["chars_per_slave"] = (sum(char_hits), "count")
                    m_turn = re.search(
                        rf"(?:turnaround|chuyển\s+chiều|xử\s+lý|trễ|rỗi)[^.\n]{{0,45}}?({_NUM_PAT})\s*(ns|µs|μs|us|ms|s)\b",
                        s,
                        re.IGNORECASE,
                    )
                    if m_turn:
                        u_tn = UNIT_DIM_SCALE.get(m_turn.group(2).lower())
                        if u_tn:
                            state["T_turnaround"] = (_f(m_turn.group(1)) * u_tn[1], "time")
            elif not t_comp_vals and re.search(r"tần\s+số\s+(?:cập\s+nhật|quét)", low):
                m_tcyc = re.search(rf"(?:chu\s+kỳ(?:\s+quét)?|\bT\b)\s*(?:=|≈|bằng|là)?\s*({_NUM_PAT})\s*(ns|µs|μs|us|ms|s)\b", s, re.IGNORECASE)
                if m_tcyc:
                    u_cy = UNIT_DIM_SCALE.get(m_tcyc.group(2).lower())
                    if u_cy:
                        cy_v = _f(m_tcyc.group(1)) * u_cy[1]
                        if cy_v > 0:
                            state["T_cycle_in"] = (cy_v, "time")
    if re.search(r"rs-?485|tải\s+đơn\s+vị|\bul\b", low):
        m_ul = re.search(r"1\s*/\s*(\d+)\s*(?:ul\b|tải\s+đơn\s+vị)", low)
        if m_ul:
            state["ul_denom"] = (float(int(m_ul.group(1))), "count")
        has_3rd_resistor = bool(re.search(r"thứ\s+ba|mắc\s+thêm\s+(?:một\s+|1\s+)?điện\s+trở|3\s*điện\s+trở", low))
        m_rtm = re.search(rf"(?:hai\s+điện\s+trở|R_?1\s*=\s*R_?2\s*=)[^.\n]{{0,25}}?({_NUM_PAT})\s*(?:ω|Ω|ohm\b)", s, re.IGNORECASE)
        if m_rtm and not has_3rd_resistor:
            state["R_term"] = (_f(m_rtm.group(1)), "ohm")
        m_vod = re.search(rf"(?:v_?od|điện\s+áp\s+(?:chênh\s+lệch|đầu\s+ra)[^.\n]{{0,24}}?)\s*(?:=|bằng|là)?\s*({_NUM_PAT})\s*(mv|v)\b", low)
        if m_vod:
            v_sc = 1e-3 if m_vod.group(2).lower() == "mv" else 1.0
            state["V_OD"] = (_f(m_vod.group(1)) * v_sc, "volt")

    return state


def propagate_dag(init_state: dict[str, tuple[float, str]], low_stem: str = "") -> dict[str, tuple[float, str]]:
    """Lan truyền điểm bất động qua 25+ phương trình nguyên tử SI; trả riêng các biến suy diễn mới."""
    st = dict(init_state)
    derived: dict[str, tuple[float, str]] = {}

    def _put(name: str, val: float, dim: str) -> None:
        if name not in st and math.isfinite(val):
            st[name] = (float(val), dim)
            derived[name] = (float(val), dim)

    for _ in range(6):
        prev_n = len(st)

        # Baud -> Bit rate R (hỗ trợ Manchester / PROFIBUS-PA / MBP / Foundation Fieldbus H1)
        is_manchester = any(k in low_stem for k in ("manchester", "profibus-pa", "profibus pa", "mbp", "foundation fieldbus h1"))
        if "R_baud" in st and "R" not in st:
            bps = math.log2(st["M"][0]) if ("M" in st and st["M"][0] >= 2.0) else (0.5 if is_manchester else 1.0)
            _put("R", st["R_baud"][0] * bps, "rate")
        if "R" in st and "R_baud" not in st and is_manchester and "M" not in st:
            _put("R_baud", st["R"][0] * 2.0, "baud")
        if "R" in st and "R_baud" not in st and "M" in st and st["M"][0] >= 2.0:
            _put("R_baud", st["R"][0] / math.log2(st["M"][0]), "baud")

        # Khung dữ liệu + mào đầu -> N_total
        if "data_bytes" in st and "oh_bytes" in st:
            bpb = st["bits_per_byte"][0] if "bits_per_byte" in st else 8.0
            _put("N_total", (st["data_bytes"][0] + st["oh_bytes"][0]) * bpb, "bits")
            _put("N_data_useful", st["data_bytes"][0] * 8.0, "bits")
        elif "frame_bytes" in st:
            bpb = st["bits_per_byte"][0] if "bits_per_byte" in st else 8.0
            _put("N_total", st["frame_bytes"][0] * bpb, "bits")
            if "uart_data_bits" in st and "N_data" not in st:
                _put("N_data", st["frame_bytes"][0] * st["uart_data_bits"][0], "bits")

        if "L_stuff" in st:
            l_stf = st["L_stuff"][0]
            n_unst = st["N_unstuffed"][0] if "N_unstuffed" in st else 0.0
            _put("N_total", l_stf + float((int(round(l_stf)) - 1) // 4) + n_unst, "bits")

        if "N_data" in st and "N_oh" in st:
            _put("N_total", st["N_data"][0] + st["N_oh"][0], "bits")

        if "uart_char_query" in st and "bits_per_byte" in st:
            _put("N_uart_char", st["bits_per_byte"][0], "bits")

        # Khung CAN 2.0A / 2.0B chuẩn khi đề cho data_bytes (0..8) mà không ghi N_oh/N_total/L_stuff riêng
        if (
            re.search(r"\bcan\b", low_stem)
            and "data_bytes" in st
            and "N_total" not in st
            and "N_oh" not in st
            and "L_stuff" not in st
        ):
            d_can = int(round(st["data_bytes"][0]))
            if 0 <= d_can <= 8:
                is_ext_can = bool(re.search(r"2[.,]0b|mở\s+rộng|29\s*bit", low_stem))
                no_stf = bool(re.search(r"(?:không|chưa)\s+tính\s+bit\s+nhồi", low_stem))
                worst_stf = bool(re.search(r"xấu\s+nhất|tối\s+đa\s+bit\s+nhồi|có\s+tính\s+bit\s+nhồi", low_stem)) and not no_stf
                has_explicit_ifs = bool(re.search(r"(?:có|gồm|tính(?:\s+cả)?)\s*(?:3\s*bit\s*)?ifs\b", low_stem))
                no_ifs = bool(re.search(r"(?:không|chưa)\s+tính[^.,;\)\n]{0,25}ifs\b", low_stem))
                inc_ifs = True if has_explicit_ifs else (not no_ifs)
                base_can = (64 if is_ext_can else 44) + 8 * d_can
                zone_can = (54 if is_ext_can else 34) + 8 * d_can
                stf_bits = ((zone_can - 1) // 4) if worst_stf else 0
                ifs_bits = 3 if inc_ifs else 0
                if worst_stf:
                    _put("N_can_stuff", float(stf_bits), "bits")
                _put("N_total", float(base_can + stf_bits + ifs_bits), "bits")

        if "N_total" in st and "idle_sync_bits" in st:
            _put("N_total_with_idle", st["N_total"][0] + st["idle_sync_bits"][0], "bits")

        # Hiệu suất & thông lượng & thời gian truyền khung
        if (
            "uart_data_bits" in st
            and "bits_per_byte" in st
            and "hiệu suất" in low_stem
            and not ("data_bytes" in st and "oh_bytes" in st)
        ):
            if st["bits_per_byte"][0] > 0:
                _put("eta_uart", st["uart_data_bits"][0] / st["bits_per_byte"][0], "ratio")

        n_use = st.get("N_data_useful", st.get("N_data"))
        if n_use is not None and "N_total" in st and st["N_total"][0] > 0:
            if "p" in st:
                _put("eta_ber", (n_use[0] * ((1.0 - st["p"][0]) ** st["N_total"][0])) / st["N_total"][0], "ratio")
            _put("eta", n_use[0] / st["N_total"][0], "ratio")
            if 0.0 < n_use[0] < st["N_total"][0]:
                _put("overhead_ratio", (st["N_total"][0] - n_use[0]) / st["N_total"][0], "ratio")
        elif "N_oh" in st and "N_total" in st and st["N_total"][0] > 0 and 0.0 < st["N_oh"][0] < st["N_total"][0]:
            _put("overhead_ratio", st["N_oh"][0] / st["N_total"][0], "ratio")

        if "eta" in st and "R" in st:
            _put("R_eff", st["eta"][0] * st["R"][0], "rate")
        if "eta_ber" in st and "R" in st:
            _put("R_eff_ber", st["eta_ber"][0] * st["R"][0], "rate")

        if "R1" in st and "R2" in st and "N_total" in st and st["R1"][0] > 0 and st["R2"][0] > 0:
            t1_val = st["N_total"][0] / st["R1"][0]
            t2_val = st["N_total"][0] / st["R2"][0]
            _put("T_1", t1_val, "time")
            _put("T_2", t2_val, "time")
            _put("delta_T", abs(t1_val - t2_val), "time")
            _put("ratio_T", t1_val / t2_val, "ratio")
        if "f_step" in st and "bits_per_step" in st and "R" not in st:
            _put("R", st["f_step"][0] * st["bits_per_step"][0], "rate")
        if "T_bit" in st and "R" not in st and st["T_bit"][0] > 0:
            _put("R", 1.0 / st["T_bit"][0], "rate")
        if "R" in st and st["R"][0] > 0:
            _put("T_bit", 1.0 / st["R"][0], "time")
            if "N_total" in st:
                _put("T_frame", st["N_total"][0] / st["R"][0], "time")
            if "N_total_with_idle" in st:
                _put("T_frame_with_idle", st["N_total_with_idle"][0] / st["R"][0], "time")
            if "bits_per_byte" in st:
                t_char = st["bits_per_byte"][0] / st["R"][0]
                _put("T_char", t_char, "time")
                if "modbus" in low_stem:
                    _put("t_1_5", 1.5 * t_char if st["R"][0] <= 19200.0 else 7.5e-4, "time")
                    _put("t_3_5", 3.5 * t_char if st["R"][0] <= 19200.0 else 1.75e-3, "time")
        if "T_frame" in st and "k_frames" in st:
            _put("T_k_frames", st["k_frames"][0] * st["T_frame"][0], "time")
        if "T_frame_with_idle" in st and "k_frames" in st:
            _put("T_k_frames_with_idle", st["k_frames"][0] * st["T_frame_with_idle"][0], "time")

        # Suy hao cáp & công suất (S, N) & Shannon & Nyquist
        if "P_signal" in st and "P_noise" in st and st["P_noise"][0] > 0:
            _put("SNR_lin", st["P_signal"][0] / st["P_noise"][0], "unitless")
        if "alpha_db_per_m" in st and "l" in st:
            _put("loss_dB", st["alpha_db_per_m"][0] * st["l"][0], "db")
        if "SNR_tx_dB" in st and "delta_snr_dB" in st:
            _put("SNR_dB", st["SNR_tx_dB"][0] - st["delta_snr_dB"][0], "db")
        if "SNR_tx_dB" in st and "loss_dB" in st:
            _put("SNR_dB", st["SNR_tx_dB"][0] - st["loss_dB"][0], "db")
        if "SNR_dB" in st:
            _put("SNR_lin", 10.0 ** (st["SNR_dB"][0] / 10.0), "unitless")
        if "SNR_lin" in st and st["SNR_lin"][0] > 0:
            _put("SNR_dB", 10.0 * math.log10(st["SNR_lin"][0]), "db")
        if "H" in st and "SNR_lin" in st and "shannon" in low_stem:
            _put("C_shannon", st["H"][0] * math.log2(1.0 + max(0.0, st["SNR_lin"][0])), "rate")
        if "H2" in st and "SNR_lin" in st and "shannon" in low_stem:
            _put("C_shannon_2", st["H2"][0] * math.log2(1.0 + max(0.0, st["SNR_lin"][0])), "rate")
        if "C_shannon" in st and "N_total" in st and st["C_shannon"][0] > 0:
            _put("T_shannon_tx", st["N_total"][0] / st["C_shannon"][0], "time")
        # Nối chuỗi Shannon -> Nyquist: tìm số mức tín hiệu tối thiểu M (M = 2^k) đạt tốc độ >= C_shannon
        if "C_shannon" in st and "H" in st and "nyquist" in low_stem and st["H"][0] > 0:
            k_req = st["C_shannon"][0] / (2.0 * st["H"][0])
            if 0.0 < k_req <= 24.0:
                _put("M_nyquist_pow2", float(2 ** math.ceil(k_req - 1e-9)), "count")
                if not re.search(r"2\s*\^\s*k|lũy\s+thừa\s+của\s+2", low_stem):
                    _put("M_nyquist_exact", 2.0 ** k_req, "count")
        if "H" in st and "M" in st and "nyquist" in low_stem:
            c_nyq = 2.0 * st["H"][0] * math.log2(st["M"][0])
            _put("C_nyquist", c_nyq, "rate")
            if "R" not in st and "T_bit" not in st and c_nyq > 0:
                _put("T_bit", 1.0 / c_nyq, "time")
        if "C_nyquist" in st and "C_shannon" in st:
            _put("C_real_min", min(st["C_nyquist"][0], st["C_shannon"][0]), "rate")
        if "H2" in st and "M" in st and "nyquist" in low_stem:
            _put("C_nyquist_2", 2.0 * st["H2"][0] * math.log2(st["M"][0]), "rate")
        if "H" in st and "R" in st and "M" not in st and "nyquist" in low_stem and st["H"][0] > 0:
            exp_v = st["R"][0] / (2.0 * st["H"][0])
            if 0.0 < exp_v <= 24.0:
                _put("M_nyquist", 2.0 ** exp_v, "count")
                if abs(exp_v - round(exp_v)) > 1e-3:
                    _put("M_nyquist_pow2", float(2 ** math.ceil(exp_v - 1e-9)), "count")
        # Shannon ngược tìm SNR yêu cầu (tuyến tính & dB) từ R và băng thông H
        if "H" in st and "R" in st and "SNR_dB" not in st and "SNR_lin" not in st and "shannon" in low_stem and st["H"][0] > 0:
            ratio_ch = st["R"][0] / st["H"][0]
            if 0.0 < ratio_ch <= 30.0:
                sn_req = (2.0 ** ratio_ch) - 1.0
                if sn_req > 0:
                    _put("SNR_lin_req", sn_req, "unitless")
                    _put("SNR_dB_req", 10.0 * math.log10(sn_req), "db")
        # Nyquist / Shannon ngược tìm băng thông tối thiểu H_min
        if "R" in st and "M" in st and "H" not in st and "nyquist" in low_stem and st["M"][0] > 1.0:
            _put("H_min_nyquist", st["R"][0] / (2.0 * math.log2(st["M"][0])), "freq")
        if "R" in st and "SNR_lin" in st and "H" not in st and "shannon" in low_stem and st["SNR_lin"][0] > 0:
            _put("H_min_shannon", st["R"][0] / math.log2(1.0 + st["SNR_lin"][0]), "freq")

        # Lan truyền sóng & CSMA/CD & CSMA/CA
        vp_eff = st["v_p"][0] if "v_p" in st and st["v_p"][0] > 0 else 2e8
        if "l1" in st and "l2" in st and "v_p" in st and st["v_p"][0] > 0:
            tp1 = st["l1"][0] / st["v_p"][0]
            tp2 = st["l2"][0] / st["v_p"][0]
            _put("T_prop_1", tp1, "time")
            _put("T_prop_2", tp2, "time")
            _put("delta_T_prop", abs(tp1 - tp2), "time")
        wants_rtt = bool(re.search(r"khứ\s+hồi|2\s*[τt]_?(?:prop|s)|csma/cd|xung\s+đột", low_stem))
        if "v_p" in st and "l" in st and st["v_p"][0] > 0:
            tp_v = st["l"][0] / st["v_p"][0]
            _put("T_prop", tp_v, "time")
            if wants_rtt:
                _put("T_rtt", 2.0 * tp_v, "time")
        if "T_prop" in st and "T_bit" in st and st["T_bit"][0] > 0:
            _put("a_ts_tb", st["T_prop"][0] / st["T_bit"][0], "ratio")
            if wants_rtt:
                _put("ratio_2ts_tb", (2.0 * st["T_prop"][0]) / st["T_bit"][0], "ratio")
        if "v_p" in st and "R" in st and st["R"][0] > 0:
            _put("l_bit", st["v_p"][0] / st["R"][0], "length")
        if "l_bit" in st and "k_mult_tb" in st:
            _put("d_cable", st["l_bit"][0] * st["k_mult_tb"][0], "length")
        if "l" in st and "R" in st and "csma/cd" in low_stem and st["l"][0] > 0:
            n_min_val = 2.0 * (st["l"][0] / vp_eff) * st["R"][0]
            _put("n_min_csmacd", n_min_val, "bits")
            if st["R"][0] > 0:
                _put("T_min_csmacd", n_min_val / st["R"][0], "time")
        if "N_total" in st and "R" in st and "l" not in st and "csma/cd" in low_stem and st["R"][0] > 0:
            l_max_cd = (st["N_total"][0] * vp_eff) / (2.0 * st["R"][0])
            _put("l_max_csmacd", l_max_cd, "length")
            if vp_eff > 0:
                _put("T_prop_csmacd", l_max_cd / vp_eff, "time")
        if "N_total" in st and "l" in st and "R" not in st and "csma/cd" in low_stem and st["l"][0] > 0:
            _put("R_max_csmacd", (st["N_total"][0] * vp_eff) / (2.0 * st["l"][0]), "rate")
        if "l" in st and "csma/ca" in low_stem and st["l"][0] > 0:
            _put("R_max_csmaca", vp_eff / (2.0 * st["l"][0]), "rate")
        if "R" in st and "l" not in st and "csma/ca" in low_stem and st["R"][0] > 0:
            _put("l_max_csmaca", vp_eff / (2.0 * st["R"][0]), "length")

        # Hamming / AS-i / Token Passing / RS-485 / MTBF
        if "d_min" in st and st["d_min"][0] >= 2:
            dm = int(round(st["d_min"][0]))
            _put("e_d", float(dm - 1), "bits")
            _put("e_c", float((dm - 1) // 2), "bits")
        if "N_slave" in st and "asi_add_k" in st:
            asi_slot = st["asi_slot_time"][0] if "asi_slot_time" in st else 150e-6
            _put("T_asi_cycle", asi_slot * (st["N_slave"][0] + st["asi_add_k"][0]), "time")
        if "T_asi_cycle" in st and "T_limit" in st and st["T_limit"][0] > st["T_asi_cycle"][0]:
            _put("T_margin_asi", st["T_limit"][0] - st["T_asi_cycle"][0], "time")
        if "slave_time_sum_1" in st and "slave_time_sum_2" in st and "N_slave" in st and st["N_slave"][0] > 0:
            _put("T_scan_1", st["N_slave"][0] * st["slave_time_sum_1"][0], "time")
            _put("T_scan_2", st["N_slave"][0] * st["slave_time_sum_2"][0], "time")
        if "chars_per_slave" in st and "bits_per_byte" in st and "R" in st and st["R"][0] > 0:
            t_turn = st["T_turnaround"][0] if "T_turnaround" in st else 0.0
            _put("T_per_slave", (st["chars_per_slave"][0] * st["bits_per_byte"][0] / st["R"][0]) + t_turn, "time")
        if "slave_time_sum" in st:
            _put("T_per_slave", st["slave_time_sum"][0], "time")
        if "N_slave" in st and "T_per_slave" in st and st["N_slave"][0] > 0:
            _put("T_scan_cycle", st["N_slave"][0] * st["T_per_slave"][0], "time")
        if "T_scan_cycle" in st and "T_limit" in st and st["T_limit"][0] > st["T_scan_cycle"][0]:
            _put("T_margin_scan", st["T_limit"][0] - st["T_scan_cycle"][0], "time")
        if "T_TR" in st and "T_RR" in st and st["T_TR"][0] >= st["T_RR"][0]:
            _put("T_TH", st["T_TR"][0] - st["T_RR"][0], "time")
        if "T_scan_cycle" in st and st["T_scan_cycle"][0] > 0:
            _put("f_update", 1.0 / st["T_scan_cycle"][0], "freq")
        elif "T_asi_cycle" in st and st["T_asi_cycle"][0] > 0:
            _put("f_update", 1.0 / st["T_asi_cycle"][0], "freq")
        elif "T_cycle_in" in st and st["T_cycle_in"][0] > 0:
            _put("f_update", 1.0 / st["T_cycle_in"][0], "freq")
        if "N_total" in st and "R" in st and "R_err" in st and st["R"][0] > 0 and st["R_err"][0] > 0:
            _put("T_mtbf", st["N_total"][0] / (st["R"][0] * st["R_err"][0]), "time")
        if "ul_denom" in st:
            _put("N_max_rs485", 32.0 * st["ul_denom"][0], "count")
        if "R_term" in st:
            _put("R_term_eq", st["R_term"][0] / 2.0, "ohm")
        if "V_OD" in st and "R_term_eq" in st and st["R_term_eq"][0] > 0:
            _put("I_term", st["V_OD"][0] / st["R_term_eq"][0], "current")

        # Bảng tra xác định giáo trình 2006: PROFIBUS-DP cáp STP loại A (Bảng 4.1, Tr. 152) & DeviceNet (Tr. 191)
        if "profibus" in low_stem and "R" in st and "l" not in st and "l_max_profibus_a" not in st:
            r_pb = st["R"][0]
            pb_table = (
                (9.6e3, 1200.0),
                (19.2e3, 1200.0),
                (45.45e3, 1200.0),
                (93.75e3, 1200.0),
                (187.5e3, 1000.0),
                (500e3, 400.0),
                (1.5e6, 200.0),
                (3e6, 100.0),
                (6e6, 100.0),
                (12e6, 100.0),
            )
            for spd_bps, max_len_m in pb_table:
                if abs(r_pb - spd_bps) / spd_bps <= 0.02:
                    _put("l_max_profibus_a", max_len_m, "length")
                    break
        if "devicenet" in low_stem and "R" in st and "l" not in st and "l_max_devicenet" not in st:
            r_dn = st["R"][0]
            for spd_bps, max_len_m in ((125e3, 500.0), (250e3, 250.0), (500e3, 100.0)):
                if abs(r_dn - spd_bps) / spd_bps <= 0.02:
                    _put("l_max_devicenet", max_len_m, "length")
                    break

        if len(st) == prev_n:
            break

    return derived


def _dim_compatible(opt_dim: str, var_dim: str) -> bool:
    if opt_dim == var_dim:
        return True
    if opt_dim == "unitless" and var_dim in ("ratio", "count", "bits", "time", "rate", "length", "freq", "ohm", "db", "baud", "current", "volt"):
        return True
    return False


def match_dag_to_options(
    derived: dict[str, tuple[float, str]],
    options: dict[str, str],
    *,
    rel_tol: float = 0.015,
    stem_hint: str = "",
) -> dict[str, Any]:
    """Khớp đồng thời thứ nguyên & giá trị giữa các biến suy diễn DAG và từng phương án A..F."""
    if not derived or not options:
        return {"matched": False, "label": None, "vars_used": []}

    # Lọc các giá trị hợp lệ; đưa các biến tổ hợp/lá cuối (C_real_min, eta_ber, T_k_frames_with_idle...) lên trước để thắng khi trùng giá trị
    _dom_priority = {
        "C_real_min": 0,
        "eta_ber": 0,
        "R_eff_ber": 0,
        "T_k_frames_with_idle": 0,
        "T_frame_with_idle": 0,
        "M_nyquist_pow2": 0,
    }
    deriv_items = sorted(derived.items(), key=lambda kv: _dom_priority.get(kv[0], 1))
    cand_scores: list[tuple[float, str, list[str]]] = []

    # Xử lý câu hỏi có nhiều đại lượng giống nhau hoặc cùng thứ nguyên (vd bộ ba Modbus ms, ms, ms hoặc T_S vs T_B)
    for lbl, opt_txt in options.items():
        q_list = parse_quantities_with_labels(opt_txt)
        if not q_list:
            continue

        # Bỏ qua các số phụ chú thích quy đổi đơn vị tương đương nhau đứng ngay liền nhau (vd "10^6 giây (xấp xỉ 11,57 ngày)")
        filtered_q: list[tuple[float, str, str, str]] = []
        for q_val, q_dim, q_raw, q_tag in q_list:
            if (
                filtered_q
                and not q_tag
                and filtered_q[-1][1] == q_dim
                and q_dim != "unitless"
                and abs(q_val - filtered_q[-1][0]) / max(abs(filtered_q[-1][0]), 1e-12) <= 0.02
            ):
                continue
            filtered_q.append((q_val, q_dim, q_raw, q_tag))

        # Tránh bài nhiều đại lượng bị khớp trùng 1 biến DAG duy nhất; khớp các đại lượng có đơn vị tường minh TRƯỚC đại lượng không đơn vị
        used_vars: set[str] = set()
        used_names_by_idx: list[str] = [""] * len(filtered_q)
        errs: list[float] = []
        all_hit = True
        match_order = sorted(range(len(filtered_q)), key=lambda i: (1 if filtered_q[i][1] == "unitless" else 0, i))
        for qi in match_order:
            q_val, q_dim, _, q_tag = filtered_q[qi]
            allowed_for_tag = _OPT_VAR_TAG_TO_DAG.get(q_tag) if q_tag else None
            if allowed_for_tag is not None and not any(v in derived for v in allowed_for_tag):
                allowed_for_tag = None
            best_v: str | None = None
            best_e = float("inf")
            for v_name, (v_val, v_dim) in deriv_items:
                if v_name in used_vars or not _dim_compatible(q_dim, v_dim):
                    continue
                if allowed_for_tag is not None and v_name not in allowed_for_tag:
                    continue
                denom = max(abs(v_val), 1e-12)
                e = abs(q_val - v_val) / denom
                # Hỗ trợ tỷ lệ phần trăm ghi dạng 40% hoặc 0.40 không ký hiệu %
                if q_dim == "unitless" and v_dim == "ratio" and e > rel_tol:
                    e_pct = abs((q_val * 0.01) - v_val) / denom
                    if e_pct < e:
                        e = e_pct
                if e <= rel_tol and e < best_e:
                    best_e = e
                    best_v = v_name
            if best_v is None:
                all_hit = False
                break
            used_vars.add(best_v)
            used_names_by_idx[qi] = best_v
            errs.append(best_e)
        used_names = used_names_by_idx

        if all_hit and errs:
            cand_scores.append((max(errs), lbl, used_names))

    if len(cand_scores) == 1:
        mx_e, win_lbl, vars_u = cand_scores[0]
        return {"matched": True, "label": win_lbl, "rel_error": round(mx_e, 6), "vars_used": vars_u}

    if len(cand_scores) >= 2:
        # Khử bẫy trung gian: nếu 1 phương án khớp biến lá cuối chuỗi DAG (vd T_k_frames, T_frame, T_shannon_tx)
        # còn các phương án trùng khớp khác chỉ khớp biến tiền nhiệm ngay trước nó, ưu tiên biến lá cuối chuỗi.
        ancestors = {
            "T_k_frames_with_idle": {"T_k_frames", "T_frame_with_idle", "T_frame", "T_bit"},
            "T_frame_with_idle": {"T_frame", "T_bit"},
            "T_k_frames": {"T_frame", "T_bit"},
            "T_frame": {"T_bit"},
            "T_shannon_tx": {"C_shannon", "SNR_dB", "SNR_lin", "loss_dB"},
            "C_shannon": {"SNR_dB", "SNR_lin", "loss_dB"},
            "SNR_dB": {"loss_dB"},
            "R_eff": {"eta", "eta_uart"},
            "eta_ber": {"eta", "eta_uart"},
            "eta": {"eta_uart"},
            "R_eff_ber": {"R_eff", "eta_ber", "eta"},
            "d_cable": {"l_bit"},
            "M_nyquist_pow2": {"M_nyquist_exact", "M_nyquist"},
            "C_real_min": {"C_nyquist", "C_shannon"},
        }
        cand_scores.sort(key=lambda x: (x[0], x[1]))
        low_hint = _normalize_calc_text(stem_hint).lower()

        def _vars_strictly_dominate(c_vars: list[str], o_vars: list[str]) -> bool:
            if len(c_vars) != len(o_vars):
                return False
            strictly_better = False
            for cv, ov in zip(c_vars, o_vars):
                if cv == ov:
                    continue
                if ov in ancestors.get(cv, set()):
                    strictly_better = True
                else:
                    return False
            return strictly_better

        exact_cands = [c for c in cand_scores if c[0] <= 0.005 and any(v in ancestors for v in c[2])]
        if exact_cands and not re.search(r"\b(?:hỏi|tính)\s+[^\n]{0,20}(?:1|một|mỗi|từng)\s+khung", low_hint):
            dominators = [
                c for c in exact_cands
                if all(
                    (o[1] == c[1]) or _vars_strictly_dominate(c[2], o[2])
                    for o in cand_scores
                )
            ]
            if len(dominators) == 1:
                win_cand = dominators[0]
                return {"matched": True, "label": win_cand[1], "rel_error": round(win_cand[0], 6), "vars_used": win_cand[2]}
        # Khử bẫy hoán vị thứ tự ("A. 6 µs và 10 µs" vs "B. 10 µs và 6 µs" cho đề hỏi "... (T_S) và ... (T_B) lần lượt là?")
        close_multi = [c for c in cand_scores if c[0] <= 0.005 and len(c[2]) >= 2]
        if len(close_multi) >= 2 and low_hint:
            var_set = set(close_multi[0][2])
            if all(set(c[2]) == var_set for c in close_multi) and len({tuple(c[2]) for c in close_multi}) >= 2:
                # Lấy mệnh đề hỏi cuối cùng của thân câu hỏi (chứa 'lần lượt' / '?')
                q_tail = low_hint.rsplit(".", 1)[-1].strip() if "." in low_hint else low_hint
                if len(q_tail) < 12:
                    q_tail = low_hint
                pos_map: list[tuple[int, str]] = []
                for vn in var_set:
                    p_re = _STEM_VAR_ORDER_PATTERNS.get(vn)
                    if not p_re:
                        pos_map = []
                        break
                    m_pos = re.search(p_re, q_tail, re.IGNORECASE) or re.search(p_re, low_hint, re.IGNORECASE)
                    if not m_pos:
                        pos_map = []
                        break
                    pos_map.append((m_pos.start(), vn))
                if len(pos_map) == len(var_set) and len({p for p, _ in pos_map}) == len(var_set):
                    expected_seq = [vn for _, vn in sorted(pos_map)]
                    ord_hits = [c for c in close_multi if c[2] == expected_seq]
                    if len(ord_hits) == 1:
                        w_ord = ord_hits[0]
                        return {"matched": True, "label": w_ord[1], "rel_error": round(w_ord[0], 6), "vars_used": w_ord[2]}
        e0, e1 = cand_scores[0][0], cand_scores[1][0]
        if (e0 <= 5e-4 and e1 >= max(5e-4, 4.0 * e0)) or (e1 - e0 >= 0.002):
            return {"matched": True, "label": cand_scores[0][1], "rel_error": round(e0, 6), "vars_used": cand_scores[0][2]}

    return {"matched": False, "label": None, "vars_used": []}


def try_solve_via_formula_dag(stem: str, options: dict[str, str]) -> dict[str, Any] | None:
    """Giải tự động đề toán tổ hợp bằng Đồ thị Công thức SI (0B, < 2ms). Trả None nếu chưa đủ chắc chắn."""
    if not stem or not options or len(options) < 2:
        return None
    low = _normalize_calc_text(stem).lower()
    # Không áp dụng cho bài nội suy tuyến tính / tích hằng số đồ thị / chuỗi bit nhồi tường minh / VLSM (nhường bộ giải chuyên biệt)
    if re.search(r"nội\s+suy|(?:giảm|tăng|phụ\s+thuộc|quan\s+hệ)\s+tuyến\s+t[ií]nh|tích\s+[^.,;]{1,20}không\s+đổi|crc|đa\s+thức|sau\s+khi\s+nhồi|chèn\s+thêm\s+(?:một\s+|1\s+)?bit\s+0|vlsm|subnet", low):
        return None
    # Chống cướp câu hỏi lý thuyết/khái niệm dài (vd "nhận định nào sau đây ĐÚNG?" với 4 câu văn dài không có biểu thức "=")
    if re.search(r"(?:nhận\s+định|phát\s+biểu|khẳng\s+định|giải\s+thích)\s+nào\s+(?:sau\s+đây\s+)?(?:là\s+)?(?:đúng|sai|chính\s+xác)", low):
        avg_words = sum(len(_normalize_calc_text(v).split()) for v in options.values()) / max(1, len(options))
        if avg_words >= 12.0 and not all("=" in _normalize_calc_text(v) for v in options.values()):
            return None

    init_st = extract_problem_state(stem)
    if not init_st:
        return None
    derived = propagate_dag(init_st, low_stem=low)
    if not derived:
        return None

    m = match_dag_to_options(derived, options, rel_tol=0.015, stem_hint=stem)
    if not (m.get("matched") and m.get("label")):
        # Nhịp 2 cho đáp án làm tròn/xấp xỉ (tối đa 3.5%, hoặc 5.0% khi đề/đáp án có 'xấp xỉ/gần bằng/≈')
        # CHỈ chốt khi có DUY NHẤT 1 phương án khớp và MỌI phương án còn lại lệch ít nhất max(10%, 4x sai số của phương án thắng)
        full_low_hint = low + " " + " ".join(_normalize_calc_text(v).lower() for v in options.values())
        approx_tol = 0.05 if re.search(r"xấp\s+xỉ|gần\s+bằng|khoảng|≈|~", full_low_hint) else 0.035
        m_ap = match_dag_to_options(derived, options, rel_tol=approx_tol, stem_hint=stem)
        if m_ap.get("matched") and m_ap.get("label"):
            win_lbl = m_ap["label"]
            win_err = float(m_ap.get("rel_error") or 0.0)
            guard_tol = max(0.10, 4.0 * win_err)
            other_close = any(
                match_dag_to_options(derived, {k: v}, rel_tol=guard_tol, stem_hint=stem).get("matched")
                for k, v in options.items()
                if k != win_lbl
            )
            if not other_close:
                m = m_ap
    if not (m.get("matched") and m.get("label")):
        return None

    ans = m["label"]
    vars_u = m.get("vars_used") or []
    summary_parts = []
    for vn in vars_u:
        val, dim = derived[vn]
        summary_parts.append(f"{vn}={val:.6g} ({dim})")
    summary_str = ", ".join(summary_parts)
    reason = (
        f"Tính xác định 0B bằng Formula-DAG ({summary_str}) -> khớp phương án {ans} "
        f"({options[ans]}, sai số tương đối {m['rel_error']*100:.2f}%).\n"
        f"KET_LUAN: {ans}"
    )
    primary_val = derived[vars_u[0]][0] if len(vars_u) == 1 else [round(derived[vn][0], 6) for vn in vars_u]
    primary_unit = derived[vars_u[0]][1] if len(vars_u) == 1 else ""
    return {
        "answer": ans,
        "confidence": 1.0,
        "raw_output": reason,
        "reasoning": reason,
        "formula_id": "formula_dag_0b",
        "computed_value": primary_val,
        "computed_unit": primary_unit,
        "calc_trace": {
            "fast_deterministic_0b": True,
            "formula_id": "formula_dag_0b",
            "dag_inputs": {k: v[0] for k, v in init_st.items()},
            "dag_derived": {vn: derived[vn][0] for vn in vars_u},
            "option_match": m,
        },
        "status": "DEEP_CONFIRMED",
    }
