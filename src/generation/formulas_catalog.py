"""src/generation/formulas_catalog.py — Kho 28 công thức tính toán 0B + SymPy chuẩn giáo trình Hoàng Minh Sơn (2006)."""
from __future__ import annotations

import math
import re
from typing import Any, Callable

import sympy as sp

# ============================================================================
# BỘ QUY ĐỔI ĐƠN VỊ CHUẨN (CƠ SỞ: bit, bps, second, meter, hz, ohm)
# ============================================================================
UNIT_GROUPS: dict[str, dict[str, sp.Rational]] = {
    "data_size": {
        "bit": sp.Rational(1),
        "bits": sp.Rational(1),
        "b": sp.Rational(1),
        "byte": sp.Rational(8),
        "bytes": sp.Rational(8),
        "kbit": sp.Rational(1024),
        "kbits": sp.Rational(1024),
        "kb": sp.Rational(1024),
        "kib": sp.Rational(1024),
        "kbyte": sp.Rational(8 * 1024),
        "kbytes": sp.Rational(8 * 1024),
        "kibyte": sp.Rational(8 * 1024),
        "kibytes": sp.Rational(8 * 1024),
        "mbit": sp.Rational(1024**2),
        "mbits": sp.Rational(1024**2),
        "mb": sp.Rational(1024**2),
        "mib": sp.Rational(1024**2),
        "mbyte": sp.Rational(8 * 1024**2),
        "mbytes": sp.Rational(8 * 1024**2),
        "mibyte": sp.Rational(8 * 1024**2),
        "mibytes": sp.Rational(8 * 1024**2),
        "gbit": sp.Rational(1024**3),
        "gbits": sp.Rational(1024**3),
        "gb": sp.Rational(1024**3),
        "gib": sp.Rational(1024**3),
        "gbyte": sp.Rational(8 * 1024**3),
        "gbytes": sp.Rational(8 * 1024**3),
        "gibyte": sp.Rational(8 * 1024**3),
        "gibytes": sp.Rational(8 * 1024**3),
    },
    "data_rate": {
        "bps": sp.Rational(1),
        "b/s": sp.Rational(1),
        "kb/s": sp.Rational(1000),
        "mb/s": sp.Rational(10**6),
        "gb/s": sp.Rational(10**9),
        "bit/s": sp.Rational(1),
        "bits/s": sp.Rational(1),
        "baud": sp.Rational(1),
        "bd": sp.Rational(1),
        "kbit/s": sp.Rational(1000),
        "kbps": sp.Rational(1000),
        "kbd": sp.Rational(1000),
        "kbaud": sp.Rational(1000),
        "mbit/s": sp.Rational(10**6),
        "mbps": sp.Rational(10**6),
        "mbaud": sp.Rational(10**6),
        "gbit/s": sp.Rational(10**9),
        "gbps": sp.Rational(10**9),
        "byte/s": sp.Rational(8),
        "kbyte/s": sp.Rational(8000),
    },
    "time": {
        "ns": sp.Rational(1, 10**9),
        "us": sp.Rational(1, 10**6),
        "µs": sp.Rational(1, 10**6),
        "μs": sp.Rational(1, 10**6),
        "ms": sp.Rational(1, 1000),
        "s": sp.Rational(1),
        "sec": sp.Rational(1),
        "giây": sp.Rational(1),
        "min": sp.Rational(60),
        "phút": sp.Rational(60),
        "h": sp.Rational(3600),
        "giờ": sp.Rational(3600),
        "ngày": sp.Rational(86400),
        "năm": sp.Rational(31536000),
    },
    "length": {
        "mm": sp.Rational(1, 1000),
        "cm": sp.Rational(1, 100),
        "m": sp.Rational(1),
        "mét": sp.Rational(1),
        "km": sp.Rational(1000),
    },
    "frequency": {
        "hz": sp.Rational(1),
        "khz": sp.Rational(1000),
        "mhz": sp.Rational(10**6),
        "ghz": sp.Rational(10**9),
    },
    "resistance": {
        "ohm": sp.Rational(1),
        "ω": sp.Rational(1),
        "kohm": sp.Rational(1000),
        "kω": sp.Rational(1000),
        "megaohm": sp.Rational(10**6),
        "milliohm": sp.Rational(1, 1000),
    },
}


def _norm_unit(unit: str) -> str:
    raw = (unit or "").strip().replace("μ", "µ").replace("Ω", "Ω")
    raw_nospace = re.sub(r"\s+", "", raw)
    # Phân biệt hoa/thường cho Byte (B/kB/MB/GB) và Megaohm/milliohm (MΩ vs mΩ)
    case_map = {
        "B": "byte",
        "kB": "kbyte",
        "KB": "kbyte",
        "KiB": "kibyte",
        "MB": "mbyte",
        "MiB": "mibyte",
        "GB": "gbyte",
        "GiB": "gibyte",
        "MΩ": "megaohm",
        "Mohm": "megaohm",
        "MOhm": "megaohm",
        "mΩ": "milliohm",
        "mohm": "milliohm",
    }
    if raw_nospace in case_map:
        return case_map[raw_nospace]
    u = raw_nospace.lower()
    u = u.replace("ω", "ω").replace("ohms", "ohm")
    return u


def _to_float(val: Any) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip().replace(",", ".")
    # Hỗ trợ phân số ở đầu chuỗi như "1/4", "1/4 UL", "5/6" (không bắt nhầm "4.2 dB/100m")
    m_frac = re.match(r"^\s*(-?\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)(?:\s|$|[^0-9./])", s)
    if m_frac:
        return float(sp.Rational(m_frac.group(1)) / sp.Rational(m_frac.group(2)))
    m_num = re.match(r"^\s*(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)", s, re.IGNORECASE)
    if m_num:
        return float(m_num.group(1))
    return float(s)


def _to_int(val: Any) -> int:
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if not math.isfinite(val) or abs(val - round(val)) > 1e-6:
            raise ValueError(f"Giá trị không phải số nguyên hợp lệ: {val}")
        return int(round(val))
    s = str(val).strip().replace(",", ".")
    m = re.match(r"^\s*(-?\d+(?:\.\d+)?)", s)
    if not m:
        raise ValueError(f"Không thể chuyển sang int: {val!r}")
    fval = float(m.group(1))
    if not math.isfinite(fval) or abs(fval - round(fval)) > 1e-6:
        raise ValueError(f"Giá trị không phải số nguyên hợp lệ: {val!r}")
    return int(round(fval))


def _to_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val).strip().lower()
    if s in ("false", "0", "no", "n", "sai", "không", "tắt", "off", "none", "null", ""):
        return False
    if s in ("true", "1", "yes", "y", "đúng", "có", "bật", "on"):
        return True
    raise ValueError(f"Không thể chuyển sang bool: {val!r}")


def _to_base_unit(value: Any, default_unit: str, group: str) -> float:
    """Cho phép truyền số thuần (float/int) hoặc chuỗi có đơn vị như '187.5 kbit/s', '1.2 km'."""
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip().replace(",", ".")
    m = re.match(r"^\s*(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:/\d+)?)\s*([a-zA-ZµμΩω/]*)\s*$", s, re.IGNORECASE)
    if not m:
        return _to_float(s)
    num = _to_float(m.group(1))
    unit_raw = m.group(2).strip()
    if not unit_raw:
        unit_raw = default_unit
    uk = _norm_unit(unit_raw)
    tbl = UNIT_GROUPS[group]
    if uk in tbl:
        return float(sp.Float(num) * tbl[uk])
    return num


# ============================================================================
# 28 HÀM TÍNH TOÁN CHUẨN GIÁO TRÌNH (SYMPY + XÁC ĐỊNH 100%)
# ============================================================================

def calc_bit_rate_from_baud(baud_rate: Any, levels_M: Any) -> dict[str, Any]:
    rs = sp.Float(_to_base_unit(baud_rate, "baud", "data_rate"))
    m = sp.Float(_to_float(levels_M))
    rb = float(rs * sp.log(m, 2))
    return {"value": rb, "unit": "bit/s", "kbit_s": rb / 1e3, "mbit_s": rb / 1e6}


def calc_nyquist_capacity(bandwidth_hz: Any, levels_M: Any) -> dict[str, Any]:
    b = sp.Float(_to_base_unit(bandwidth_hz, "hz", "frequency"))
    m = sp.Float(_to_float(levels_M))
    c = float(2 * b * sp.log(m, 2))
    return {"value": c, "unit": "bit/s", "kbit_s": c / 1e3, "mbit_s": c / 1e6}


def calc_shannon_capacity(
    bandwidth_hz: Any,
    snr_db: Any = None,
    snr_linear: Any = None,
) -> dict[str, Any]:
    b = sp.Float(_to_base_unit(bandwidth_hz, "hz", "frequency"))
    if snr_linear is not None:
        sn = sp.Float(_to_float(snr_linear))
    elif snr_db is not None:
        sn = sp.Integer(10) ** (sp.Float(_to_float(snr_db)) / sp.Integer(10))
    else:
        raise ValueError("Cần cung cấp snr_db hoặc snr_linear.")
    c = float(b * sp.log(1 + sn, 2))
    return {"value": c, "unit": "bit/s", "kbit_s": c / 1e3, "mbit_s": c / 1e6, "snr_linear": float(sn)}


def calc_snr_db_to_linear(snr_db: Any = None, snr_linear: Any = None) -> dict[str, Any]:
    if snr_db is not None:
        lin = float(sp.Integer(10) ** (sp.Float(_to_float(snr_db)) / sp.Integer(10)))
        return {"value": lin, "unit": "linear", "snr_db": _to_float(snr_db), "snr_linear": lin}
    if snr_linear is not None:
        db = float(10 * sp.log(sp.Float(_to_float(snr_linear)), 10))
        return {"value": db, "unit": "dB", "snr_db": db, "snr_linear": _to_float(snr_linear)}
    raise ValueError("Cần cung cấp snr_db hoặc snr_linear.")


def calc_bit_duration(bit_rate_bps: Any) -> dict[str, Any]:
    rb = sp.Float(_to_base_unit(bit_rate_bps, "bps", "data_rate"))
    tb_s = float(sp.Integer(1) / rb)
    return {"value": tb_s * 1e6, "unit": "µs", "s": tb_s, "ms": tb_s * 1e3, "us": tb_s * 1e6}


def calc_bit_length_on_wire(bit_rate_bps: Any, propagation_speed: Any = 2e8) -> dict[str, Any]:
    rb = sp.Float(_to_base_unit(bit_rate_bps, "bps", "data_rate"))
    v = sp.Float(_to_float(propagation_speed))
    length_m = float(v / rb)
    return {"value": length_m, "unit": "m", "km": length_m / 1e3}


def calc_propagation_delay(
    distance_m: Any,
    propagation_speed: Any = 2e8,
    epsilon: Any = None,
) -> dict[str, Any]:
    d = sp.Float(_to_base_unit(distance_m, "m", "length"))
    if epsilon is not None:
        eps = _to_float(epsilon)
        # Theo giáo trình Hoàng Minh Sơn (2006), cáp cách điện Polyethylen (ε = 2.3) lấy v_s ≈ 2e8 m/s
        v = sp.Float(2e8) if abs(eps - 2.3) <= 0.05 else sp.Float(3e8) / sp.sqrt(sp.Float(eps))
    else:
        v = sp.Float(_to_float(propagation_speed))
    tau_s = float(d / v)
    return {"value": tau_s * 1e6, "unit": "µs", "s": tau_s, "ms": tau_s * 1e3, "us": tau_s * 1e6}


def calc_ts_tb_ratio(
    distance_m: Any,
    bit_rate_bps: Any,
    propagation_speed: Any = 2e8,
    epsilon: Any = None,
) -> dict[str, Any]:
    """Tỷ số giữa thời gian lan truyền toàn tuyến T_S và chu kỳ 1 bit T_B: a = T_S / T_B = (l / v_s) * R_b."""
    ts_res = calc_propagation_delay(distance_m, propagation_speed=propagation_speed, epsilon=epsilon)
    tb_res = calc_bit_duration(bit_rate_bps)
    ratio = float(sp.Float(ts_res["s"]) / sp.Float(tb_res["s"]))
    return {
        "value": ratio,
        "unit": "",
        "ts_us": ts_res["us"],
        "tb_us": tb_res["us"],
        "ratio": ratio,
    }


def calc_frame_tx_time(
    frame_bits: Any = None,
    bit_rate_bps: Any = None,
    num_bytes: Any = None,
    bits_per_byte: Any = None,
) -> dict[str, Any]:
    if bit_rate_bps is None:
        raise ValueError("Thiếu bit_rate_bps.")
    bpb = _to_float(bits_per_byte) if bits_per_byte is not None else 11.0
    if frame_bits is not None:
        if isinstance(frame_bits, str) and "byte" in frame_bits.lower() and bits_per_byte is not None:
            n_bits = sp.Float(_to_float(frame_bits)) * sp.Float(bpb)
        else:
            n_bits = sp.Float(_to_base_unit(frame_bits, "bit", "data_size"))
    elif num_bytes is not None:
        n_bits = sp.Float(_to_float(num_bytes)) * sp.Float(bpb)
    else:
        raise ValueError("Cần cung cấp frame_bits hoặc num_bytes.")
    rb = sp.Float(_to_base_unit(bit_rate_bps, "bps", "data_rate"))
    t_s = float(n_bits / rb)
    return {"value": t_s * 1e3, "unit": "ms", "s": t_s, "ms": t_s * 1e3, "us": t_s * 1e6}


def calc_uart_char_bits(data_bits: Any = 8, has_parity: Any = True, stop_bits: Any = 1) -> dict[str, Any]:
    total = 1 + _to_int(data_bits) + (1 if _to_bool(has_parity) else 0) + _to_float(stop_bits)
    val = int(total) if total == int(total) else total
    return {"value": val, "unit": "bit"}


def calc_modbus_rtu_t35_t15(
    baud_rate: Any,
    bits_per_char: Any = 11,
    target: str = "t35",
) -> dict[str, Any]:
    br = sp.Float(_to_base_unit(baud_rate, "bps", "data_rate"))
    bpc = sp.Integer(_to_int(bits_per_char))
    # Theo chuẩn Modbus RTU (Hoàng Minh Sơn, 2006): khi tốc độ > 19200 bit/s, cố định t1.5 = 750 µs và t3.5 = 1750 µs
    if float(br) > 19200.0:
        t15_ms = 0.75
        t35_ms = 1.75
    else:
        t15_ms = float(sp.Rational(3, 2) * bpc / br * 1000)
        t35_ms = float(sp.Rational(7, 2) * bpc / br * 1000)
    tgt = str(target or "t35").lower().replace(",", ".").replace("_", "").strip()
    is_t15 = ("1.5" in tgt) or (tgt in ("t15", "15"))
    chosen_ms = t15_ms if is_t15 else t35_ms
    return {
        "value": chosen_ms,
        "unit": "ms",
        "target": "t15" if is_t15 else "t35",
        "t35_ms": t35_ms,
        "t15_ms": t15_ms,
        "t35_us": t35_ms * 1000.0,
        "t15_us": t15_ms * 1000.0,
    }


def calc_frame_efficiency(
    data_bits: Any = None,
    overhead_bits: Any = None,
    bits_per_byte: Any = 8,
    data_bytes: Any = None,
    overhead_bytes: Any = None,
    total_bytes: Any = None,
) -> dict[str, Any]:
    bpb = float(_to_float(bits_per_byte)) if bits_per_byte is not None else 8.0
    if bpb <= 0:
        raise ValueError("bits_per_byte phải > 0.")

    if abs(bpb - 8.0) > 1e-9:
        # Khung truyền ký tự (vd UART 11 bit/byte trên PROFIBUS-DP/Modbus): tử số là số bit dữ liệu hữu ích (data_bytes * 8), mẫu số là tổng bit đường dây (total_bytes * bits_per_byte)
        d_is_bytes = False
        if data_bytes is not None:
            d_bytes = float(_to_float(data_bytes))
            useful_bits = d_bytes * 8.0
            d_is_bytes = True
        elif isinstance(data_bits, str) and "byte" in data_bits.lower():
            d_bytes = float(_to_base_unit(data_bits, "byte", "data_size")) / 8.0
            useful_bits = d_bytes * 8.0
            d_is_bytes = True
        elif isinstance(data_bits, str) and "bit" in data_bits.lower():
            useful_bits = float(_to_base_unit(data_bits, "bit", "data_size"))
            d_bytes = useful_bits / 8.0
        else:
            raw_d = float(_to_float(data_bits))
            if overhead_bytes is not None or total_bytes is not None or (isinstance(overhead_bits, str) and "byte" in overhead_bits.lower()):
                d_bytes = raw_d
                useful_bits = d_bytes * 8.0
                d_is_bytes = True
            else:
                useful_bits = raw_d
                d_bytes = useful_bits / 8.0

        if total_bytes is not None:
            total_line_bits = float(_to_float(total_bytes)) * bpb
        elif overhead_bytes is not None:
            total_line_bits = (d_bytes + float(_to_float(overhead_bytes))) * bpb
        elif isinstance(overhead_bits, str) and "byte" in overhead_bits.lower():
            ov_bytes = float(_to_base_unit(overhead_bits, "byte", "data_size")) / 8.0
            total_line_bits = (d_bytes + ov_bytes) * bpb
        elif isinstance(overhead_bits, str) and "bit" in overhead_bits.lower():
            ov_b = float(_to_base_unit(overhead_bits, "bit", "data_size"))
            total_line_bits = d_bytes * bpb + ov_b
        else:
            ov_raw = float(_to_float(overhead_bits)) if overhead_bits is not None else 0.0
            total_line_bits = (d_bytes + ov_raw) * bpb if d_is_bytes else (d_bytes * bpb + ov_raw)

        if total_line_bits <= 0:
            raise ValueError("Tổng số bit khung bằng 0.")
        ratio = float(useful_bits / total_line_bits)
        return {"value": ratio * 100.0, "unit": "%", "ratio": ratio}

    d = sp.Float(_to_float(data_bytes)) * 8 if data_bytes is not None else sp.Float(_to_base_unit(data_bits, "bit", "data_size"))
    if total_bytes is not None:
        tot = sp.Float(_to_float(total_bytes)) * 8
        ov = tot - d
    elif overhead_bytes is not None:
        ov = sp.Float(_to_float(overhead_bytes)) * 8
    else:
        ov = sp.Float(_to_base_unit(overhead_bits, "bit", "data_size"))
    if (d + ov) == 0:
        raise ValueError('Tổng số bit khung bằng 0.')
    ratio = float(d / (d + ov))
    return {"value": ratio * 100.0, "unit": "%", "ratio": ratio}


def calc_effective_throughput(efficiency: Any, bit_rate_bps: Any) -> dict[str, Any]:
    eff = _to_float(efficiency)
    if eff > 1.0:
        eff = eff / 100.0
    rb = _to_base_unit(bit_rate_bps, "bps", "data_rate")
    reff = float(sp.Float(eff) * sp.Float(rb))
    return {"value": reff, "unit": "bit/s", "kbit_s": reff / 1e3, "mbit_s": reff / 1e6}


def calc_hamming_error_detect(d_min: Any) -> dict[str, Any]:
    ed = max(0, _to_int(d_min) - 1)
    return {"value": ed, "unit": "bit"}


def calc_hamming_error_correct(d_min: Any) -> dict[str, Any]:
    ec = max(0, (_to_int(d_min) - 1) // 2)
    return {"value": ec, "unit": "bit"}


def calc_crc_remainder(data_bits_str: str, generator_poly_str: str) -> dict[str, Any]:
    data = re.sub(r"\s+", "", str(data_bits_str))
    if data.lower().startswith("0b"):
        data = data[2:]
    gen = re.sub(r"\s+", "", str(generator_poly_str))
    if gen.lower().startswith("0b"):
        gen = gen[2:]
    gen = gen.lstrip("0")
    if not set(data).issubset({"0", "1"}) or not set(gen).issubset({"0", "1"}) or len(gen) < 2:
        raise ValueError("Chuỗi bit dữ liệu và đa thức sinh phải chỉ gồm 0/1.")
    rem_len = len(gen) - 1
    work = [int(c) for c in (data + "0" * rem_len)]
    g = [int(c) for c in gen]
    for i in range(len(data)):
        if work[i] == 1:
            for j in range(len(g)):
                work[i + j] ^= g[j]
    rem = "".join(str(b) for b in work[-rem_len:])
    return {"value": rem, "unit": "bits_str", "transmitted_frame": data + rem}


def calc_can_stuff_bits_worst(
    arbitration_control_data_bits: Any = None,
    data_bytes: Any = None,
    is_extended: Any = False,
) -> dict[str, Any]:
    if arbitration_control_data_bits is not None:
        n = _to_int(arbitration_control_data_bits)
    elif data_bytes is not None:
        d = _to_int(data_bytes)
        if not (0 <= d <= 8):
            raise ValueError("Khung CAN chỉ hỗ trợ 0..8 byte dữ liệu.")
        n = (54 if _to_bool(is_extended) else 34) + 8 * d
    else:
        raise ValueError("Cần cung cấp arbitration_control_data_bits hoặc data_bytes.")
    # CAN nhồi 1 bit đảo sau 5 bit giống nhau liên tiếp; tối đa floor((N - 1) / 4)
    stuff = (n - 1) // 4 if n >= 5 else 0
    return {"value": stuff, "unit": "bit"}


def calc_can_frame_total_bits(
    data_bytes: Any,
    is_extended: Any = False,
    worst_case_stuff: Any = False,
    include_ifs: Any = True,
) -> dict[str, Any]:
    d = _to_int(data_bytes)
    if not (0 <= d <= 8):
        raise ValueError("Khung CAN chỉ hỗ trợ 0..8 byte dữ liệu.")
    ext_b = _to_bool(is_extended)
    stuff_b = _to_bool(worst_case_stuff)
    ifs_b = _to_bool(include_ifs)
    base_no_ifs = (64 if ext_b else 44) + 8 * d
    stuffed_zone = (54 if ext_b else 34) + 8 * d
    stuff_bits = ((stuffed_zone - 1) // 4) if stuff_b else 0
    ifs = 3 if ifs_b else 0
    total = base_no_ifs + stuff_bits + ifs
    return {
        "value": total,
        "unit": "bit",
        "base_no_ifs": base_no_ifs,
        "stuff_bits": stuff_bits,
        "ifs_bits": ifs,
    }


def calc_can_bus_cycle(total_bits: Any, bit_rate_bps: Any, num_frames: Any = 1) -> dict[str, Any]:
    bits = sp.Float(_to_float(total_bits))
    rb = sp.Float(_to_base_unit(bit_rate_bps, "bps", "data_rate"))
    t_s = float(bits * sp.Integer(_to_int(num_frames)) / rb)
    return {"value": t_s * 1e3, "unit": "ms", "s": t_s, "ms": t_s * 1e3, "us": t_s * 1e6}


def calc_profibus_uart_frame_bits(num_bytes: Any) -> dict[str, Any]:
    return {"value": 11 * _to_int(num_bytes), "unit": "bit"}


def calc_profibus_dp_cycle_time(
    num_slaves: Any,
    tx_time: Any,
    tsdi: Any = 0.0,
    tid: Any = 0.0,
) -> dict[str, Any]:
    n = sp.Integer(_to_int(num_slaves))
    t_tx = sp.Float(_to_base_unit(tx_time, "s", "time"))
    t_sdi = sp.Float(_to_base_unit(tsdi, "s", "time"))
    t_id = sp.Float(_to_base_unit(tid, "s", "time"))
    t_cycle_s = float(n * (t_tx + t_sdi + t_id))
    return {"value": t_cycle_s * 1e3, "unit": "ms", "s": t_cycle_s, "ms": t_cycle_s * 1e3, "us": t_cycle_s * 1e6}


def calc_asi_cycle_time(num_slaves: Any = 31, is_extended_v21: Any = False) -> dict[str, Any]:
    """Chu kỳ quét tối đa mạng AS-i theo giáo trình Hoàng Minh Sơn (2006), Tr. 225-226:
    31 slave chuẩn: (31 + 2) * 25 bit * 6 µs/bit = 4.95 ms (tối đa 5 ms); v2.1 (62 slave): 9.90 ms (tối đa 10 ms)."""
    n = _to_int(num_slaves)
    ext21 = _to_bool(is_extended_v21)
    if n <= 0:
        raise ValueError("Số slave AS-i phải > 0.")
    # Mỗi bức điện trao đổi dài 25 bit * 6 µs/bit = 150 µs; cộng 2 khe điều khiển/quản lý = (n + 2)
    t_us = float(sp.Rational(n + 2) * sp.Integer(150))
    if ext21 and n <= 31:
        t_us *= 2.0
    elif ext21 and n > 31:
        t_us = float(sp.Rational(n + 4) * sp.Integer(150))
    t_ms = t_us / 1000.0
    return {
        "value": t_ms,
        "unit": "ms",
        "ms": t_ms,
        "us": t_us,
        "textbook_max_ms": 10.0 if ext21 else 5.0,
    }


def calc_csma_cd_min_frame(max_distance_m: Any, bit_rate_bps: Any, prop_speed: Any = 2e8) -> dict[str, Any]:
    d = sp.Float(_to_base_unit(max_distance_m, "m", "length"))
    rb = sp.Float(_to_base_unit(bit_rate_bps, "bps", "data_rate"))
    v = sp.Float(_to_float(prop_speed))
    l_min = float(2 * (d / v) * rb)
    return {"value": l_min, "unit": "bit", "bytes": l_min / 8.0}


def calc_rs485_unit_load(unit_load_fraction: Any = 1.0, standard_limit: Any = 32) -> dict[str, Any]:
    ul = sp.Float(_to_float(unit_load_fraction))
    if ul <= 0:
        raise ValueError("unit_load_fraction phải > 0.")
    n_max = int(math.floor(float(sp.Integer(_to_int(standard_limit)) / ul) + 1e-9))
    return {"value": n_max, "unit": "thiết bị"}


def calc_rs485_parallel_resistance(r1_ohm: Any, r2_ohm: Any) -> dict[str, Any]:
    r1 = sp.Float(_to_base_unit(r1_ohm, "ohm", "resistance"))
    r2 = sp.Float(_to_base_unit(r2_ohm, "ohm", "resistance"))
    if (r1 + r2) == 0:
        raise ValueError('Tổng điện trở mắc song song bằng 0.')
    req = float((r1 * r2) / (r1 + r2))
    return {"value": req, "unit": "Ω"}


def calc_cable_attenuation_db(attenuation_per_100m: Any, length_m: Any) -> dict[str, Any]:
    a100 = sp.Float(_to_float(attenuation_per_100m))
    l_m = sp.Float(_to_base_unit(length_m, "m", "length"))
    total_db = float(a100 * (l_m / sp.Integer(100)))
    return {"value": total_db, "unit": "dB"}


def calc_manchester_baud_rate(bit_rate_bps: Any) -> dict[str, Any]:
    rb = sp.Float(_to_base_unit(bit_rate_bps, "bps", "data_rate"))
    rs = float(2 * rb)
    return {"value": rs, "unit": "Baud", "kbaud": rs / 1e3, "mbaud": rs / 1e6}


def calc_ethernet_slot_time(bit_rate_bps: Any = 10_000_000, slot_bits: Any = 512) -> dict[str, Any]:
    rb = sp.Float(_to_base_unit(bit_rate_bps, "bps", "data_rate"))
    t_s = float(sp.Integer(_to_int(slot_bits)) / rb)
    return {"value": t_s * 1e6, "unit": "µs", "s": t_s, "ms": t_s * 1e3, "us": t_s * 1e6}


def convert_data_units(value: Any, from_unit: str, to_unit: str) -> dict[str, Any]:
    val = sp.Float(_to_float(value))
    u_from = _norm_unit(from_unit)
    u_to = _norm_unit(to_unit)
    for group_name, tbl in UNIT_GROUPS.items():
        if u_from in tbl and u_to in tbl:
            out = float(val * tbl[u_from] / tbl[u_to])
            return {"value": out, "unit": to_unit, "group": group_name}
    raise ValueError(f"Không thể quy đổi giữa '{from_unit}' và '{to_unit}'.")


# ============================================================================
# DANH MỤC ĐĂNG KÝ CHÍNH THỨC 28 CÔNG THỨC
# ============================================================================
FORMULAS_CATALOG: dict[str, dict[str, Any]] = {
    "calc_bit_rate_from_baud": {
        "formula_id": "calc_bit_rate_from_baud",
        "required_vars": ["baud_rate", "levels_M"],
        "description": "Tốc độ bit từ tốc độ baud: R_b = R_s * log2(M) (bit/s)",
        "func": calc_bit_rate_from_baud,
    },
    "calc_nyquist_capacity": {
        "formula_id": "calc_nyquist_capacity",
        "required_vars": ["bandwidth_hz", "levels_M"],
        "description": "Giới hạn tốc độ Nyquist kênh không nhiễu: C = 2*B*log2(M) (bit/s)",
        "func": calc_nyquist_capacity,
    },
    "calc_shannon_capacity": {
        "formula_id": "calc_shannon_capacity",
        "required_vars": ["bandwidth_hz", "snr_db|snr_linear"],
        "description": "Dung lượng kênh Shannon: C = B*log2(1 + S/N) (bit/s)",
        "func": calc_shannon_capacity,
    },
    "calc_snr_db_to_linear": {
        "formula_id": "calc_snr_db_to_linear",
        "required_vars": ["snr_db|snr_linear"],
        "description": "Đổi SNR giữa dB và tỷ số tuyến tính S/N",
        "func": calc_snr_db_to_linear,
    },
    "calc_bit_duration": {
        "formula_id": "calc_bit_duration",
        "required_vars": ["bit_rate_bps"],
        "description": "Thời gian 1 bit: T_b = 1 / R_b (µs, ms, s)",
        "func": calc_bit_duration,
    },
    "calc_bit_length_on_wire": {
        "formula_id": "calc_bit_length_on_wire",
        "required_vars": ["bit_rate_bps", "propagation_speed(opt=2e8)"],
        "description": "Chiều dài vật lý 1 bit trên cáp: L_b = v / R_b (m)",
        "func": calc_bit_length_on_wire,
    },
    "calc_propagation_delay": {
        "formula_id": "calc_propagation_delay",
        "required_vars": ["distance_m", "propagation_speed(opt=2e8)", "epsilon(opt=None)"],
        "description": "Thời gian trễ lan truyền tín hiệu T_S = l / v_p (tỷ lệ thuận với chiều dài cáp l; hỗ trợ hằng số điện môi epsilon, trả về µs, ms, s)",
        "func": calc_propagation_delay,
    },
    "calc_ts_tb_ratio": {
        "formula_id": "calc_ts_tb_ratio",
        "required_vars": ["distance_m", "bit_rate_bps", "epsilon(opt=None)", "propagation_speed(opt=2e8)"],
        "description": "Tỷ số giữa thời gian lan truyền toàn tuyến T_S và chu kỳ 1 bit T_B: a = T_S / T_B = (l / v_p) * v (khi giữ nguyên tốc độ truyền v và v_p, tăng chiều dài cáp l lên k lần thì cả T_S và T_S/T_B đều tăng k lần)",
        "func": calc_ts_tb_ratio,
    },
    "calc_frame_tx_time": {
        "formula_id": "calc_frame_tx_time",
        "required_vars": ["frame_bits(opt)", "num_bytes(opt)", "bit_rate_bps", "bits_per_byte(opt=11)"],
        "description": "Thời gian truyền xong 1 khung/bức điện (truyền frame_bits hoặc num_bytes kèm bits_per_byte) ở tốc độ bit_rate_bps (ms, µs, s)",
        "func": calc_frame_tx_time,
    },
    "calc_uart_char_bits": {
        "formula_id": "calc_uart_char_bits",
        "required_vars": ["data_bits", "has_parity", "stop_bits"],
        "description": "Tổng số bit 1 ký tự UART = 1 + data + parity + stop",
        "func": calc_uart_char_bits,
    },
    "calc_modbus_rtu_t35_t15": {
        "formula_id": "calc_modbus_rtu_t35_t15",
        "required_vars": ["baud_rate", "bits_per_char(opt=11)", "target(opt='t35'|'t15')"],
        "description": "Khoảng lặng t_3.5 và t_1.5 của Modbus RTU (ms, µs)",
        "func": calc_modbus_rtu_t35_t15,
    },
    "calc_frame_efficiency": {
        "formula_id": "calc_frame_efficiency",
        "required_vars": ["data_bits", "overhead_bits", "bits_per_byte(opt=8, set 11 for UART 11-bit/byte)"],
        "description": "Hiệu suất khung truyền: eta = useful_data_bits / total_line_bits * 100% (nếu truyền qua khung UART 11 bit/byte thì truyền data_bits='... byte', overhead_bits='... byte', bits_per_byte=11)",
        "func": calc_frame_efficiency,
    },
    "calc_effective_throughput": {
        "formula_id": "calc_effective_throughput",
        "required_vars": ["efficiency", "bit_rate_bps"],
        "description": "Thông lượng hữu ích: R_eff = eta * R_b (bit/s)",
        "func": calc_effective_throughput,
    },
    "calc_hamming_error_detect": {
        "formula_id": "calc_hamming_error_detect",
        "required_vars": ["d_min"],
        "description": "Số lỗi tối đa phát hiện được: e_d = d_min - 1",
        "func": calc_hamming_error_detect,
    },
    "calc_hamming_error_correct": {
        "formula_id": "calc_hamming_error_correct",
        "required_vars": ["d_min"],
        "description": "Số lỗi tối đa sửa được: e_c = floor((d_min - 1)/2)",
        "func": calc_hamming_error_correct,
    },
    "calc_crc_remainder": {
        "formula_id": "calc_crc_remainder",
        "required_vars": ["data_bits_str", "generator_poly_str"],
        "description": "Phép chia đa thức modulo-2 tìm chuỗi dư CRC (FCS)",
        "func": calc_crc_remainder,
    },
    "calc_can_stuff_bits_worst": {
        "formula_id": "calc_can_stuff_bits_worst",
        "required_vars": ["arbitration_control_data_bits"],
        "description": "Số bit nhồi tối đa trường hợp xấu nhất trong khung CAN",
        "func": calc_can_stuff_bits_worst,
    },
    "calc_can_frame_total_bits": {
        "formula_id": "calc_can_frame_total_bits",
        "required_vars": ["data_bytes", "is_extended(opt=False)", "worst_case_stuff(opt=False)"],
        "description": "Tổng chiều dài khung CAN 2.0A/2.0B (bit)",
        "func": calc_can_frame_total_bits,
    },
    "calc_can_bus_cycle": {
        "formula_id": "calc_can_bus_cycle",
        "required_vars": ["total_bits", "bit_rate_bps", "num_frames(opt=1)"],
        "description": "Thời gian truyền 1 hoặc K khung CAN (ms, µs)",
        "func": calc_can_bus_cycle,
    },
    "calc_profibus_uart_frame_bits": {
        "formula_id": "calc_profibus_uart_frame_bits",
        "required_vars": ["num_bytes"],
        "description": "Tổng số bit bức điện PROFIBUS-DP dùng UART 11 bit/byte",
        "func": calc_profibus_uart_frame_bits,
    },
    "calc_profibus_dp_cycle_time": {
        "formula_id": "calc_profibus_dp_cycle_time",
        "required_vars": ["num_slaves", "tx_time", "tsdi(opt=0)", "tid(opt=0)"],
        "description": "Chu kỳ bus PROFIBUS-DP cho N slave (ms)",
        "func": calc_profibus_dp_cycle_time,
    },
    "calc_asi_cycle_time": {
        "formula_id": "calc_asi_cycle_time",
        "required_vars": ["num_slaves", "is_extended_v21(opt=False)"],
        "description": "Chu kỳ quét tối đa của mạng AS-i: (N + 2) * 150 µs (31 slave chuẩn = 4.95 ms ~ xấp xỉ 5 ms; 62 slave v2.1 = 9.90 ms ~ 10 ms)",
        "func": calc_asi_cycle_time,
    },
    "calc_csma_cd_min_frame": {
        "formula_id": "calc_csma_cd_min_frame",
        "required_vars": ["max_distance_m", "bit_rate_bps", "prop_speed(opt=2e8)"],
        "description": "Kích thước khung tối thiểu CSMA/CD: n_min = 2*(l / v_p)*v (bit, với l là chiều dài cáp, v là tốc độ truyền bit, v_p là vận tốc truyền sóng; tương đương l*v < 10^8 * n khi v_p = 2*10^8 m/s)",
        "func": calc_csma_cd_min_frame,
    },
    "calc_rs485_unit_load": {
        "formula_id": "calc_rs485_unit_load",
        "required_vars": ["unit_load_fraction", "standard_limit(opt=32)"],
        "description": "Số thiết bị tối đa trên 1 đoạn RS-485 theo tải đơn vị (1/2, 1/4, 1/8 UL)",
        "func": calc_rs485_unit_load,
    },
    "calc_rs485_parallel_resistance": {
        "formula_id": "calc_rs485_parallel_resistance",
        "required_vars": ["r1_ohm", "r2_ohm"],
        "description": "Điện trở tương đương 2 điện trở đầu cuối mắc song song (Ω)",
        "func": calc_rs485_parallel_resistance,
    },
    "calc_cable_attenuation_db": {
        "formula_id": "calc_cable_attenuation_db",
        "required_vars": ["attenuation_per_100m", "length_m"],
        "description": "Tổng suy hao tín hiệu cáp (dB) từ dB/100m và chiều dài (m)",
        "func": calc_cable_attenuation_db,
    },
    "calc_manchester_baud_rate": {
        "formula_id": "calc_manchester_baud_rate",
        "required_vars": ["bit_rate_bps"],
        "description": "Tốc độ baud trong mã hóa Manchester: R_s = 2 * R_b",
        "func": calc_manchester_baud_rate,
    },
    "calc_ethernet_slot_time": {
        "formula_id": "calc_ethernet_slot_time",
        "required_vars": ["bit_rate_bps", "slot_bits(opt=512)"],
        "description": "Thời gian khe (Slot Time) chuẩn Ethernet (512 bit / R_b): Ethernet 10 Mbit/s = 51,2 µs (51.2 µs); Fast Ethernet 100 Mbit/s = 5,12 µs (5.12 µs) — cả hai đều ĐÚNG theo công thức chuẩn.",
        "func": calc_ethernet_slot_time,
    },
    "convert_data_units": {
        "formula_id": "convert_data_units",
        "required_vars": ["value", "from_unit", "to_unit"],
        "description": "Quy đổi đơn vị chuẩn giữa bit/byte, bps/kbit/s/Mbit/s, µs/ms/s, m/km, Hz, Ω",
        "func": convert_data_units,
    },
}


def execute_formula(formula_id: str, args: dict[str, Any]) -> dict[str, Any]:
    """Thực thi an toàn 1 hàm trong danh mục 28 công thức."""
    entry = FORMULAS_CATALOG.get(formula_id)
    if not entry:
        return {"ok": False, "error": f"Không tìm thấy formula_id='{formula_id}' trong danh mục."}
    try:
        import inspect
        func: Callable[..., dict[str, Any]] = entry["func"]
        sig = inspect.signature(func)
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        raw_args = args or {}
        if accepts_var_kw:
            clean_args = dict(raw_args)
        else:
            norm_raw: dict[str, Any] = {}
            for k, v in raw_args.items():
                k_str = str(k).split("(", 1)[0].strip()
                if "|" in k_str:
                    parts = [p.strip() for p in k_str.split("|") if p.strip()]
                    if "num_bytes" in parts and (
                        "bits_per_byte" in raw_args
                        or any(str(rk).startswith("bits_per_byte") for rk in raw_args)
                        or (isinstance(v, str) and "byte" in v.lower())
                    ):
                        k_str = "num_bytes"
                    else:
                        k_str = parts[0]
                norm_raw[k_str] = v
            alias_map = {
                "bytes": "num_bytes",
                "n_bytes": "num_bytes",
                "total_bytes": "num_bytes",
                "bits": "frame_bits",
                "n_bits": "frame_bits",
            }
            clean_args = {}
            for k, v in norm_raw.items():
                if k in sig.parameters:
                    clean_args[k] = v
                elif alias_map.get(k) in sig.parameters and alias_map[k] not in norm_raw:
                    clean_args[alias_map[k]] = v
        res = func(**clean_args)
        if isinstance(res, dict):
            v = res.get("value")
            if isinstance(v, (int, float)) and not math.isfinite(float(v)):
                return {"ok": False, "formula_id": formula_id, "result": None, "error": f"Giá trị không hữu hạn: {v}"}
        return {"ok": True, "formula_id": formula_id, "result": res, "error": ""}
    except Exception as exc:
        return {"ok": False, "formula_id": formula_id, "result": None, "error": str(exc)}


def get_formulas_summary(candidate_ids: list[str] | None = None) -> str:
    """Sinh danh sách gọn các công thức sẵn có để chèn vào Prompt 3."""
    ids = candidate_ids if candidate_ids else list(FORMULAS_CATALOG.keys())
    lines = []
    for fid in ids:
        item = FORMULAS_CATALOG.get(fid)
        if item:
            vars_str = ", ".join(item["required_vars"])
            lines.append(f"- {fid}({vars_str}): {item['description']}")
    return "\n".join(lines)


def _unit_group_of(unit: str) -> str | None:
    uk = _norm_unit(unit)
    if not uk:
        return None
    for gname, tbl in UNIT_GROUPS.items():
        if uk in tbl:
            return gname
    if uk in ("%", "db", "thiết bị", "linear", "ma"):
        return uk
    return None


UNIT_TOKEN_PATTERN = (
    r"(?:kbit/s|mbit/s|gbit/s|bit/s|kb/s|mb/s|gb/s|b/s|kbps|mbps|gbps|bps|"
    r"kbaud|mbaud|baud|bd|µs|μs|us|ms|ns|sec|giây|phút|giờ|ngày|năm|min|s|"
    r"km|cm|mm|mét|m|kibytes?|mibytes?|gibytes?|kbytes?|mbytes?|gbytes?|bytes?|kbits?|mbits?|gbits?|bits?|KiB|MiB|GiB|kB|MB|GB|(?-i:B)|"
    r"ghz|mhz|khz|hz|kω|kΩ|MΩ|mΩ|ω|Ω|kohm|mohm|Mohm|megaohm|ohm|mA|ma|dB|db|%)"
)


def _clean_latex_units(text: str) -> str:
    """Làm sạch cú pháp LaTeX toán học trong đề/đáp án copy-paste & VLM (vd: `$440\\text{ }\\mu\\text{s}$`, `\\(B = 4\\text{ kHz}\\)`, `\\mu\\text(s)` -> `440 µs`, `B = 4 kHz`, `µs`)."""
    s = str(text or "")
    if "\\" not in s and "$" not in s and "{" not in s:
        return s
    # Gỡ dấu phân cách inline/display LaTeX \( ... \) và \[ ... \]
    s = s.replace(r"\(", " ").replace(r"\)", " ").replace(r"\[", " ").replace(r"\]", " ")
    for _ in range(3):
        s = re.sub(r"\\(?:d|t)?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"(\1)/(\2)", s)
    for _ in range(2):
        s = re.sub(r"\\(?:text|mathrm|mathbf|mathit|operatorname|rm|textbf|textit)\s*\{([^{}]*)\}", r"\1", s)
        # Xử lý dạng copy-paste KaTeX/HTML lỗi ngoặc tròn như \mu\text(s) hoặc \text(ms)
        s = re.sub(r"\\(?:text|mathrm)\s*\(([^()]{1,20})\)", r"\1", s)
    s = s.replace(r"\%", "%").replace(r"\mu", "µ").replace(r"\Omega", "Ω").replace(r"\omega", "ω")
    s = s.replace(r"\tau", "τ").replace(r"\alpha", "α").replace(r"\beta", "β").replace(r"\Delta", "Δ")
    s = s.replace(r"\eta", "η").replace(r"\varepsilon", "ε").replace(r"\epsilon", "ε").replace(r"\approx", "≈").replace(r"\sim", "≈")
    s = s.replace(r"\leq", "<=").replace(r"\le", "<=").replace(r"\geq", ">=").replace(r"\ge", ">=").replace(r"\neq", "!=")
    s = s.replace(r"\rightarrow", "→").replace(r"\to", "→")
    s = re.sub(r"\\sqrt\s*\{\s*([^{}]+?)\s*\}", r"√(\1)", s)
    s = s.replace(r"\times", "*").replace(r"\cdot", "*").replace(r"\Rightarrow", "=>")
    s = re.sub(r"\\(?:left|right)\b", "", s)
    s = re.sub(r"\\(?:min|max|log|ln)\b", lambda m: m.group(0)[1:], s)
    s = s.replace(r"\_", "_")
    s = s.replace(r"\,", " ").replace(r"\;", " ").replace(r"\:", " ").replace(r"\ ", " ")
    s = re.sub(
        r"\^\s*\{\s*([^{}]+?)\s*\}",
        lambda m: f"^{m.group(1)}" if len(m.group(1)) <= 5 and " " not in m.group(1) else f"^({m.group(1)})",
        s,
    )
    s = re.sub(r"_\s*\{\s*([^{}]+?)\s*\}", r"_\1", s)
    s = s.replace("$", " ")
    s = re.sub(r"µ\s+([smWA])\b", r"µ\1", s)
    s = re.sub(r"\b(Gbit|Mbit|kbit|bit|GB|MB|kB|byte|km|m|dB)\s*/\s*(s|100m|km|byte)\b", r"\1/\2", s, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", s).strip()


_DEC_SPACE_UNIT_RE = re.compile(
    r"(?<![.,\d])(?<!\d,\s)(\d+),\s+(\d+)(\s*(?:"
    r"%|dB\s*/\s*100\s*m|dB\s*/\s*km|dB\s*/\s*m|dBm|dB|db|"
    r"kbit/s|mbit/s|gbit/s|bit/s|kbps|mbps|bps|kBd|MBd|Bd|kBaud|MBaud|Baud|"
    r"µs|μs|us|ms|ns|µm|μm|km|m/s|khz|mhz|ghz|hz|"
    r"kW|mW|µW|μW|uW|mA|µA|uA|kΩ|kω|ohm|ω|Ω|"
    r"giây|ngày|phút|giờ|năm|\*10\^|×10\^"
    r"|(?-i:m|W|V)(?![a-zA-ZÀ-ỹ0-9_/])"
    r")(?![a-zA-ZÀ-ỹ0-9_])|%)",
    re.IGNORECASE,
)


def _normalize_decimal_spaces(text: str) -> str:
    """Ghép an toàn số thập phân bị tách khoảng trắng sau dấu phẩy (0, 04608 -> 0,04608), giữ nguyên danh sách số nguyên như '5, 2 bit'."""
    if not text or "," not in text:
        return str(text or "")
    s = str(text)
    s = re.sub(r"\b0,\s+(\d+)", r"0,\1", s)
    s = re.sub(r"(\b\d+),\s+(0\d+)\b", r"\1,\2", s)
    s = re.sub(r"([=≈~<>≤≥]\s*-?\d+),\s+(\d+\b)", r"\1,\2", s)
    s = _DEC_SPACE_UNIT_RE.sub(r"\1,\2\3", s)
    return s


def _normalize_vn_thousands(text: str) -> str:
    """Chuẩn hóa dấu chấm phân tách hàng nghìn kiểu Việt Nam cho đơn vị quy mô nguyên (19.200 bit/s -> 19200 bit/s, 1.200 m -> 1200 m)."""
    if not text or "." not in text:
        return str(text or "")
    s = str(text)
    s = re.sub(r"\b(\d{1,3}(?:\.\d{3}){2,})\b", lambda m: m.group(1).replace(".", ""), s)
    s = re.sub(
        r"\b([1-9]\d{0,2})\.(\d{3})(?=\s*(?:bit/s|bits/s|bps|b/s|baud|bd|hz|kbits?|kbytes?|bits?|bytes?|m(?![a-zA-ZÀ-ỹ0-9_/])|mét|thiết\s+bị|trạm|slave)\b)",
        r"\1\2",
        s,
        flags=re.IGNORECASE,
    )
    return s


def _extract_all_numbers_and_units(text: str) -> list[tuple[float, str]]:
    s_clean = _clean_latex_units(text)
    s_clean = _normalize_vn_thousands(s_clean)
    s_clean = re.sub(r"\b(\d+(?:[.,]\d+)?)\s*[µμ]\s+s\b", r"\1 µs", s_clean)
    s_clean = re.sub(r"\b(\d{1,3})\s+(\d{3})(?=\s*(?:bit/s|bps|kbit/s|baud|hz|bit|byte)\b)", r"\1\2", s_clean, flags=re.IGNORECASE)
    # Loại bỏ chỉ số dưới của tên biến (vd: E_1, E_2, n_1, n_2, t_1.5, T_tx_8B =) để không trích nhầm chỉ số 1, 2 làm giá trị số
    s_clean = re.sub(r"\b[A-Za-zÀ-ỹηµ]+_(?:\{\s*[A-Za-z0-9.,_]+\s*\}|[A-Za-z0-9.,_]*\d+[A-Za-z0-9.,_]*)\b", " ", s_clean)
    s_clean = re.sub(r"\bt_?[13][.,]5\b", " ", s_clean, flags=re.IGNORECASE)
    s_clean = _normalize_decimal_spaces(s_clean)
    s = s_clean.replace(",", ".")
    # Quy đổi ký hiệu lũy thừa cơ số 10 (vd: "9.6 * 10^6 giây", "9.6 × 10^6", "10^6 giây", "10^-8") sang chuẩn float khoa học 1e...
    s = re.sub(
        r"(-?\d+(?:\.\d+)?)\s*(?:\*|×|x|X)\s*10\s*\^\s*\{?\s*([+-]?\d+)\s*\}?",
        r"\1e\2",
        s,
    )
    s = re.sub(
        r"(?<![\d\.eE])10\s*\^\s*\{?\s*([+-]?\d+)\s*\}?",
        r"1e\1",
        s,
    )
    # (?![a-zA-ZÀ-ỹ0-9_]) chặn cướp chữ đầu của từ khác (vd: "31 slave" KHÔNG được đọc thành "31 s")
    pat = re.compile(
        rf"(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*(?:({UNIT_TOKEN_PATTERN})(?![a-zA-ZÀ-ỹ0-9_/]))?",
        re.IGNORECASE,
    )
    out: list[tuple[float, str]] = []
    for m in pat.finditer(s):
        out.append((float(m.group(1)), (m.group(2) or "").strip()))
    return out


def _infer_target_unit_from_stem(stem: str) -> str:
    """Suy ra đơn vị đích trên thân câu hỏi (vd: 'bằng bao nhiêu µs?', 'tính bằng ms', '(theo kbit/s)', 'đổi sang kbit/s')."""
    s = _clean_latex_units(stem).strip()
    if not s:
        return ""
    pat = re.compile(
        rf"(?:bao\s+nhiêu|theo\s+(?:đơn\s+vị\s*)?|đơn\s+vị\s*(?:là)?|tính\s+(?:theo|ra|bằng)|đổi\s+(?:sang|ra)|quy\s+đổi\s+(?:sang|ra))\s*\(?({UNIT_TOKEN_PATTERN})(?![a-zA-ZÀ-ỹ0-9_/])",
        re.IGNORECASE,
    )
    matches = list(pat.finditer(s))
    if matches:
        return matches[-1].group(1).strip()
    return ""


def match_numeric_to_options(
    computed_value: float | str | list[float] | tuple[float, ...],
    options: dict[str, str],
    computed_unit: str = "",
    rel_tol: float = 0.01,
    stem_hint: str = "",
) -> dict[str, Any]:
    """Đối chiếu kết quả số thực/danh sách nhiều số/chuỗi bit từ SymPy với phương án A/B/C/D (chặn khớp mơ hồ khi >= 2 phương án trùng 1 số)."""
    if not options:
        return {"matched": False, "label": None, "rel_error": None}

    if isinstance(computed_value, (list, tuple)):
        comp_seq = [float(x) for x in computed_value]
        k = len(comp_seq)
        if k == 0:
            return {"matched": False, "label": None, "rel_error": None}
        if k == 1:
            computed_value = comp_seq[0]
        else:
            tuple_hits: list[tuple[str, float]] = []
            min_seq_err = float("inf")
            from itertools import combinations

            for lbl, txt in options.items():
                opt_nums = [num for num, _ in _extract_all_numbers_and_units(txt)]
                if len(opt_nums) < k:
                    continue
                # Ưu tiên các giá trị đứng ngay sau dấu '=/≈/~' nếu phương án ghi dạng 'X = ... và Y = ...' hoặc 'E_1 ≈ ... và E_2 ≈ ...'
                txt_for_rhs = _clean_latex_units(txt)
                eq_rhs = re.findall(r"[=≈~]\s*([^=≈~;]+)", txt_for_rhs)
                eq_nums: list[float] = []
                for seg in eq_rhs:
                    seg_pairs = _extract_all_numbers_and_units(seg)
                    if seg_pairs:
                        eq_nums.append(seg_pairs[0][0])
                if len(eq_nums) == k:
                    cand_seqs = [tuple(eq_nums)]
                elif len(opt_nums) == k:
                    cand_seqs = [tuple(opt_nums)]
                elif len(opt_nums) <= 10:
                    cand_seqs = list(combinations(opt_nums, k))
                else:
                    cand_seqs = [tuple(opt_nums[:k])]
                mx_err = min(
                    max(abs(seq[i] - comp_seq[i]) / max(abs(comp_seq[i]), 1e-12) for i in range(k))
                    for seq in cand_seqs
                )
                if mx_err < min_seq_err:
                    min_seq_err = mx_err
                if mx_err <= rel_tol:
                    tuple_hits.append((lbl, mx_err))
            if len(tuple_hits) == 1:
                return {"matched": True, "label": tuple_hits[0][0], "rel_error": round(tuple_hits[0][1], 6)}
            if len(tuple_hits) >= 2:
                tuple_hits.sort(key=lambda x: (x[1], x[0]))
                e0, e1 = tuple_hits[0][1], tuple_hits[1][1]
                if (e0 <= 5e-4 and e1 >= max(5e-4, 4.0 * e0)) or (e1 - e0 >= 0.002):
                    return {"matched": True, "label": tuple_hits[0][0], "rel_error": round(e0, 6)}
            return {
                "matched": False,
                "label": None,
                "rel_error": round(min_seq_err, 6) if min_seq_err < float("inf") else None,
                "ambiguous_tie": len(tuple_hits) > 1,
            }

    if isinstance(computed_value, str):
        target = computed_value.strip()
        for lbl, txt in options.items():
            if re.search(rf"(?<![01]){re.escape(target)}(?![01])", txt):
                return {"matched": True, "label": lbl, "rel_error": 0.0}
        return {"matched": False, "label": None, "rel_error": None}

    best_match_lbl: str | None = None
    best_match_key: tuple[int, float] = (2, float("inf"))
    best_match_err = float("inf")
    min_any_err = float("inf")
    per_label_best: dict[str, tuple[int, float]] = {}

    comp_val = float(computed_value)
    comp_group = _unit_group_of(computed_unit)
    stem_unit = _infer_target_unit_from_stem(stem_hint)
    stem_group = _unit_group_of(stem_unit) if stem_unit else None

    for lbl, txt in options.items():
        pairs = _extract_all_numbers_and_units(txt)
        if not pairs:
            continue

        same_group = [(num, u) for num, u in pairs if comp_group and _unit_group_of(u) == comp_group]
        unitless = [(num, u) for num, u in pairs if not u]
        if same_group:
            eval_pairs = [(num, u, 0) for num, u in same_group]
        elif unitless:
            eval_pairs = [(num, u, 1) for num, u in unitless]
        elif not comp_group:
            eval_pairs = [(num, u, 1) for num, u in pairs]
        else:
            continue

        for opt_num, opt_unit, tier in eval_pairs:
            eff_opt_unit = opt_unit
            if not eff_opt_unit and stem_unit and comp_group and stem_group == comp_group:
                eff_opt_unit = stem_unit

            target_val = comp_val
            if computed_unit and eff_opt_unit and _norm_unit(computed_unit) != _norm_unit(eff_opt_unit):
                try:
                    conv = convert_data_units(comp_val, computed_unit, eff_opt_unit)
                    target_val = float(conv["value"])
                except Exception:
                    pass

            denom = max(abs(target_val), 1e-12)
            err = abs(opt_num - target_val) / denom
            if err < min_any_err:
                min_any_err = err
            if err <= rel_tol:
                cand_key = (tier, err)
                if lbl not in per_label_best or cand_key < per_label_best[lbl]:
                    per_label_best[lbl] = cand_key
                if cand_key < best_match_key:
                    best_match_key = cand_key
                    best_match_lbl = lbl
                    best_match_err = err

    if best_match_lbl is not None:
        win_tier = best_match_key[0]
        tier_errs = sorted((err_v, lb) for lb, (tr, err_v) in per_label_best.items() if tr == win_tier)
        if len(tier_errs) >= 2:
            second_err = tier_errs[1][0]
            # Chỉ chặn ambiguous_tie khi 2 phương án thực sự trùng giá trị gần như nhau (vd B='256 và 240', D='256 và 60'),
            # KHÔNG chặn khi phương án nhất khớp sát rõ rệt (vd 99,6667 vs A=99,6666, B=99,9 hay 16,046 vs A=16,05, B=16,20)
            is_distinct_winner = (
                (best_match_err <= 5e-4 and second_err >= max(5e-4, 4.0 * best_match_err))
                or (second_err - best_match_err >= 0.002)
            )
            if not is_distinct_winner:
                return {"matched": False, "label": None, "rel_error": round(best_match_err, 6), "ambiguous_tie": True}
        return {"matched": True, "label": best_match_lbl, "rel_error": round(best_match_err, 6)}
    return {"matched": False, "label": None, "rel_error": round(min_any_err, 6) if min_any_err < float("inf") else None}
