"""tests/test_step5_2.py — Kiểm thử toàn diện router.py, formulas_catalog.py (28 hàm) và sandbox.py."""
from __future__ import annotations

import math

import pytest

from src.generation.formulas_catalog import (
    FORMULAS_CATALOG,
    execute_formula,
    get_formulas_summary,
    match_numeric_to_options,
)
from src.generation.router import parse_raw_question, route_question
from src.generation.sandbox import safe_exec_python


def test_router_4_types_negation_and_table_guard() -> None:
    # 1. Tra bảng tĩnh PROFIBUS (có số liệu nhưng KHÔNG được đánh nhầm là calculation)
    r_tbl = route_question(
        "Theo Bảng 4.1, chiều dài tối đa của một đoạn mạng PROFIBUS-DP ở tốc độ 187,5 kbit/s là bao nhiêu?",
        {"A": "100 m", "B": "400 m", "C": "1000 m", "D": "1200 m"},
    )
    assert r_tbl["question_type"] == "single_choice"
    assert r_tbl["initial_path"] == "fast"
    assert r_tbl["is_negation"] is False
    assert r_tbl["route_ms"] < 5.0

    # 2. Câu bẫy phủ định
    r_neg = route_question(
        "Phát biểu nào sau đây KHÔNG ĐÚNG về cơ chế phân xử bit trong mạng CAN?",
        {"A": "a", "B": "b", "C": "c", "D": "d"},
    )
    assert r_neg["question_type"] == "single_choice"
    assert r_neg["is_negation"] is True

    # 3. Câu nhiều đáp án & Đúng/Sai
    r_multi = route_question("Chọn tất cả các phát biểu đúng về PROFIBUS-PA:", {"A": "1", "B": "2", "C": "3", "D": "4"})
    assert r_multi["question_type"] == "multi_choice"
    r_tf = route_question("Phát biểu sau Đúng hay Sai: Chuẩn CAN qui định rõ bit 0 là mức trội.")
    assert r_tf["question_type"] == "true_false"

    # 4. Câu tính toán thật -> đi thẳng Deep-Path + gợi ý công thức
    r_calc = route_question(
        "Tính khoảng lặng t3.5 của chế độ Modbus RTU ở tốc độ 9600 bit/s với 11 bit/ký tự.",
        {"A": "1.75 ms", "B": "4.01 ms", "C": "2.50 ms", "D": "8.02 ms"},
    )
    assert r_calc["question_type"] == "calculation"
    assert r_calc["initial_path"] == "deep"
    assert "calc_modbus_rtu_t35_t15" in r_calc["candidate_formulas"]


def test_fast_input_parsers() -> None:
    # Dạng gõ tốc ký 1 dòng " / "
    p1 = parse_raw_question("Tốc độ MBP là bao nhiêu / 9.6 kbit/s / 31.25 kbit/s / 500 kbit/s / 12 Mbit/s")
    assert p1["stem"] == "Tốc độ MBP là bao nhiêu"
    assert p1["options"] == {"A": "9.6 kbit/s", "B": "31.25 kbit/s", "C": "500 kbit/s", "D": "12 Mbit/s"}

    # Dạng inline giống slide BTC: a) ... b) ... c) ... d) ...
    p2 = parse_raw_question("Chuẩn mạng nào dùng hình sao? a) 10BASE-T b) 10BASE2 c) 10BASE5 d) Token Ring")
    assert p2["stem"] == "Chuẩn mạng nào dùng hình sao?"
    assert p2["options"]["A"] == "10BASE-T" and p2["options"]["D"] == "Token Ring"


def test_all_28_formulas_exactness_and_option_matching() -> None:
    assert len(FORMULAS_CATALOG) == 29
    assert len(get_formulas_summary().splitlines()) == 29

    # Kiểm chứng chéo các công thức trụ cột bằng số liệu giáo trình
    assert execute_formula("calc_bit_rate_from_baud", {"baud_rate": 1000, "levels_M": 4})["result"]["value"] == pytest.approx(2000.0)
    assert execute_formula("calc_nyquist_capacity", {"bandwidth_hz": "3 kHz", "levels_M": 8})["result"]["value"] == pytest.approx(18000.0)
    assert execute_formula("calc_shannon_capacity", {"bandwidth_hz": 3000, "snr_db": 30})["result"]["value"] == pytest.approx(3000 * math.log2(1001), rel=1e-4)
    assert execute_formula("calc_snr_db_to_linear", {"snr_db": 20})["result"]["value"] == pytest.approx(100.0)
    assert execute_formula("calc_bit_duration", {"bit_rate_bps": "500 kbit/s"})["result"]["value"] == pytest.approx(2.0)  # 2 µs
    assert execute_formula("calc_bit_length_on_wire", {"bit_rate_bps": "1 Mbit/s"})["result"]["value"] == pytest.approx(200.0)  # 200 m
    assert execute_formula("calc_propagation_delay", {"distance_m": "1.2 km"})["result"]["value"] == pytest.approx(6.0)  # 6 µs
    assert execute_formula("calc_propagation_delay", {"distance_m": 600, "epsilon": 2.3})["result"]["value"] == pytest.approx(3.0)
    assert execute_formula("calc_ts_tb_ratio", {"distance_m": 600, "bit_rate_bps": "500 kbit/s", "epsilon": 2.3})["result"]["value"] == pytest.approx(1.5)
    assert execute_formula("calc_frame_tx_time", {"frame_bits": 110, "bit_rate_bps": "100 kbit/s"})["result"]["value"] == pytest.approx(1.1)  # 1.1 ms
    assert execute_formula("calc_uart_char_bits", {"data_bits": 8, "has_parity": True, "stop_bits": 1})["result"]["value"] == 11

    rtu = execute_formula("calc_modbus_rtu_t35_t15", {"baud_rate": 9600, "bits_per_char": 11})["result"]
    assert rtu["t35_ms"] == pytest.approx(4.0104, rel=1e-3)
    m_opt = match_numeric_to_options(rtu["t35_ms"], {"A": "1.75 ms", "B": "4010 µs", "C": "2.5 ms", "D": "8 ms"}, computed_unit="ms")
    assert m_opt["matched"] is True and m_opt["label"] == "B"  # Tự quy đổi ms -> µs!

    assert execute_formula("calc_frame_efficiency", {"data_bits": 64, "overhead_bits": 36})["result"]["value"] == pytest.approx(64.0)
    assert execute_formula("calc_effective_throughput", {"efficiency": 64, "bit_rate_bps": "1 Mbit/s"})["result"]["value"] == pytest.approx(640000.0)
    assert execute_formula("calc_hamming_error_detect", {"d_min": 4})["result"]["value"] == 3
    assert execute_formula("calc_hamming_error_correct", {"d_min": 4})["result"]["value"] == 1
    assert execute_formula("calc_crc_remainder", {"data_bits_str": "11010011101100", "generator_poly_str": "1011"})["result"]["value"] == "100"
    assert execute_formula("calc_can_stuff_bits_worst", {"arbitration_control_data_bits": 98})["result"]["value"] == 24
    assert execute_formula("calc_can_frame_total_bits", {"data_bytes": 8, "is_extended": False, "worst_case_stuff": False})["result"]["value"] == 111
    assert execute_formula("calc_can_bus_cycle", {"total_bits": 111, "bit_rate_bps": "1 Mbit/s", "num_frames": 10})["result"]["value"] == pytest.approx(1.11)
    assert execute_formula("calc_profibus_uart_frame_bits", {"num_bytes": 10})["result"]["value"] == 110
    assert execute_formula("calc_profibus_dp_cycle_time", {"num_slaves": 10, "tx_time": "0.5 ms", "tsdi": "0.1 ms", "tid": "0.1 ms"})["result"]["value"] == pytest.approx(7.0)
    assert execute_formula("calc_asi_cycle_time", {"num_slaves": 31})["result"]["value"] == pytest.approx(4.95)
    assert execute_formula("calc_csma_cd_min_frame", {"max_distance_m": 2500, "bit_rate_bps": "10 Mbit/s"})["result"]["value"] == pytest.approx(250.0)
    assert execute_formula("calc_rs485_unit_load", {"unit_load_fraction": "1/4"})["result"]["value"] == 128
    assert execute_formula("calc_rs485_parallel_resistance", {"r1_ohm": 120, "r2_ohm": 120})["result"]["value"] == pytest.approx(60.0)
    assert execute_formula("calc_cable_attenuation_db", {"attenuation_per_100m": 4.2, "length_m": 500})["result"]["value"] == pytest.approx(21.0)
    assert execute_formula("calc_manchester_baud_rate", {"bit_rate_bps": "31.25 kbit/s"})["result"]["value"] == pytest.approx(62500.0)
    assert execute_formula("calc_ethernet_slot_time", {"bit_rate_bps": "10 Mbit/s"})["result"]["value"] == pytest.approx(51.2)
    assert execute_formula("convert_data_units", {"value": 1.5, "from_unit": "ms", "to_unit": "µs"})["result"]["value"] == pytest.approx(1500.0)


def test_sandbox_sympy_security_and_timeout() -> None:
    # 1. Code hợp lệ dùng math + sympy
    ok_res = safe_exec_python("import math, sympy\nprint(sympy.Rational(1, 2) + sympy.Rational(1, 3), round(math.log2(16), 2))")
    assert ok_res["ok"] is True, f"Sandbox failed on valid sympy code: {ok_res}"
    assert ok_res["output"] == "5/6 4.0"

    # 2. Chặn import nguy hiểm, open(), và dunder escape
    for evil in (
        "import os\nprint(os.listdir('.'))",
        "open('configs/config.yaml').read()",
        "().__class__.__bases__[0].__subclasses__()",
        "__import__('subprocess').run(['dir'])",
    ):
        blk = safe_exec_python(evil)
        assert blk["ok"] is False and "AST Blocked" in blk["error"]

    # 3. Chặn vòng lặp vô tận đúng timeout
    to_res = safe_exec_python("while True:\n    pass", timeout_sec=0.5)
    assert to_res["ok"] is False and "timeout" in to_res["error"].lower()