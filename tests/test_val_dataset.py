"""tests/test_val_dataset.py — Kiểm định toàn vẹn 120 câu Bộ đề Vàng (tests/val_dataset.json)."""
from __future__ import annotations

import json
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from src.generation.formulas_catalog import (
    calc_asi_cycle_time,
    calc_bit_duration,
    calc_bit_rate_from_baud,
    calc_can_frame_total_bits,
    calc_crc_remainder,
    calc_csma_cd_min_frame,
    calc_ethernet_slot_time,
    calc_frame_tx_time,
    calc_hamming_error_correct,
    calc_hamming_error_detect,
    calc_modbus_rtu_t35_t15,
    calc_nyquist_capacity,
    calc_profibus_uart_frame_bits,
    calc_propagation_delay,
    calc_rs485_parallel_resistance,
    calc_rs485_unit_load,
    calc_shannon_capacity,
    convert_data_units,
    match_numeric_to_options,
)

VAL_PATH = Path("tests/val_dataset.json")
PARENT_PATH = Path("data/processed/parent_sections.json")
DOCSTORE_PATH = Path("data/indexes/docstore.jsonl")

REQUIRED_KEYS = {
    "id",
    "question",
    "options",
    "type",
    "answer",
    "gold_page",
    "gold_section_id",
    "category",
    "is_negation",
}
VALID_TYPES = {"single_choice", "multi_choice", "true_false", "calculation"}
EXPECTED_CATEGORIES = {
    "theory_negation": 25,
    "table_cross_bus": 25,
    "diagram_detail": 20,
    "multi_and_tf": 20,
    "calculation": 20,
    "out_of_scope": 10,
}


def _load_val() -> list[dict[str, Any]]:
    data = json.loads(VAL_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, list)
    return data


def _is_nfc(s: str) -> bool:
    return s == unicodedata.normalize("NFC", s)


def test_val_dataset_schema_counts_and_nfc() -> None:
    items = _load_val()
    assert len(items) == 120, f"Bắt buộc đủ 120 câu, hiện có {len(items)}"

    ids = [it["id"] for it in items]
    expected_ids = [f"val_{i:03d}" for i in range(1, 121)]
    assert ids == expected_ids, "ID phải liên tục từ val_001 đến val_120"

    seen_q: set[str] = set()
    cat_cnt: Counter[str] = Counter()
    abcd_cnt: Counter[str] = Counter()

    for it in items:
        assert set(it.keys()) == REQUIRED_KEYS, f"{it.get('id')} sai khóa JSON: {set(it.keys())}"
        assert isinstance(it["question"], str) and len(it["question"].strip()) >= 15
        assert _is_nfc(it["question"]), f"{it['id']} question chưa chuẩn NFC"
        q_norm = it["question"].strip().lower()
        assert q_norm not in seen_q, f"{it['id']} bị trùng nội dung câu hỏi"
        seen_q.add(q_norm)

        assert isinstance(it["options"], dict)
        for k, v in it["options"].items():
            assert k in ("A", "B", "C", "D") and isinstance(v, str) and v.strip()
            assert _is_nfc(v), f"{it['id']} option {k} chưa chuẩn NFC"

        assert it["type"] in VALID_TYPES, f"{it['id']} type không hợp lệ: {it['type']}"
        assert isinstance(it["is_negation"], bool)
        cat_cnt[it["category"]] += 1

        if it["category"] == "out_of_scope":
            assert it["answer"] == "ABSTAIN"
            assert it["gold_page"] is None and it["gold_section_id"] is None
        else:
            assert isinstance(it["gold_page"], int) and 16 <= it["gold_page"] <= 271
            assert isinstance(it["gold_section_id"], str) and it["gold_section_id"].startswith("sec_")
            if it["type"] == "single_choice":
                assert set(it["options"].keys()) == {"A", "B", "C", "D"}
                assert it["answer"] in ("A", "B", "C", "D")
                abcd_cnt[it["answer"]] += 1
            elif it["type"] == "multi_choice":
                assert set(it["options"].keys()) == {"A", "B", "C", "D"}
                assert isinstance(it["answer"], list) and len(it["answer"]) >= 2
                assert it["answer"] == sorted(set(it["answer"]))
                assert all(a in ("A", "B", "C", "D") for a in it["answer"])
            elif it["type"] == "true_false":
                assert it["answer"] in ("Đúng", "Sai")
            elif it["type"] == "calculation":
                if it["options"]:
                    assert set(it["options"].keys()) == {"A", "B", "C", "D"}
                    assert it["answer"] in ("A", "B", "C", "D")
                    abcd_cnt[it["answer"]] += 1
                else:
                    assert isinstance(it["answer"], str) and it["answer"].strip()

    assert dict(cat_cnt) == EXPECTED_CATEGORIES

    # Kiểm tra các chỉ tiêu chi tiết từng nhóm
    tn_neg = [it for it in items if it["category"] == "theory_negation" and it["is_negation"]]
    assert len(tn_neg) == 12, f"theory_negation phải có đúng 12 câu phủ định, hiện có {len(tn_neg)}"

    mtf = [it for it in items if it["category"] == "multi_and_tf"]
    assert sum(1 for it in mtf if it["type"] == "multi_choice") == 12
    assert sum(1 for it in mtf if it["type"] == "true_false") == 8

    # Cân bằng phân bố đáp án A/B/C/D (không lệch về một chữ cái)
    for lbl in ("A", "B", "C", "D"):
        assert 15 <= abcd_cnt[lbl] <= 27, f"Phân bố đáp án {lbl} bị lệch: {dict(abcd_cnt)}"


def test_val_dataset_ground_truth_pages_sections_and_5_chapters() -> None:
    items = _load_val()
    ps_raw = json.loads(PARENT_PATH.read_text(encoding="utf-8"))
    ps_map = {x["section_id"]: x for x in (ps_raw.values() if isinstance(ps_raw, dict) else ps_raw)}
    docs = [
        json.loads(ln)
        for ln in DOCSTORE_PATH.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    chapters_covered: set[int] = set()
    for it in items:
        if it["category"] == "out_of_scope":
            continue
        sid = it["gold_section_id"]
        pg = it["gold_page"]
        assert sid in ps_map, f"{it['id']}: gold_section_id '{sid}' không tồn tại trong parent_sections.json"
        sec = ps_map[sid]
        assert sec["page_start"] <= pg <= sec["page_end"], (
            f"{it['id']}: gold_page={pg} nằm ngoài dải [{sec['page_start']}..{sec['page_end']}] của {sid}"
        )
        assert any((d.get("page_start") or 0) <= pg <= (d.get("page_end") or 0) for d in docs), (
            f"{it['id']}: gold_page={pg} không có chunk nào trong docstore.jsonl"
        )
        chapters_covered.add(int(sec["chapter"]))

    assert chapters_covered == {1, 2, 3, 4, 5}, f"Phải phủ đủ 5 chương, hiện phủ: {chapters_covered}"


def test_val_dataset_20_calculations_sympy_verified() -> None:
    by_id = {it["id"]: it for it in _load_val()}

    # 16 câu calculation trắc nghiệm đối chiếu trực tiếp qua match_numeric_to_options (<= 1%)
    mcq_checks: list[tuple[str, float, str]] = [
        ("val_091", calc_bit_duration("500 kbit/s")["us"], "µs"),
        ("val_092", calc_propagation_delay("1200 m")["us"], "µs"),
        ("val_093", convert_data_units(2, "kB", "bit")["value"], "bit"),
        ("val_094", calc_bit_rate_from_baud(9600, 4)["value"], "bit/s"),
        ("val_095", calc_csma_cd_min_frame(100, "100 Mbit/s")["value"], "bit"),
        ("val_096", calc_csma_cd_min_frame(2500, "10 Mbit/s")["value"], "bit"),
        ("val_097", float(calc_hamming_error_detect(6)["value"]), "bit"),
        ("val_098", float(calc_hamming_error_correct(5)["value"]), "bit"),
        ("val_099", float(8 * ((1.0 - 1e-3) ** 11) / 11.0), ""),
        ("val_101", float(calc_rs485_unit_load("1/4")["value"]), ""),
        ("val_102", calc_rs485_parallel_resistance(120, 120)["value"], "ohm"),
        ("val_103", calc_nyquist_capacity(3000, 4)["value"], "bit/s"),
        ("val_104", calc_shannon_capacity(3000, 30)["kbit_s"], "kbit/s"),
        ("val_105", float(calc_profibus_uart_frame_bits(20)["value"]), "bit"),
        ("val_106", calc_frame_tx_time(220, "500 kbit/s")["us"], "µs"),
        ("val_107", float(calc_can_frame_total_bits(8, False)["value"]), "bit"),
    ]
    for qid, val, unit in mcq_checks:
        it = by_id[qid]
        m = match_numeric_to_options(val, it["options"], computed_unit=unit, rel_tol=0.01, stem_hint=it["question"])
        assert m["matched"] and m["label"] == it["answer"], f"{qid} lệch khớp SymPy: {m} vs gold={it['answer']}"

    # 4 câu calculation tự luận số mở
    assert by_id["val_100"]["answer"] == calc_crc_remainder("110101", "1011")["value"] == "111"
    assert abs(float(by_id["val_108"]["answer"].split()[0]) - calc_modbus_rtu_t35_t15(9600, 11, "t35")["t35_ms"]) < 0.01
    assert abs(float(by_id["val_109"]["answer"].split()[0]) - calc_asi_cycle_time(31, False)["ms"]) < 1e-6
    assert abs(float(by_id["val_110"]["answer"].split()[0]) - calc_ethernet_slot_time("10 Mbit/s")["us"]) < 1e-6
