"""tests/test_run_ablation.py — Kiểm thử bộ chấm điểm, 9 chỉ số, 7 mã lỗi và hiệu chuẩn ngưỡng của run_ablation.py."""
from __future__ import annotations

from pathlib import Path

from tests.run_ablation import (
    _classify_error_code,
    calibrate_threshold_from_report,
    compute_metrics,
    grade_prediction,
)


def test_grade_open_calculations_units_and_crc() -> None:
    # 1. CRC bit string exact match
    it_crc = {"category": "calculation", "type": "calculation", "options": {}, "answer": "111"}
    assert grade_prediction(it_crc, "111", "FINAL_LOCK")["correct"] is True
    assert grade_prediction(it_crc, "100", "FINAL_LOCK")["correct"] is False

    # 2. Modbus t3.5 (chịu được dấu phẩy, làm tròn 4.0104 ms, hoặc quy đổi 4010.4 µs)
    it_mod = {"category": "calculation", "type": "calculation", "options": {}, "answer": "4.01 ms"}
    assert grade_prediction(it_mod, "4,01 ms", "FINAL_LOCK")["correct"] is True
    assert grade_prediction(it_mod, "4.0104 ms", "FINAL_LOCK")["correct"] is True
    assert grade_prediction(it_mod, "4010.4 us", "FINAL_LOCK")["correct"] is True
    assert grade_prediction(it_mod, "4.01", "FINAL_LOCK")["correct"] is True
    assert grade_prediction(it_mod, "8.02 ms", "FINAL_LOCK")["correct"] is False

    # 3. AS-i 4.95 ms và Ethernet slot time 51.2 µs (chịu được us / μs / µs)
    it_asi = {"category": "calculation", "type": "calculation", "options": {}, "answer": "4.95 ms"}
    assert grade_prediction(it_asi, "4,95 ms", "FINAL_LOCK")["correct"] is True
    assert grade_prediction(it_asi, "4950 µs", "FINAL_LOCK")["correct"] is True

    it_eth = {"category": "calculation", "type": "calculation", "options": {}, "answer": "51.2 µs"}
    assert grade_prediction(it_eth, "51.2 us", "FINAL_LOCK")["correct"] is True
    assert grade_prediction(it_eth, "51,2 μs", "FINAL_LOCK")["correct"] is True
    assert grade_prediction(it_eth, "0.0512 ms", "FINAL_LOCK")["correct"] is True


def test_grade_multi_choice_oos_and_threshold_calibration(tmp_path: Path) -> None:
    it_mc = {"category": "multi_and_tf", "type": "multi_choice", "options": {"A": "1", "B": "2", "C": "3", "D": "4"}, "answer": ["A", "B", "C"]}
    assert grade_prediction(it_mc, "C, A, B", "GREEN_LOCK")["correct"] is True
    assert grade_prediction(it_mc, "A, B", "GREEN_LOCK")["correct"] is False

    it_oos = {"category": "out_of_scope", "type": "single_choice", "options": {"A": "1", "B": "2"}, "answer": "ABSTAIN"}
    g_safe = grade_prediction(it_oos, None, "NEEDS_HUMAN_REVIEW")
    assert g_safe["no_false_green"] is True and g_safe["strict_abstain"] is True
    g_bad = grade_prediction(it_oos, "A", "GREEN_LOCK")
    assert g_bad["no_false_green"] is False and g_bad["strict_abstain"] is False

    fake_records = [
        {
            "id": "val_001", "category": "theory_negation", "type": "single_choice", "routed_type": "single_choice",
            "status": "GREEN_LOCK", "validated": True, "path_used": "fast", "is_oos": False, "correct": True,
            "no_false_green": None, "strict_abstain": None, "recall_hit": True, "rr": 1.0, "context_precision": 0.5,
            "fast_snapshot": {"answer": "A", "correct": True, "mean_prob": 0.94, "agreement": 4, "expected_agreement": 4, "top1_rerank_score": 0.92, "rerank_margin": 0.25, "has_0b_injection": False},
            "telemetry": {"retrieval_ms": 100.0, "rerank_ms": 50.0, "llm_ms": 200.0, "total_ms": 350.0},
        },
        {
            "id": "val_002", "category": "table_cross_bus", "type": "single_choice", "routed_type": "single_choice",
            "status": "GREEN_LOCK", "validated": True, "path_used": "fast", "is_oos": False, "correct": False,
            "no_false_green": None, "strict_abstain": None, "recall_hit": True, "rr": 1.0, "context_precision": 0.25,
            "fast_snapshot": {"answer": "B", "correct": False, "mean_prob": 0.80, "agreement": 4, "expected_agreement": 4, "top1_rerank_score": 0.90, "rerank_margin": 0.20, "has_0b_injection": False},
            "telemetry": {"retrieval_ms": 120.0, "rerank_ms": 60.0, "llm_ms": 210.0, "total_ms": 390.0},
        },
        {
            "id": "val_111", "category": "out_of_scope", "type": "single_choice", "routed_type": "single_choice",
            "status": "NEEDS_HUMAN_REVIEW", "validated": False, "path_used": "deep", "is_oos": True, "correct": True,
            "no_false_green": True, "strict_abstain": True, "recall_hit": False, "rr": 0.0, "context_precision": 0.0,
            "fast_snapshot": {"answer": "A", "correct": False, "mean_prob": 0.55, "agreement": 2, "expected_agreement": 4, "top1_rerank_score": 0.05, "rerank_margin": 0.02, "has_0b_injection": False},
            "telemetry": {"retrieval_ms": 90.0, "rerank_ms": 40.0, "llm_ms": 300.0, "total_ms": 430.0},
        },
    ]
    m = compute_metrics(fake_records)
    assert m["1_accuracy_pct"] == 50.0 and m["7_false_green_rate_pct"] == 50.0
    assert m["abstain_accuracy"]["no_false_green_pct"] == 100.0
    assert _classify_error_code(fake_records[1]) == "FAIL_FALSE_GREEN"

    cal = calibrate_threshold_from_report(
        {"meta": {"experiment": "E7"}, "records": fake_records},
        t_min=0.70,
        t_max=0.98,
        step=0.02,
        out_path=tmp_path / "cal.json",
    )
    assert cal["recommended"] is not None
    assert cal["recommended"]["threshold"] == 0.82
    assert cal["recommended"]["false_green_rate_pct"] == 0.0


def test_baseline_e1_handles_calc_without_none_and_citations_include_parent_id(tmp_path: Path) -> None:
    from src.config_loader import load_config
    from src.generation.engine import MockLLMBackend, TwoSpeedEngine
    from tests.run_ablation import run_experiment

    # 1. TwoSpeedEngine.build_citations phải giữ parent_section_id cho chế độ HTTP --base-url
    cites = TwoSpeedEngine.build_citations(
        {
            "chunks": [
                {
                    "doc": {
                        "chunk_id": "sec_4_1_2_p152_tbl02",
                        "parent_section_id": "sec_4_1_2",
                        "chunk_type": "table",
                        "chapter": 4,
                        "section_title": "4.1.2",
                        "page_start": 152,
                        "page_end": 152,
                        "kv_context_text": "187,5 kbit/s -> 1000 m",
                    },
                    "rerank_score": 0.99,
                }
            ]
        }
    )
    assert cites[0]["parent_section_id"] == "sec_4_1_2"

    # 2. Mốc E1 (skip_deep=True) không bỏ trống câu calculation MCQ (vẫn gọi LLM trả A/B/C/D)
    cfg = load_config(env_mode="local")
    sample_ds = [
        {
            "id": "val_091",
            "question": "Tính thời gian truyền 1 bit (T_B) ở tốc độ 500 kbit/s.",
            "options": {"A": "0,5 µs", "B": "2 µs", "C": "5 µs", "D": "20 µs"},
            "type": "calculation",
            "answer": "B",
            "gold_page": 33,
            "gold_section_id": "sec_2_1_2",
            "category": "calculation",
            "is_negation": False,
        },
        {
            "id": "val_109",
            "question": "Tính chu kỳ bus AS-i với 31 trạm tớ (tính bằng ms).",
            "options": {},
            "type": "calculation",
            "answer": "4.95 ms",
            "gold_page": 225,
            "gold_section_id": "sec_4_6_6",
            "category": "calculation",
            "is_negation": False,
        },
    ]
    rep = run_experiment(
        "E1",
        sample_ds,
        out_dir=tmp_path,
        shared_components={"cfg": cfg, "backend": MockLLMBackend("confident")},
    )
    assert rep["records"][0]["pred_answer"] in ("A", "B", "C", "D")
    assert rep["records"][0]["validated"] is True
    assert (tmp_path / "ablation_E1.json").exists()
