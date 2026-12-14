"""tests/test_antigravity_fixes.py — Kiểm thử hồi quy sống xác nhận đã vá sạch 10/10 lỗi kiểm toán Antigravity."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ["ENV_MODE"] = "local"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["AI4I_NO_AUTOINIT"] = "1"

from fastapi.testclient import TestClient

from src.app import create_app
from src.config_loader import load_config
from src.generation.engine import (
    BaseLLMBackend,
    MockLLMBackend,
    OllamaBackend,
    TransformersBackend,
    TwoSpeedEngine,
    VLLMBackend,
    _truncate_prompt_to_budget,
    build_llm_backend,
)
from src.generation.formulas_catalog import (
    _extract_all_numbers_and_units,
    convert_data_units,
    execute_formula,
)
from src.generation.router import route_question
from src.retrieval.retriever import _match_whole_term, _truncate_lines_to_words
from src.validation.validator import validate_answer


def test_fix2_validator_allows_technical_loi_terms() -> None:
    r1 = validate_answer("single_choice", "KET_LUAN: Khung lỗi CAN gồm 6 bit trội và 8 bit lặn.", [])
    assert r1["valid"] is True and "Khung lỗi CAN" in r1["answer"]

    r2 = validate_answer("calculation", "KET_LUAN: 10^-3 (tỉ lệ lỗi bit)", [])
    assert r2["valid"] is True and "10^-3" in r2["answer"]

    # Lỗi thực thi hệ thống thật vẫn phải bị chặn
    r3 = validate_answer("calculation", "Lỗi cú pháp sandbox timeout", [])
    assert r3["valid"] is False and r3["status"] == "NEEDS_HUMAN_REVIEW"


def test_fix3_engine_keeps_0b_in_deep_path_tf_dot_and_5_options() -> None:
    cfg = load_config(env_mode="local")
    seen_prompts: list[str] = []

    class SpyBackend(BaseLLMBackend):
        def score_first_token(self, prompts, candidate_tokens):
            seen_prompts.extend(prompts)
            if set(candidate_tokens) == {"Y", "N"}:
                return [{"Y": 0.96, "N": 0.04} for _ in prompts]
            return [{c: (0.96 if c == "E" else 0.01) for c in candidate_tokens} for _ in prompts]

        def generate_text(self, prompts, max_tokens=180, temperature=0.0):
            seen_prompts.extend(prompts)
            return ["Phân tích theo Ma trận 0B.\nKET_LUAN: B" for _ in prompts]

    class StubRetWith0B:
        def retrieve(self, stem, options=None, **kwargs):
            return {
                "context_text": (
                    "[TÀI SẢN 0B — MA TRẬN ĐỐI CHIẾU BUS]\n"
                    "# Bảng tổng hợp\n\n"
                    "| Bus | Tốc độ |\n|---|---|\n| PROFIBUS-PA | 31.25 kbit/s |\n\n"
                    "[Chương 4 | Trang 152] Chi tiết DP."
                ),
                "chunks": [{"doc": {"chunk_id": "c1", "parent_section_id": "sec_1", "page_start": 152, "page_end": 152, "kv_context_text": "DP"}, "rerank_score": 0.95}],
                "top1_rerank_score": 0.95,
                "rerank_margin": 0.25,
                "has_0b_injection": True,
                "injected_0b_ids": ["master_bus_matrix"],
                "query_embedding": None,
                "telemetry": {"embed_ms": 1.0, "bm25_ms": 1.0, "rerank_ms": 2.0, "total_retrieval_ms": 4.0},
            }

        def get_parent_context(self, section_ids, word_budget=2200):
            return "[Mục cha 4.1.2 | Trang 151-154] Nội dung mục cha."

    eng = TwoSpeedEngine(cfg, StubRetWith0B(), SpyBackend())

    # 3a. Deep-Path vẫn giữ TRỌN VẸN bảng [TÀI SẢN 0B] (kể cả sau \n\n) cùng với mục cha
    seen_prompts.clear()
    res_deep = eng.solve("So sánh PROFIBUS-DP và PA?", {"A": "1", "B": "2", "C": "3", "D": "4"}, force_deep=True)
    assert res_deep["answer"] == "B"
    assert any("[TÀI SẢN 0B" in p and "| PROFIBUS-PA | 31.25 kbit/s |" in p and "Nội dung mục cha" in p for p in seen_prompts)

    # 3b. True/False có dấu chấm "Đúng." / "Sai." -> chạy đúng nhánh Y/N, trả "Đúng"
    res_tf = eng.solve("Chuẩn CAN dùng bit 0 là mức trội.", {"A": "Đúng.", "B": "Sai."}, skip_deep=True)
    assert res_tf["question_type"] == "true_false" and res_tf["answer"] == "Đúng"

    # 3c. Single-choice 5 và 6 phương án (A..E, A..F) -> không crash IndexError, không rơi sang multi_choice
    opts5 = {"A": "1", "B": "2", "C": "3", "D": "4", "E": "5"}
    res_5 = eng.solve("Chọn 1 đáp án đúng:", opts5, skip_deep=True)
    assert res_5["question_type"] == "single_choice" and res_5["answer"] in ("A", "B", "C", "D", "E")
    assert "," not in str(res_5["answer"]) and res_5["fast_path"]["expected_agreement"] == 5

    opts6 = {"A": "1", "B": "2", "C": "3", "D": "4", "E": "5", "F": "31.25 kbit/s"}
    eng_mock6 = TwoSpeedEngine(cfg, StubRetWith0B(), MockLLMBackend("confident"))
    res_6 = eng_mock6.solve("Chọn 1 đáp án đúng:", opts6, skip_deep=True)
    assert res_6["question_type"] == "single_choice" and res_6["answer"] == "F"
    assert res_6["fast_path"]["expected_agreement"] == 6


def test_fix4_token_truncation_guards_max_model_len() -> None:
    class FakeTok:
        def encode(self, s, add_special_tokens=False):
            return s.split()
        def decode(self, ids, skip_special_tokens=False):
            return " ".join(ids)

    big = "SYSTEM_HEADER " + ("noi_dung_rat_dai " * 2000) + "CAU_HOI_CUOI: A.1 B.2"
    cut = _truncate_prompt_to_budget(big, FakeTok(), max_input_tokens=500)
    assert len(cut.split()) <= 520
    assert "SYSTEM_HEADER" in cut and "CAU_HOI_CUOI:" in cut

    # Kiểm chứng cắt bảng theo ranh giới dòng không làm bẹp cấu trúc Markdown
    md_tbl = "| Cột 1 | Cột 2 |\n|---|---|\n" + "\n".join(f"| Hàng {i} | Giá trị {i} |" for i in range(60))
    cut_tbl = _truncate_lines_to_words(md_tbl, max_words=60)
    assert "\n|---|---|\n" in cut_tbl and len(cut_tbl.splitlines()) >= 4

    # Kiểm chứng VLLMBackend thật sự cắt prompt theo max_model_len - max_tokens - 64 trước llm.generate
    captured: list[str] = []
    vb = VLLMBackend.__new__(VLLMBackend)
    vb.tokenizer = FakeTok()
    vb.max_model_len = 900
    vb.logprobs_k = 20
    vb._SamplingParams = lambda **kw: kw

    class FakeLLM:
        def generate(self, prompts, params, use_tqdm=False):
            captured.extend(prompts)
            class _Out:
                class _Seq:
                    text = "KET_LUAN: A"
                outputs = [_Seq()]
            return [_Out() for _ in prompts]

    vb.llm = FakeLLM()
    vb.generate_text([big], max_tokens=180, temperature=0.0)
    assert captured and len(captured[0].split()) <= (900 - 180 - 64) + 25


def test_fix5_formulas_book_over_world_and_case_units() -> None:
    # Trang 28: 1 kbit = 1024 bit, 1 Mbit = 1024 kbit (data_size), trong khi data_rate vẫn là 1000
    assert convert_data_units(1, "kbit", "bit")["value"] == 1024.0
    assert convert_data_units(1, "Mbit", "kbit")["value"] == 1024.0
    assert convert_data_units(1, "kbit/s", "bit/s")["value"] == 1000.0

    # Phân biệt hoa/thường kB vs kb, MB, MΩ, KiB/MiB/GiB và B độc lập
    assert convert_data_units(1, "kB", "bit")["value"] == 8192.0
    assert convert_data_units(1, "KiB", "bit")["value"] == 8192.0
    assert convert_data_units(1, "MB", "byte")["value"] == 1024.0 * 1024.0
    assert convert_data_units(1, "MiB", "byte")["value"] == 1024.0 * 1024.0
    assert convert_data_units(1, "MΩ", "ohm")["value"] == 1_000_000.0
    pairs_b = _extract_all_numbers_and_units("Khung dài 64 B tối đa và bộ đệm 4 KiB")
    assert pairs_b == [(64.0, "B"), (4.0, "KiB")]

    # Trang 225-226: AS-i 31 slave = 4.95 ms
    r_asi = execute_formula("calc_asi_cycle_time", {"num_slaves": 31})
    assert r_asi["ok"] and abs(r_asi["result"]["value"] - 4.95) < 1e-6


def test_fix7_fix9_deep_calc_fields_and_ollama_safety() -> None:
    cfg = load_config(env_mode="local")

    class StubRetCalc:
        def retrieve(self, stem, options=None, **kwargs):
            return {
                "context_text": "Tốc độ truyền 500 kbit/s.",
                "zero_b_text": "",
                "chunks": [],
                "top1_rerank_score": 0.9,
                "rerank_margin": 0.2,
                "has_0b_injection": False,
                "injected_0b_ids": [],
                "query_embedding": None,
                "telemetry": {"embed_ms": 1.0, "bm25_ms": 1.0, "rerank_ms": 1.0, "total_retrieval_ms": 3.0},
            }

    eng = TwoSpeedEngine(cfg, StubRetCalc(), MockLLMBackend("confident"))
    r_calc = eng.solve("Tính thời gian truyền 1 bit ở tốc độ 500 kbit/s?", {"A": "1 us", "B": "2 us", "C": "4 us", "D": "8 us"})
    assert r_calc["answer"] == "B"
    assert r_calc["confidence"] == 1.0
    assert r_calc["deep_path"]["formula_id"] == "calc_bit_duration"
    assert r_calc["deep_path"]["computed_value"] == 2.0
    assert r_calc["deep_path"]["computed_unit"] == "µs"

    # OllamaBackend không bọc chồng <|im_start|> và không khóa GREEN_LOCK nhầm khi trả lời dài
    ol = OllamaBackend(cfg)
    rendered = ol.render_chat([{"role": "system", "content": "SYS_RULE"}, {"role": "user", "content": "USER_Q"}])
    assert "<|im_start|>" not in rendered
    msgs = ol._build_messages(rendered)
    assert msgs == [{"role": "system", "content": "SYS_RULE"}, {"role": "user", "content": "USER_Q"}]

    # Giả lập phản hồi gọn vs phản hồi dài có giải thích
    responses = iter(["C", "A không đúng, đáp án là C"])
    ol._call_chat = lambda prompt, max_tokens=16, temperature=0.0: next(responses)  # type: ignore[method-assign]
    p_strict, p_verbose = ol.score_first_token(["p1", "p2"], ["A", "B", "C", "D"])
    assert p_strict["C"] == 0.94
    assert max(p_verbose.values()) == 0.72  # < ngưỡng 0.88 -> không khóa nhầm GREEN_LOCK


def test_option_b_router_vietnamese_tinh_tf_priority_and_multi() -> None:
    # 1. Cụm danh từ ghép chứa 'tính' không kích hoạt calculation
    r_rt = route_question(
        "Mạng Ethernet chuyển mạch cải thiện mạnh tính thời gian thực và tính ổn định đúng hay sai?",
        {},
    )
    assert r_rt["question_type"] == "true_false" and r_rt["is_calculation"] is False

    r_noun = route_question(
        "Ưu điểm về tính năng, đặc tính, tính tiền định và tính đối xứng trên máy tính là gì?",
        {"A": "Chống nhiễu", "B": "Tốc độ thấp", "C": "Tốn dây", "D": "Không cách ly"},
    )
    assert r_noun["question_type"] == "single_choice" and r_noun["is_calculation"] is False

    # 2. Câu Đúng/Sai chứa khái niệm tính toán vẫn ưu tiên true_false
    r_tf_hd = route_question(
        "Nhận định sau đúng hay sai: Phương pháp parity 2 chiều đạt khoảng cách Hamming HD = 4.",
        {},
    )
    assert r_tf_hd["question_type"] == "true_false" and r_tf_hd["is_calculation"] is False

    # 3. Động từ 'tính' thật sự vẫn giữ calculation
    r_calc = route_question("Tính thời gian truyền 1 bit ở tốc độ 500 kbit/s.", {"A": "1 us", "B": "2 us"})
    assert r_calc["question_type"] == "calculation" and r_calc["is_calculation"] is True

    # 4. Mẫu tổng quát 'chọn tất cả các <danh từ>' vào multi_choice
    r_multi = route_question(
        "Chọn tất cả các lợi ích và dịch vụ của bus trường:",
        {"A": "Giảm dây", "B": "Chẩn đoán", "C": "Mở rộng", "D": "Không cần nguồn"},
    )
    assert r_multi["question_type"] == "multi_choice"


def test_fix6_whole_word_0b_triggers() -> None:
    assert _match_whole_term("ed", "high speed ethernet hay shielded twisted pair") is False
    assert _match_whole_term("las", "class a và ch1") is False
    assert _match_whole_term("h1", "class a và ch1") is False
    assert _match_whole_term("asi", "basic cycle") is False
    assert _match_whole_term("ed", "trường kết thúc ed của khung profibus") is True
    assert _match_whole_term("las", "bộ điều độ las trong foundation fieldbus h1") is True


def test_fix7_fix8_fix9_fix10_telemetry_ui_ollama_and_negation(tmp_path: Path) -> None:
    # Fix #10: phủ định "không bao gồm" / "không dùng" / "không thể"
    assert route_question("Giao thức nào không bao gồm lớp trình diễn?", {"A": "1", "B": "2"})["is_negation"] is True
    assert route_question("Hệ thống nào không dùng RS-485?", {"A": "1", "B": "2"})["is_negation"] is True

    # Fix #9: OllamaBackend được đấu nối đúng trong build_llm_backend
    cfg_ol = load_config(env_mode="local")
    cfg_ol["runtime"]["llm_backend"] = "ollama"
    assert isinstance(build_llm_backend(cfg_ol), OllamaBackend)

    # Fix #8: app.js highlightSafe chạy trên raw text trước escapeHtml (không hỏng &#39;)
    js_txt = Path("src/ui/app.js").read_text(encoding="utf-8")
    assert "dp.calc_trace" in js_txt
    assert "escapeHtml(m[0])" in js_txt

    # Fix #7: /api/ask ghi retrieval_ms > 0 & /api/ask_stream True/False trả agreement "1/1"
    cfg = load_config(env_mode="local")
    class StubRet:
        def retrieve(self, stem, options=None, **kwargs):
            return {
                "context_text": "CAN bit 0 trội.",
                "chunks": [{"doc": {"chunk_id": "c1", "page_start": 183, "page_end": 183, "kv_context_text": "CAN bit 0 trội."}, "rerank_score": 0.96}],
                "top1_rerank_score": 0.96,
                "rerank_margin": 0.25,
                "has_0b_injection": False,
                "injected_0b_ids": [],
                "query_embedding": None,
                "telemetry": {"embed_ms": 2.0, "bm25_ms": 1.0, "rerank_ms": 5.0, "total_retrieval_ms": 8.0},
            }

    log_f = tmp_path / "bench.jsonl"
    app = create_app(cfg=cfg, retriever=StubRet(), engine=TwoSpeedEngine(cfg, StubRet(), MockLLMBackend("confident")), latency_log_path=log_f)
    with TestClient(app) as client:
        r_sync = client.post("/api/ask", json={"raw_text": "Phát biểu sau Đúng hay Sai: Bit 1 là mức trội trong mạng CAN."})
        assert r_sync.status_code == 200
        log_rec = json.loads(log_f.read_text(encoding="utf-8").splitlines()[-1])
        assert log_rec["retrieval_ms"] == 8.0

        r_sse = client.post("/api/ask_stream", json={"raw_text": "Phát biểu sau Đúng hay Sai: Bit 1 là mức trội trong mạng CAN."})
        assert '"agreement": "1/1"' in r_sse.text


def test_day9_ablation_fixes_negation_oos_tf_and_validator() -> None:
    cfg = load_config(env_mode="local")
    assert cfg["routing"]["deep_path_max_tokens"] >= 300

    # 1. Khử từ phủ định ở tiêu đề câu hỏi cho Prompt 2 (chống Double Negation)
    s1 = TwoSpeedEngine._neutralize_stem_for_yn("Thành phần nào sau đây KHÔNG thuộc 7 lớp của mô hình ISO/OSI?")
    assert "không" not in s1.lower() and "thuộc 7 lớp" in s1.lower()
    s2 = TwoSpeedEngine._neutralize_stem_for_yn("Phát biểu nào sau đây KHÔNG đúng về mạng CAN?")
    assert "không đúng" not in s2.lower() and "đúng" in s2.lower()

    # 2. Validator hỗ trợ KẾT LUẬN có dấu và chặn KHONG_CO_THONG_TIN -> NEEDS_HUMAN_REVIEW
    assert validate_answer("single_choice", "Giải thích ngắn.\nKẾT LUẬN: B")["answer"] == "B"
    ab = validate_answer("single_choice", "Không có trong sách.\nKET_LUAN: KHONG_CO_THONG_TIN")
    assert ab["valid"] is False and ab["answer"] is None and ab["status"] == "NEEDS_HUMAN_REVIEW"

    # 3. true_false với top1=0.86 < 0.92 KHÔNG được GREEN_LOCK (chặn OOS EtherCAT G)
    class LowTFRet:
        def retrieve(self, stem, options=None, **kwargs):
            return {
                "context_text": "Ethernet 2006.",
                "chunks": [{"doc": {"chunk_id": "sec_4_8_p239_c01", "parent_section_id": "sec_4_8", "page_start": 239, "page_end": 239, "kv_context_text": "Ethernet 2006."}, "rerank_score": 0.86}],
                "top1_rerank_score": 0.86,
                "rerank_margin": 0.50,
                "has_0b_injection": False,
                "injected_0b_ids": [],
                "query_embedding": None,
                "telemetry": {"embed_ms": 2.0, "bm25_ms": 1.0, "rerank_ms": 5.0, "total_retrieval_ms": 8.0},
            }

        def get_parent_context(self, section_ids, word_budget=2200):
            return "Ethernet 2006."

    class AbstainBackend(MockLLMBackend):
        def generate_text(self, prompts, max_tokens=180, temperature=0.0):
            return ["Tài liệu 2006 không đề cập EtherCAT G.\nKET_LUAN: KHONG_CO_THONG_TIN"]

    eng_tf = TwoSpeedEngine(cfg, LowTFRet(), AbstainBackend("confident"))
    r_oos_tf = eng_tf.solve("Nhận định sau đúng hay sai: Công nghệ EtherCAT G nâng băng thông lên 10 Gbit/s.")
    assert r_oos_tf["path_used"] == "deep"
    assert r_oos_tf["status"] == "NEEDS_HUMAN_REVIEW" and r_oos_tf["answer"] is None

    # 4. OOS evidence floor: top1 < 0.35 ở Deep-Path lập tức trả NEEDS_HUMAN_REVIEW
    class VeryLowRet(LowTFRet):
        def retrieve(self, stem, options=None, **kwargs):
            d = super().retrieve(stem, options, **kwargs)
            d["top1_rerank_score"] = 0.08
            d["chunks"][0]["rerank_score"] = 0.08
            return d

    eng_oos = TwoSpeedEngine(cfg, VeryLowRet(), MockLLMBackend("ambiguous"))
    r_oos = eng_oos.solve("Chuẩn PROFINET over TSN quy định Time-Aware Shaper ở chuẩn IEEE nào?", {"A": "802.1Qbv", "B": "802.1Qbu"})
    assert r_oos["status"] == "NEEDS_HUMAN_REVIEW" and r_oos["answer"] is None

    # 5. Deep-Path phải bảo toàn Thẻ Tri Thức Top-4 (parent_section_id=None) + chạy Finalizer 24 token khi Prompt 4 bị cắt cụt
    captured_prompts: list[str] = []

    class CardAndTruncRet(LowTFRet):
        def retrieve(self, stem, options=None, **kwargs):
            return {
                "context_text": "[Thẻ Tri thức] Router lớp 3.",
                "zero_b_text": "",
                "chunks": [
                    {
                        "doc": {
                            "chunk_id": "card_network_interconnect_devices",
                            "parent_section_id": None,
                            "page_start": 144,
                            "page_end": 144,
                            "kv_context_text": "[Thẻ Tri thức] Router hoạt động ở lớp 3 (Network).",
                        },
                        "rerank_score": 0.9997,
                    },
                    {
                        "doc": {
                            "chunk_id": "sec_3_4_2_p143_c01",
                            "parent_section_id": "sec_3_4_2",
                            "page_start": 143,
                            "page_end": 143,
                            "kv_context_text": "Cầu nối lớp 2 LLC.",
                        },
                        "rerank_score": 0.998,
                    },
                ],
                "top1_rerank_score": 0.9997,
                "rerank_margin": 0.001,
                "has_0b_injection": True,
                "injected_0b_ids": ["card_network_interconnect_devices"],
                "query_embedding": None,
                "telemetry": {"embed_ms": 2.0, "bm25_ms": 1.0, "rerank_ms": 5.0, "total_retrieval_ms": 8.0},
            }

        def get_parent_context(self, section_ids, word_budget=2200):
            return "[Mục cha 3.4.2] Cầu nối lớp 2 LLC."

    class TruncThenFinalizeBackend(MockLLMBackend):
        def __init__(self) -> None:
            super().__init__("ambiguous")
            self.calls = 0

        def generate_text(self, prompts, max_tokens=180, temperature=0.0):
            captured_prompts.extend(prompts)
            self.calls += 1
            if self.calls == 1:
                return ["Phân tích dài bị cắt cụt trước khi kịp ghi nhãn kết luận..."]
            return ["KET_LUAN: C"]

    eng_fin = TwoSpeedEngine(cfg, CardAndTruncRet(), TruncThenFinalizeBackend())
    r_fin = eng_fin.solve(
        "Thiết bị nào hoạt động ở lớp 3?",
        {"A": "Repeater", "B": "Bridge", "C": "Router", "D": "Hub"},
    )
    assert any("Router hoạt động ở lớp 3" in p for p in captured_prompts)
    assert r_fin["answer"] == "C" and r_fin["status"] == "DEEP_CONFIRMED"


def test_buzzer_safety_no_wrong_flash_full_negation_and_open_ended_guards(tmp_path: Path) -> None:
    cfg = load_config(env_mode="local")

    # 1. SSE Beat 2 (YELLOW_VERIFYING) TUYỆT ĐỐI KHÔNG lộ chữ cái đáp án chưa kiểm chứng
    class LowConfRet:
        def retrieve(self, stem, options=None, **kwargs):
            return {
                "context_text": "[Chương 4 | Trang 152] PROFIBUS-DP 187.5 kbit/s đạt 1000 m.",
                "chunks": [{"doc": {"chunk_id": "c1", "parent_section_id": "sec_4_1_2", "page_start": 152, "page_end": 152, "kv_context_text": "1000 m"}, "rerank_score": 0.58}],
                "top1_rerank_score": 0.58,
                "rerank_margin": 0.05,
                "has_0b_injection": False,
                "injected_0b_ids": [],
                "query_embedding": None,
                "telemetry": {"embed_ms": 1.0, "bm25_ms": 1.0, "rerank_ms": 3.0, "total_retrieval_ms": 5.0},
            }

        def get_parent_context(self, section_ids, word_budget=2200):
            return "[Mục cha 4.1.2] PROFIBUS-DP 187.5 kbit/s -> 1000 m."

    app = create_app(
        cfg=cfg,
        retriever=LowConfRet(),
        engine=TwoSpeedEngine(cfg, LowConfRet(), MockLLMBackend("ambiguous")),
        latency_log_path=tmp_path / "buzzer.jsonl",
    )
    with TestClient(app) as client:
        r = client.post(
            "/api/ask_stream",
            json={
                "stem": "Ở tốc độ 187,5 kbit/s chiều dài tối đa PROFIBUS-DP là bao nhiêu?",
                "options": {"A": "100 m", "B": "400 m", "C": "1000 m", "D": "1200 m"},
            },
        )
        assert r.status_code == 200
        evs = {}
        cur = ""
        for ln in r.text.splitlines():
            if ln.startswith("event:"):
                cur = ln.split(":", 1)[1].strip()
            elif ln.startswith("data:"):
                evs[cur] = json.loads(ln.split(":", 1)[1].strip())
        assert evs["fast_path"]["status"] == "YELLOW_VERIFYING"
        assert evs["fast_path"]["answer"] is None
        assert evs["fast_path"]["probs"] == {}
        assert evs["final"]["status"] == "FINAL_LOCK" and evs["final"]["answer"] == "C"

    # 2. Khử phủ định đầy đủ cho val_008 ('KHÔNG bao gồm') & 'KHÔNG được sử dụng'
    n8 = TwoSpeedEngine._neutralize_stem_for_yn(
        "Kiến trúc giao thức của PROFIBUS-DP KHÔNG bao gồm lớp nào sau đây trong mô hình OSI?"
    )
    assert "không" not in n8.lower() and "bao gồm lớp nào" in n8.lower()
    n_used = TwoSpeedEngine._neutralize_stem_for_yn("Lớp nào sau đây KHÔNG được sử dụng trong PROFIBUS-DP?")
    assert "không" not in n_used.lower() and "được sử dụng" in n_used.lower()

    # 3. Chặn false-negation trên câu hỏi khẳng định (val_038, val_044) và câu Đúng/Sai
    assert route_question(
        "Theo Bảng 4.5, khoảng giá trị hex của Nhóm thông báo 2 và khoảng giá trị không hợp lệ lần lượt là gì?",
        {"A": "1", "B": "2"},
    )["is_negation"] is False
    assert route_question(
        "Theo Bảng 5.1, dịch vụ nào chỉ quy định phía PLC đáp ứng (X) mà không có yêu cầu từ PLC và không có khối chức năng có sẵn (0)?",
        {"A": "1", "B": "2"},
    )["is_negation"] is False
    assert route_question(
        "Nhận định sau đúng hay sai: Thời gian lan truyền không có quan hệ trực tiếp với tốc độ bit/s.",
        {},
    )["is_negation"] is False

    # 4. Bảo toàn dấu ngoặc đóng và thuật ngữ tiếng Anh chuyên ngành ('Error Frame', 'Watchdog timeout') ở câu hỏi mở
    v_par = validate_answer("single_choice", "KET_LUAN: Tối đa 128 trạm (khi dùng vi mạch 1/4 UL)", [])
    assert v_par["valid"] is True and v_par["answer"].endswith("(khi dùng vi mạch 1/4 UL)")
    v_en = validate_answer("single_choice", "KET_LUAN: Khung lỗi (Error Frame) và cơ chế Watchdog timeout.", [])
    assert v_en["valid"] is True and "Error Frame" in v_en["answer"]

    # 5. execute_formula chịu được khóa có hậu tố '(opt=...)' hoặc '|' và _extract_json_object chịu được backslash LaTeX (\mu)
    from src.generation.engine import _extract_json_object

    fx = execute_formula(
        "calc_frame_tx_time",
        {"frame_bits|num_bytes": 20, "bit_rate_bps": "500 kbit/s", "bits_per_byte(opt=11)": 11},
    )
    assert fx["ok"] is True and abs(fx["result"]["us"] - 440.0) < 1e-6
    j_ltx = _extract_json_object('{"formula_id":"custom_python","python_code":"print(\'440 \\mu s\')"}')
    assert j_ltx is not None and j_ltx["formula_id"] == "custom_python"

    # 6. Đề mẫu BTC: Câu 7 Hamming lý thuyết (1D parity) phải đi single_choice; 'những hệ thống/giao thức nào' phải đi multi_choice kể cả khi không ghi '(Chọn nhiều đáp án)'
    r_btc7 = route_question(
        "Khoảng cách Hamming của phương pháp kiểm tra bằng bit chẵn lẻ một chiều (1D parity bit) luôn bằng bao nhiêu?",
        {"A": "2", "B": "1", "C": "4", "D": "6"},
    )
    assert r_btc7["question_type"] == "single_choice" and r_btc7["is_calculation"] is False
    r_hd_calc = route_question(
        "Một mã kiểm lỗi có khoảng cách Hamming HD = 6. Số lỗi tối đa phát hiện được là bao nhiêu?",
        {"A": "5", "B": "6", "C": "3", "D": "2"},
    )
    assert r_hd_calc["question_type"] == "calculation" and r_hd_calc["is_calculation"] is True
    assert route_question(
        "Những hệ thống nào sau đây thuộc nhóm bus trường hoặc bus cảm biến/chấp hành được sử dụng rộng rãi?",
        {"A": "PROFIBUS", "B": "AS-i", "C": "Modbus", "D": "ATM"},
    )["question_type"] == "multi_choice"
    assert route_question(
        "Trong kiến trúc TCP/IP, những giao thức nào sau đây thuộc về Lớp ứng dụng?",
        {"A": "FTP", "B": "SMTP", "C": "SNMP", "D": "ARP"},
    )["question_type"] == "multi_choice"

    # 7. Khiên 2 bất biến chống đẩy nhầm câu lý thuyết chứa từ khóa toán (Shannon, Nyquist, Stuff bit, CRC, Slot Time, t3.5, Manchester) sang SymPy
    theory_traps = [
        (
            "Theo định lý Shannon, dung lượng kênh tối đa phụ thuộc vào yếu tố nào?",
            {"A": "Băng thông B và tỷ số S/N", "B": "Chiều dài cáp", "C": "Số lượng trạm", "D": "Điện trở đầu cuối"},
        ),
        (
            "Công thức định lý Nyquist cho kênh không nhiễu là gì?",
            {"A": "C = 2B log2(M)", "B": "C = B log2(1 + S/N)", "C": "TB = 1 / v", "D": "Rs = 2 Rb"},
        ),
        (
            "Trong mạng CAN, cơ chế chèn bit nhồi (stuff bit) được thực hiện sau bao nhiêu bit giống nhau liên tiếp?",
            {"A": "5 bit", "B": "4 bit", "C": "6 bit", "D": "8 bit"},
        ),
        (
            "Mạng CAN sử dụng mã CRC với đa thức sinh bậc mấy?",
            {"A": "Bậc 15", "B": "Bậc 16", "C": "Bậc 8", "D": "Bậc 32"},
        ),
        (
            "Trong Modbus RTU, các khung truyền được phân cách nhau bởi khoảng lặng t3.5 tối thiểu bằng bao nhiêu thời gian ký tự?",
            {"A": "3,5 ký tự", "B": "1,5 ký tự", "C": "11 bit", "D": "33 bit"},
        ),
        (
            "Trong chuẩn Ethernet IEEE 802.3, kích thước khung tối thiểu là bao nhiêu byte?",
            {"A": "64 byte", "B": "46 byte", "C": "1518 byte", "D": "512 byte"},
        ),
        (
            "Khi hai điện trở chặn đầu cuối mắc song song ở hai đầu bus RS-485, tác dụng chính là gì?",
            {"A": "Chống phản xạ tín hiệu", "B": "Tăng tốc độ truyền", "C": "Cấp nguồn 24V", "D": "Giảm nhiễu từ trường"},
        ),
    ]
    for q_trap, o_trap in theory_traps:
        rt = route_question(q_trap, o_trap)
        assert rt["question_type"] == "single_choice" and rt["is_calculation"] is False, f"Bị đẩy nhầm sang calculation: {q_trap} -> {rt}"


def test_explicit_multi_min_two_and_plural_auto_routing() -> None:
    # 1. Auto-routing cho câu nhiều đáp án dạng số nhiều tự nhiên (không cần chữ 'nào')
    for q_nat in (
        "Các phát biểu đúng về mạng CAN gồm:",
        "Những đặc điểm đúng của chuẩn RS-485 là:",
        "Các giao thức thuộc nhóm bus trường phổ biến bao gồm:",
        "Câu 2 (Nhiều đáp án): Giao thức nào thuộc lớp ứng dụng?",
    ):
        assert route_question(q_nat, {"A": "1", "B": "2", "C": "3", "D": "4"})["question_type"] == "multi_choice"

    # Bảo toàn câu ngoại trừ số nhiều vẫn là single_choice (chọn 1 ngoại lệ)
    r_exc = route_question("Các phát biểu sau đây đều đúng, ngoại trừ:", {"A": "1", "B": "2", "C": "3", "D": "4"})
    assert r_exc["question_type"] == "single_choice" and r_exc["is_negation"] is True

    # 2. Khi ép explicit_type="multi_choice", luôn trả tối thiểu 2 đáp án ngay cả khi chỉ 1 phương án > 0.5
    class _StubRet:
        def retrieve(self, stem, options=None, **kwargs):
            return {
                "context_text": "CAN dùng bit 0 làm bit trội.",
                "chunks": [{"doc": {"chunk_id": "c1", "parent_section_id": None, "kv_context_text": "CAN dùng bit 0 làm bit trội."}, "rerank_score": 0.95}],
                "top1_rerank_score": 0.95,
                "rerank_margin": 0.25,
                "has_0b_injection": False,
                "injected_0b_ids": [],
                "query_embedding": None,
                "telemetry": {"embed_ms": 1.0, "bm25_ms": 1.0, "rerank_ms": 1.0, "total_retrieval_ms": 3.0},
            }

        def get_parent_context(self, section_ids, word_budget=2200):
            return ""

    cfg = load_config(env_mode="local")
    eng = TwoSpeedEngine(cfg, _StubRet(), backend=MockLLMBackend(mode="confident"))
    r_min2 = eng.solve(
        "Chọn đáp án về CAN:",
        {"A": "Hỗ trợ đa chủ", "B": "Nội dung sai", "C": "Ý sai hoàn toàn", "D": "2500 Mbit/s sai"},
        explicit_type="multi_choice",
    )
    picks = [p.strip() for p in str(r_min2["answer"] or "").split(",") if p.strip()]
    assert len(picks) >= 2, f"multi_choice chỉ trả 1 đáp án: {r_min2}"

    # 3. Đúng/Sai không dấu A. Dung B. Sai vẫn trả về Đúng/Sai chuẩn xác
    r_tf_unacc = eng.solve(
        "mang can su dung bit 0 lam bit troi",
        {"A": "Dung", "B": "Sai"},
        explicit_type="true_false",
    )
    assert r_tf_unacc["question_type"] == "true_false" and r_tf_unacc["answer"] in ("Đúng", "Sai")

    # 4. Chặn nhận nhầm câu khẳng định có 'không sử dụng / không có / không được / lỗi sai' thành câu phủ định,
    #    và chặn 'tính tuần hoàn / tính đồng bộ / tính từ dưới lên' rơi nhầm sang calculation
    for q_pos in (
        "Chiều dài tối đa của một đoạn mạng RS-485 khi không sử dụng bộ lặp là bao nhiêu?",
        "Đặc điểm của dịch vụ giao tiếp không có xác nhận trong mô hình kết nối là gì?",
        "Mạng nào dùng cáp không được bọc kim chống nhiễu và có tốc độ bao nhiêu?",
        "Phương pháp phát hiện bit sai: sử dụng cơ chế nào?",
    ):
        rp = route_question(q_pos, {"A": "1", "B": "2", "C": "3", "D": "4"})
        assert rp["is_negation"] is False, f"Nhận nhầm phủ định: {q_pos} -> {rp}"

    for q_th in (
        "Hệ thống có tính tuần hoàn và tính đồng bộ giữa các trạm với tốc độ 1,5 Mbit/s dùng chuẩn nào?",
        "Thứ tự các cấp mạng tính từ dưới lên trên là gì?",
    ):
        rt = route_question(q_th, {"A": "100 m", "B": "200 m", "C": "400 m", "D": "1200 m"})
        assert rt["is_calculation"] is False, f"Đẩy nhầm sang calculation: {q_th} -> {rt}"


def test_six_trap_question_classes_and_no_val_routing_regression() -> None:
    from src.generation.engine import _parse_first_number_from_output
    from src.generation.formulas_catalog import calc_frame_efficiency, match_numeric_to_options
    from src.generation.router import parse_raw_question

    # 1. UART 11-bit/byte efficiency vs standard 8-bit/byte backwards compatibility
    eff_8 = calc_frame_efficiency("11 byte", "9 byte")
    assert abs(eff_8["value"] - 55.0) < 1e-6
    eff_11 = calc_frame_efficiency("11 byte", "9 byte", bits_per_byte=11)
    assert abs(eff_11["value"] - 40.0) < 1e-6

    # 2. Multi-value tuple matching & ambiguous single-number tie rejection
    opts_q13 = {
        "A": r"$128$ thiết bị và $60\text{ }\Omega$",
        "B": r"$256$ thiết bị và $240\text{ }\Omega$",
        "C": r"$128$ thiết bị và $120\text{ }\Omega$",
        "D": r"$256$ thiết bị và $60\text{ }\Omega$",
    }
    m_tie = match_numeric_to_options(256, opts_q13, computed_unit="thiết bị")
    assert m_tie["matched"] is False and m_tie.get("ambiguous_tie") is True
    m_tuple = match_numeric_to_options([256, 60], opts_q13)
    assert m_tuple["matched"] is True and m_tuple["label"] == "D"
    assert _parse_first_number_from_output("[256, 60.0]") == ([256.0, 60.0], "")
    assert _parse_first_number_from_output("4,95") == (4.95, "")

    # 3. Routing invariants on all 6 hard/trap question classes + POS_UNCONF
    p_q5 = parse_raw_question(
        "Theo Hình 4.36 (Cấu trúc bức điện trong Foundation Fieldbus), kích thước tính theo byte của 4 trường tiêu đề/kiểm lỗi FMS PCI, FAS PCI, DLL PCI và FCS lần lượt là bao nhiêu?\n"
        "A. 2 byte — 2 byte — 4 byte — 1 byte\nB. 4 byte — 2 byte — 4 byte — 2 byte\n"
        "C. 1 byte — 4 byte — 5 byte — 1 byte\nD. 4 byte — 1 byte — 5 byte — 2 byte"
    )
    r_q5 = route_question(p_q5["stem"], p_q5["options"])
    assert r_q5["question_type"] == "single_choice" and r_q5["is_calculation"] is False

    r_q9 = route_question(
        "Trong bảng cấu trúc 9 lệnh gọi từ trạm chủ AS-i (Hình 4.30), những ánh xạ nào giữa tên lệnh và 5 bit thông tin I4..I0 (với bit điều khiển CB = 1) là CHÍNH XÁC?",
        {"A": "Xóa địa chỉ mặc định: 0 0 0 0 0", "B": "Đọc cấu hình vào/ra: 1 0 0 0 0"},
    )
    assert r_q9["question_type"] == "multi_choice" and r_q9["is_negation"] is False

    r_q10 = route_question(
        "Quan sát sơ đồ bề mặt ba module giao diện mạng SN 321, SN 322 và SN 323 (Hình 3.13), module nào không có công tắc trở đầu cuối TERM/GND và sở hữu đủ 4 cổng quang OT1/OR1/OT2/OR2?",
        {"A": "SN 321", "B": "SN 322", "C": "SN 323", "D": "Cả SN 322 và SN 323"},
    )
    assert r_q10["question_type"] == "single_choice" and r_q10["is_negation"] is False

    r_q13 = route_question(
        r"Một đoạn bus RS-485 sử dụng toàn bộ bộ thu phát loại $1/8$ tải đơn vị ($1/8\text{ UL}$) và gắn hai điện trở đầu cuối $120\text{ }\Omega$ ở hai đầu đường dây. Số thiết bị tối đa có thể mắc trên đoạn bus này và điện trở tương đương của hai điện trở đầu cuối lần lượt là bao nhiêu?",
        opts_q13,
    )
    assert r_q13["question_type"] == "calculation" and r_q13["is_calculation"] is True
    r_q13_f1 = route_question(
        r"Một đoạn bus RS-485 sử dụng toàn bộ bộ thu phát loại $1/8$ tải đơn vị ($1/8\text{ UL}$) và gắn hai điện trở đầu cuối $120\text{ }\Omega$ ở hai đầu đường dây. Số thiết bị tối đa có thể mắc trên đoạn bus này và điện trở tương đương của hai điện trở đầu cuối lần lượt là bao nhiêu?",
        opts_q13,
        explicit_type="single_choice",
    )
    assert r_q13_f1["question_type"] == "single_choice" and r_q13_f1["is_calculation"] is True

    r_q14 = route_question(
        "Những thông số tính toán nào sau đây ĐÚNG theo giáo trình Mạng truyền thông công nghiệp (2006)?",
        {
            "A": r"Chu kỳ quét tối đa của hệ thống AS-i chuẩn gồm 31 slave xấp xỉ $4,95\text{ ms}$.",
            "B": r"Thời gian khe (slot time) của Fast Ethernet $100\text{ Mbit/s}$ bằng $5,12\text{ }\mu\text{s}$.",
            "C": "Một khung truyền UART gồm 8 bit dữ liệu, 1 bit chẵn lẻ và 1 bit kết thúc (kèm 1 bit khởi đầu) có tổng chiều dài 11 bit.",
            "D": r"Chu kỳ quét tối đa của hệ thống AS-i chuẩn gồm 31 slave là $50\text{ ms}$.",
        },
    )
    assert r_q14["question_type"] == "multi_choice" and r_q14["is_calculation"] is False
    assert "calc_ethernet_slot_time" in r_q14["candidate_formulas"]

    r_unconf = route_question(
        "Dịch vụ không có xác nhận (unconfirmed service) trong Hình 2.14 sử dụng những nguyên hàm nào?",
        {"A": "Request và Indication", "B": "Request, Indication, Response, Confirm"},
    )
    assert r_unconf["question_type"] == "single_choice" and r_unconf["is_negation"] is False


def test_layer1_fast_deterministic_calc_solver() -> None:
    """Khóa hồi quy cho tầng tính nhanh 0B (Lớp 1): đơn đại lượng, ghép 2 đại lượng RS-485, và hiệu suất UART 11 bit."""
    from src.generation.engine import TwoSpeedEngine
    from src.generation.formulas_catalog import match_numeric_to_options

    cases = [
        (
            "Tính khoảng lặng t3.5 của chế độ Modbus RTU ở tốc độ 9600 bit/s với khung 11 bit/ký tự.",
            {"A": "1,75 ms", "B": "4,01 ms", "C": "2,50 ms", "D": "8,00 ms"},
            "B",
        ),
        (
            "Một đoạn mạng RS-485 dùng bộ thu phát loại 1/8 tải đơn vị (1/8 UL) và mắc song song hai điện trở đầu cuối 120 Ω ở hai đầu cáp. Số thiết bị tối đa và điện trở tương đương của hai điện trở đầu cuối lần lượt là bao nhiêu?",
            {"A": "128 thiết bị và 60 Ω", "B": "256 thiết bị và 60 Ω", "C": "256 thiết bị và 240 Ω", "D": "32 thiết bị và 60 Ω"},
            "B",
        ),
        (
            "Một khung PROFIBUS-DP SD2 mang 4 byte dữ liệu hữu ích và 9 byte mào đầu/kết thúc, truyền theo chuẩn UART 11 bit/byte. Hiệu suất truyền dữ liệu thực tế theo bit là bao nhiêu?",
            {"A": "30,8%", "B": "22,4%", "C": "40,0%", "D": "44,4%"},
            "B",
        ),
    ]
    for stem, opts, gold in cases:
        hit = TwoSpeedEngine._try_fast_deterministic_calc(stem, opts, {})
        assert hit is not None, f"0B Fast-Solver không bắt được: {stem}"
        _, val, unit = hit
        m = match_numeric_to_options(val, opts, computed_unit=unit, rel_tol=0.01, stem_hint=stem)
        assert m["matched"] and m["label"] == gold and not m.get("ambiguous_tie"), f"Khớp sai: {m}"

    # Câu thiếu dữ kiện bắt buộc trả None để rơi an toàn sang LLM Prompt 3
    assert TwoSpeedEngine._try_fast_deterministic_calc("Tính tốc độ truyền của hệ thống này?", {}, {}) is None


def test_router_and_fast0b_hard_calc_suite() -> None:
    """Khóa hồi quy Router + Fast-0B cho 4 bài toán khó: BER efficiency, CSMA/CA bound, Modbus RTU pair, CSMA/CD pair."""
    from src.generation.router import route_question
    from src.generation.engine import TwoSpeedEngine
    from src.generation.formulas_catalog import match_numeric_to_options

    cases = [
        (
            "Một bức điện có tổng chiều dài n = 100 bit, trong đó số bit dữ liệu hữu ích là m = 80 bit, được truyền trên đường dây có tỉ lệ lỗi bit p = 10^-3. Áp dụng công thức hiệu suất truyền tin có xét xác suất lỗi E = m*(1-p)^n / n, giá trị hiệu suất E xấp xỉ bằng bao nhiêu?",
            {"A": "72,4%", "B": "80,0%", "C": "79,9%", "D": "64,0%"},
            "A",
        ),
        (
            "Theo công thức ràng buộc của phương pháp truy nhập CSMA/CA trong giáo trình (1/v > 2*T_S với hệ số k = 0,67, Tr. 66), trên một đoạn dây dẫn có chiều dài l = 800 m, tốc độ truyền tối đa v của hệ thống phải nhỏ hơn giá trị nào?",
            {"A": "100 kbit/s", "B": "250 kbit/s", "C": "500 kbit/s", "D": "125 kbit/s"},
            "D",
        ),
        (
            "Trong chế độ Modbus RTU sử dụng khung truyền 11 bit/ký tự ở tốc độ 19200 bit/s, giá trị khoảng lặng tối đa giữa hai ký tự liên tiếp (t1.5) và khoảng lặng tối thiểu tách hai bức điện (t3.5) lần lượt xấp xỉ bằng bao nhiêu?",
            {"A": "0,75 ms và 1,75 ms", "B": "0,86 ms và 2,01 ms", "C": "1,72 ms và 4,01 ms", "D": "0,57 ms và 2,01 ms"},
            "B",
        ),
        (
            "Áp dụng điều kiện ràng buộc của phương pháp CSMA/CD trong giáo trình (v_p = 2*10^8 m/s), với một đoạn cáp dài l = 1250 m hoạt động ở tốc độ v = 10 Mbit/s, thời gian lan truyền T_S và chiều dài khung tối thiểu n_min tương ứng bằng bao nhiêu?",
            {"A": "T_S = 12,5 µs và n_min = 250 bit", "B": "T_S = 6,25 µs và n_min = 64 bit", "C": "T_S = 6,25 µs và n_min = 125 bit", "D": "T_S = 6,25 µs và n_min = 512 bit"},
            "C",
        ),
    ]
    for stem, opts, gold in cases:
        r = route_question(stem, opts)
        assert r["question_type"] == "calculation", f"Router nhận sai dạng câu: {r['question_type']} | {stem}"
        hit = TwoSpeedEngine._try_fast_deterministic_calc(stem, opts, {})
        assert hit is not None, f"Fast-0B không bắt được: {stem}"
        _, val, unit = hit
        m = match_numeric_to_options(val, opts, computed_unit=unit, rel_tol=0.01, stem_hint=stem)
        assert m["matched"] and m["label"] == gold and not m.get("ambiguous_tie"), f"Khớp sai: {m}"


def test_router_and_fast0b_batch2_calc_suite() -> None:
    """Khóa hồi quy Router + Fast-0B cho đợt 2: Manchester Baud, (T_B, L_bit), (UART bits, Tx time), Hamming pair, AS-i explicit µs."""
    from src.generation.router import route_question
    from src.generation.engine import TwoSpeedEngine
    from src.generation.formulas_catalog import match_numeric_to_options

    cases = [
        (
            "Một hệ thống sử dụng mã hóa Manchester truyền dữ liệu với tốc độ bit v = 500 kbit/s. Tốc độ điều biến (tốc độ Baud) trên đường truyền bằng bao nhiêu?",
            {"A": "250 kBd", "B": "500 kBd", "C": "750 kBd", "D": "1000 kBd"},
            "D",
        ),
        (
            "Tính thời gian truyền 1 bit (T_B) và chiều dài vật lý của 1 bit trên dây dẫn (với vận tốc truyền sóng v_p = 2*10^8 m/s) khi tốc độ truyền là 10 Mbit/s:",
            {"A": "T_B = 1 µs và chiều dài 1 bit = 200 m", "B": "T_B = 0,1 µs và chiều dài 1 bit = 20 m", "C": "T_B = 0,1 µs và chiều dài 1 bit = 200 m", "D": "T_B = 0,01 µs và chiều dài 1 bit = 2 m"},
            "B",
        ),
        (
            "Một bức điện PROFIBUS-DP gồm 20 byte được truyền qua khung UART chuẩn 11 bit/byte ở tốc độ 500 kbit/s. Tổng số bit trên đường truyền và thời gian truyền bức điện này lần lượt là bao nhiêu?",
            {"A": "160 bit và 0,32 ms", "B": "200 bit và 0,40 ms", "C": "220 bit và 0,44 ms", "D": "220 bit và 4,40 ms"},
            "C",
        ),
        (
            "Một mã kiểm soát lỗi có khoảng cách Hamming tối thiểu d_min = 6. Số bit lỗi ngẫu nhiên tối đa có thể phát hiện chắc chắn và số bit lỗi tối đa có thể tự sửa được lần lượt là bao nhiêu?",
            {"A": "Phát hiện tối đa 5 bit lỗi và sửa tối đa 2 bit lỗi.", "B": "Phát hiện tối đa 6 bit lỗi và sửa tối đa 3 bit lỗi.", "C": "Phát hiện tối đa 5 bit lỗi và sửa tối đa 3 bit lỗi.", "D": "Phát hiện tối đa 4 bit lỗi và sửa tối đa 2 bit lỗi."},
            "A",
        ),
        (
            "Một mạng AS-i phiên bản chuẩn (v2.0) có 20 trạm tớ (slave) hoạt động. Biết mỗi chu kỳ quét gồm tối đa (N + 2) lần trao đổi bức điện và mỗi lần tốn xấp xỉ 156 µs, thời gian chu kỳ quét tối đa xấp xỉ bằng bao nhiêu?",
            {"A": "3,12 ms", "B": "3,43 ms", "C": "5,15 ms", "D": "1,56 ms"},
            "B",
        ),
    ]
    for stem, opts, gold in cases:
        r = route_question(stem, opts)
        assert r["question_type"] == "calculation", f"Router sai: {r['question_type']} | {stem}"
        hit = TwoSpeedEngine._try_fast_deterministic_calc(stem, opts, {})
        assert hit is not None, f"Fast-0B bỏ sót: {stem}"
        _, val, unit = hit
        m = match_numeric_to_options(val, opts, computed_unit=unit, rel_tol=0.01, stem_hint=stem)
        assert m["matched"] and m["label"] == gold and not m.get("ambiguous_tie"), f"Khớp sai: {m}"


def test_router_and_fast0b_batch4_calc_suite() -> None:
    """Khóa hồi quy Router + Fast-0B đợt 4: Baud + M mức (U21) và cặp CSMA/CD có 'lần lượt' (U17)."""
    from src.generation.router import route_question
    from src.generation.engine import TwoSpeedEngine
    from src.generation.formulas_catalog import match_numeric_to_options

    cases = [
        (
            "Một hệ thống truyền dẫn hoạt động ở tốc độ điều biến 2400 Baud và sử dụng tín hiệu có M = 8 mức rời rạc. Tốc độ truyền bit của hệ thống bằng bao nhiêu?",
            {"A": "4800 bit/s", "B": "7200 bit/s", "C": "9600 bit/s", "D": "19200 bit/s"},
            "B",
        ),
        (
            "Áp dụng điều kiện ràng buộc của phương pháp CSMA/CD (v_p = 2*10^8 m/s), với đoạn cáp dài l = 200 m hoạt động ở tốc độ v = 100 Mbit/s, thời gian lan truyền T_S và chiều dài khung tối thiểu n_min lần lượt bằng bao nhiêu?",
            {"A": "T_S = 1 µs và n_min = 200 bit", "B": "T_S = 2 µs và n_min = 400 bit", "C": "T_S = 1 µs và n_min = 100 bit", "D": "T_S = 0,5 µs và n_min = 200 bit"},
            "A",
        ),
    ]
    for stem, opts, gold in cases:
        r = route_question(stem, opts)
        assert r["question_type"] == "calculation", f"Router sai: {r['question_type']} | {stem}"
        hit = TwoSpeedEngine._try_fast_deterministic_calc(stem, opts, {})
        assert hit is not None, f"Fast-0B bỏ sót: {stem}"
        _, val, unit = hit
        m = match_numeric_to_options(val, opts, computed_unit=unit, rel_tol=0.01, stem_hint=stem)
        assert m["matched"] and m["label"] == gold and not m.get("ambiguous_tie"), f"Khớp sai: {m}"
