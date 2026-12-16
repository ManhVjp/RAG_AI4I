"""Kiểm thử hồi quy cho Formula DAG (0B), Sandbox numpy/math shim, Rerank giả & cách ly nhánh tính toán."""
from __future__ import annotations

import time
import types
from pathlib import Path

import numpy as np
import pytest

from src.generation.engine import TwoSpeedEngine
from src.generation.formula_dag import try_solve_via_formula_dag
from src.generation.sandbox import safe_exec_python
from src.retrieval.retriever import HybridGPURetriever


def test_formula_dag_can_20a_pair_reff_and_t10():
    stem = (
        "Một mạng CAN 2.0A có khung dữ liệu gồm 64 bit dữ liệu hữu ích và 47 bit mào đầu/kết thúc, "
        "truyền ở tốc độ 500 kbit/s. Hỏi thông lượng hữu ích thực tế R_eff và tổng thời gian truyền "
        "liên tiếp 10 khung trên bus lần lượt xấp xỉ bao nhiêu?"
    )
    options = {
        "A": "R_eff ≈ 288,29 kbit/s và 2,22 ms",
        "B": "R_eff ≈ 500,00 kbit/s và 2,22 ms",
        "C": "R_eff ≈ 333,30 kbit/s và 1,11 ms",
        "D": "R_eff ≈ 288,29 kbit/s và 4,44 ms",
    }
    res = try_solve_via_formula_dag(stem, options)
    assert res is not None
    assert res["status"] == "DEEP_CONFIRMED"
    assert res["answer"] == "A"
    assert res["formula_id"] == "formula_dag_0b"


def test_formula_dag_can_5_frames_total_time():
    stem = (
        "Một mạng CAN chạy ở tốc độ 1 Mbit/s truyền liên tiếp 5 khung giống nhau, "
        "mỗi khung có chiều dài tổng cộng 111 bit (đã bao gồm phần mào đầu và bit nhồi). "
        "Tổng thời gian truyền trọn vẹn cả 5 khung này trên đường bus bằng bao nhiêu?"
    )
    options = {
        "A": "111 µs",
        "B": "555 µs (0,555 ms)",
        "C": "1,11 ms",
        "D": "5,55 ms",
    }
    res = try_solve_via_formula_dag(stem, options)
    assert res is not None
    assert res["answer"] == "B"


def test_formula_dag_attenuation_shannon_and_frame_tx():
    # loss = 2.5 * 4 = 10 dB; SNR_rx = 30 - 10 = 20 dB (SNR_lin = 100);
    # C = 3000 * log2(101) ≈ 19974.6 bit/s; T_tx = 1000 / 19974.6 ≈ 0.05006 s = 50.06 ms
    stem = (
        "Một đường dây dài 4 km có suy hao 2,5 dB/km, tín hiệu 30 dB ban đầu, "
        "băng thông B = 3 kHz. Áp dụng công thức Shannon cho kênh truyền trên, "
        "thời gian truyền tối thiểu một gói tin tổng cộng 1000 bit là bao nhiêu?"
    )
    options = {
        "A": "25,03 ms",
        "B": "50,06 ms",
        "C": "100,12 ms",
        "D": "12,50 ms",
    }
    res = try_solve_via_formula_dag(stem, options)
    assert res is not None
    assert res["answer"] == "B"


def test_formula_dag_hamming_csmacd_asi():
    res_h = try_solve_via_formula_dag(
        "Một bộ mã có khoảng cách Hamming d_min = 4. Số bit phát hiện lỗi và số bit sửa lỗi lần lượt là:",
        {"A": "2 bit và 1 bit", "B": "3 bit và 1 bit", "C": "4 bit và 2 bit", "D": "3 bit và 2 bit"},
    )
    assert res_h is not None and res_h["answer"] == "B"

    res_csma = try_solve_via_formula_dag(
        "Mạng CSMA/CD dài 2500 m chạy ở tốc độ 10 Mbit/s. Chiều dài khung tối thiểu n_min bằng bao nhiêu bit?",
        {"A": "125 bit", "B": "250 bit", "C": "500 bit", "D": "64 bit"},
    )
    assert res_csma is not None and res_csma["answer"] == "B"

    res_asi = try_solve_via_formula_dag(
        "Tính chu kỳ quét tối đa mạng AS-i gồm 31 slave theo công thức T = 156 µs * (N_slave + 1):",
        {"A": "3,12 ms", "B": "4,99 ms", "C": "10,0 ms", "D": "50,0 ms"},
    )
    assert res_asi is not None and res_asi["answer"] == "B"


def test_formula_dag_no_false_match_on_raw_inputs():
    stem = "Một mạng truyền tốc độ 500 kbit/s có chiều dài khung 100 bit. Hãy chọn đáp án không liên quan:"
    options = {
        "A": "500 kbit/s",
        "B": "100 bit",
        "C": "200 bit",
        "D": "300 kbit/s",
    }
    res = try_solve_via_formula_dag(stem, options)
    assert res is None


def test_sandbox_allows_numpy_math_and_ans_and_blocks_os():
    code_ok = (
        "import numpy as np\n"
        "import math\n"
        "ans = round(float(np.log2(16) + math.sqrt(9)), 1)\n"
    )
    r_ok = safe_exec_python(code_ok)
    assert r_ok["ok"] is True
    assert float(r_ok["output"]) == pytest.approx(7.0)

    r_bad = safe_exec_python("import os\nans = os.getcwd()\n")
    assert r_bad["ok"] is False
    assert "AST Blocked" in r_bad["error"]


def test_retrieve_bm25_fast_never_fakes_rerank_1_0():
    dummy = object.__new__(HybridGPURetriever)
    dummy.docstore = [
        {
            "id": 0,
            "chunk_id": "c0",
            "chapter": "Chương 4",
            "section": "4.2",
            "page": 100,
            "is_figure": False,
            "chunk_type": "text",
            "text": "Mạng CAN tốc độ 500 kbit/s.",
            "kv_context_text": "Mạng CAN tốc độ 500 kbit/s.",
            "parent_section_id": "4.2",
        },
        {
            "id": 1,
            "chunk_id": "c1",
            "chapter": "Chương 2",
            "section": "2.1",
            "page": 30,
            "is_figure": False,
            "chunk_type": "text",
            "text": "Hiệu suất truyền dữ liệu UART.",
            "kv_context_text": "Hiệu suất truyền dữ liệu UART.",
            "parent_section_id": "2.1",
        },
    ]
    dummy.cfg = {"retrieval": {"max_chunks_per_parent": 2, "fast_word_budget": 400}}
    dummy.cards = []
    dummy._bus_table_section = ""
    dummy._bus_kv_lines = []
    dummy.synonyms = {}
    dummy.bm25 = types.SimpleNamespace(get_scores=lambda toks: np.array([12.0, 2.0]))
    dummy._expand_bm25_query = lambda q, use_synonyms=True: ["can", "500"]
    dummy.get_parent_context = lambda pid: ""

    out = dummy.retrieve_bm25_fast(
        "Mạng CAN tốc độ 500 kbit/s",
        options={"A": "1", "B": "2"},
        top_k=2,
        use_0b_injection=False,
    )
    assert out["rerank_skipped"] is True
    assert out["top1_rerank_score"] <= 0.45
    assert out["top1_rerank_score"] < 1.0


def test_run_deep_path_never_falls_back_to_2hop_theory_for_calculation():
    eng = object.__new__(TwoSpeedEngine)
    eng.backend = types.SimpleNamespace(backend_name="transformers")
    eng._try_fast_deterministic_calc = lambda *a, **kw: None
    eng._run_deep_calculation = lambda *a, **kw: {
        "answer": None,
        "status": "NEEDS_HUMAN_REVIEW",
        "reasoning": "Sandbox không chốt được.",
    }
    called = {"hop2": False}

    def _forbidden_hop2(*a, **kw):
        called["hop2"] = True
        return {"answer": "C", "status": "DEEP_CONFIRMED"}

    eng._run_deep_theory_2hop = _forbidden_hop2

    res = eng.run_deep_path(
        stem="Tính giá trị X chưa xác định bằng phương trình phi tuyến?",
        options={"A": "10", "B": "20", "C": "30", "D": "40"},
        route_info={"question_type": "calculation", "is_calculation": True},
        retrieval_res={"rerank_skipped": True, "top1_rerank_score": 0.35},
        fast_res={"answer": "C"},
    )
    assert called["hop2"] is False
    assert res["status"] == "NEEDS_HUMAN_REVIEW"
    assert res["answer"] is None


def test_formula_dag_shannon_power_sn_mw_and_dbm():
    stem = (
        "Một tín hiệu hình sin có công suất tín hiệu S = 150 mW và công suất nhiễu N = 1,5 mW "
        "truyền qua kênh có băng thông H = 4000 Hz. Giá trị tỷ số S/N theo dB và dung lượng Shannon xấp xỉ là:"
    )
    options = {
        "A": "20,0 dB và 26,63 kbit/s",
        "B": "10,0 dB và 13,84 kbit/s",
        "C": "20,0 dB và 13,84 kbit/s",
        "D": "30,0 dB và 39,86 kbit/s",
    }
    t0 = time.perf_counter()
    res = try_solve_via_formula_dag(stem, options)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res is not None
    assert res["status"] == "DEEP_CONFIRMED"
    assert res["answer"] == "A"
    assert elapsed_ms < 5.0

    # Kiểm chứng quy đổi dBm -> Watt: 20 dBm = 100 mW = 0.1 W; N = 1 mW = 0.001 W => SNR = 100 (20 dB)
    res_dbm = try_solve_via_formula_dag(
        "Tính tỷ số S/N và dung lượng kênh Shannon với công suất tín hiệu P_s = 20 dBm, công suất nhiễu P_n = 1 mW và H = 4000 Hz:",
        options,
    )
    assert res_dbm is not None
    assert res_dbm["answer"] == "A"


def test_paddle_vl_strip_budget_prevents_mid_sentence_truncation():
    import torch
    from PIL import Image
    from src.ocr.paddle_vl_ocr import PaddleOCRVLEngine

    slide7 = Path("logs/ocr_demo/slide7_modbus_approx.png")
    if not slide7.exists():
        pytest.skip("Thiếu logs/ocr_demo/slide7_modbus_approx.png")

    eng = PaddleOCRVLEngine("models/ocr", device="cpu", dtype="float32", offload_after_call=True, lazy_load=True)
    eng._load_mode = "mock"
    eng._is_quantized = False
    captured: dict = {}

    class _DummyBatch(dict):
        def to(self, *_a, **_kw):
            return self

    class _FakeModel:
        def generate(self, **kwargs):
            captured["max_new_tokens"] = kwargs.get("max_new_tokens")
            n_b = kwargs["input_ids"].shape[0]
            return torch.ones((n_b, 6), dtype=torch.long)

    class _FakeTok:
        pad_token_id = 0
        eos_token_id = 1

        def batch_decode(self, ids, skip_special_tokens=True):
            return ["C. Nếu tăng tốc độ truyền lên 19 200 bit/s và giữ nguyên khoảng ngắt 2,5 ms thì lỗi ngắt quãng trong khung sẽ tự khắc biến mất."] * len(ids)

    class _FakeProc:
        tokenizer = _FakeTok()

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return "OCR:"

        def batch_decode(self, ids, skip_special_tokens=True):
            return self.tokenizer.batch_decode(ids, skip_special_tokens=skip_special_tokens)

        def __call__(self, text=None, images=None, padding=True, return_tensors="pt"):
            captured["strip_widths"] = [im.size[0] for im in (images or [])]
            n_b = len(text or [])
            return _DummyBatch({"input_ids": torch.ones((n_b, 4), dtype=torch.long)})

    eng._model = _FakeModel()
    eng._processor = _FakeProc()

    out = eng.recognize(Image.open(slide7), task="ocr", preprocess=True)
    assert captured["max_new_tokens"] >= 192
    assert len(captured["strip_widths"]) >= 3
    assert all(w >= 680 for w in captured["strip_widths"])
    assert "tự khắc biến mất" in out["raw_text"]


def test_formula_dag_ethernet_slot_time_two_lengths_and_rs485_case1():
    # 1. Ca 2: Ethernet Slot Time (2 chế độ tốc độ R1, R2 + khoảng trắng dấu phẩy thập phân)
    stem_eth = (
        "Tính thời gian khe chuẩn Ethernet (Slot Time = 512 bit) ở tốc độ 10 Mbit/s, "
        "ở tốc độ 100 Mbit/s, và độ chênh lệch thời gian giữa hai chế độ này đổi ra mili-giây (ms):"
    )
    opts_eth = {
        "A": "51,2 µs; 5,12 µs; chênh lệch 0,4608 ms",
        "B": "51,2 µs; 5,12 µs; chênh lệch 0, 04608 ms",
        "C": "5,12 µs; 0,512 µs; chênh lệch 0, 004608 ms",
        "D": "51,2 µs; 10,24 µs; chênh lệch 0, 04096 ms",
    }
    t0 = time.perf_counter()
    res_eth = try_solve_via_formula_dag(stem_eth, opts_eth)
    elapsed_eth = (time.perf_counter() - t0) * 1000.0
    assert res_eth is not None and res_eth["answer"] == "B"
    assert elapsed_eth < 5.0

    # 2. Ca mở rộng: so sánh 2 chiều dài cáp (l1, l2)
    res_len2 = try_solve_via_formula_dag(
        "Một tuyến cáp đồng v_p = 2*10^8 m/s có 2 nhánh dài 200 m và 800 m. Thời gian lan truyền mỗi nhánh và chênh lệch lần lượt là:",
        {"A": "1,0 µs; 4,0 µs; chênh lệch 3,0 µs", "B": "2,0 µs; 4,0 µs; chênh lệch 2,0 µs", "C": "1,0 µs; 8,0 µs; chênh lệch 7,0 µs"},
    )
    assert res_len2 is not None and res_len2["answer"] == "A"

    # 3. Ca 1 (qa_audit 05:00:46): RS-485 với R_1 = R_2 = 120 Ω và V_OD = 1,5 V
    stem_rs485 = (
        "Trên một đoạn bus RS-485 tiêu chuẩn (giới hạn 32 UL), người ta lắp các bộ thu phát loại 1/8 UL "
        "và gắn hai điện trở đầu cuối R_1 = R_2 = 120 Ω ở hai đầu cáp. Biết điện áp chênh lệch đầu ra tối thiểu "
        "của bộ kích thích là V_OD = 1,5 V, hãy xác định số thiết bị tối đa trên đoạn bus, điện trở tương đương "
        "của mạch đầu cuối (R_eq) và dòng điện chạy qua cặp điện trở đầu cuối này:"
    )
    opts_rs485 = {
        "A": "128 thiết bị; R_eq = 60 Ω; I_term = 25 mA",
        "B": "256 thiết bị; R_eq= 240 Ω; I_term= 6,25 mA",
        "C": "256 thiết bị; R_eq = 60 Ω; I_term = 12,5 mA",
        "D": "256 thiết bị; R_eq = 60 Ω; I_term = 25 mA",
    }
    res_rs = try_solve_via_formula_dag(stem_rs485, opts_rs485)
    assert res_rs is not None and res_rs["answer"] == "D"


def test_sandbox_retry_on_constant_guess_and_empty_fence():
    eng = object.__new__(TwoSpeedEngine)
    eng.deep_max_tokens = 256
    eng.sandbox_timeout = 4.5
    calls = {"n": 0}

    class _StubVllmBackend:
        backend_name = "vllm"

        def render_chat(self, msgs):
            return "\n".join(m["content"] for m in msgs)

        def generate_text(self, prompts, max_tokens=180, temperature=0.0):
            calls["n"] += 1
            if calls["n"] == 1:
                return ['{"formula_id":"custom_python","python_code":"ans = [51.2, 5.12, 0.0004608]"}']
            return ['{"formula_id":"custom_python","python_code":"bits = 512; ans = [bits/10.0, bits/100.0, (bits/10e6 - bits/100e6)*1e3]; print(ans)"}']

    eng.backend = _StubVllmBackend()
    # Kiểm chứng trực tiếp logic retry (vượt qua tầng DAG bằng câu hỏi mô tả phi chuẩn)
    res_exec_empty = eng._exec_parsed_calc({"formula_id": "custom_python", "python_code": "```python\n```"}, "đề", {})
    assert res_exec_empty[1] is None and res_exec_empty[3].strip() != ""

    res_exec_pass_only = eng._exec_parsed_calc(
        {"formula_id": "custom_python", "python_code": "if True:\n    x = 1 + 2\n    pass"},
        "đề",
        {},
    )
    assert res_exec_pass_only[1] is None and res_exec_pass_only[3].startswith("Sandbox Python báo lỗi:") and len(res_exec_pass_only[3]) > 25

    res_calc = eng._run_deep_calculation(
        stem="Tính bộ ba X từ đại lượng tổng hợp không nằm trong bảng công thức chuẩn:",
        options={"A": "51,2; 5,12; 0,04608", "B": "1; 2; 3"},
        route_info={"question_type": "calculation", "candidate_formulas": []},
        retrieval_res={"context_text": ""},
    )
    assert calls["n"] == 2
    assert res_calc["status"] == "DEEP_CONFIRMED"
    assert res_calc["answer"] == "A"


def test_formula_dag_can_20b_bit_stuffing():
    stem = (
        "Xét khung mở rộng CAN 2.0B mang 8 byte dữ liệu (64 bit), có phần chịu quy tắc nhồi bit dài 118 bit "
        "và phần còn lại của khung (cả khoảng cách giữa hai khung) dài 13 bit. Ở trường hợp xấu nhất về bit nhồi, "
        "tổng chiều dài một khung và thời gian truyền liên tiếp 4 khung ở tốc độ 250 kbit/s lần lượt là bao nhiêu?"
    )
    opts = {
        "A": "154 bit và 2,464 ms",
        "B": "131 bit và 2,096 ms",
        "C": "160 bit và 1,280 ms",
        "D": "160 bit và 2,560 ms",
    }
    res = try_solve_via_formula_dag(stem, opts)
    assert res is not None
    assert res["status"] == "DEEP_CONFIRMED"
    assert res["answer"] == "D"


def test_formula_dag_profibus_18_slaves_scan_cycle_and_f_update():
    stem = (
        "Một mạng PROFIBUS-DP gồm 1 trạm chủ và 18 trạm tớ. Thời gian truyền khung yêu cầu và trả lời "
        "cho mỗi trạm tớ là T_tx = 0,40 ms, thời gian trễ đáp ứng của trạm tớ T_SDI = 40 µs và thời gian "
        "rỗi giữa các lượt hỏi T_ID = 60 µs. Chu kỳ quét tối thiểu toàn mạng và tần số cập nhật dữ liệu "
        "tối đa của mỗi trạm tớ lần lượt xấp xỉ bằng bao nhiêu?"
    )
    opts = {
        "A": "7,2 ms và 138,89 Hz",
        "B": "9,0 ms và 111,11 Hz",
        "C": "9,0 ms và 2000 Hz",
        "D": "18,0 ms và 55,56 Hz",
    }
    t0 = time.perf_counter()
    res = try_solve_via_formula_dag(stem, opts)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res is not None
    assert res["status"] == "DEEP_CONFIRMED"
    assert res["answer"] == "B"
    assert elapsed_ms < 25.0

    # Kiểm chứng thêm câu đơn hỏi tần số cập nhật từ chu kỳ T = 5 ms -> 200 Hz
    res_f = try_solve_via_formula_dag(
        "Một hệ thống điều khiển có chu kỳ quét T = 5 ms. Tần số cập nhật dữ liệu bằng bao nhiêu?",
        {"A": "100 Hz", "B": "200 Hz", "C": "500 Hz", "D": "50 Hz"},
    )
    assert res_f is not None and res_f["answer"] == "B"


def test_sandbox_truncated_code_triggers_retry_and_uses_224_tokens():
    from src.generation.engine import TransformersBackend

    eng = object.__new__(TwoSpeedEngine)
    eng.deep_max_tokens = 180
    eng.sandbox_timeout = 4.5
    seen_max_tokens: list[int] = []
    calls = {"n": 0}

    class _StubTfBackend(TransformersBackend):
        backend_name = "transformers"

        def __init__(self):
            pass

        def render_chat(self, msgs):
            return "\n".join(m["content"] for m in msgs)

        def generate_text(self, prompts, max_tokens=180, temperature=0.0, json_prefix=""):
            seen_max_tokens.append(max_tokens)
            calls["n"] += 1
            if calls["n"] == 1:
                # Mô phỏng code bị cắt cụt giữa chừng chỉ kịp khai báo biến
                return ["```python\n# Dữ kiện\nnum_slaves = 18\nT_tx = 0.40\n"]
            return ["```python\na = 6.25 / 10.0\nans = [a * 4096, 4.0 + a * 16.0]\n```"]

    eng.backend = _StubTfBackend()
    trunc_chk = eng._exec_parsed_calc(
        {"formula_id": "custom_python", "python_code": "num_slaves = 18\nT_tx = 0.40"},
        "đề",
        {},
    )
    assert trunc_chk[1] is None and "cắt cụt" in trunc_chk[3]

    res = eng._run_deep_calculation(
        stem="Cảm biến 0-10 bar, ADC 12 bit, dòng 4-20 mA. Ở 6,25 bar giá trị ADC và dòng ngõ ra là:",
        options={"A": "2560 và 14,0 mA", "B": "2048 và 12,0 mA", "C": "3072 và 16,0 mA", "D": "1024 và 8,0 mA"},
        route_info={"question_type": "calculation", "candidate_formulas": []},
        retrieval_res={"context_text": ""},
    )
    assert calls["n"] == 2
    assert seen_max_tokens == [224, 224]
    assert res["status"] == "DEEP_CONFIRMED"
    assert res["answer"] == "A"


def test_formula_dag_profibus_33bit_idle_sync_and_sd2_efficiency():
    # Câu 3: Bẫy 33 bit rỗi đồng bộ bắt buộc trước khung yêu cầu PROFIBUS-DP (Tr. 143 / PDF 158)
    stem_c3 = (
        "Một trạm chủ PROFIBUS-DP gửi đi một khung yêu cầu (request frame) có chiều dài 10 byte "
        "ở tốc độ truyền 500 kbit/s (mỗi byte đóng gói theo khung UART 11 bit). Tính tổng thời gian "
        "tối thiểu chiếm bus kể từ lúc bắt đầu khoảng thời gian rỗi đồng bộ bắt buộc trước khung yêu cầu "
        "(trang sách 143) đến khi phát xong bit cuối cùng của khung:"
    )
    opts_c3 = {"A": "286 µs", "B": "220 µs", "C": "160 µs", "D": "330 µs."}
    t0 = time.perf_counter()
    res_c3 = try_solve_via_formula_dag(stem_c3, opts_c3)
    assert (time.perf_counter() - t0) * 1000.0 < 5.0
    assert res_c3 is not None and res_c3["status"] == "DEEP_CONFIRMED"
    assert res_c3["answer"] == "A"

    # Đối chứng âm: khung PROFIBUS 10 byte KHÔNG nhắc thời gian rỗi đồng bộ vẫn phải ra 220 µs (B)
    stem_no_idle = (
        "Một bức điện PROFIBUS-DP có tổng chiều dài 10 byte được truyền ở tốc độ 500 kbit/s "
        "(mỗi byte theo khung UART 11 bit). Thời gian truyền xong bức điện này trên đường dây bằng bao nhiêu?"
    )
    res_no_idle = try_solve_via_formula_dag(stem_no_idle, opts_c3)
    assert res_no_idle is not None and res_no_idle["answer"] == "B"

    # Câu 2: Hiệu suất khung PROFIBUS-DP SD2 (DU dài 11 byte + 9 byte mào đầu cố định, UART 11 bit -> 40,0%, loại bẫy D=72,7%)
    stem_c2 = (
        "Một khung dữ liệu PROFIBUS-DP định dạng SD2 mang trường dữ liệu người dùng DU dài 11 byte "
        "(biết phần mào đầu/kết thúc cố định ngoài DU gồm 9 byte và mỗi byte truyền trên RS-485 theo khung UART 11 bit). "
        "Hiệu suất truyền dữ liệu thực tế tính theo bit bằng bao nhiêu?"
    )
    opts_c2 = {"A": "40,0%", "B": "55,0%", "C": "45,0%", "D": "72,7%"}
    res_c2 = try_solve_via_formula_dag(stem_c2, opts_c2)
    assert res_c2 is not None and res_c2["answer"] == "A"


def test_formula_dag_csmacd_pair_shannon_nyquist_chain_and_asi_margin():
    # Câu 4: CSMA/CD l = 400 m, 100 Mbit/s -> n_min = 400 bit và T = 4,0 µs
    stem_c4 = (
        "Áp dụng đúng công thức ràng buộc của phương pháp CSMA/CD trong giáo trình (l * v < 100 000 000 * n, "
        "trang sách 64), nếu kéo dài một đoạn mạng Fast Ethernet (100 Mbit/s) lên chiều dài l = 400 m, "
        "chiều dài tối thiểu của một bức điện (n_min) và thời gian truyền hết bức điện tối thiểu đó lần lượt là bao nhiêu?"
    )
    opts_c4 = {
        "A": "n_min = 100 bit và T = 1,0 µs",
        "B": "n_min = 200 bit và T = 2,0 µs",
        "C": "n_min = 512 bit và T = 5,12 µs",
        "D": "n_min = 400 bit và T = 4,0 µs.",
    }
    t0 = time.perf_counter()
    res_c4 = try_solve_via_formula_dag(stem_c4, opts_c4)
    assert (time.perf_counter() - t0) * 1000.0 < 5.0
    assert res_c4 is not None and res_c4["answer"] == "D"

    # Câu 7: Shannon -> Nyquist ngược tìm M = 2^k tối thiểu (B = 5 kHz, SNR = 20 dB -> 33,29 kbit/s và M = 16)
    stem_c7 = (
        "Một kênh truyền có băng thông B = 5 kHz và tỷ số tín hiệu trên nhiễu SNR = 20 dB. "
        "Dung lượng kênh tối đa theo định lý Shannon bằng bao nhiêu, và nếu dùng một kênh lý tưởng không nhiễu "
        "có cùng băng thông B = 5 kHz thì cần tối thiểu bao nhiêu mức tín hiệu rời rạc (M, với M = 2^k) "
        "theo định lý Nyquist để đạt tốc độ truyền ít nhất bằng dung lượng Shannon vừa tính?"
    )
    opts_c7 = {
        "A": "C ≈ 33,29 kbit/s và cần tối thiểu M = 8 mức",
        "B": "C ≈ 49,84 kbit/s và cần tối thiểu M = 32 mức",
        "C": "C ≈ 33,29 kbit/s và cần tối thiểu M = 16 mức",
        "D": "C = 100,00 kbit/s và cần tối thiểu M = 64 mức.",
    }
    t1 = time.perf_counter()
    res_c7 = try_solve_via_formula_dag(stem_c7, opts_c7)
    assert (time.perf_counter() - t1) * 1000.0 < 5.0
    assert res_c7 is not None and res_c7["answer"] == "C"

    # Ca AS-i v2.1 50 slave + phần dự trữ còn lại so với trần 10 ms (trước đây mất 50.6s qua LLM)
    stem_asi50 = (
        "Một mạng AS-i phiên bản mở rộng v2.1 vận hành với N_slave = 50 trạm tớ. "
        "Áp dụng công thức ước tính chu kỳ quét T_cycle ≈ 156 µs * (N_slave + 1) và đối chiếu với trần chu kỳ tối đa 10 ms "
        "của chuẩn v2.1, chu kỳ quét ước tính và phần thời gian dự trữ còn lại so với trần 10 ms lần lượt là bao nhiêu?"
    )
    opts_asi50 = {
        "A": "7,800 ms và 2,200 ms",
        "B": "7,956 ms và –2,956 ms (vượt trần 5 ms)",
        "C": "7,956 ms và 2,044 ms",
        "D": "8,112 ms và 1,888 ms",
    }
    t2 = time.perf_counter()
    res_asi50 = try_solve_via_formula_dag(stem_asi50, opts_asi50)
    assert (time.perf_counter() - t2) * 1000.0 < 5.0
    assert res_asi50 is not None and res_asi50["answer"] == "C"

    # Kiểm chứng AS-i chuẩn sách 2006 (không ghi 156 µs) vẫn dùng 150 µs * (31+2) = 4,95 ms
    res_asi31_book = try_solve_via_formula_dag(
        "Tính chu kỳ quét tối đa của mạng AS-i chuẩn gồm 31 slave theo giáo trình 2006:",
        {"A": "4,95 ms", "B": "5,15 ms", "C": "10,0 ms", "D": "50,0 ms"},
    )
    assert res_asi31_book is not None and res_asi31_book["answer"] == "A"


def test_audited_formula_bugfixes_and_vlm_escalation_guard():
    from src.app import _needs_batched_vlm_escalation
    from src.generation.formulas_catalog import execute_formula

    # 1. Modbus RTU > 19200 bit/s bắt buộc kẹp cố định t1.5 = 0.75 ms, t3.5 = 1.75 ms
    r_38k = execute_formula("calc_modbus_rtu_t35_t15", {"baud_rate": 38400, "bits_per_char": 11})["result"]
    assert r_38k["t15_ms"] == pytest.approx(0.75)
    assert r_38k["t35_ms"] == pytest.approx(1.75)
    r_19k = execute_formula("calc_modbus_rtu_t35_t15", {"baud_rate": 19200, "bits_per_char": 11})["result"]
    assert r_19k["t35_ms"] == pytest.approx(2.0052, rel=1e-3)

    # 2. calc_frame_efficiency không bị lệch 8x khi pha trộn data_bytes (int) + overhead_bits="9 byte" (str)
    r_eff = execute_formula("calc_frame_efficiency", {"data_bytes": 11, "overhead_bits": "9 byte", "bits_per_byte": 11})["result"]
    assert r_eff["value"] == pytest.approx(40.0)

    # 3. calc_can_stuff_bits_worst hỗ trợ cả data_bytes + is_extended
    r_stf = execute_formula("calc_can_stuff_bits_worst", {"data_bytes": 8, "is_extended": False})["result"]
    assert r_stf["value"] == 24

    # 4. Token Passing T_TH = T_TR - T_RR trong Formula DAG
    res_tp = try_solve_via_formula_dag(
        "Trong mạng PROFIBUS dùng Token Passing, thời gian quay vòng đích T_TR = 15 ms và thời gian quay vòng thực tế T_RR = 9 ms. Thời gian giữ thẻ bài T_TH là:",
        {"A": "6 ms", "B": "9 ms", "C": "15 ms", "D": "24 ms"},
    )
    assert res_tp is not None and res_tp["answer"] == "A"

    # 5. Bộ gác VLM phải tự leo thang khi Tesseract làm vỡ 'µs' -> 'ps'/'1S' dù Router bị đánh lừa sang single_choice
    broken_c4 = "Mmin = 100 bit và T = 1,0 ps\nD. Mmin = 400 bit vaT = 4,0 1S."
    assert _needs_batched_vlm_escalation(
        {"mean_conf_words": 88.0, "low_conf_count": 1},
        broken_c4,
        {"is_calculation": False, "question_type": "single_choice", "options": {"A": "1", "B": "2", "C": "3", "D": "4"}, "warnings": []},
    ) is True

    # 6. Ảnh lý thuyết thuần sạch vẫn giữ FastTesseractOCR (< 1s), không tự leo thang VLM
    clean_theory = "Chuẩn truyền dẫn nào sau đây hỗ trợ cấp nguồn trực tiếp qua cáp bus trong vùng dễ cháy nổ?"
    assert _needs_batched_vlm_escalation(
        {"mean_conf_words": 92.0, "low_conf_count": 0},
        clean_theory,
        {"is_calculation": False, "question_type": "single_choice", "options": {"A": "RS-485", "B": "MBP (IEC 61158-2)", "C": "RS-232", "D": "RS-422"}, "warnings": []},
    ) is False


def test_formula_dag_swapped_order_cau8_and_ocr_0_vs_9_escalation():
    from src.app import _needs_batched_vlm_escalation
    from src.ocr.fast_ocr import _postprocess_common_ocr_glitches

    # 1. Câu 8 (A vs B hoán vị T_S = 6 µs, T_B = 10 µs) -> chốt đúng A trong < 5 ms
    stem_c8 = (
        "Một tuyến RS-485 dài 1200 m (vận tốc truyền tín hiệu v_p = 2 * 10^8 m/s) "
        "hoạt động ở tốc độ 100 kbit/s (mỗi nhịp truyền 1 bit). "
        "Thời gian lan truyền tín hiệu trên toàn tuyến (T_S) và chu kỳ của một bit (T_B) lần lượt là bao nhiêu?"
    )
    opts_c8_labeled = {
        "A": "T_S = 6 µs và T_B = 10 µs",
        "B": "T_S = 10 µs và T_B = 6 µs",
        "C": "T_S = 12 µs và T_B = 1 µs",
        "D": "T_S = 1,2 µs và T_B = 100 µs.",
    }
    t0 = time.perf_counter()
    res_c8 = try_solve_via_formula_dag(stem_c8, opts_c8_labeled)
    assert (time.perf_counter() - t0) * 1000.0 < 5.0
    assert res_c8 is not None and res_c8["answer"] == "A"

    # 2. Câu 8 dạng không lặp lại tên biến (A. 6 µs và 10 µs vs B. 10 µs và 6 µs) -> chốt đúng A theo thứ tự 'lần lượt'
    opts_c8_unlabeled = {
        "A": "6 µs và 10 µs",
        "B": "10 µs và 6 µs",
        "C": "12 µs và 1 µs",
        "D": "1,2 µs và 100 µs",
    }
    res_c8_u = try_solve_via_formula_dag(stem_c8, opts_c8_unlabeled)
    assert res_c8_u is not None and res_c8_u["answer"] == "A"

    # 3. Hoán vị thứ tự Hamming (d_min = 4: phát hiện 3 bit, sửa 1 bit)
    res_h_swap = try_solve_via_formula_dag(
        "Mã có khoảng cách Hamming d_min = 4. Số bit phát hiện lỗi và số bit sửa lỗi lần lượt là:",
        {"A": "1 bit và 3 bit", "B": "3 bit và 1 bit", "C": "2 bit và 1 bit", "D": "4 bit và 2 bit"},
    )
    assert res_h_swap is not None and res_h_swap["answer"] == "B"

    # 4. Ảnh Câu 8 bị Tesseract đọc nhầm 0->9 (1299 m, 199 kbit/s, 2*19^8, T-S=) PHẢI tự leo thang VLM
    corrupted_c8 = (
        "Một tuyến RS-485 dài 1299 m (vận tốc truyền tín hiệu v_p = 2*19^8 m/s) hoạt động ở tốc độ 199 kbit/s.\n"
        "A. T-S= 6 µs và T_B = 10 µs\nB. T_S = 19 µs và T_B = 6 µs"
    )
    assert _needs_batched_vlm_escalation(
        {"mean_conf_words": 91.0, "low_conf_count": 0},
        corrupted_c8,
        {"is_calculation": True, "question_type": "calculation", "options": {"A": "1", "B": "2", "C": "3", "D": "4"}, "warnings": []},
    ) is True
    # Kể cả khi Router tưởng nhầm là single_choice, dấu hiệu 1299 m / 199 kbit/s / 19^8 vẫn bắt buộc leo thang VLM
    assert _needs_batched_vlm_escalation(
        {"mean_conf_words": 91.0, "low_conf_count": 0},
        corrupted_c8,
        {"is_calculation": False, "question_type": "single_choice", "options": {"A": "1", "B": "2", "C": "3", "D": "4"}, "warnings": []},
    ) is True

    # 5. Slide lý thuyết có công thức hoặc bảng lệnh bit nhị phân AS-i tự leo thang VLM để chống lỗi 0->9 & Ty/TI
    assert _needs_batched_vlm_escalation(
        {"mean_conf_words": 90.0, "low_conf_count": 0},
        "Xét công thức C = 2B log2 M và T_B = 1/v:",
        {"is_calculation": False, "question_type": "multi_choice", "options": {"A": "1", "B": "2", "C": "3", "D": "4"}, "warnings": []},
    ) is True
    assert _needs_batched_vlm_escalation(
        {"mean_conf_words": 90.0, "low_conf_count": 0},
        "A. Xóa địa chỉ mặc định: 0 0 0 0 0\nB. Đọc cấu hình: 1 0 0 0 0",
        {"is_calculation": False, "question_type": "multi_choice", "options": {"A": "1", "B": "2", "C": "3", "D": "4"}, "warnings": []},
    ) is True

    # 6. Hậu xử lý dự phòng FastOCR tự vá 2*19^8 -> 2*10^8 và T-S= -> T_S =
    fixed_fast = _postprocess_common_ocr_glitches("v_p = 2*19^8 m/s, T-S= 6 µs và T-B= 10 µs, mạch 4-29 mA, Logic @, -@,2 V")
    assert "2*10^8" in fixed_fast and "T_S = 6" in fixed_fast and "T_B = 10" in fixed_fast
    assert "4-20 mA" in fixed_fast and "Logic 0" in fixed_fast and "-0,2 V" in fixed_fast


def test_formula_dag_vn_thousands_dot_and_profibus_type_a_table():
    # 1. Ca 09:22:01 (trước mất 21,6s vì '19.200 bit/s' bị đọc nhầm thành 19.2 bit/s) -> chốt D trong < 5 ms
    stem_19200 = (
        "Một khung thông báo dài 12 byte được truyền theo chế độ nối tiếp với khung 11 bit/ký tự "
        "ở tốc độ 19.200 bit/s . Thời gian truyền trọn vẹn khung này trên đường dây xấp xỉ bằng bao nhiêu?"
    )
    opts_19200 = {"A": "4,58 ms", "B": "5,73 ms", "C": "3,44 ms", "D": "6,88 ms ."}
    t0 = time.perf_counter()
    res_19200 = try_solve_via_formula_dag(stem_19200, opts_19200)
    assert (time.perf_counter() - t0) * 1000.0 < 5.0
    assert res_19200 is not None and res_19200["answer"] == "D"

    # Đảm bảo số thập phân 3 chữ số ở đơn vị km / ms KHÔNG bị nuốt dấu chấm (vd 1.200 km vẫn là 1200 m, không phải 1200 km)
    from src.generation.formulas_catalog import _normalize_vn_thousands
    assert _normalize_vn_thousands("19.200 bit/s và 1.200 m và 1.200 km và 2.044 ms") == "19200 bit/s và 1200 m và 1.200 km và 2.044 ms"

    # 2. Ca 09:20:51 (trước mất 40,7s do kết hợp 1/2 UL + Bảng 4.1 PROFIBUS loại A 187,5 kbit/s -> 1000 m) -> chốt C trong < 5 ms
    stem_pb = (
        "Một đoạn mạng PROFIBUS-DP dùng cáp STP loại A chạy ở tốc độ 187,5 kbit/s , trang bị các bộ thu phát "
        "loại 1/2 tải đơn vị (1/2UL) . Số thiết bị tối đa theo giới hạn tải 32UL trên đoạn RS-485 này và "
        "chiều dài đoạn cáp tối đa ở 187,5 kbit/s lần lượt là bao nhiêu?"
    )
    opts_pb = {
        "A": "32 thiết bị và 400 m",
        "B": "128 thiết bị và 1200 m",
        "C": "64 thiết bị và 1000 m",
        "D": "64 thiết bị và 200 m .",
    }
    t1 = time.perf_counter()
    res_pb = try_solve_via_formula_dag(stem_pb, opts_pb)
    assert (time.perf_counter() - t1) * 1000.0 < 5.0
    assert res_pb is not None and res_pb["answer"] == "C"


def test_formula_audit_3_edge_bugs_mbyte_uart_2stop_can_ifs():
    from src.generation.router import route_question

    eng = object.__new__(TwoSpeedEngine)
    eng.backend = types.SimpleNamespace(backend_name="transformers")

    # 1. Quy đổi MByte -> kbit với dấu chấm hàng nghìn (2 MByte = 16.384 kbit)
    st1 = "Theo quy ước nhị phân trong giáo trình 2006, dung lượng 2 MByte tương đương bao nhiêu kbit?"
    op1 = {"A": "16.000 kbit", "B": "16.384 kbit", "C": "2.048 kbit", "D": "8.192 kbit"}
    r1 = eng.try_instant_deterministic_0b(st1, op1, route_question(st1, op1))
    assert r1 is not None and r1["answer"] == "B"

    # 2. Ký tự UART không parity + 2 bit kết thúc = 1 + 8 + 0 + 2 = 11 bit (không bị hụt thành 10 bit)
    st2 = "Một ký tự truyền không đồng bộ UART gồm 1 bit khởi đầu, 8 bit dữ liệu, không dùng bit chẵn lẻ và 2 bit kết thúc có tổng chiều dài bao nhiêu bit?"
    op2 = {"A": "10 bit", "B": "11 bit", "C": "9 bit", "D": "12 bit"}
    r2 = try_solve_via_formula_dag(st2, op2)
    assert r2 is not None and r2["answer"] == "B"

    # 3. CAN 2.0B 4 byte (không tính bit nhồi, có 3 bit IFS) = 64 + 32 + 3 = 99 bit (không bị ăn nhầm dấu phẩy sang không tính IFS = 96 bit)
    st3 = "Khung mở rộng CAN 2.0B mang 4 byte dữ liệu (không tính bit nhồi, có 3 bit IFS) có tổng chiều dài bao nhiêu bit?"
    op3 = {"A": "79 bit", "B": "99 bit", "C": "96 bit", "D": "111 bit"}
    r3 = try_solve_via_formula_dag(st3, op3)
    assert r3 is not None and r3["answer"] == "B"


def test_dual_bandwidth_shannon_and_ocr_option_I_to_1_and_latex_sqrt():
    from src.ocr.slide_parser import parse_ocr_slide

    # 1. Ca 09:44:42 (trước mất 24,38s vì chỉ trích 1 băng thông 10 kHz, bỏ qua H2 = 20 kHz) -> chốt C trong < 5 ms
    st_bw2 = (
        "Một kênh truyền có nhiễu trắng với băng thông B = 10 kHz và SNR = 20 dB. "
        "Dung lượng kênh tối đa theo Shannon (C_1), thời gian truyền một gói 100 byte (800 bit) ở tốc độ C_1, "
        "và dung lượng kênh tối đa mới (C_2) nếu tăng băng thông lên 20 kHz (giữ nguyên SNR = 20 dB) lần lượt xấp xỉ là bao nhiêu?"
    )
    op_bw2 = {
        "A": "C_1 ≈ 33,29 kbit/s, T ≈ 24,03 ms, C_2 ≈ 66,58 kbit/s",
        "B": "C_1 ≈ 66,58 kbit/s, T ≈ 6,01 ms, C_2 ≈ 66,58 kbit/s",
        "C": "C_1 ≈ 66,58 kbit/s, T ≈ 12,02 ms, C_2 ≈ 133,15 kbit/s",
        "D": "C_1 = 200,00 kbit/s, T = 4,00 ms, C_2 = 400,00 kbit/s",
    }
    t0 = time.perf_counter()
    r_bw2 = try_solve_via_formula_dag(st_bw2, op_bw2)
    assert (time.perf_counter() - t0) * 1000.0 < 5.0
    assert r_bw2 is not None and r_bw2["answer"] == "C"

    # 2. Ca 09:51:06: phương án B là số 1 bị OCR đọc nhầm thành 'I' hoặc 'l' -> tự chuẩn hóa thành '1'
    p_one = parse_ocr_slide(
        "Khoảng cách Hamming của phương pháp kiểm tra bằng bit chẵn lẻ một chiều (1D parity bit) luôn bằng bao nhiêu?\n"
        "A. 2\nB. I\nC. 4\nD. 6"
    )
    assert p_one["options"]["B"] == "1"
    p_one_l = parse_ocr_slide(
        "Khoảng cách Hamming của phương pháp kiểm tra bằng bit chẵn lẻ một chiều (1D parity bit) luôn bằng bao nhiêu?\n"
        "A. 2\nB. l\nC. 4\nD. 6"
    )
    assert p_one_l["options"]["B"] == "1"

    # 3. Ca 09:49:51 & 09:50:23: chuẩn hóa sạch \sqrt{v} và \varepsilon (không báo cảnh báo LaTeX)
    p_tex = parse_ocr_slide(
        "Cáp cách điện Polyethylen (\\varepsilon = 2,3) có TB xác định thế nào?\n"
        "A. TB = 1 / v\nB. TB = v^2\nC. TB = 2 * v\nD. TB = \\sqrt{v}"
    )
    assert p_tex["warnings"] == [] and p_tex["auto_solve_safe"] is True
    assert "ε = 2,3" in p_tex["stem"] and "√(v)" in p_tex["options"]["D"]


def test_ber_plus_overhead_ratio_and_composite_hamming_crc_0b():
    from src.config_loader import load_config
    from src.generation.engine import MockLLMBackend, TwoSpeedEngine
    from src.generation.router import route_question

    # 1. Ca 2026-12-15 09:51:53: E = m(1-p)^n/n + % mào đầu (trước 51.3s SAI A -> giờ < 5ms ĐÚNG B!)
    st_ber = (
        "Một bức điện có m = 128 bit dữ liệu hữu ích và 32 bit mào đầu/kết thúc (n = 160 bit), "
        "truyền qua kênh có tỉ lệ lỗi bit p = 5*10^-4. Hiệu suất truyền tin thực tế có xét xác suất lỗi "
        "E = (m(1 - p)^n)/(n) và tỷ lệ phần trăm số bit mào đầu/kết thúc trong khung lần lượt xấp xỉ bằng bao nhiêu?"
    )
    op_ber = {
        "A": "E ≈ 80,00% và mào đầu chiếm 20,0%",
        "B": "E ≈ 73,85% và mào đầu chiếm 20,0%",
        "C": "E ≈ 73,85% và mào đầu chiếm 25,0%",
        "D": "E ≈ 64,00% và mào đầu chiếm 20,0%",
    }
    t0 = time.perf_counter()
    r_ber = try_solve_via_formula_dag(st_ber, op_ber)
    assert (time.perf_counter() - t0) * 1000.0 < 50.0
    assert r_ber is not None and r_ber["answer"] == "B"

    # 2. Ca 2026-12-15 09:54:34: Ghép Hamming d_min = 4 + CRC G(x) = x^3 + x + 1 (1011) (trước 28.6s -> < 5ms ĐÚNG A!)
    st_hc = (
        "Một mã kiểm soát lỗi có khoảng cách Hamming tối thiểu d_min = 4, và hệ thống dùng đa thức sinh "
        "G(x) = x^3 + x + 1 ( 1011 ) để tính chuỗi dư CRC 3 bit cho chuỗi dữ liệu 11010011101100 . "
        "Cặp giá trị (e_d, e_c) và chuỗi dư CRC 3 bit tương ứng là gì?"
    )
    op_hc = {
        "A": "e_d = 3 bit, e_c = 1 bit và chuỗi dư CRC là 100",
        "B": "e_d = 4 bit, e_c = 2 bit và chuỗi dư CRC là 100",
        "C": "e_d = 3 bit, e_c = 1 bit và chuỗi dư CRC là 111",
        "D": "e_d = 2 bit, e_c = 1 bit và chuỗi dư CRC là 011",
    }
    cfg = load_config(env_mode="local")
    eng = TwoSpeedEngine(cfg, retriever=None, backend=MockLLMBackend())
    rt_hc = route_question(st_hc, op_hc)
    fh = eng._try_fast_deterministic_calc(st_hc, op_hc, rt_hc)
    assert fh is not None and fh[0] == "calc_hamming_crc_0b"
    res_hc = eng._format_deterministic_0b_result(fh, st_hc, op_hc)
    assert res_hc is not None and res_hc["answer"] == "A"

    # 3. Biến thể chỉ ghi đa thức đại số G(x) = x^3 + x + 1 (không kèm ngoặc 1011) cũng giải tức thì!
    st_hc_poly = (
        "Một mã kiểm soát lỗi có khoảng cách Hamming tối thiểu d_min = 4, và hệ thống dùng đa thức sinh "
        "G(x) = x^3 + x + 1 để tính chuỗi dư CRC 3 bit cho chuỗi dữ liệu 11010011101100. "
        "Cặp giá trị (e_d, e_c) và chuỗi dư CRC 3 bit tương ứng là gì?"
    )
    fh2 = eng._try_fast_deterministic_calc(st_hc_poly, op_hc, route_question(st_hc_poly, op_hc))
    assert fh2 is not None and fh2[1] == [3, 1, "100"]
    res_hc2 = eng._format_deterministic_0b_result(fh2, st_hc_poly, op_hc)
    assert res_hc2 is not None and res_hc2["answer"] == "A"


def test_live_btc_server_16_edge_cases_regression():
    from src.config_loader import load_config
    from src.generation.engine import MockLLMBackend, TwoSpeedEngine
    from src.generation.formulas_catalog import _clean_latex_units
    from src.generation.router import parse_raw_question, route_question

    cfg = load_config(env_mode="local")
    eng = TwoSpeedEngine(cfg, retriever=None, backend=MockLLMBackend())
    eng.backend.backend_name = "vllm"

    cases = [
        (
            "A",
            "Trong một mạng CSMA/CD hoạt động ở tốc độ R_b = 10 Mbit/s trên cáp có tốc độ lan truyền tín hiệu v_p = 2*10^8 m/s, kích thước khung tối thiểu được quy định là L_min = 200 bit. Chiều dài cáp tối đa cho phép (d_max) theo điều kiện CSMA/CD và thời gian trễ lan truyền một chiều tương ứng (τ_prop) bằng bao nhiêu?\nA. d_max = 2000 m và τ_prop = 10,0 µs\nB. d_max=4000m và τ_prop=20,0 µs\nC. d_max = 1000 m và τ_prop = 5,0 µs\nD. d_max = 2500 m và τ_prop = 12,5 µs",
        ),
        (
            "B",
            r"Một mạng PROFIBUS-DP gồm $1$ trạm chủ và $15$ trạm tớ. Ban đầu mỗi lượt hỏi-đáp có thời gian truyền $T_{\text{tx}} = 0,32\text{ ms}$, thời gian trễ đáp ứng của trạm tớ $T_{\text{SDI}} = 40\text{ }\mu\text(s)$ và thời gian rỗi giữa các lượt hỏi $T_{\text{ID}} = 40\text{ }\mu\text(s)$. Chu kỳ quét tối thiểu ban đầu ($T_1$) và chu kỳ quét tối thiểu mới ($T_2$) khi nâng tốc độ truyền làm $T_{\text{tx}}$ giảm xuống còn $0,22\text{ ms}$ (giữ nguyên $T_{\text{SDI}}, T_{\text{ID}}$) lần lượt là bao nhiêu?A. $T_1 = 4,80\text{ ms}$ và $T_2 = 3,30\text{ ms}$B. $T_1 = 6,00\text{ ms}$ và $T_2 = 4,50\text{ ms}$C. $T_1 = 6,00\text{ ms}$ và $T_2 = 3,00\text{ ms}$D. $T_1 = 12,00\text{ ms}$ và $T_2 = 9,00\text{ ms}$",
        ),
        (
            "A, B",
            "Khi áp dụng VLSM trên dải 192.168.50.0/24 theo thứ tự từ lớn đến nhỏ cho Phòng A (50 host), Phòng B (25 host), Phòng C (10 host) và 1 đường nối điểm-điểm giữa 2 router (2 host), những phân bổ nào sau đây đúng? (Chọn 2 đáp án)\n• A. Phòng A dùng 192.168.50.0/26 (62 host khả dụng).\n• B. Phòng B dùng 192.168.50.64/27 (30 host khả dụng).\n• C. Phòng C dùng 192.168.50.96/29 (14 host khả dụng).",
        ),
        (
            "C",
            r"Trong chế độ Modbus RTU ở tốc độ 9600 bit/s (khung 11 bit/ký tự), khoảng lặng tách khung tối thiểu $t_{3.5}$ đổi sang đơn vị micro-giây ($\mu\text(s)$) và thời gian truyền một khung dài $16\text{ byte}$ ở cùng tốc độ 9600 bit/s lần lượt xấp xỉ là bao nhiêu?A. $t_{3.5} \approx 1718,8\text{ }\mu\text(s)$ và $T_{\text{tx\_16B}} \approx 18,33\text{ ms}$B. $t_{3.5} \approx 4010,4\text{ }\mu\text(s)$ và $T_{\text{tx\_16B}} \approx 13,33\text{ ms}$C. $t_{3.5} \approx 4010,4\text{ }\mu\text(s)$ và $T_{\text{tx\_16B}} \approx 18,33\text{ ms}$D. $t_{3.5} \approx 4,01\text{ }\mu\text(s)$ và $T_{\text{tx\_16B}} \approx 18,33\text{ ms}$.",
        ),
        (
            "B",
            r"Một kênh truyền không có nhiễu có độ rộng băng thông $H = 25\text{ kHz}$ và sử dụng tín hiệu nhị phân ($X = 2$). Theo thuyết Nyquist ở mục 3.1, tốc độ bit tối đa lý thuyết và chu kỳ bit nhỏ nhất tương ứng với tốc độ tối đa này lần lượt là bao nhiêu?A. $25\text{ kbit/s}$ và $40\text{ }\mu\text(s)$B. $50\text{ kbit/s}$ và $20\text{ }\mu\text(s)$C. $100\text{ kbit/s}$ và $10\text{ }\mu\text(s)$D. $50\text{ kbit/s}$ và $2\text{ }\mu\text(s)$",
        ),
        (
            "C",
            "• Chia mạng 192.168.10.0/24 thành 4 subnet bằng nhau (đánh số từ subnet thứ 1 đến thứ 4). Địa chỉ Broadcast của subnet thứ 3 là gì?\n• A. 192.168.10.127\n• B. 192.168.10.190\n• C. 192.168.10.191\n• D. 192.168.10.255",
        ),
        (
            "A",
            "• Để tránh chuỗi dữ liệu trùng với cờ biên khung 01111110, bên phát áp dụng quy tắc chèn thêm một bit 0 ngay sau mỗi chuỗi 5 bit 1 liên tiếp trong phần dữ liệu. Cho chuỗi dữ liệu gốc 01111101111110 (14 bit). Chuỗi bit sau khi nhồi và tổng độ dài là bao nhiêu?\n• A. 0111110011111010 (16 bit)\n• B. 011111011111010 (15 bit)\n• C. 01111100111110010 (17 bit)\n• D. 01111101111110 (14 bit)",
        ),
        (
            "A",
            r"• Dữ liệu cần truyền là \(D = 101101\), đa thức sinh là \(G(x) = x^3 + x^2 + 1\) (tương ứng chuỗi nhị phân \(G = 1101\), bậc \(r = 3\)). Khung bit hoàn chỉnh (gồm dữ liệu ghép với phần dư FCS) được phát đi trên đường truyền là gì?" + "\n• A. 101101010\n• B. 101101110\n• C. 101101001\n• D. 101101101",
        ),
        (
            "B",
            "Một mạng trường Master/Slave chạy ở tốc độ 19.200 bit/s, định dạng khung ký tự 8E1 (1 start, 8 data, 1 parity, 1 stop = 11 bit/ký tự). Master quét tuần tự 15 Slave: mỗi lượt gồm 1 bức điện hỏi dài 8 ký tự, 1 bức điện đáp dài 12 ký tự, và tổng thời gian trễ chuyển chiều/xử lý (turnaround) cho cả hỏi lẫn đáp là 2 ms. Chu kỳ quét toàn mạng T_cycle và tần số cập nhật tối đa của mỗi Slave xấp xỉ bao nhiêu?\nA. T_cycle ≈ 171,88 ms; f ≈ 5,82 Hz\nB. T_cycle ≈ 201,88 ms; f ≈ 4,95 Hz\nC. T_cycle ≈ 146,82 ms; f ≈ 6,81 Hz\nD. T_cycle ≈ 13,46 ms; f ≈ 74,30 Hz",
        ),
        (
            "B",
            r"Một đoạn mạng CSMA/CD dùng cáp dài $d = 600\text{ m}$ ($v_p = 2 \times 10^8\text{ m/s}$) chạy ở tốc độ $R_b = 10\text{ Mbit/s}$. Khi so sánh thời gian khứ hồi tín hiệu ($2\tau_{\text{prop}}$) với chu kỳ bit ($T_b$) và điều kiện độ dài khung tối thiểu ($L_{\min}$), kết luận nào sau đây ĐÚNG?A. $2\tau_{\text{prop}} = 3\text{ }\mu\text{s}$, $T_b = 1\text{ }\mu\text{s}$, và $L_{\min}$ phải lớn hơn 30 bit.B. $2\tau_{\text{prop}} = 6\text{ }\mu\text{s}$, $T_b = 0,1\text{ }\mu\text{s}$ (tức $2\tau_{\text{prop}}$ gấp 60 lần $T_b$), nên chiều dài khung tối thiểu $L_{\min}$ phải lớn hơn 60 bit để trạm kịp phát hiện xung đột trước khi gửi xong khung.C. $2\tau_{\text{prop}} = 6\text{ }\mu\text{s}$, $T_b = 10\text{ }\mu\text{s}$, nên không cần ràng buộc chiều dài tối thiểu của khung.D. $2\tau_{\text{prop}} = 1,5\text{ }\mu\text{s}$, $T_b = 0,1\text{ }\mu\text{s}$, và $L_{\min}$ phải lớn hơn 512 bit.",
        ),
        (
            "A",
            r"• Câu 1 (Nyquist & Shannon – suy luận giới hạn kép): Một kênh truyền dải cơ sở có băng thông \(B = 4\text{ kHz}\), dùng tín hiệu đa mức với \(M = 16\) mức điện áp và có tỷ số tín hiệu trên nhiễu \(SNR = 30\text{ dB}\) (\(SNR_{\text{tuyến tính}} = 10^{30/10} = 1000\)). Tốc độ truyền bit tối đa thực tế có thể đạt trên kênh này là bao nhiêu?" + "\n\t• A. \\(32.000\\text{ bit/s}\\)\n\t• B. \\(39.869\\text{ bit/s}\\)\n\t• C. \\(71.869\\text{ bit/s}\\)\n\t• D. \\(16.000\\text{ bit/s}\\)",
        ),
    ]
    for exp, raw in cases:
        p = parse_raw_question(raw)
        st = _clean_latex_units(p["stem"])
        op = {k: _clean_latex_units(v) for k, v in p["options"].items()}
        rt = route_question(st, op)
        res = eng.try_instant_deterministic_0b(st, op, rt)
        assert res is not None and res["answer"] == exp, f"Failed exp={exp}, got={res}"

    # Chống cướp câu hỏi lý thuyết RS-485 điện trở thứ 3 bởi Formula-DAG
    p_r3 = parse_raw_question(
        "Một đoạn bus RS-485 mắc hai điện trở đầu cuối 120 Ω ở hai đầu cáp (R_eq = 60 Ω) và dự kiến dùng linh kiện 1/8 UL để đạt số thiết bị tối đa 256. "
        "Nếu kỹ sư mắc thêm một điện trở 120 Ω thứ ba song song ngay giữa đoạn dây, nhận định nào sau đây ĐÚNG?\n"
        "A. Điện trở tương đương tăng lên 360 Ω và số thiết bị tối đa tăng lên 512.\n"
        "B. Điện trở tương đương giữ nguyên 60 Ω vì mắc thêm điện trở vào giữa đường dây không làm thay đổi tải song song.\n"
        "C. Số thiết bị tối đa giảm xuống 64 vì thêm điện trở 120 Ω làm giảm tải đơn vị mỗi trạm xuống 1/2 UL.\n"
        "D. Số thiết bị tối đa theo 1/8 UL là 256, nhưng việc mắc thêm trở 120 Ω song song ở giữa làm điện trở tương đương giảm từ 60 Ω xuống 40 Ω."
    )
    assert try_solve_via_formula_dag(p_r3["stem"], p_r3["options"]) is None

    # RS-485 60 mA "cấu thành từ những thành phần nào?" phải đi single_choice (không nhầm multi_choice)
    p_60 = parse_raw_question(
        "Theo phân tích ở trang sách 93 về giới hạn 32 tải đơn vị (UL) của RS-485, dòng tổng cộng 60 mA mà một bộ kích thích chuẩn phải đáp ứng được cấu thành từ những thành phần nào?\n"
        "A. 32 mA cho hai trở đầu cuối 60 Ω và 25 mA cho 32 tải đơn vị.\n"
        "B. Khoảng 25 mA cho hai trở đầu cuối mắc song song và 32 mA cho 32 tải đơn vị mắc song song.\n"
        "C. 60 mA cho riêng từng trạm thu.\n"
        "D. 120 mA chia đều cho 4 bộ lặp."
    )
    assert route_question(p_60["stem"], p_60["options"])["question_type"] == "single_choice"


def test_ts_tb_ratio_latex_and_approximate_rounding():
    from src.generation.router import parse_raw_question

    # 1. Câu dán LaTeX dính đáp án A/B/C/D có tỷ số T_S / T_B = 8,0 phải chốt ngay 0B bằng Formula-DAG (< 5ms)
    raw = (
        r"Một tuyến cáp dài $l = 800\text{ m}$ (với đánh giá tổng quát $T_S\text{ (giây)} = l\text{ (mét)} / 200.000.000$) "
        r"truyền tín hiệu ở tốc độ $v = 2\text{ Mbit/s}$ ($n = 1\text{ bit/nhịp}$). "
        r"Thời gian lan truyền tín hiệu ($T_S$), chu kỳ bit ($T_B$) và tỷ số $T_S / T_B$ lần lượt bằng bao nhiêu?"
        r"A. $T_S = 8,0\text{ }\mu\text{s}$, $T_B = 0,5\text{ }\mu\text{s}$, $T_S / T_B = 16,0$"
        r"B. $T_S = 4,0\text{ }\mu\text{s}$, $T_B = 0,5\text{ }\mu\text{s}$, $T_S / T_B = 8,0$"
        r"C. $T_S = 4,0\text{ }\mu\text{s}$, $T_B = 2,0\text{ }\mu\text{s}$, $T_S / T_B = 2,0$"
        r"D. $T_S = 2,0\text{ }\mu\text{s}$, $T_B = 0,5\text{ }\mu\text{s}$, $T_S / T_B = 4,0$."
    )
    p = parse_raw_question(raw)
    assert list(p["options"].keys()) == ["A", "B", "C", "D"]
    res = try_solve_via_formula_dag(p["stem"], p["options"])
    assert res is not None and res["answer"] == "B" and res["formula_id"] == "formula_dag_0b"

    # 2. Đáp án xấp xỉ/làm tròn mạnh (~3.7% sai số) vẫn chốt đúng khi 3 phương án còn lại lệch xa >= 10%
    stem_ap = (
        "Một kênh truyền có băng thông H = 4 kHz và tỷ số tín hiệu trên nhiễu SNR = 20 dB. "
        "Dung lượng kênh theo Shannon gần bằng giá trị nào sau đây?"
    )
    # Chính xác = 4000 * log2(101) = 26.633 kbit/s; làm tròn mạnh thành ≈ 27,5 kbit/s (~3.25% sai số)
    opts_ap = {"A": "≈ 12 kbit/s", "B": "≈ 27,5 kbit/s", "C": "≈ 45 kbit/s", "D": "≈ 60 kbit/s"}
    res_ap = try_solve_via_formula_dag(stem_ap, opts_ap)
    assert res_ap is not None and res_ap["answer"] == "B"

    # 3. Đối chứng an toàn: nếu có 2 phương án gần nhau (27,5 và 28,0) ở vùng xấp xỉ -> KHÔNG chốt bừa
    opts_amb = {"A": "≈ 12 kbit/s", "B": "≈ 27,5 kbit/s", "C": "≈ 28,0 kbit/s", "D": "≈ 60 kbit/s"}
    assert try_solve_via_formula_dag(stem_ap, opts_amb) is None


def test_force_best_competition_answer_never_returns_none():
    eng = object.__new__(TwoSpeedEngine)
    eng.backend = types.SimpleNamespace(backend_name="transformers")

    # 1. Có fallback_answer từ verifier -> chốt ngay không để mất thành None
    fb1 = eng.force_best_competition_answer(
        "Tính X?",
        {"A": "10", "B": "20", "C": "30", "D": "40"},
        {"question_type": "calculation"},
        {},
        fast_res={},
        deep_res={"answer": "B", "fallback_answer": "B", "confidence": 0.65, "status": "NEEDS_HUMAN_REVIEW"},
    )
    assert fb1 is not None and fb1["answer"] == "B"

    # 2. Có computed_value nhưng lệch > 5% so với mọi phương án -> chốt phương án số học gần nhất
    fb2 = eng.force_best_competition_answer(
        "Tính chu kỳ quét?",
        {"A": "10 ms", "B": "20 ms", "C": "50 ms", "D": "100 ms"},
        {"question_type": "calculation"},
        {},
        fast_res={},
        deep_res={"answer": None, "computed_value": 22.0, "computed_unit": "ms", "status": "NEEDS_HUMAN_REVIEW"},
    )
    assert fb2 is not None and fb2["answer"] == "B"

    # 3. Có probs từ Fast-Path nhưng không đủ gate -> chốt argmax (single) hoặc top-k (multi)
    fb3 = eng.force_best_competition_answer(
        "Câu hỏi ngoài sách 2006?",
        {"A": "TCP", "B": "UDP", "C": "ICMP", "D": "ARP"},
        {"question_type": "single_choice"},
        {},
        fast_res={"probs": {"A": 0.12, "B": 0.58, "C": 0.15, "D": 0.15}},
        deep_res={"answer": None, "status": "NEEDS_HUMAN_REVIEW"},
    )
    assert fb3 is not None and fb3["answer"] == "B"

    fb4 = eng.force_best_competition_answer(
        "Chọn 2 giao thức đúng?",
        {"A": "P1", "B": "P2", "C": "P3", "D": "P4"},
        {"question_type": "multi_choice", "min_multi_choices": 2},
        {},
        fast_res={"probs": {"A": 0.42, "B": 0.05, "C": 0.88, "D": 0.10}},
        deep_res={"answer": None, "status": "NEEDS_HUMAN_REVIEW"},
    )
    assert fb4 is not None and fb4["answer"] == "A, C"

    # 4. Priority 4 OOS multi_choice phải gọi đúng score_first_token (không lỗi tên hàm)
    class _StubSFT:
        backend_name = "transformers"

        def render_chat(self, msgs):
            return str(msgs)

        def score_first_token(self, prompts, toks):
            assert toks == ["Y", "N"] and len(prompts) == 4
            return [{"Y": 0.9, "N": 0.1}, {"Y": 0.1, "N": 0.9}, {"Y": 0.85, "N": 0.15}, {"Y": 0.05, "N": 0.95}]

    eng.backend = _StubSFT()
    fb5 = eng.force_best_competition_answer(
        "Chọn 2 giao thức tầng Transport?",
        {"A": "TCP", "B": "IP", "C": "UDP", "D": "ARP"},
        {"question_type": "multi_choice", "min_multi_choices": 2},
        {"context_text": ""},
        fast_res={},
        deep_res={"answer": None, "status": "NEEDS_HUMAN_REVIEW"},
    )
    assert fb5 is not None and fb5["answer"] == "A, C"

    # 5. Công thức nền tảng Tr.34: v = f * n (tần số nhịp × bit/nhịp) chạy 0B Formula-DAG
    d_vfn = try_solve_via_formula_dag(
        "Một hệ thống truyền dẫn có tần số nhịp f = 150 kHz và chuyển đi n = 4 bit trong mỗi nhịp. Tốc độ truyền bit (v) và chu kỳ bit (T_B) lần lượt xấp xỉ bằng bao nhiêu?",
        {
            "A": "v = 600 kbit/s và T_B ≈ 1,67 µs",
            "B": "v = 150 kbit/s và T_B ≈ 6,67 µs",
            "C": "v = 300 kbit/s và T_B ≈ 3,33 µs",
            "D": "v = 600 kbit/s và T_B ≈ 6,67 µs",
        },
    )
    assert d_vfn is not None and d_vfn["answer"] == "A" and d_vfn["formula_id"] == "formula_dag_0b"










