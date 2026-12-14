"""tests/test_engine.py — Kiểm thử toàn diện TwoSpeedEngine (Bước 5.3)."""
from __future__ import annotations

import os

os.environ["ENV_MODE"] = "local"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch

from src.config_loader import load_config
from src.generation.engine import MockLLMBackend, TwoSpeedEngine


class StubRetriever:
    """Stub siêu nhẹ giúp kiểm thử xác định mọi nhánh Deep-Path, Semantic Guard và Parent Expansion."""

    def __init__(self, top1_score: float = 0.96, margin: float = 0.25, same_hop2_vec: bool = False) -> None:
        self.top1_score = top1_score
        self.margin = margin
        self.same_hop2_vec = same_hop2_vec
        self.hop2_called = 0
        self.parent_called = 0

    def retrieve(self, stem: str, options=None, **kwargs):
        if kwargs.get("top_k_final") == 2:
            self.hop2_called += 1
            return {
                "context_text": "[Hop2] Bổ sung định nghĩa chi tiết trang 162.",
                "chunks": [{
                    "doc": {
                        "chunk_id": "hop2_extra_chunk",
                        "chunk_type": "prose",
                        "chapter": 4,
                        "section_title": "4.2.2",
                        "page_start": 177,
                        "page_end": 177,
                        "parent_section_id": "sec_4_2_2",
                        "kv_context_text": "[Chương 4 | 4.2.2 | Trang 177] Chuẩn CAN không qui định bit trội hay lặn.",
                    },
                    "rerank_score": 0.91,
                }],
                "top1_rerank_score": 0.91,
                "rerank_margin": 0.15,
                "has_0b_injection": False,
                "injected_0b_ids": [],
                "query_embedding": torch.tensor([0.0, 1.0, 0.0, 0.0]),
                "telemetry": {"embed_ms": 2.0, "bm25_ms": 1.0, "rerank_ms": 5.0, "total_retrieval_ms": 8.0},
            }

        return {
            "context_text": "[Chương 4 | 4.1.2 | Trang 152] Bảng 4.1: Ở tốc độ 187.5 kbit/s dùng cáp STP loại A, chiều dài tối đa của đoạn mạng PROFIBUS-DP là 1000 m.",
            "chunks": [{
                "doc": {
                    "chunk_id": "sec_4_1_2_p152_tbl02",
                    "chunk_type": "table",
                    "chapter": 4,
                    "section_title": "4.1.2 Cấu trúc mạng",
                    "page_start": 152,
                    "page_end": 152,
                    "parent_section_id": "sec_4_1_2",
                    "kv_context_text": "[Chương 4 | 4.1.2 | Trang 152] PROFIBUS-DP 187.5 kbit/s đạt chiều dài tối đa 1000 m.",
                },
                "rerank_score": self.top1_score,
            }],
            "top1_rerank_score": self.top1_score,
            "rerank_margin": self.margin,
            "has_0b_injection": False,
            "injected_0b_ids": [],
            "query_embedding": torch.tensor([1.0, 0.0, 0.0, 0.0]),
            "telemetry": {"embed_ms": 3.0, "bm25_ms": 1.0, "rerank_ms": 10.0, "total_retrieval_ms": 14.0},
        }

    def encode_queries(self, texts: list[str]) -> torch.Tensor:
        if self.same_hop2_vec:
            return torch.tensor([[1.0, 0.0, 0.0, 0.0]])  # cosine = 1.0 >= 0.985 -> Semantic Guard ngắt!
        return torch.tensor([[0.0, 1.0, 0.0, 0.0]])      # cosine = 0.0 < 0.985 -> Chạy Hop 2!

    def get_parent_context(self, section_ids: list[str], word_budget: int = 2200) -> str:
        self.parent_called += 1
        return "[Mục cha 4.1.2 | Trang 151-154] Toàn bộ nội dung mục cha PROFIBUS-DP cáp STP loại A 187.5 kbit/s -> 1000 m."


def test_fast_path_cyclic_rotation_and_green_lock() -> None:
    cfg = load_config(env_mode="local")
    eng = TwoSpeedEngine(cfg, StubRetriever(top1_score=0.98, margin=0.25), MockLLMBackend("confident"))
    res = eng.solve(
        "Theo Bảng 4.1, chiều dài tối đa của đoạn mạng PROFIBUS-DP ở tốc độ 187,5 kbit/s là bao nhiêu?",
        {"A": "100 m", "B": "400 m", "C": "1000 m", "D": "1200 m"},
    )
    assert res["path_used"] == "fast"
    assert res["status"] == "GREEN_LOCK"
    assert res["answer"] == "C"
    assert res["agreement"] == "4/4"
    assert len(res["citations"]) == 1 and res["citations"][0]["page_start"] == 152


def test_double_negation_guard_binary_yn() -> None:
    cfg = load_config(env_mode="local")
    eng = TwoSpeedEngine(cfg, StubRetriever(top1_score=0.95, margin=0.30), MockLLMBackend("confident"))
    res = eng.solve(
        "Phát biểu nào sau đây KHÔNG ĐÚNG về mạng CAN?",
        {
            "A": "Mạng CAN hỗ trợ cấu trúc đa chủ.",
            "B": "Mạng CAN qui định bit 1 là mức trội và chiều dài tối đa 2500 m ở 1 Mbit/s.",
            "C": "Mạng CAN dùng mã kiểm lỗi CRC-15.",
            "D": "Mạng CAN truyền dữ liệu tối đa 8 byte mỗi khung.",
        },
    )
    assert res["is_negation"] is True
    assert res["answer"] == "B"
    assert res["status"] == "GREEN_LOCK"
    assert res["fast_path"]["probs"]["B"] > 0.90


def test_multi_choice_and_true_false() -> None:
    cfg = load_config(env_mode="local")
    eng = TwoSpeedEngine(cfg, StubRetriever(top1_score=0.96, margin=0.20), MockLLMBackend("confident"))

    r_mc = eng.solve(
        "Chọn tất cả các phát biểu đúng về CAN:",
        {"A": "Hỗ trợ đa chủ", "B": "Bit 1 là mức trội (sai)", "C": "Có cơ chế phân xử bit", "D": "Tốc độ 2500 Mbit/s (sai)"},
    )
    assert r_mc["question_type"] == "multi_choice"
    assert r_mc["answer"] == "A, C"
    assert r_mc["path_used"] == "deep" and r_mc["status"] == "DEEP_CONFIRMED"

    r_tf = eng.solve("Phát biểu sau Đúng hay Sai: Bit 1 là mức trội trong mạng CAN.")
    assert r_tf["question_type"] == "true_false"
    assert r_tf["answer"] == "Sai"
    assert r_tf["status"] == "GREEN_LOCK"


def test_deep_path_calculation_catalog_and_sandbox() -> None:
    cfg = load_config(env_mode="local")
    eng = TwoSpeedEngine(cfg, StubRetriever(), MockLLMBackend("confident"))

    # 1. Gọi đúng hàm formulas_catalog.py + tự quy đổi đơn vị ms -> µs
    r_cat = eng.solve(
        "Tính khoảng lặng t3.5 của chế độ Modbus RTU ở tốc độ 9600 bit/s với 11 bit/ký tự.",
        {"A": "1.75 ms", "B": "4010 µs", "C": "2.50 ms", "D": "8.00 ms"},
    )
    assert r_cat["path_used"] == "deep"
    assert r_cat["status"] == "DEEP_CONFIRMED"
    assert r_cat["answer"] == "B"

    # 2. Gọi custom_python chạy qua sandbox.py thật (2 * 1200 / 2e8 * 1e6 = 12.0 µs)
    r_sb = eng.solve(
        "Tính bài toán hai bước custom thời gian trễ khứ hồi trên cáp 1200 m.",
        {"A": "6 µs", "B": "12 µs", "C": "24 µs", "D": "48 µs"},
    )
    assert r_sb["path_used"] == "deep"
    assert r_sb["status"] == "DEEP_CONFIRMED"
    assert r_sb["answer"] == "B"

    # 3. Cấm đoán mò khi kết quả SymPy lệch > 1% mọi phương án
    r_miss = eng.solve(
        "Tính khoảng lặng t3.5 của chế độ Modbus RTU ở tốc độ 9600 bit/s với 11 bit/ký tự.",
        {"A": "1.0 ms", "B": "2.0 ms", "C": "9.0 ms", "D": "15.0 ms"},
    )
    assert r_miss["status"] == "NEEDS_HUMAN_REVIEW"
    assert r_miss["answer"] is None


def test_deep_path_2hop_and_semantic_guard() -> None:
    cfg = load_config(env_mode="local")

    # Ca 1: Cosine = 0.0 < 0.985 -> Phải chạy Hop 2 + Parent Expansion
    ret_diff = StubRetriever(top1_score=0.90, margin=0.20, same_hop2_vec=False)
    eng_diff = TwoSpeedEngine(cfg, ret_diff, MockLLMBackend("ambiguous"))
    r1 = eng_diff.solve(
        "Theo Bảng 4.1, chiều dài tối đa của PROFIBUS-DP ở 187,5 kbit/s là bao nhiêu?",
        {"A": "100 m", "B": "400 m", "C": "1000 m", "D": "1200 m"},
    )
    assert r1["path_used"] == "deep"
    assert r1["deep_path"]["hop2_used"] is True
    assert ret_diff.hop2_called == 1 and ret_diff.parent_called == 1
    assert r1["answer"] == "C"

    # Ca 2: Cosine = 1.0 >= 0.985 -> Semantic Guard ngắt Hop 2, tiết kiệm độ trễ
    ret_same = StubRetriever(top1_score=0.90, margin=0.20, same_hop2_vec=True)
    eng_same = TwoSpeedEngine(cfg, ret_same, MockLLMBackend("ambiguous"))
    r2 = eng_same.solve(
        "Theo Bảng 4.1, chiều dài tối đa của PROFIBUS-DP ở 187,5 kbit/s là bao nhiêu?",
        {"A": "100 m", "B": "400 m", "C": "1000 m", "D": "1200 m"},
    )
    assert r2["path_used"] == "deep"
    assert r2["deep_path"]["hop2_used"] is False
    assert r2["deep_path"]["hop2_cosine"] >= 0.985
    assert ret_same.hop2_called == 0 and ret_same.parent_called == 1


def test_warmup_and_no_rag_e1() -> None:
    cfg = load_config(env_mode="local")
    eng = TwoSpeedEngine(cfg, StubRetriever(), MockLLMBackend("confident"))
    w = eng.warmup()
    assert w["warmup_ok"] is True and len(w["sample_answers"]) == 2