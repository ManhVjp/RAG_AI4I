"""tests/test_retriever.py — Kiểm thử thực chiến Offline cho HybridGPURetriever (Bước 5.1)."""
from __future__ import annotations

import os

os.environ["ENV_MODE"] = "local"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import pytest

from src.config_loader import load_config
from src.retrieval.retriever import HybridGPURetriever


@pytest.fixture(scope="module")
def retriever() -> HybridGPURetriever:
    cfg = load_config(env_mode="local")
    return HybridGPURetriever(cfg, load_reranker=True)


def test_profibus_table_option_aware(retriever: HybridGPURetriever) -> None:
    res = retriever.retrieve(
        stem="Với cáp đôi dây xoắn STP loại A, ở tốc độ truyền 187,5 kbit/s thì chiều dài tối đa của một đoạn mạng PROFIBUS-DP là bao nhiêu?",
        options={"A": "100 m", "B": "400 m", "C": "1000 m", "D": "1200 m"},
    )
    pages = [c["doc"]["page_start"] for c in res["chunks"]]
    print(f"\n[Q1 PROFIBUS] top1={res['top1_rerank_score']:.4f} margin={res['rerank_margin']:.4f} pages={pages} tel={res['telemetry']}")
    assert 152 in pages or any("1000" in c["doc"]["kv_context_text"] for c in res["chunks"])
    assert res["top1_rerank_score"] >= 0.70
    assert res["query_embedding"].shape == (1024,)


def test_can_arbitration_and_no_duplicate_card(retriever: HybridGPURetriever) -> None:
    res = retriever.retrieve(
        stem="Trong mạng CAN, bit nào là mức trội và cơ chế phân xử bit ưu tiên khung có mã căn cước như thế nào?",
        options=["A. Bit 0 trội, ID nhỏ ưu tiên cao", "B. Bit 1 trội, ID lớn ưu tiên cao"],
    )
    print(f"\n[Q2 CAN] top1={res['top1_rerank_score']:.4f} 0b={res['injected_0b_ids']} tel={res['telemetry']}")
    assert res["top1_rerank_score"] >= 0.80
    assert "card_can_bit_arbitration_and_frames" in res["injected_0b_ids"]
    assert res["context_text"].count("ô phân xử dài 12 bit") <= 1


def test_cross_bus_matrix_injection_and_word_boundary(retriever: HybridGPURetriever) -> None:
    res_cmp = retriever.retrieve(
        stem="So sánh phương pháp truy nhập đường truyền của PROFIBUS-PA và Foundation Fieldbus H1.",
    )
    print(f"\n[Q3 CROSS-BUS] 0b={res_cmp['injected_0b_ids']} words={len(res_cmp['context_text'].split())} tel={res_cmp['telemetry']}")
    assert res_cmp["has_0b_injection"] is True
    assert any(x.startswith("master_bus_matrix:") for x in res_cmp["injected_0b_ids"])
    assert "[PROFIBUS-PA]" in res_cmp["context_text"]
    assert "[Foundation Fieldbus]" in res_cmp["context_text"]
    assert len(res_cmp["chunks"]) >= 2

    # Bẫy "cạnh tranh" KHÔNG được kích hoạt nhầm bus CAN
    snippet, tags = retriever._select_bus_matrix_snippet("các quá trình tính toán song song cạnh tranh trên lớp kiểm soát nối")
    assert "can" not in tags and snippet is None


def test_parent_expansion_and_ablation_modes(retriever: HybridGPURetriever) -> None:
    res_dense = retriever.retrieve("Modbus RTU dùng khoảng lặng bao nhiêu ký tự?", mode="dense", use_reranker=False)
    res_bm25 = retriever.retrieve("Modbus RTU dùng khoảng lặng bao nhiêu ký tự?", mode="bm25", use_reranker=False)
    assert len(res_dense["chunks"]) > 0 and len(res_bm25["chunks"]) > 0

    parent_ids = [c["doc"].get("parent_section_id") for c in res_dense["chunks"] if c["doc"].get("parent_section_id")]
    parent_ctx = retriever.get_parent_context(parent_ids)
    assert len(parent_ctx) > 200
    print(f"\n[Q4 PARENT & ABLATION] parent_ids={parent_ids[:2]} parent_words={len(parent_ctx.split())}")


def test_misnumbered_table_does_not_bury_top_table_and_bus_kv_injected(retriever: HybridGPURetriever) -> None:
    """Câu hỏi nêu nhầm 'Bảng 4.4' cho PROFIBUS 500 kbit/s vẫn không được đẩy bảng FMS (rr thấp) lên trên Bảng 4.1 (rr~1.0)."""
    res = retriever.retrieve(
        stem="Một đoạn cáp STP loại A của mạng PROFIBUS có chiều dài thực tế 650 m và tốc độ truyền đặt là 500 kbit/s. Theo Bảng 4.4, nhận định nào sau đây ĐÚNG?",
        options={"A": "Vượt giới hạn tối đa 400 m.", "B": "Cho phép tới 1000 m."},
    )
    assert res["chunks"][0]["rerank_score"] >= 0.85
    assert "400" in res["context_text"]
    assert any("profibus-dp" in x for x in res["injected_0b_ids"])