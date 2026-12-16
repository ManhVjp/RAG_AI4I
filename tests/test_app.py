"""tests/test_app.py — Kiểm thử FastAPI /health, /api/ask, /api/ask_stream (SSE 3 nhịp) và telemetry JSONL."""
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
import torch

from src.app import create_app
from src.config_loader import load_config
from src.generation.engine import MockLLMBackend, TwoSpeedEngine


class StubAppRetriever:
    def __init__(self, top1_score: float = 0.97, margin: float = 0.28) -> None:
        self.top1_score = top1_score
        self.margin = margin

    def retrieve(self, stem: str, options=None, **kwargs) -> dict[str, Any]:
        return {
            "context_text": "[Chương 4 | 4.1.2 | Trang 152] Ở tốc độ 187.5 kbit/s dùng cáp STP loại A, chiều dài tối đa đoạn mạng PROFIBUS-DP là 1000 m.",
            "chunks": [
                {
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
                }
            ],
            "top1_rerank_score": self.top1_score,
            "rerank_margin": self.margin,
            "has_0b_injection": True,
            "injected_0b_ids": ["master_bus_matrix"],
            "query_embedding": torch.tensor([1.0, 0.0, 0.0, 0.0]),
            "telemetry": {"embed_ms": 4.2, "bm25_ms": 1.1, "rerank_ms": 9.5, "total_retrieval_ms": 14.8},
        }

    def encode_queries(self, texts: list[str]) -> torch.Tensor:
        return torch.tensor([[0.0, 1.0, 0.0, 0.0]])

    def get_parent_context(self, section_ids: list[str], word_budget: int = 2200) -> str:
        return "[Mục cha 4.1.2 | Trang 151-154] PROFIBUS-DP 187.5 kbit/s -> 1000 m."


def _parse_sse(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    cur_ev = ""
    for line in raw_text.splitlines():
        if line.startswith("event:"):
            cur_ev = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            payload = json.loads(line.split(":", 1)[1].strip())
            events.append((cur_ev, payload))
    return events


def test_health_and_sync_ask(tmp_path: Path) -> None:
    cfg = load_config(env_mode="local")
    ret = StubAppRetriever()
    eng = TwoSpeedEngine(cfg, ret, MockLLMBackend("confident"))
    log_f = tmp_path / "benchmark_latency.jsonl"
    app = create_app(cfg=cfg, retriever=ret, engine=eng, latency_log_path=log_f)

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        hd = h.json()
        assert hd["status"] == "ok" and hd["models_loaded"] is True and hd["warmup_done"] is True and hd["offline"] is True

        # Câu hỏi rỗng -> 400
        bad = client.post("/api/ask", json={"raw_text": "   "})
        assert bad.status_code == 400

        # Gửi đề dạng tốc ký 1 dòng " / "
        r = client.post(
            "/api/ask",
            json={"raw_text": "Ở tốc độ 187,5 kbit/s chiều dài tối đa PROFIBUS-DP là bao nhiêu? / 100 m / 400 m / 1000 m / 1200 m"},
        )
        assert r.status_code == 200
        d = r.json()
        assert d["answer"] == "C" and d["status"] == "GREEN_LOCK" and d["validated"] is True
        assert "187,5 kbit/s" in d["highlight_terms"] or "1000 m" in d["highlight_terms"]
        assert log_f.exists() and len(log_f.read_text(encoding="utf-8").splitlines()) == 1


def test_sse_3_beats_green_lock_and_deep_calc(tmp_path: Path) -> None:
    cfg = load_config(env_mode="local")
    ret = StubAppRetriever()
    eng = TwoSpeedEngine(cfg, ret, MockLLMBackend("confident"))
    log_f = tmp_path / "benchmark_latency.jsonl"
    app = create_app(cfg=cfg, retriever=ret, engine=eng, latency_log_path=log_f)

    with TestClient(app) as client:
        # 1. Fast-Path GREEN_LOCK -> đủ 3 nhịp (retrieval -> fast_path -> final)
        r1 = client.post(
            "/api/ask_stream",
            json={
                "raw_text": "Theo Bảng 4.1, chiều dài tối đa PROFIBUS-DP ở 187,5 kbit/s?\nA. 100 m\nB. 400 m\nC. 1000 m\nD. 1200 m"
            },
        )
        assert r1.status_code == 200
        assert "text/event-stream" in r1.headers["content-type"]
        evs1 = _parse_sse(r1.text)
        assert [e[0] for e in evs1] == ["retrieval", "fast_path", "final"]
        assert evs1[0][1]["citations"][0]["page_start"] == 152
        assert evs1[1][1]["status"] == "GREEN_LOCK" and evs1[1][1]["answer"] == "C"
        assert evs1[2][1]["status"] == "GREEN_LOCK" and evs1[2][1]["path_used"] == "fast"

        # 2. Calculation -> Nhịp 2 YELLOW_VERIFYING, Nhịp 3 FINAL_LOCK từ SymPy
        r2 = client.post(
            "/api/ask_stream",
            json={
                "stem": "Tính khoảng lặng t3.5 của chế độ Modbus RTU ở tốc độ 9600 bit/s (11 bit/ký tự).",
                "options": {"A": "1.75 ms", "B": "4.01 ms", "C": "2.50 ms", "D": "8.00 ms"},
                "question_type": "calculation",
            },
        )
        assert r2.status_code == 200
        evs2 = _parse_sse(r2.text)
        assert [e[0] for e in evs2] == ["retrieval", "fast_path", "final"]
        assert evs2[1][1]["status"] == "YELLOW_VERIFYING"
        assert evs2[2][1]["status"] == "FINAL_LOCK" and evs2[2][1]["answer"] == "B" and evs2[2][1]["path_used"] == "deep"

        # 3. Kiểm tra đã ghi đủ 2 dòng telemetry JSONL chuẩn
        lines = [json.loads(ln) for ln in log_f.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == 2
        for rec in lines:
            for k in ("router_ms", "retrieval_ms", "rerank_ms", "llm_ms", "total_ms"):
                assert k in rec


def test_sse_ambiguous_triggers_deep_2hop(tmp_path: Path) -> None:
    cfg = load_config(env_mode="local")
    ret = StubAppRetriever(top1_score=0.58, margin=0.05)
    eng = TwoSpeedEngine(cfg, ret, MockLLMBackend("ambiguous"))
    log_f = tmp_path / "benchmark_latency.jsonl"
    app = create_app(cfg=cfg, retriever=ret, engine=eng, latency_log_path=log_f)

    with TestClient(app) as client:
        r = client.post(
            "/api/ask_stream",
            json={
                "stem": "Ở tốc độ 187,5 kbit/s dùng cáp STP loại A, chiều dài tối đa PROFIBUS-DP là bao nhiêu?",
                "options": {"A": "100 m", "B": "400 m", "C": "1000 m", "D": "1200 m"},
            },
        )
        assert r.status_code == 200
        evs = _parse_sse(r.text)
        assert [e[0] for e in evs] == ["retrieval", "fast_path", "final"]
        assert evs[1][1]["status"] == "YELLOW_VERIFYING"
        assert evs[2][1]["path_used"] == "deep" and evs[2][1]["status"] == "FINAL_LOCK" and evs[2][1]["answer"] == "C"


def test_sse_confidence_and_error_handling(tmp_path: Path) -> None:
    cfg = load_config(env_mode="local")
    ret = StubAppRetriever()
    eng = TwoSpeedEngine(cfg, ret, MockLLMBackend("confident"))
    log_f = tmp_path / "benchmark_latency.jsonl"
    app = create_app(cfg=cfg, retriever=ret, engine=eng, latency_log_path=log_f)

    with TestClient(app) as client:
        r = client.post(
            "/api/ask_stream",
            json={
                "stem": "Theo Bảng 4.1, chiều dài tối đa PROFIBUS-DP ở 187,5 kbit/s?",
                "options": {"A": "100 m", "B": "400 m", "C": "1000 m", "D": "1200 m"},
            },
        )
        evs = _parse_sse(r.text)
        b2 = next(d for n, d in evs if n == "fast_path")
        b3 = next(d for n, d in evs if n == "final")
        assert b2["confidence"] >= 0.88, f"Confidence Beat 2 phải >= 0.88, nhận {b2['confidence']}"
        assert b3["confidence"] >= 0.88, f"Confidence Beat 3 phải >= 0.88, nhận {b3['confidence']}"

    class BoomRetriever:
        def retrieve(self, *args, **kwargs):
            raise RuntimeError("boom_test_gpu")

    app_err = create_app(
        cfg=cfg,
        retriever=BoomRetriever(),
        engine=TwoSpeedEngine(cfg, BoomRetriever(), MockLLMBackend("confident")),
        latency_log_path=log_f,
    )
    with TestClient(app_err) as client:
        r_err = client.post("/api/ask_stream", json={"raw_text": "Câu hỏi gây lỗi"})
        assert r_err.status_code == 200
        evs_err = _parse_sse(r_err.text)
        assert evs_err[-1][0] == "final"
        d_err = evs_err[-1][1]
        assert d_err["status"] == "NEEDS_HUMAN_REVIEW"
        assert d_err["path_used"] == "error"
        assert d_err["failed_beat"] == 1
        assert "boom_test_gpu" in d_err["error"]
        assert "total_ms" in d_err["telemetry"]


def test_sse_force_deep_and_stem_only_do_not_crash_on_none_fast_res(tmp_path: Path) -> None:
    cfg = load_config(env_mode="local")
    ret = StubAppRetriever()
    eng = TwoSpeedEngine(cfg, ret, MockLLMBackend("confident"))
    log_f = tmp_path / "bench_fd.jsonl"
    app = create_app(cfg=cfg, retriever=ret, engine=eng, latency_log_path=log_f)

    with TestClient(app) as client:
        # 1. force_deep=True -> skip_fast=True (fast_res=None) nhưng Deep-Path vẫn chạy sạch không AttributeError
        r_fd = client.post(
            "/api/ask_stream",
            json={
                "stem": "Theo Bảng 4.1, chiều dài tối đa PROFIBUS-DP ở 187,5 kbit/s?",
                "options": {"A": "100 m", "B": "400 m", "C": "1000 m", "D": "1200 m"},
                "force_deep": True,
            },
        )
        assert r_fd.status_code == 200
        evs_fd = _parse_sse(r_fd.text)
        assert [e[0] for e in evs_fd] == ["retrieval", "fast_path", "final"]
        assert evs_fd[0][1]["citations"][0]["parent_section_id"] == "sec_4_1_2"
        assert evs_fd[2][1]["path_used"] == "deep"
        assert evs_fd[2][1]["status"] == "FINAL_LOCK"
        assert evs_fd[2][1]["answer"] == "C"

        # 2. stem_only=True (Shift+Enter tra cứu mở không có A/B/C/D) -> không crash NoneType
        r_so = client.post(
            "/api/ask_stream",
            json={
                "raw_text": "Chiều dài tối đa đoạn mạng PROFIBUS-DP ở 187,5 kbit/s là bao nhiêu?",
                "stem_only": True,
            },
        )
        assert r_so.status_code == 200
        evs_so = _parse_sse(r_so.text)
        assert [e[0] for e in evs_so] == ["retrieval", "fast_path", "final"]
        assert evs_so[2][1]["path_used"] == "deep"
        assert "AttributeError" not in str(evs_so[2][1].get("reasoning", ""))

        # 3. /favicon.ico trả 204 không spam 404 đỏ trên console
        r_fav = client.get("/favicon.ico")
        assert r_fav.status_code == 204


