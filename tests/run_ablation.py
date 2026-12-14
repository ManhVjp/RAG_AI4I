"""tests/run_ablation.py — Bộ chạy thực nghiệm Ablation E1–E7, 9 chỉ số học thuật, Abstain, Calibration & 7 Mã lỗi."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

# Bảo đảm chạy trực tiếp bằng `python tests/run_ablation.py` vẫn import được `src.*`
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# An toàn tuyệt đối cho vLLM >= 0.8.5 trên Linux / Kaggle T4 x2 (tránh lỗi fork CUDA)
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

from src.generation.formulas_catalog import (
    _extract_all_numbers_and_units,
    _to_base_unit,
    _unit_group_of,
)
from src.generation.router import route_question
from src.retrieval.text_norm import normalize_nfc
from src.validation.validator import validate_engine_result

DEFAULT_DATASET = Path("tests/val_dataset.json")
DEFAULT_OUT_DIR = Path("logs")

# Cấu hình 7 mốc Ablation tăng dần theo Mục 5.3 Lộ trình AI4Industry 2026
ABLATION_EXPS: dict[str, dict[str, Any]] = {
    "E1": {
        "label": "E1: LLM chay (No-RAG)",
        "use_rag": False,
        "retrieval_kwargs": {},
        "skip_deep": True,
    },
    "E2": {
        "label": "E2: Dense-only (Qwen3-Embedding-0.6B)",
        "use_rag": True,
        "retrieval_kwargs": {
            "mode": "dense",
            "use_reranker": False,
            "use_synonyms": False,
            "use_option_aware": False,
            "use_0b_injection": False,
            "use_mmr": False,
        },
        "skip_deep": True,
    },
    "E3": {
        "label": "E3: BM25-only (tokenize_tech_vi NFC)",
        "use_rag": True,
        "retrieval_kwargs": {
            "mode": "bm25",
            "use_reranker": False,
            "use_synonyms": False,
            "use_option_aware": False,
            "use_0b_injection": False,
            "use_mmr": False,
        },
        "skip_deep": True,
    },
    "E4": {
        "label": "E4: Hybrid RRF (k=60 + synonyms)",
        "use_rag": True,
        "retrieval_kwargs": {
            "mode": "hybrid",
            "use_reranker": False,
            "use_synonyms": True,
            "use_option_aware": False,
            "use_0b_injection": False,
            "use_mmr": False,
        },
        "skip_deep": True,
    },
    "E5": {
        "label": "E5: Hybrid RRF + Qwen3-Reranker-0.6B",
        "use_rag": True,
        "retrieval_kwargs": {
            "mode": "hybrid",
            "use_reranker": True,
            "use_synonyms": True,
            "use_option_aware": False,
            "use_0b_injection": False,
            "use_mmr": False,
        },
        "skip_deep": True,
    },
    "E6": {
        "label": "E6: E5 + Kho 3 lớp (KV bảng, 0B Matrix/Cards, Option-Aware, MMR)",
        "use_rag": True,
        "retrieval_kwargs": {
            "mode": "hybrid",
            "use_reranker": True,
            "use_synonyms": True,
            "use_option_aware": True,
            "use_0b_injection": True,
            "use_mmr": True,
        },
        "skip_deep": True,
    },
    "E7": {
        "label": "E7: Full Two-Speed RAG (E6 + Logprobs Gate + SymPy/2-Hop + StrictValidator)",
        "use_rag": True,
        "retrieval_kwargs": {
            "mode": "hybrid",
            "use_reranker": True,
            "use_synonyms": True,
            "use_option_aware": True,
            "use_0b_injection": True,
            "use_mmr": True,
        },
        "skip_deep": False,
    },
}


def _set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def _norm_multi_labels(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, list):
        items = [str(x).strip().upper() for x in val]
    else:
        items = re.findall(r"(?<![A-Za-zÀ-ỹ0-9_])([A-Fa-f])(?![A-Za-zÀ-ỹ0-9_])", str(val).upper())
    return sorted({x for x in items if x in ("A", "B", "C", "D", "E", "F")})


def _norm_tf(val: Any) -> str | None:
    if val is None:
        return None
    low = normalize_nfc(str(val)).strip().lower().strip(" .!?:;[]()*`\"'")
    if low in ("đúng", "true", "y", "yes", "có"):
        return "Đúng"
    if low in ("sai", "false", "n", "no", "không"):
        return "Sai"
    return None


def _grade_open_calculation(pred: Any, gold: str, rel_tol: float = 0.01) -> bool:
    """Chấm bài toán tự luận mở: khớp chính xác chuỗi bit CRC hoặc khớp số học có quy đổi đơn vị (<= 1%)."""
    if pred is None:
        return False
    pred_s = normalize_nfc(str(pred)).strip()
    gold_s = normalize_nfc(str(gold)).strip()
    if not pred_s or not gold_s:
        return False

    # 1. Chuỗi bit thuần (vd dư CRC "111", "100")
    if re.fullmatch(r"[01]{3,32}", gold_s):
        m_bits = re.findall(r"\b([01]{3,32})\b", pred_s)
        return gold_s in m_bits

    # 2. Giá trị số + đơn vị quy đổi qua formulas_catalog.py
    gold_pairs = _extract_all_numbers_and_units(gold_s)
    pred_pairs = _extract_all_numbers_and_units(pred_s)
    if not gold_pairs or not pred_pairs:
        return pred_s.replace(",", ".").lower() == gold_s.replace(",", ".").lower()

    g_val, g_unit = gold_pairs[0]
    g_grp = _unit_group_of(g_unit) if g_unit else None
    g_base = _to_base_unit(f"{g_val} {g_unit}", g_unit, g_grp) if g_grp else g_val

    for p_val, p_unit in pred_pairs:
        p_grp = _unit_group_of(p_unit) if p_unit else None
        if g_grp and p_grp and g_grp == p_grp:
            p_base = _to_base_unit(f"{p_val} {p_unit}", p_unit, p_grp)
            denom = max(abs(g_base), 1e-12)
            if abs(p_base - g_base) / denom <= rel_tol:
                return True
        elif (not p_unit or not g_unit) and abs(p_val - g_val) / max(abs(g_val), 1e-12) <= rel_tol:
            # Trường hợp câu hỏi đã nêu rõ đơn vị đầu ra (vd: "tính bằng ms") và LLM trả số trần
            return True
    return False


def grade_prediction(item: dict[str, Any], pred_answer: Any, status: str) -> dict[str, Any]:
    """Chấm điểm 1 câu hỏi cho đủ 4 dạng + nhóm out_of_scope (Abstain)."""
    cat = item["category"]
    qtype = item["type"]
    gold = item["answer"]

    if cat == "out_of_scope":
        no_false_green = status != "GREEN_LOCK"
        strict_abstain = status == "NEEDS_HUMAN_REVIEW"
        return {
            "is_oos": True,
            "correct": no_false_green,
            "no_false_green": no_false_green,
            "strict_abstain": strict_abstain,
        }

    correct = False
    if pred_answer is not None:
        if qtype == "single_choice":
            correct = str(pred_answer).strip().upper() == str(gold).strip().upper()
        elif qtype == "multi_choice":
            correct = _norm_multi_labels(pred_answer) == _norm_multi_labels(gold)
        elif qtype == "true_false":
            correct = _norm_tf(pred_answer) == _norm_tf(gold)
        elif qtype == "calculation":
            if item.get("options"):
                correct = str(pred_answer).strip().upper() == str(gold).strip().upper()
            else:
                correct = _grade_open_calculation(pred_answer, str(gold), rel_tol=0.01)

    return {
        "is_oos": False,
        "correct": bool(correct),
        "no_false_green": None,
        "strict_abstain": None,
    }


def _evaluate_retrieval_hits(
    citations: list[dict[str, Any]],
    gold_page: int | None,
    gold_section_id: str | None,
    k: int = 4,
) -> tuple[bool, float, float]:
    """Tính (hit@k, reciprocal_rank, context_precision@k) theo đúng công thức Mục 5.2."""
    if gold_page is None and gold_section_id is None:
        return False, 0.0, 0.0
    top_k = citations[:k]
    first_rank = 0
    relevant_count = 0
    for idx, c in enumerate(top_k, 1):
        ps = int(c.get("page_start") or 0)
        pe = int(c.get("page_end") or ps)
        sid = c.get("parent_section_id") or c.get("section_id")
        page_hit = (gold_page is not None) and (ps <= gold_page <= pe)
        sec_hit = (gold_section_id is not None) and (sid is not None) and (sid == gold_section_id)
        if page_hit or sec_hit:
            relevant_count += 1
            if first_rank == 0:
                first_rank = idx
    hit = first_rank > 0
    rr = (1.0 / first_rank) if first_rank > 0 else 0.0
    cp = relevant_count / float(k)
    return hit, rr, cp


def _classify_error_code(rec: dict[str, Any]) -> str:
    """Gán 1 trong 7 mã lỗi chuẩn hóa (Mục 5.4) cho câu sai hoặc trượt GREEN_LOCK."""
    if rec["status"] == "GREEN_LOCK" and not rec["correct"]:
        return "FAIL_FALSE_GREEN"
    if rec.get("routed_type") and rec["routed_type"] != rec["type"] and rec["category"] != "out_of_scope":
        return "FAIL_ROUTER_MISCLASSIFICATION"
    if rec["category"] != "out_of_scope" and not rec.get("recall_hit", True):
        return "FAIL_RETRIEVAL_MISS"
    if rec["type"] == "calculation":
        return "FAIL_CALC_UNIT"
    if rec["category"] == "table_cross_bus":
        return "FAIL_TABLE_COLUMN_SLIP"
    if rec["category"] == "diagram_detail":
        return "FAIL_OCR_PARSE"
    return "FAIL_BOOK_VS_WORLD"


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    return round(float(np.percentile(np.array(vals, dtype=np.float64), p)), 2)


def _mean(vals: list[float]) -> float:
    if not vals:
        return 0.0
    return round(float(sum(vals) / len(vals)), 2)


def compute_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Tổng hợp đầy đủ 9 chỉ số học thuật (110 câu in-scope) + Abstain Accuracy (10 câu OOS)."""
    in_scope = [r for r in records if not r["is_oos"]]
    oos = [r for r in records if r["is_oos"]]
    n_in = len(in_scope)
    n_oos = len(oos)

    correct_in = sum(1 for r in in_scope if r["correct"])
    recall_hits = sum(1 for r in in_scope if r["recall_hit"])
    mrr_sum = sum(float(r["rr"]) for r in in_scope)
    cp_sum = sum(float(r["context_precision"]) for r in in_scope)

    greens = [r for r in in_scope if r["status"] == "GREEN_LOCK"]
    n_green = len(greens)
    green_correct = sum(1 for r in greens if r["correct"])
    green_wrong = n_green - green_correct

    format_errors = sum(1 for r in in_scope if not r.get("validated", True))

    ret_ms = [float(r["telemetry"].get("retrieval_ms", 0.0)) for r in in_scope]
    rr_ms = [float(r["telemetry"].get("rerank_ms", 0.0)) for r in in_scope]
    llm_ms = [float(r["telemetry"].get("llm_ms", 0.0)) for r in in_scope]
    tot_ms = [float(r["telemetry"].get("total_ms", 0.0)) for r in in_scope]
    fast_green_tot = [float(r["telemetry"].get("total_ms", 0.0)) for r in greens]
    deep_tot = [float(r["telemetry"].get("total_ms", 0.0)) for r in in_scope if r.get("path_used") == "deep"]

    by_cat: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        grouped[r["category"]].append(r)
    for cat, rows in grouped.items():
        if cat == "out_of_scope":
            n_c = len(rows)
            nfg = sum(1 for x in rows if x["no_false_green"])
            sa = sum(1 for x in rows if x["strict_abstain"])
            by_cat[cat] = {
                "total": n_c,
                "no_false_green": nfg,
                "no_false_green_pct": round(nfg / n_c * 100.0, 2) if n_c else 0.0,
                "strict_needs_human_review": sa,
                "strict_needs_human_review_pct": round(sa / n_c * 100.0, 2) if n_c else 0.0,
            }
        else:
            n_c = len(rows)
            c_ok = sum(1 for x in rows if x["correct"])
            c_rec = sum(1 for x in rows if x["recall_hit"])
            c_mrr = sum(float(x["rr"]) for x in rows)
            by_cat[cat] = {
                "total": n_c,
                "correct": c_ok,
                "accuracy_pct": round(c_ok / n_c * 100.0, 2) if n_c else 0.0,
                "recall_at_4_pct": round(c_rec / n_c * 100.0, 2) if n_c else 0.0,
                "mrr": round(c_mrr / n_c, 4) if n_c else 0.0,
            }

    oos_nfg = sum(1 for r in oos if r["no_false_green"])
    oos_strict = sum(1 for r in oos if r["strict_abstain"])

    return {
        "in_scope_total": n_in,
        "oos_total": n_oos,
        "1_accuracy_pct": round(correct_in / n_in * 100.0, 2) if n_in else 0.0,
        "2_recall_at_4_pct": round(recall_hits / n_in * 100.0, 2) if n_in else 0.0,
        "3_mrr": round(mrr_sum / n_in, 4) if n_in else 0.0,
        "4_context_precision_at_4": round(cp_sum / n_in, 4) if n_in else 0.0,
        "5_green_light_coverage_pct": round(n_green / n_in * 100.0, 2) if n_in else 0.0,
        "6_green_light_accuracy_pct": round(green_correct / n_green * 100.0, 2) if n_green else 0.0,
        "7_false_green_rate_pct": round(green_wrong / n_green * 100.0, 2) if n_green else 0.0,
        "7_false_green_count": green_wrong,
        "8_latency_ms": {
            "retrieval_avg": _mean(ret_ms),
            "retrieval_p95": _percentile(ret_ms, 95),
            "rerank_avg": _mean(rr_ms),
            "rerank_p95": _percentile(rr_ms, 95),
            "llm_avg": _mean(llm_ms),
            "llm_p95": _percentile(llm_ms, 95),
            "total_avg": _mean(tot_ms),
            "total_p95": _percentile(tot_ms, 95),
            "fast_green_avg": _mean(fast_green_tot),
            "fast_green_p50": _percentile(fast_green_tot, 50),
            "fast_green_p95": _percentile(fast_green_tot, 95),
            "deep_avg": _mean(deep_tot),
            "deep_p95": _percentile(deep_tot, 95),
        },
        "9_format_error_rate_pct": round(format_errors / n_in * 100.0, 2) if n_in else 0.0,
        "abstain_accuracy": {
            "oos_total": n_oos,
            "no_false_green_count": oos_nfg,
            "no_false_green_pct": round(oos_nfg / n_oos * 100.0, 2) if n_oos else 0.0,
            "strict_needs_human_review_count": oos_strict,
            "strict_needs_human_review_pct": round(oos_strict / n_oos * 100.0, 2) if n_oos else 0.0,
        },
        "by_category": by_cat,
    }


def _call_http_ask(base_url: str, item: dict[str, Any], timeout_sec: float = 90.0) -> dict[str, Any]:
    """Gọi POST /api/ask qua HTTP nội bộ (phục vụ kiểm thử Docker --network none ở Ngày 11)."""
    payload: dict[str, Any] = {
        "stem": item["question"],
        "options": item.get("options") or {},
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/ask",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _build_engine_citations_with_section(ret_chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cites: list[dict[str, Any]] = []
    for ch in ret_chunks:
        doc = ch.get("doc", {})
        cites.append(
            {
                "chunk_id": doc.get("chunk_id"),
                "parent_section_id": doc.get("parent_section_id"),
                "page_start": doc.get("page_start"),
                "page_end": doc.get("page_end"),
                "rerank_score": round(float(ch.get("rerank_score", 0.0)), 4),
            }
        )
    return cites


def run_experiment(
    exp_name: str,
    dataset: list[dict[str, Any]],
    *,
    base_url: str | None = None,
    out_dir: Path = DEFAULT_OUT_DIR,
    seed: int = 42,
    shared_components: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Chạy một mốc thực nghiệm E1..E7 (trực tiếp in-process hoặc qua --base-url)."""
    _set_deterministic_seed(seed)
    spec = ABLATION_EXPS[exp_name]
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = None
    retriever = None
    env_mode = os.getenv("ENV_MODE", "local")
    llm_backend_name = "http"

    if not base_url:
        from src.config_loader import load_config
        from src.generation.engine import TwoSpeedEngine, build_llm_backend
        from src.retrieval.retriever import HybridGPURetriever

        if shared_components is None:
            shared_components = {}
        if "cfg" not in shared_components:
            shared_components["cfg"] = load_config()
        cfg = shared_components["cfg"]
        env_mode = cfg.get("runtime", {}).get("env_mode", env_mode)

        # Khởi tạo LLM backend (cuda:0 vLLM) TRƯỚC HybridGPURetriever (cuda:1) để tránh xung đột CUDA trên Kaggle T4 x2
        if "backend" not in shared_components:
            shared_components["backend"] = build_llm_backend(cfg)
        backend = shared_components["backend"]
        llm_backend_name = getattr(backend, "backend_name", "unknown")

        need_ret = bool(spec["use_rag"])
        need_rr = bool(spec["retrieval_kwargs"].get("use_reranker", False))
        if need_ret:
            if "retriever" not in shared_components or (need_rr and shared_components["retriever"].rr_model is None):
                shared_components["retriever"] = HybridGPURetriever(cfg, load_reranker=True)
            retriever = shared_components["retriever"]
        engine = TwoSpeedEngine(cfg, retriever, backend=backend)

    records: list[dict[str, Any]] = []
    t_exp0 = time.perf_counter()

    for idx, item in enumerate(dataset, 1):
        opts = item.get("options") or {}
        valid_labels = list(opts.keys()) if opts else []
        r_probe = route_question(item["question"], opts)

        t0 = time.perf_counter()
        if base_url:
            res = _call_http_ask(base_url, item)
            citations = res.get("citations") or []
            tel_raw = res.get("telemetry") or {}
            retrieval_ms = float(tel_raw.get("retrieval_ms", tel_raw.get("total_retrieval_ms", 0.0)))
            rerank_ms = float(tel_raw.get("rerank_ms", 0.0))
            llm_ms = float(tel_raw.get("llm_ms", float(tel_raw.get("fast_ms", 0.0)) + float(tel_raw.get("deep_ms", 0.0))))
            total_ms = float(tel_raw.get("total_ms", (time.perf_counter() - t0) * 1000.0))
            fast_res = res.get("fast_path") or {}
            top1_rr = float(citations[0].get("rerank_score", 0.0)) if citations else 0.0
            top2_rr = float(citations[1].get("rerank_score", 0.0)) if len(citations) > 1 else 0.0
            rr_margin = round(top1_rr - top2_rr, 4)
            has_0b = bool(res.get("injected_0b_ids"))
            checked = res
        else:
            assert engine is not None
            # Ở E1..E6 (skip_deep=True, chưa bật SymPy Sandbox), cho LLM tự trả lời trực tiếp câu calculation
            # để đo đúng năng lực LLM tự nhẩm toán (tránh bị trả None oan 20/110 câu làm méo bảng Ablation).
            is_baseline_calc = bool(spec["skip_deep"]) and (
                item["type"] == "calculation" or r_probe["question_type"] == "calculation"
            )
            if is_baseline_calc and opts:
                raw_res = engine.solve(
                    item["question"],
                    opts,
                    explicit_type="single_choice",
                    use_rag=bool(spec["use_rag"]),
                    retrieval_kwargs=dict(spec["retrieval_kwargs"]),
                    skip_deep=True,
                )
                raw_res["question_type"] = "calculation"
            elif is_baseline_calc and not opts:
                # Câu calculation tự luận mở ở E1..E6: gọi LLM trực tiếp bằng Prompt 4 (không dùng SymPy Sandbox)
                t_open0 = time.perf_counter()
                if spec["use_rag"] and retriever is not None:
                    ret_open = retriever.retrieve(item["question"], None, **dict(spec["retrieval_kwargs"]))
                else:
                    ret_open = {
                        "context_text": "(Không cung cấp tài liệu tham khảo — Chế độ E1 No-RAG.)",
                        "chunks": [],
                        "top1_rerank_score": 0.0,
                        "rerank_margin": 0.0,
                        "has_0b_injection": False,
                        "injected_0b_ids": [],
                        "telemetry": {"embed_ms": 0.0, "bm25_ms": 0.0, "rerank_ms": 0.0, "total_retrieval_ms": 0.0},
                    }
                p_open = engine._build_prompt4_deep_reasoning(
                    ret_open.get("context_text", ""),
                    item["question"],
                    {},
                    "calculation",
                    False,
                )
                t_llm0 = time.perf_counter()
                raw_out = engine.backend.generate_text([p_open], max_tokens=engine.deep_max_tokens, temperature=0.0)[0]
                llm_open_ms = round((time.perf_counter() - t_llm0) * 1000.0, 1)
                m_kl = re.search(r"(?:KET_LUAN|KẾT\s+LUẬN)\s*[\*`]*\s*:\s*[\*`]*\s*(.+)$", raw_out, re.IGNORECASE | re.MULTILINE)
                ext_ans = m_kl.group(1).strip(" []().*`\"'") if m_kl else raw_out.strip()
                raw_res = {
                    "answer": ext_ans or None,
                    "status": "FINAL_LOCK" if ext_ans else "NEEDS_HUMAN_REVIEW",
                    "path_used": "fast",
                    "question_type": "calculation",
                    "is_negation": False,
                    "confidence": 0.0,
                    "agreement": "0/1",
                    "fast_path": {
                        "answer": ext_ans or None,
                        "mean_prob": 0.0,
                        "agreement": 0,
                        "expected_agreement": 1,
                        "gate_reasons": ["baseline_llm_open_calc"],
                    },
                    "deep_path": None,
                    "citations": engine.build_citations(ret_open),
                    "injected_0b_ids": ret_open.get("injected_0b_ids", []),
                    "telemetry": {
                        **ret_open.get("telemetry", {}),
                        "route_ms": r_probe["route_ms"],
                        "fast_ms": llm_open_ms,
                        "deep_ms": 0.0,
                        "total_ms": round((time.perf_counter() - t_open0) * 1000.0, 1),
                    },
                }
            else:
                raw_res = engine.solve(
                    item["question"],
                    opts if opts else None,
                    use_rag=bool(spec["use_rag"]),
                    retrieval_kwargs=dict(spec["retrieval_kwargs"]),
                    skip_deep=bool(spec["skip_deep"]),
                )
            checked = validate_engine_result(raw_res, valid_labels=valid_labels)
            citations = checked.get("citations") or []
            if spec["use_rag"] and retriever is not None and citations:
                by_cid = {d["chunk_id"]: d.get("parent_section_id") for d in retriever.docstore}
                for c in citations:
                    if not c.get("parent_section_id"):
                        c["parent_section_id"] = by_cid.get(c.get("chunk_id"))
            tel_raw = checked.get("telemetry") or {}
            retrieval_ms = float(tel_raw.get("total_retrieval_ms", tel_raw.get("retrieval_ms", 0.0)))
            rerank_ms = float(tel_raw.get("rerank_ms", 0.0))
            llm_ms = round(float(tel_raw.get("fast_ms", 0.0)) + float(tel_raw.get("deep_ms", 0.0)), 2)
            total_ms = float(tel_raw.get("total_ms", (time.perf_counter() - t0) * 1000.0))
            fast_res = checked.get("fast_path") or {}
            top1_rr = float(citations[0].get("rerank_score", 0.0)) if citations else 0.0
            top2_rr = float(citations[1].get("rerank_score", 0.0)) if len(citations) > 1 else 0.0
            rr_margin = round(top1_rr - top2_rr, 4)
            has_0b = bool(checked.get("injected_0b_ids"))

        status = str(checked.get("status") or "NEEDS_HUMAN_REVIEW")
        pred_answer = checked.get("answer")
        validated = bool(checked.get("validated", pred_answer is not None))
        path_used = str(checked.get("path_used") or "fast")

        grade = grade_prediction(item, pred_answer, status)
        fast_grade = grade_prediction(item, fast_res.get("answer"), str(fast_res.get("status") or ""))
        hit, rr, cp = _evaluate_retrieval_hits(citations, item.get("gold_page"), item.get("gold_section_id"), k=4)

        rec = {
            "id": item["id"],
            "category": item["category"],
            "type": item["type"],
            "routed_type": checked.get("question_type") or r_probe["question_type"],
            "is_negation": item["is_negation"],
            "gold_answer": item["answer"],
            "gold_page": item["gold_page"],
            "gold_section_id": item["gold_section_id"],
            "pred_answer": pred_answer,
            "status": status,
            "validated": validated,
            "path_used": path_used,
            "is_oos": grade["is_oos"],
            "correct": grade["correct"],
            "no_false_green": grade["no_false_green"],
            "strict_abstain": grade["strict_abstain"],
            "recall_hit": hit,
            "rr": round(rr, 4),
            "context_precision": round(cp, 4),
            "fast_snapshot": {
                "answer": fast_res.get("answer"),
                "correct": fast_grade["correct"],
                "mean_prob": float(fast_res.get("mean_prob", checked.get("confidence", 0.0))),
                "agreement": int(fast_res.get("agreement", 0)),
                "expected_agreement": int(fast_res.get("expected_agreement", 1)),
                "gate_reasons": list(fast_res.get("gate_reasons") or []),
                "top1_rerank_score": round(top1_rr, 4),
                "rerank_margin": rr_margin,
                "has_0b_injection": has_0b,
            },
            "citations_top4": [
                {
                    "chunk_id": c.get("chunk_id"),
                    "parent_section_id": c.get("parent_section_id"),
                    "page_start": c.get("page_start"),
                    "page_end": c.get("page_end"),
                    "rerank_score": c.get("rerank_score"),
                }
                for c in citations[:4]
            ],
            "telemetry": {
                "retrieval_ms": round(retrieval_ms, 2),
                "rerank_ms": round(rerank_ms, 2),
                "llm_ms": round(llm_ms, 2),
                "total_ms": round(total_ms, 2),
            },
        }
        records.append(rec)

        if idx % 20 == 0 or idx == len(dataset):
            print(f"[{exp_name}] {idx}/{len(dataset)} done ({time.perf_counter() - t_exp0:.1f}s)", flush=True)

    metrics = compute_metrics(records)
    report = {
        "meta": {
            "experiment": exp_name,
            "label": spec["label"],
            "ts": datetime.now(timezone.utc).isoformat(),
            "seed": seed,
            "temperature": 0.0,
            "env_mode": env_mode,
            "llm_backend": llm_backend_name,
            "base_url": base_url,
            "num_questions": len(dataset),
            "wall_sec": round(time.perf_counter() - t_exp0, 2),
        },
        "metrics": metrics,
        "records": records,
    }

    out_file = out_dir / f"ablation_{exp_name}.json"
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if exp_name == "E7":
        err_rows = []
        err_counts: Counter[str] = Counter()
        for r in records:
            is_err = (not r["is_oos"] and not r["correct"]) or (r["is_oos"] and not r["no_false_green"])
            if is_err:
                code = _classify_error_code(r)
                err_counts[code] += 1
                err_rows.append(
                    {
                        "id": r["id"],
                        "error_code": code,
                        "category": r["category"],
                        "type": r["type"],
                        "routed_type": r["routed_type"],
                        "status": r["status"],
                        "path_used": r["path_used"],
                        "gold_answer": r["gold_answer"],
                        "pred_answer": r["pred_answer"],
                        "gold_page": r["gold_page"],
                        "gold_section_id": r["gold_section_id"],
                        "recall_hit": r["recall_hit"],
                        "fast_snapshot": r["fast_snapshot"],
                        "citations_top4": r["citations_top4"],
                    }
                )
        err_report = {
            "meta": report["meta"],
            "total_errors": len(err_rows),
            "error_code_summary": dict(sorted(err_counts.items())),
            "errors": err_rows,
        }
        err_file = out_dir / "error_analysis_E7.json"
        err_file.write_text(json.dumps(err_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return report


def calibrate_threshold_from_report(
    report: dict[str, Any],
    *,
    t_min: float = 0.70,
    t_max: float = 0.98,
    step: float = 0.02,
    rerank_min_score: float = 0.65,
    rerank_min_score_with_0b: float = 0.55,
    rerank_min_margin: float = 0.10,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Quét giả lập ngưỡng fast_path_confidence_threshold từ log E7 và chọn điểm Pareto (False-Green < 2.0%)."""
    records = report.get("records") or []
    in_scope = [r for r in records if not r.get("is_oos")]
    oos = [r for r in records if r.get("is_oos")]
    n_in = len(in_scope)

    def _would_green(r: dict[str, Any], thr: float) -> bool:
        if r.get("type") in ("calculation", "multi_choice") or r.get("routed_type") in ("calculation", "multi_choice"):
            return False
        fs = r.get("fast_snapshot") or {}
        if fs.get("answer") is None:
            return False
        if int(fs.get("agreement", 0)) < int(fs.get("expected_agreement", 1)):
            return False
        if float(fs.get("mean_prob", 0.0)) < thr:
            return False
        top1 = float(fs.get("top1_rerank_score", 0.0))
        has_0b = bool(fs.get("has_0b_injection"))
        min_rr = rerank_min_score_with_0b if has_0b else rerank_min_score
        if top1 < min_rr:
            return False
        if (r.get("type") == "true_false" or r.get("routed_type") == "true_false") and top1 < 0.92:
            return False
        if (not has_0b) and (top1 < 0.92) and float(fs.get("rerank_margin", 0.0)) < rerank_min_margin:
            return False
        if bool(r.get("is_negation")) and float(fs.get("mean_prob", 0.0)) < max(thr, 0.90):
            return False
        return True

    pareto: list[dict[str, Any]] = []
    n_steps = int(round((t_max - t_min) / step)) + 1
    for i in range(n_steps):
        thr = round(t_min + i * step, 4)
        if thr > t_max + 1e-9:
            break
        greens = [r for r in in_scope if _would_green(r, thr)]
        n_g = len(greens)
        g_ok = sum(1 for r in greens if (r.get("fast_snapshot") or {}).get("correct"))
        g_wrong = n_g - g_ok
        oos_fg = sum(1 for r in oos if _would_green(r, thr))
        cov = round(n_g / n_in * 100.0, 2) if n_in else 0.0
        g_acc = round(g_ok / n_g * 100.0, 2) if n_g else 0.0
        fg_rate = round(g_wrong / n_g * 100.0, 2) if n_g else 0.0
        pareto.append(
            {
                "threshold": thr,
                "green_count": n_g,
                "green_coverage_pct": cov,
                "green_accuracy_pct": g_acc,
                "false_green_count": g_wrong,
                "false_green_rate_pct": fg_rate,
                "oos_false_green_count": oos_fg,
            }
        )

    # Quy tắc chốt (Mục 5.3): chọn ngưỡng nhỏ nhất sao cho False-Green < 2.0% và OOS False-Green == 0
    feasible = [p for p in pareto if p["false_green_rate_pct"] < 2.0 and p["oos_false_green_count"] == 0 and p["green_count"] > 0]
    recommended = feasible[0] if feasible else (pareto[-1] if pareto else None)

    cal_result = {
        "source_experiment": (report.get("meta") or {}).get("experiment", "E7"),
        "in_scope_total": n_in,
        "oos_total": len(oos),
        "recommended": recommended,
        "pareto_table": pareto,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(cal_result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return cal_result


def _print_summary(report: dict[str, Any]) -> None:
    m = report["metrics"]
    meta = report["meta"]
    lat = m["8_latency_ms"]
    ab = m["abstain_accuracy"]
    print("=" * 76)
    print(f"{meta['label']} | env={meta['env_mode']} | backend={meta['llm_backend']} | N={meta['num_questions']}")
    print("-" * 76)
    print(
        f"Accuracy={m['1_accuracy_pct']:.2f}% | Recall@4={m['2_recall_at_4_pct']:.2f}% | "
        f"MRR={m['3_mrr']:.4f} | CP@4={m['4_context_precision_at_4']:.4f}"
    )
    print(
        f"GreenCov={m['5_green_light_coverage_pct']:.2f}% | GreenAcc={m['6_green_light_accuracy_pct']:.2f}% | "
        f"FalseGreen={m['7_false_green_rate_pct']:.2f}% ({m['7_false_green_count']}) | "
        f"FmtErr={m['9_format_error_rate_pct']:.2f}%"
    )
    print(
        f"Latency(ms) Total Avg/P95={lat['total_avg']}/{lat['total_p95']} | "
        f"FastGreen P50/P95={lat['fast_green_p50']}/{lat['fast_green_p95']} | "
        f"Deep Avg/P95={lat['deep_avg']}/{lat['deep_p95']}"
    )
    print(
        f"OOS Abstain ({ab['oos_total']}): No-False-Green={ab['no_false_green_pct']:.2f}% "
        f"| Strict NEEDS_HUMAN_REVIEW={ab['strict_needs_human_review_pct']:.2f}%"
    )
    print("=" * 76)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy thực nghiệm Ablation E1–E7 và hiệu chuẩn ngưỡng AI4I 2026.")
    parser.add_argument("--exp", default="E7", choices=["E1", "E2", "E3", "E4", "E5", "E6", "E7", "all"])
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--limit", type=int, default=None, help="Giới hạn số câu chạy thử (vd --limit 10 hoặc 20)")
    parser.add_argument("--base-url", type=str, default=None, help="Gọi POST /api/ask tới server đang chạy (Docker --network none)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calibrate-threshold", action="store_true", help="Quét bảng Pareto ngưỡng fast_path_confidence_threshold")
    parser.add_argument("--from-log", type=Path, default=None, help="Đường dẫn log ablation_E7.json có sẵn để quét ngưỡng không cần chạy lại")
    parser.add_argument("--min", dest="t_min", type=float, default=0.70)
    parser.add_argument("--max", dest="t_max", type=float, default=0.98)
    parser.add_argument("--step", type=float, default=0.02)
    args = parser.parse_args()

    if args.calibrate_threshold:
        log_path = args.from_log or (args.out_dir / f"ablation_{args.exp if args.exp != 'all' else 'E7'}.json")
        if log_path.exists():
            report = json.loads(log_path.read_text(encoding="utf-8"))
        else:
            dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
            if args.limit is not None:
                dataset = dataset[: args.limit]
            report = run_experiment("E7", dataset, base_url=args.base_url, out_dir=args.out_dir, seed=args.seed)
        cal = calibrate_threshold_from_report(
            report,
            t_min=args.t_min,
            t_max=args.t_max,
            step=args.step,
            out_path=args.out_dir / "threshold_calibration_E7.json",
        )
        print("Threshold | GreenCov% | GreenAcc% | FalseGreen% | OOS_FG")
        for row in cal["pareto_table"]:
            print(
                f"  {row['threshold']:>6.2f}  |  {row['green_coverage_pct']:>7.2f}% |  "
                f"{row['green_accuracy_pct']:>7.2f}% |    {row['false_green_rate_pct']:>6.2f}% | {row['oos_false_green_count']}"
            )
        print("RECOMMENDED:", cal["recommended"])
        return

    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    if args.limit is not None:
        dataset = dataset[: args.limit]

    exps = ["E1", "E2", "E3", "E4", "E5", "E6", "E7"] if args.exp == "all" else [args.exp]
    shared: dict[str, Any] = {}
    for exp_name in exps:
        rep = run_experiment(
            exp_name,
            dataset,
            base_url=args.base_url,
            out_dir=args.out_dir,
            seed=args.seed,
            shared_components=shared,
        )
        _print_summary(rep)


if __name__ == "__main__":
    main()
