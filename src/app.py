"""src/app.py — Máy chủ FastAPI Streaming SSE 3 nhịp (Buồng lái F1) + /api/ask + /health + Telemetry JSONL."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, AsyncIterator

import anyio
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config_loader import load_config
from src.generation.engine import TwoSpeedEngine
from src.generation.router import parse_raw_question, route_question
from src.retrieval.retriever import HybridGPURetriever
from src.retrieval.text_norm import normalize_nfc, tokenize_tech_vi
from src.validation.validator import validate_engine_result

_VI_STOPWORDS = {
    "là", "của", "và", "các", "những", "trong", "cho", "với", "được", "một", "có",
    "không", "nào", "sau", "đây", "về", "theo", "tại", "khi", "để", "hay", "hoặc",
    "từ", "đến", "trên", "dưới", "bằng", "bao", "nhiêu", "phát", "biểu", "nhận",
    "định", "khẳng", "chọn", "tất", "cả", "đúng", "sai", "phương", "án", "đáp",
    "câu", "hỏi", "hãy", "tính", "giá", "trị", "loại", "dùng", "sử", "dụng",
}


class AskRequest(BaseModel):
    raw_text: str | None = Field(default=None, description="Chuỗi đề thô (tự tách A./a)/A:/tốc ký)")
    question: str | None = Field(default=None, description="Thân câu hỏi (alias của stem)")
    stem: str | None = Field(default=None, description="Thân câu hỏi")
    options: dict[str, str] | list[str] | None = Field(default=None, description="Các phương án A/B/C/D")
    question_type: str | None = Field(default=None, description="Ép dạng: auto | single_choice | multi_choice | true_false | calculation")
    stem_only: bool = Field(default=False, description="Chế độ Shift+Enter tra nhanh không cần A/B/C/D")
    # Cờ phục vụ kiểm định Ablation E1-E7
    use_rag: bool = Field(default=True)
    force_deep: bool = Field(default=False)
    skip_deep: bool = Field(default=False)
    retrieval_mode: str = Field(default="hybrid")
    use_reranker: bool = Field(default=True)
    use_synonyms: bool = Field(default=True)
    use_option_aware: bool = Field(default=True)
    use_0b_injection: bool = Field(default=True)
    use_mmr: bool = Field(default=True)


def _json_safe(obj: Any) -> Any:
    """Chuyển đổi an toàn mọi đối tượng sang kiểu thuần JSON (loại Tensor, NaN, Inf)."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k == "query_embedding":
                continue
            out[str(k)] = _json_safe(v)
        return out
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(x) for x in obj]
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return _json_safe(obj.item())
        except Exception:
            return str(obj)
    return str(obj)


def _format_sse(event_name: str, payload: dict[str, Any]) -> str:
    body = json.dumps(_json_safe(payload), ensure_ascii=False, allow_nan=False)
    return f"event: {event_name}\ndata: {body}\n\n"


def _extract_highlight_terms(stem: str, options: dict[str, str]) -> list[str]:
    """Trích từ khóa kỹ thuật & con số quan trọng từ đề + đáp án để Buồng lái F1 bôi vàng ngay Nhịp 1."""
    raw = normalize_nfc(stem + " " + " ".join(options.values()))
    terms: list[str] = []
    seen: set[str] = set()

    # Ưu tiên cụm số + đơn vị và mã chuẩn kỹ thuật (RS-485, PROFIBUS-DP, 187.5 kbit/s, IEC 1158-2...)
    tech_pats = re.findall(
        r"\b(?:[A-Za-z]{2,}[\-/][A-Za-z0-9\-/]+|\d+(?:[.,]\d+)?\s*(?:kbit/s|mbit/s|gbit/s|bit/s|kbps|mbps|bps|kbaud|baud|khz|mhz|hz|µs|μs|us|ms|ns|km|m|ma|v|ω|ohm|db|bit|byte))\b",
        raw,
        re.IGNORECASE,
    )
    for t in tech_pats:
        clean = t.strip()
        low = clean.lower()
        if len(clean) >= 2 and low not in seen:
            seen.add(low)
            terms.append(clean)

    for tok in tokenize_tech_vi(raw):
        if len(tok) >= 3 and tok not in _VI_STOPWORDS and tok not in seen:
            seen.add(tok)
            terms.append(tok)
            if len(terms) >= 24:
                break
    return terms[:24]


def _resolve_input(req: AskRequest) -> tuple[str, dict[str, str] | list[str] | None, str | None]:
    explicit_type = req.question_type
    if explicit_type and explicit_type.strip().lower() in ("", "auto"):
        explicit_type = None

    if req.raw_text and not (req.stem or req.question):
        parsed = parse_raw_question(req.raw_text)
        stem = parsed["stem"]
        opts: dict[str, str] | list[str] | None = req.options if req.options is not None else parsed["options"]
    else:
        stem = normalize_nfc(req.stem or req.question or req.raw_text or "")
        opts = req.options
        if opts is None and stem:
            parsed = parse_raw_question(stem)
            if parsed["options"]:
                stem = parsed["stem"]
                opts = parsed["options"]

    if req.stem_only:
        opts = {}
    return normalize_nfc(stem), opts, explicit_type


def _build_retrieval_kwargs(req: AskRequest) -> dict[str, Any]:
    return {
        "mode": req.retrieval_mode,
        "use_reranker": req.use_reranker,
        "use_synonyms": req.use_synonyms,
        "use_option_aware": req.use_option_aware,
        "use_0b_injection": req.use_0b_injection,
        "use_mmr": req.use_mmr,
    }


def _build_ui_citations(ret_res: dict[str, Any]) -> list[dict[str, Any]]:
    """Chuẩn hóa danh sách bằng chứng kèm văn bản đầy đủ cho khung Bằng chứng Buồng lái F1."""
    cites: list[dict[str, Any]] = []
    for item in ret_res.get("chunks", []):
        doc = item.get("doc", {})
        full_txt = normalize_nfc(str(doc.get("kv_context_text") or doc.get("search_text") or ""))
        cites.append(
            {
                "chunk_id": doc.get("chunk_id"),
                "chunk_type": doc.get("chunk_type", "prose"),
                "chapter": doc.get("chapter"),
                "section_title": doc.get("section_title"),
                "page_start": doc.get("page_start"),
                "page_end": doc.get("page_end"),
                "rerank_score": round(float(item.get("rerank_score", 0.0)), 4),
                "text": full_txt,
                "snippet": full_txt[:360],
            }
        )
    return cites


def _append_latency_log(log_path: Path, record: dict[str, Any]) -> None:
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(_json_safe(record), ensure_ascii=False, allow_nan=False) + "\n"
        with log_path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(line)
    except OSError:
        pass


def create_app(
    cfg: dict[str, Any] | None = None,
    retriever: Any | None = None,
    engine: TwoSpeedEngine | None = None,
    auto_init: bool = True,
    latency_log_path: Path | None = None,
) -> FastAPI:
    loaded_cfg = cfg if cfg is not None else load_config()
    if loaded_cfg.get("project", {}).get("offline_mode", True):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.cfg = loaded_cfg
        application.state.gpu_lock = asyncio.Lock()
        logs_dir = Path(loaded_cfg.get("paths", {}).get("logs_dir", "logs"))
        application.state.latency_log_path = latency_log_path or (logs_dir / "benchmark_latency.jsonl")
        application.state.models_loaded = False
        application.state.warmup_done = False

        if engine is not None:
            application.state.retriever = retriever if retriever is not None else engine.retriever
            application.state.engine = engine
            application.state.models_loaded = True
            if os.getenv("AI4I_SKIP_WARMUP", "0") != "1":
                await anyio.to_thread.run_sync(engine.warmup)
            application.state.warmup_done = True
        elif auto_init:
            def _boot() -> tuple[HybridGPURetriever, TwoSpeedEngine]:
                ret_inst = retriever if retriever is not None else HybridGPURetriever(loaded_cfg)
                eng_inst = TwoSpeedEngine(loaded_cfg, ret_inst)
                if os.getenv("AI4I_SKIP_WARMUP", "0") != "1":
                    eng_inst.warmup()
                return ret_inst, eng_inst

            ret_inst, eng_inst = await anyio.to_thread.run_sync(_boot)
            application.state.retriever = ret_inst
            application.state.engine = eng_inst
            application.state.models_loaded = True
            application.state.warmup_done = True
        else:
            application.state.retriever = retriever
            application.state.engine = None

        yield

    application = FastAPI(
        title="AI4Industry 2026 — Two-Speed RAG F1 Cockpit",
        version="2.3",
        lifespan=lifespan,
    )

    ui_dir = Path(loaded_cfg.get("paths", {}).get("ui_dir", "src/ui"))
    if ui_dir.exists():
        application.mount("/ui", StaticFiles(directory=str(ui_dir)), name="ui")

    @application.get("/", include_in_schema=False)
    async def serve_index() -> Any:
        index_html = ui_dir / "index.html"
        if index_html.exists():
            return FileResponse(str(index_html), media_type="text/html; charset=utf-8")
        return JSONResponse(
            {
                "service": "AI4Industry-2026-RAG",
                "status": "ready",
                "ui_ready": False,
                "endpoints": ["/health", "/api/ask", "/api/ask_stream"],
            }
        )

    @application.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        st = request.app.state
        runtime = st.cfg.get("runtime", {})
        llm_cfg = st.cfg.get("models", {}).get("llm", {})
        return {
            "status": "ok" if st.models_loaded else "initializing",
            "models_loaded": bool(st.models_loaded),
            "warmup_done": bool(st.warmup_done),
            "offline": bool(st.cfg.get("project", {}).get("offline_mode", True)),
            "env_mode": runtime.get("env_mode", "prod"),
            "llm_backend": runtime.get("llm_backend", "vllm"),
            "dtype": llm_cfg.get("dtype", "bfloat16"),
            "total_params_label": "5.21B",
        }

    @application.post("/api/ask")
    async def ask_sync(req: AskRequest, request: Request) -> dict[str, Any]:
        st = request.app.state
        if st.engine is None:
            raise HTTPException(status_code=503, detail="Hệ thống đang khởi động mô hình.")

        stem, opts, explicit_type = _resolve_input(req)
        if not stem:
            raise HTTPException(status_code=400, detail="Câu hỏi trống.")

        timeout_sec = float((st.cfg.get("routing") or {}).get("request_timeout_sec", 80.0))
        ret_kw = _build_retrieval_kwargs(req)

        def _run_sync() -> dict[str, Any]:
            res = st.engine.solve(
                stem,
                opts,
                explicit_type=explicit_type,
                use_rag=req.use_rag,
                force_deep=req.force_deep,
                skip_deep=req.skip_deep,
                retrieval_kwargs=ret_kw,
            )
            norm_opts = route_question(stem, opts, explicit_type=explicit_type)["options_normalized"]
            valid_labels = [] if (req.stem_only or not norm_opts) else list(norm_opts.keys())
            checked = validate_engine_result(res, valid_labels=valid_labels)
            checked["stem"] = stem
            checked["options"] = norm_opts
            checked["highlight_terms"] = _extract_highlight_terms(stem, norm_opts)
            return checked

        async with st.gpu_lock:
            try:
                result = await asyncio.wait_for(anyio.to_thread.run_sync(_run_sync), timeout=timeout_sec)
            except asyncio.TimeoutError as exc:
                raise HTTPException(status_code=504, detail=f"Quá thời gian xử lý ({timeout_sec:.0f}s).") from exc

        tel = result.get("telemetry", {})
        _append_latency_log(
            st.latency_log_path,
            {
                "ts": datetime.now(timezone.utc).isoformat(),
                "endpoint": "/api/ask",
                "env_mode": st.cfg.get("runtime", {}).get("env_mode", "prod"),
                "question_type": result.get("question_type"),
                "is_negation": result.get("is_negation"),
                "path_used": result.get("path_used"),
                "status": result.get("status"),
                "answer": result.get("answer"),
                "router_ms": tel.get("router_ms", 0.0),
                "retrieval_ms": tel.get("retrieval_ms", 0.0),
                "rerank_ms": tel.get("rerank_ms", 0.0),
                "llm_ms": round(float(tel.get("fast_ms", 0.0)) + float(tel.get("deep_ms", 0.0)), 2),
                "total_ms": tel.get("total_ms", 0.0),
            },
        )
        return _json_safe(result)

    @application.post("/api/ask_stream")
    async def ask_stream(req: AskRequest, request: Request) -> StreamingResponse:
        st = request.app.state
        if st.engine is None:
            raise HTTPException(status_code=503, detail="Hệ thống đang khởi động mô hình.")

        stem, opts, explicit_type = _resolve_input(req)
        if not stem:
            raise HTTPException(status_code=400, detail="Câu hỏi trống.")

        timeout_sec = float((st.cfg.get("routing") or {}).get("request_timeout_sec", 80.0))
        ret_kw = _build_retrieval_kwargs(req)

        async def _event_generator() -> AsyncIterator[str]:
            t_total0 = time.perf_counter()
            async with st.gpu_lock:
                # ------------------------------------------------------------
                # NHỊP 1: ROUTER + HYBRID GPU RETRIEVAL + RERANK + 0B INJECTION
                # ------------------------------------------------------------
                def _step1() -> tuple[dict[str, Any], dict[str, Any]]:
                    r_info = route_question(stem, opts, explicit_type=explicit_type)
                    norm_opts = r_info["options_normalized"]
                    if req.use_rag and st.engine.retriever is not None:
                        ret_res = st.engine.retriever.retrieve(stem, norm_opts, **ret_kw)
                    else:
                        ret_res = {
                            "context_text": "",
                            "chunks": [],
                            "top1_rerank_score": 0.0,
                            "rerank_margin": 0.0,
                            "has_0b_injection": False,
                            "injected_0b_ids": [],
                            "query_embedding": None,
                            "telemetry": {"embed_ms": 0.0, "bm25_ms": 0.0, "rerank_ms": 0.0, "total_retrieval_ms": 0.0},
                        }
                    return r_info, ret_res

                try:
                    r_info, ret_res = await asyncio.wait_for(anyio.to_thread.run_sync(_step1), timeout=timeout_sec)
                except asyncio.TimeoutError:
                    yield _format_sse(
                        "final",
                        {
                            "status": "NEEDS_HUMAN_REVIEW",
                            "answer": None,
                            "validated": False,
                            "error": f"Quá thời gian truy xuất ({timeout_sec:.0f}s).",
                        },
                    )
                    return

                norm_opts = r_info["options_normalized"]
                valid_labels = [] if (req.stem_only or not norm_opts) else list(norm_opts.keys())
                highlight_terms = _extract_highlight_terms(stem, norm_opts)
                ui_cites = _build_ui_citations(ret_res)
                ret_tel = ret_res.get("telemetry", {})
                retrieval_ms = float(ret_tel.get("total_retrieval_ms", 0.0))
                rerank_ms = float(ret_tel.get("rerank_ms", 0.0))

                yield _format_sse(
                    "retrieval",
                    {
                        "beat": 1,
                        "stem": stem,
                        "options": norm_opts,
                        "question_type": r_info["question_type"],
                        "is_negation": r_info["is_negation"],
                        "initial_path": r_info["initial_path"],
                        "candidate_formulas": r_info.get("candidate_formulas", []),
                        "has_0b_injection": bool(ret_res.get("has_0b_injection", False)),
                        "injected_0b_ids": ret_res.get("injected_0b_ids", []),
                        "top1_rerank_score": round(float(ret_res.get("top1_rerank_score", 0.0)), 4),
                        "rerank_margin": round(float(ret_res.get("rerank_margin", 0.0)), 4),
                        "citations": ui_cites,
                        "highlight_terms": highlight_terms,
                        "telemetry": {
                            "router_ms": r_info.get("route_ms", 0.0),
                            "embed_ms": ret_tel.get("embed_ms", 0.0),
                            "bm25_ms": ret_tel.get("bm25_ms", 0.0),
                            "rerank_ms": rerank_ms,
                            "retrieval_ms": retrieval_ms,
                        },
                    },
                )

                # ------------------------------------------------------------
                # NHỊP 2: FAST-PATH LOGPROBS + CỔNG TỰ TIN KÉP
                # ------------------------------------------------------------
                skip_fast = (
                    req.force_deep
                    or req.stem_only
                    or r_info["initial_path"] == "deep"
                    or (r_info["question_type"] in ("single_choice", "multi_choice") and not norm_opts)
                )
                fast_res: dict[str, Any] | None = None
                fast_ms = 0.0

                if skip_fast:
                    reason = (
                        "stem_only_lookup" if req.stem_only or (not norm_opts and r_info["question_type"] in ("single_choice", "multi_choice"))
                        else ("calculation_direct_deep" if r_info["initial_path"] == "deep" else "force_deep")
                    )
                    yield _format_sse(
                        "fast_path",
                        {
                            "beat": 2,
                            "status": "YELLOW_VERIFYING",
                            "answer": None,
                            "confidence": 0.0,
                            "agreement": "0/4",
                            "probs": {},
                            "gate_passed": False,
                            "gate_reasons": [reason],
                            "fast_ms": 0.0,
                        },
                    )
                else:
                    def _step2() -> dict[str, Any]:
                        return st.engine.run_fast_path(stem, norm_opts, r_info, ret_res)

                    rem = max(1.0, timeout_sec - (time.perf_counter() - t_total0))
                    try:
                        fast_res = await asyncio.wait_for(anyio.to_thread.run_sync(_step2), timeout=rem)
                    except asyncio.TimeoutError:
                        yield _format_sse(
                            "final",
                            {
                                "status": "NEEDS_HUMAN_REVIEW",
                                "answer": None,
                                "validated": False,
                                "error": f"Quá thời gian Fast-Path ({timeout_sec:.0f}s).",
                            },
                        )
                        return

                    fast_ms = float(fast_res.get("fast_ms", 0.0))
                    fp_checked = validate_engine_result(
                        {
                            "question_type": r_info["question_type"],
                            "answer": fast_res.get("answer"),
                            "status": fast_res.get("status", "YELLOW_VERIFYING"),
                        },
                        valid_labels=valid_labels,
                    )
                    agree_str = f"{fast_res.get('agreement', 0)}/{fast_res.get('total_votes', 4)}"
                    yield _format_sse(
                        "fast_path",
                        {
                            "beat": 2,
                            "status": fp_checked["status"],
                            "answer": fp_checked["answer"],
                            "validated": fp_checked["validated"],
                            "confidence": round(float(fast_res.get("confidence", 0.0)), 4),
                            "agreement": agree_str,
                            "probs": fast_res.get("probs", {}),
                            "gate_passed": bool(fast_res.get("gate_passed", False)) and fp_checked["validated"],
                            "gate_reasons": fast_res.get("gate_reasons", []),
                            "fast_ms": round(fast_ms, 2),
                        },
                    )

                # ------------------------------------------------------------
                # NHỊP 3: CHỐT NHANH GREEN_LOCK HOẶC CHẠY DEEP-PATH + LOG JSONL
                # ------------------------------------------------------------
                need_deep = (
                    (not req.skip_deep)
                    and (
                        skip_fast
                        or fast_res is None
                        or not bool(fast_res.get("gate_passed", False))
                    )
                )

                deep_res: dict[str, Any] | None = None
                deep_ms = 0.0
                if need_deep:
                    def _step3() -> dict[str, Any]:
                        return st.engine.run_deep_path(stem, norm_opts, r_info, ret_res, fast_res)

                    rem = max(1.0, timeout_sec - (time.perf_counter() - t_total0))
                    try:
                        deep_res = await asyncio.wait_for(anyio.to_thread.run_sync(_step3), timeout=rem)
                    except asyncio.TimeoutError:
                        deep_res = {
                            "answer": None,
                            "status": "NEEDS_HUMAN_REVIEW",
                            "reasoning": f"Hết thời gian xử lý Deep-Path ({timeout_sec:.0f}s).",
                            "deep_ms": round((time.perf_counter() - t_total0) * 1000.0, 2),
                        }
                    deep_ms = float(deep_res.get("deep_ms", 0.0))

                    # Nếu Hop-2 bổ sung chunk mới, nối thêm vào citations cho người kiểm chứng
                    hop2_extra = deep_res.get("hop2_chunks") or []
                    if hop2_extra:
                        seen_ids = {c.get("chunk_id") for c in ui_cites}
                        for item in hop2_extra:
                            doc = item.get("doc", {})
                            if doc.get("chunk_id") not in seen_ids:
                                seen_ids.add(doc.get("chunk_id"))
                                full_txt = normalize_nfc(str(doc.get("kv_context_text") or doc.get("search_text") or ""))
                                ui_cites.append(
                                    {
                                        "chunk_id": doc.get("chunk_id"),
                                        "chunk_type": doc.get("chunk_type", "prose"),
                                        "chapter": doc.get("chapter"),
                                        "section_title": doc.get("section_title"),
                                        "page_start": doc.get("page_start"),
                                        "page_end": doc.get("page_end"),
                                        "rerank_score": round(float(item.get("rerank_score", 0.0)), 4),
                                        "text": full_txt,
                                        "snippet": full_txt[:360],
                                        "from_hop2": True,
                                    }
                                )

                    final_checked = validate_engine_result(
                        {
                            "question_type": r_info["question_type"],
                            "answer": deep_res.get("answer"),
                            "status": deep_res.get("status", "NEEDS_HUMAN_REVIEW"),
                            "deep_path": deep_res,
                        },
                        valid_labels=valid_labels,
                    )
                    path_used = "deep"
                    final_answer = final_checked["answer"]
                    final_status = final_checked["status"]
                    final_valid = final_checked["validated"]
                    final_conf = (
                        1.0
                        if (final_status == "FINAL_LOCK" and r_info["question_type"] == "calculation")
                        else round(float((fast_res or {}).get("confidence", 0.0)), 4)
                    )
                    final_agree = (
                        f"{fast_res.get('agreement', 0)}/{fast_res.get('total_votes', 4)}"
                        if fast_res
                        else ("SymPy" if r_info["question_type"] == "calculation" else "Deep")
                    )
                    reasoning = str(deep_res.get("reasoning") or deep_res.get("raw_output") or "")
                else:
                    final_checked = validate_engine_result(
                        {
                            "question_type": r_info["question_type"],
                            "answer": (fast_res or {}).get("answer"),
                            "status": (fast_res or {}).get("status", "NEEDS_HUMAN_REVIEW"),
                        },
                        valid_labels=valid_labels,
                    )
                    path_used = "fast"
                    final_answer = final_checked["answer"]
                    final_status = final_checked["status"]
                    final_valid = final_checked["validated"]
                    final_conf = round(float((fast_res or {}).get("confidence", 0.0)), 4)
                    final_agree = f"{(fast_res or {}).get('agreement', 0)}/{(fast_res or {}).get('total_votes', 4)}"
                    reasoning = ""

                total_ms = round((time.perf_counter() - t_total0) * 1000.0, 2)
                llm_ms = round(fast_ms + deep_ms, 2)
                telemetry = {
                    "router_ms": round(float(r_info.get("route_ms", 0.0)), 2),
                    "retrieval_ms": round(retrieval_ms, 2),
                    "rerank_ms": round(rerank_ms, 2),
                    "fast_ms": round(fast_ms, 2),
                    "deep_ms": round(deep_ms, 2),
                    "llm_ms": llm_ms,
                    "total_ms": total_ms,
                }

                _append_latency_log(
                    st.latency_log_path,
                    {
                        "ts": datetime.now(timezone.utc).isoformat(),
                        "endpoint": "/api/ask_stream",
                        "env_mode": st.cfg.get("runtime", {}).get("env_mode", "prod"),
                        "question_type": r_info["question_type"],
                        "is_negation": r_info["is_negation"],
                        "path_used": path_used,
                        "status": final_status,
                        "answer": final_answer,
                        **telemetry,
                    },
                )

                yield _format_sse(
                    "final",
                    {
                        "beat": 3,
                        "status": final_status,
                        "answer": final_answer,
                        "validated": final_valid,
                        "path_used": path_used,
                        "question_type": r_info["question_type"],
                        "is_negation": r_info["is_negation"],
                        "confidence": final_conf,
                        "agreement": final_agree,
                        "reasoning": reasoning,
                        "deep_path": deep_res,
                        "citations": ui_cites,
                        "highlight_terms": highlight_terms,
                        "telemetry": telemetry,
                    },
                )

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream; charset=utf-8",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return application


app = create_app(auto_init=(os.getenv("AI4I_NO_AUTOINIT", "0") != "1"))


if __name__ == "__main__":
    import uvicorn

    _cfg = load_config()
    srv = _cfg.get("server", {})
    uvicorn.run(
        "src.app:app",
        host=str(srv.get("host", "0.0.0.0")),
        port=int(srv.get("port", 8000)),
        workers=1,
        log_level=str(srv.get("log_level", "info")),
    )