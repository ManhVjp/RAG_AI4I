"""src/app.py — Máy chủ FastAPI Streaming SSE 3 nhịp (Buồng lái F1) + /api/ask + /health + Telemetry JSONL."""
from __future__ import annotations

import asyncio
import base64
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
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config_loader import load_config
from src.generation.engine import TwoSpeedEngine, build_llm_backend
from src.generation.router import parse_raw_question, route_question
from src.retrieval.retriever import HybridGPURetriever
from src.retrieval.text_norm import normalize_nfc, tokenize_tech_vi
from src.ocr.fast_ocr import FastTesseractOCR, find_tesseract_executable
from src.ocr.paddle_vl_ocr import PaddleOCRVLEngine
from src.ocr.slide_parser import parse_ocr_slide
from src.validation.validator import validate_engine_result

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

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


class OcrRequest(BaseModel):
    image_base64: str = Field(..., description="Ảnh chụp slide Google Meet dạng Base64 hoặc Data URL")
    task: str = Field(default="ocr", description="Tác vụ OCR: ocr | table | formula | chart")
    preprocess: bool = Field(default=True, description="Bật phóng nét Lanczos + xử lý ảnh slide")
    engine: str = Field(default="auto", description="Bộ OCR: auto | fast | vlm")


def _decode_base64_image(raw_b64: str, max_bytes: int = 15 * 1024 * 1024) -> bytes:
    """Giải mã an toàn Data URL / Base64 thành bytes ảnh gốc (giới hạn <= 15 MB)."""
    s = (raw_b64 or "").strip()
    if not s:
        raise HTTPException(status_code=400, detail="Ảnh OCR trống.")
    if "," in s and s[:64].lower().startswith("data:"):
        s = s.split(",", 1)[1].strip()
    try:
        img_bytes = base64.b64decode(s, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Chuỗi Base64 ảnh không hợp lệ: {exc}") from exc
    if not img_bytes:
        raise HTTPException(status_code=400, detail="Dữ liệu ảnh sau giải mã rỗng.")
    if len(img_bytes) > max_bytes:
        raise HTTPException(status_code=413, detail="Ảnh vượt quá giới hạn 15 MB.")
    return img_bytes


def _format_slide_for_textarea(stem: str, options: dict[str, str]) -> str:
    """Định dạng sạch stem + A/B/C/D để đổ thẳng vào 1 ô questionInput trên Web UI."""
    lines = [stem.strip()] if stem.strip() else []
    for k in sorted(options.keys()):
        val = str(options[k]).strip()
        if val:
            lines.append(f"{k}. {val}")
    return "\n".join(lines).strip()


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


_BROKEN_MATH_OR_LAYOUT_RE = re.compile(
    r"10\s*[ˆ”\"'°®Š\*](?!\s*[\-\+]?\d)"
    r"|10\s*\^(?!\s*[\-\+]?\d)"
    r"|\b10[4-9]\s*(?:giây|ngày|giờ|s\b|Hz\b)"
    r"|m\s*\(\s*1\s*-\s*p\s*\)\s*[”\"'ˆ\*\w]{0,3}\s*/\s*n"
    r"|\(\s*1\s*-\s*p\s*\)\s*[”\"'ˆ°\*]"
    r"|(?:xác\s+suất|tỉ\s+lệ|tỷ\s+lệ|\b[pR]\s*=)[^\n]{0,24}\b10(?!\s*\^[\-\+]?\d|[.,]\d|\s*(?:%|m|bit|byte|ms|µs|kbit|Mbit|dB|lần|trạm))"
    r"|(?:v_?p|lan\s+truyền|vận\s+tốc)[^\n]{0,30}\b[1-9]\s*[*×x]\s*10(?:\s|\.|,|$)(?!\s*\^[\-\+]?\d)"
    r"|—\s*m[i1l]ne\)|\(£|\bdain[;:\s=]"
    r"|\b[A-Za-z],\s*[=≈~]\s*\d"
    r"|\b(?:Ey|By)\s*[=≈~]\s*\d"
    r"|\b[BC]\d{3,}[.,]\d+"
    r"|\b(?:Snannon|Nyqu[il1]st)\b"
    r"|\bdB\s*va\b|\d%\s*va\b|\bvà\s*z>|\bva\s*\*"
    r"|\bÍt\s*\d|\bTix\s*sp|\bT,x_|\bVỚI\s*T"
    r"|\b[Tt]?Lo[Tt]r[rniì]nh|Al4[Il]ndustry",
    re.IGNORECASE,
)


def _needs_batched_vlm_escalation(ocr_res: dict[str, Any], raw_txt: str, parsed_res: dict[str, Any]) -> bool:
    """Trên local 6GB VRAM: giữ FastTesseractOCR (< 1s, 0MB VRAM) cho mọi ảnh chữ sạch và câu toán sạch;
    chỉ tự leo thang sang PaddleOCR-VL khi thực sự hỏng bố cục, vỡ công thức toán hoặc chữ quá mờ."""
    txt_s = (raw_txt or "").strip()
    if len(txt_s) < 20:
        return bool(txt_s)
    mean_conf = ocr_res.get("mean_conf_words", ocr_res.get("mean_conf"))
    if mean_conf is not None and float(mean_conf) < 62.0:
        return True

    opts = parsed_res.get("options") or {}
    q_type = str(parsed_res.get("question_type", ""))
    # (a) Thiếu phương án, nhãn nhảy cóc hoặc dính đáp án vào nhau
    if q_type != "true_false":
        if len(opts) in (1, 3):
            return True
        if len(opts) < 2 and re.search(r"\bChọn\s+\d+\s+đáp\s+án|\b[ABCD][\.\)]\s+\S", txt_s, re.IGNORECASE):
            return True
        if opts:
            opt_keys = sorted(opts.keys())
            expected_keys = [chr(ord("A") + i) for i in range(len(opt_keys))]
            if opt_keys != expected_keys:
                return True
    if any(re.search(r"(?<=\s)[B-F]\.\s+\S", str(v)) for v in opts.values()):
        return True

    # (b0) Lỗi nhận dạng công thức/ký hiệu toán hoặc nhầm 0->9/@ đặc trưng của Tesseract trên font KaTeX/monospace
    # (vd '1200->1299', '100->199', '10^8->19^8', '4-20 mA->4-29 mA', 'Logic 0->Logic @', '1,0 µs->1,0 ps/4,0 1S', 'B.->∃.', 'T_S=->T-S=')
    if re.search(
        r"[©®§∃]|\bLogic\s*@|[-+]@,\d|\b4\s*[-–]\s*29\s*mA\b|\d\s*(?:ps|pus|jus|ws|1S)\b|\b[MT]min\s*=|\bT-[SB]\s*=|19\s*\^\s*[\-\+]?\d|10\s*\^(?!\s*[\-\+]?\d)",
        txt_s,
    ):
        return True
    if re.search(
        r"\b(?:19\s*mbit/s|(?:199|299|399|499|599|699|799|899|1099|1199|1299|1599|2099|2499|4899|9699|19299|38499|57699|115299)"
        r"\s*(?:kbit/s|mbit/s|gbit/s|bit/s|bps|baud|kbd|khz|mhz|hz|m|km|ms|µs|us|ns|ω|Ω|ohm|bit|byte))\b",
        txt_s,
        re.IGNORECASE,
    ):
        return True
    # Chuỗi bit nhị phân dài (bảng lệnh AS-i / CAN ID / CRC) rất dễ bị Tesseract đọc nhầm số 0 gạch chéo thành 9/8/6
    if re.search(r"(?:^|\s)(?:[01689]\s+){4,}[01689](?=\s|$|[,\.;\)])", txt_s):
        return True
    # Slide lý thuyết nhưng chứa biểu thức ký hiệu toán học/công thức (C = 2B log2 M, T_B = 1/v, v_p = 2*10^8)
    if re.search(
        r"\b(?:T_?[SB]|v_?p|R_?eff|d_?min|n_?min|e_[dc]|t_[13][.,]5)\b\s*[=≈~]|10\s*\^\s*[\-\+]?\d|\blog_?2\b",
        txt_s,
    ):
        return True

    # (b) MỌI câu tính toán trên local tự động dùng PaddleOCR-VL BF16 batched strips (~3.2-4.0s)
    # để diệt triệt để lỗi Tesseract đọc nhầm chữ số (0->9 như 1200->1299, 100->199, 10->19) làm hỏng Formula DAG (< 2ms)
    if parsed_res.get("is_calculation"):
        return True

    # Ảnh thuần chữ lý thuyết đã tách đủ phương án sạch -> KHÔNG leo thang VLM (giữ < 1s)
    return False


def _extract_highlight_terms(stem: str, options: dict[str, str]) -> list[str]:
    """Trích từ khóa sắc nét (số, đơn vị, mã kỹ thuật, từ chuyên ngành) — tránh bôi vàng tràn lan âm tiết đơn."""
    from src.generation.formulas_catalog import _normalize_decimal_spaces

    raw = _normalize_decimal_spaces(normalize_nfc(stem + " " + " ".join(options.values())))
    terms: list[str] = []
    seen: set[str] = set()

    def _add(t: str) -> None:
        clean = t.strip(" ,.;:()[]{}")
        low = clean.lower()
        if len(clean) >= 2 and low not in seen:
            seen.add(low)
            terms.append(clean)

    # 1. Cụm số + đơn vị và mã chuẩn kỹ thuật (RS-485, PROFIBUS-DP, 10BASE-T, 187,5 kbit/s...)
    for t in re.findall(
        r"\b(?:[A-Za-z]{2,}[\-/][A-Za-z0-9\-/]+|\d+(?:[.,]\d+)?\s*(?:kbit/s|mbit/s|gbit/s|bit/s|kbps|mbps|bps|kbaud|baud|khz|mhz|hz|µs|μs|us|ms|ns|km|m|ma|v|ω|ohm|db|bit|byte))\b",
        raw,
        re.IGNORECASE,
    ):
        _add(t)

    # 2. Các con số độc lập trong đề & đáp án (vd: 187,5 | 1000 | 400 | 1200)
    for num in re.findall(r"(?<![A-Za-z0-9])\d+(?:[.,]\d+)?(?![A-Za-z0-9])", raw):
        if len(num) >= 2:
            _add(num)
            if "," in num:
                _add(num.replace(",", "."))
            elif "." in num:
                _add(num.replace(".", ","))

    # 3. Tên viết tắt / giao thức in hoa (PROFIBUS, CAN, MODBUS, STP, UTP, MBP, CRC, OSI, UART, CSMA...)
    for abbr in re.findall(r"\b[A-Z][A-Z0-9\-]{1,14}\b", raw):
        if abbr not in ("A", "B", "C", "D", "KHÔNG", "SAI", "ĐÚNG", "NGOẠI", "TRỪ"):
            _add(abbr)

    return terms[:20]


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
                "parent_section_id": doc.get("parent_section_id"),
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
    ocr_engine: Any | None = None,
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
        application.state.audit_log_path = application.state.latency_log_path.parent / "qa_audit.jsonl"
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
                import gc
                # Khởi tạo LLM backend (vLLM) TRƯỚC HybridGPURetriever để an toàn CUDA trên Linux/Docker/Kaggle
                backend_inst = build_llm_backend(loaded_cfg)
                gc.collect()
                ret_inst = retriever if retriever is not None else HybridGPURetriever(loaded_cfg)
                gc.collect()
                eng_inst = TwoSpeedEngine(loaded_cfg, ret_inst, backend=backend_inst)
                if os.getenv("AI4I_SKIP_WARMUP", "0") != "1":
                    eng_inst.warmup()
                gc.collect()
                return ret_inst, eng_inst

            ret_inst, eng_inst = await anyio.to_thread.run_sync(_boot)
            application.state.retriever = ret_inst
            application.state.engine = eng_inst
            application.state.models_loaded = True
            application.state.warmup_done = True
        else:
            application.state.retriever = retriever
            application.state.engine = None

        # Khởi tạo song song 2 bộ OCR ngoại tuyến:
        # - ocr_fast (FastTesseractOCR: < 1s, 0 MB VRAM) — mặc định trên Laptop local 6GB VRAM
        # - ocr_vlm  (PaddleOCR-VL-1.8: đọc LaTeX/mũ/bảng khó, BF16 offload) — mặc định trên server prod A30/L40 & tự động kích hoạt khi công thức khó
        application.state.ocr_fast = None
        application.state.ocr_vlm = None
        if ocr_engine is not None:
            application.state.ocr_engine = ocr_engine
            application.state.ocr_injected = True
        else:
            application.state.ocr_injected = False
            ocr_cfg = (loaded_cfg.get("models") or {}).get("ocr") or {}
            ocr_dir = Path(str(ocr_cfg.get("local_dir", "models/ocr")))
            req_backend = os.getenv("AI4I_OCR_BACKEND", str(ocr_cfg.get("engine", "auto"))).strip().lower()
            env_m = str((loaded_cfg.get("runtime") or {}).get("env_mode", "prod"))
            ocr_enabled = bool(ocr_cfg.get("enabled", True))

            if ocr_enabled and Path("models/tessdata/vie.traineddata").exists() and find_tesseract_executable():
                try:
                    application.state.ocr_fast = FastTesseractOCR("models/tessdata")
                    if auto_init and os.getenv("AI4I_SKIP_WARMUP", "0") != "1":
                        await anyio.to_thread.run_sync(application.state.ocr_fast.warmup)
                except Exception:
                    application.state.ocr_fast = None

            if ocr_enabled and req_backend != "tesseract" and ocr_dir.exists():
                # Mặc định lazy_load theo config/env (run_local.bat đặt LOCAL_OCR_LAZY=0 để nạp nóng & warmup VLM ~2.3s ngay từ câu đầu)
                lazy_ocr = bool(ocr_cfg.get("lazy_load", env_m == "local")) or (not auto_init)
                vlm_offload = bool(ocr_cfg.get("offload_after_call", env_m == "local"))
                if env_m == "prod" and auto_init and os.getenv("AI4I_OCR_FORCE_RESIDENT", "0") != "1":
                    try:
                        import torch
                        if torch.cuda.is_available():
                            free_gb = torch.cuda.mem_get_info(0)[0] / (1024.0 ** 3)
                            if free_gb < 4.5:
                                vlm_offload = True
                    except Exception:
                        pass
                try:
                    application.state.ocr_vlm = PaddleOCRVLEngine(
                        model_dir=ocr_dir,
                        device=str(ocr_cfg.get("device", "cuda")),
                        dtype=str(ocr_cfg.get("dtype", "bfloat16")),
                        offload_after_call=vlm_offload,
                        max_new_tokens=int(ocr_cfg.get("max_new_tokens", 512)),
                        lazy_load=lazy_ocr,
                        use_4bit_local=bool(ocr_cfg.get("use_4bit_local", False)),
                    )
                    if not lazy_ocr and os.getenv("AI4I_SKIP_WARMUP", "0") != "1":
                        await anyio.to_thread.run_sync(application.state.ocr_vlm.warmup)
                except Exception as exc:
                    print(f"[OCR-VLM] Không nạp được PaddleOCR-VL ({type(exc).__name__}: {exc}); dùng FastTesseractOCR dự phòng.")
                    application.state.ocr_vlm = None

            if req_backend == "tesseract":
                application.state.ocr_engine = application.state.ocr_fast or application.state.ocr_vlm
            elif req_backend == "paddle_vl":
                application.state.ocr_engine = application.state.ocr_vlm or application.state.ocr_fast
            elif env_m == "prod":
                # Trên L40S 48GB / A30 24GB dùng trực tiếp PaddleOCR-VL BF16 (~1.0-1.8s), rơi về Tesseract nếu lỗi môi trường
                application.state.ocr_engine = application.state.ocr_vlm or application.state.ocr_fast
            else:
                # local auto: FastTesseractOCR (< 1s) trước, tự leo thang sang PaddleOCR-VL BF16 (~2.5s) khi conf thấp / công thức / khuyết đáp án
                application.state.ocr_engine = application.state.ocr_fast or application.state.ocr_vlm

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

    @application.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        return Response(status_code=204)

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
            "total_params_label": (
                "5.21B"
                if (getattr(st, "ocr_engine", None) is None or isinstance(getattr(st, "ocr_engine", None), FastTesseractOCR))
                else "6.17B"
            ),
            "ocr_enabled": bool(getattr(st, "ocr_engine", None) is not None),
            "ocr_loaded": bool(getattr(st, "ocr_engine", None) is not None and getattr(st.ocr_engine, "is_loaded", False)),
            "ocr_engine": "tesseract5_tsv" if isinstance(getattr(st, "ocr_engine", None), FastTesseractOCR) else ("paddleocr_vl" if getattr(st, "ocr_engine", None) is not None else None),
            "ocr_fast_available": bool(getattr(st, "ocr_fast", None) is not None),
            "ocr_vlm_available": bool(getattr(st, "ocr_vlm", None) is not None),
        }


    @application.post("/api/ocr")
    async def ocr_slide(req: OcrRequest, request: Request) -> dict[str, Any]:
        st = request.app.state
        ocr_fast = getattr(st, "ocr_fast", None)
        ocr_vlm = getattr(st, "ocr_vlm", None)
        ocr_default = getattr(st, "ocr_engine", None)
        if ocr_default is None and ocr_fast is None and ocr_vlm is None:
            raise HTTPException(status_code=503, detail="Mô-đun OCR offline chưa được kích hoạt hoặc thiếu models/ocr.")

        req_mode = str(getattr(req, "engine", "auto") or "auto").strip().lower()
        if getattr(st, "ocr_injected", False) or req_mode == "auto":
            ocr_inst = ocr_default or ocr_fast or ocr_vlm
        elif req_mode == "fast":
            ocr_inst = ocr_fast or ocr_default or ocr_vlm
        elif req_mode == "vlm":
            ocr_inst = ocr_vlm or ocr_default or ocr_fast
        else:
            ocr_inst = ocr_default or ocr_fast or ocr_vlm

        img_bytes = _decode_base64_image(req.image_base64)
        env_m = str((st.cfg.get("runtime") or {}).get("env_mode", "prod"))
        base_to = float((st.cfg.get("routing") or {}).get("request_timeout_sec", 80.0))
        timeout_sec = max(base_to, 180.0) if env_m == "local" else base_to

        def _exec_single_ocr(inst: Any, run_task: str) -> tuple[dict[str, Any], dict[str, Any]]:
            res = inst.recognize(
                img_bytes,
                task=run_task,
                preprocess=req.preprocess,
            )
            p_res = parse_ocr_slide(str(res.get("raw_text", "")))
            return res, p_res

        can_auto_escalate = (
            not getattr(st, "ocr_injected", False)
            and req_mode == "auto"
            and isinstance(ocr_inst, FastTesseractOCR)
            and ocr_vlm is not None
        )

        def _build_ocr_payload(ocr_res: dict[str, Any], parsed: dict[str, Any]) -> dict[str, Any]:
            formatted_input = _format_slide_for_textarea(parsed["stem"], parsed["options"])
            return {
                **parsed,
                "formatted_input": formatted_input,
                "telemetry": {
                    "engine": ocr_res.get("engine"),
                    "preprocess_ms": ocr_res.get("preprocess_ms", 0.0),
                    "ocr_ms": ocr_res.get("ocr_ms", 0.0),
                    "total_ms": ocr_res.get("total_ms", 0.0),
                    "vram_peak_mb": ocr_res.get("vram_peak_mb", 0.0),
                    "vram_after_mb": ocr_res.get("vram_after_mb", 0.0),
                    "device": ocr_res.get("device"),
                    "dtype": ocr_res.get("dtype"),
                    "cpu_fallback": bool(ocr_res.get("cpu_fallback", False)),
                    "orig_size": ocr_res.get("orig_size"),
                    "proc_size": ocr_res.get("proc_size"),
                },
            }

        needs_gpu_lock = bool(getattr(ocr_inst, "uses_gpu", False))
        try:
            if needs_gpu_lock:
                async with st.gpu_lock:
                    ocr_res, parsed = await asyncio.wait_for(
                        anyio.to_thread.run_sync(_exec_single_ocr, ocr_inst, req.task),
                        timeout=timeout_sec,
                    )
            else:
                ocr_res, parsed = await asyncio.wait_for(
                    anyio.to_thread.run_sync(_exec_single_ocr, ocr_inst, req.task),
                    timeout=min(timeout_sec, 30.0),
                )
                if can_auto_escalate and _needs_batched_vlm_escalation(ocr_res, str(ocr_res.get("raw_text", "")), parsed):
                    async with st.gpu_lock:
                        ocr_res, parsed = await asyncio.wait_for(
                            anyio.to_thread.run_sync(_exec_single_ocr, ocr_vlm, req.task),
                            timeout=timeout_sec,
                        )
            result = _build_ocr_payload(ocr_res, parsed)
        except asyncio.TimeoutError as exc:
            raise HTTPException(status_code=504, detail=f"Quá thời gian OCR ({timeout_sec:.0f}s).") from exc
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Không đọc được ảnh slide: {type(exc).__name__}: {exc}") from exc

        tel = result.get("telemetry", {})
        _append_latency_log(
            st.latency_log_path,
            {
                "ts": datetime.now(timezone.utc).isoformat(),
                "endpoint": "/api/ocr",
                "env_mode": env_m,
                "question_type": result.get("question_type"),
                "is_calculation": result.get("is_calculation"),
                "auto_solve_safe": result.get("auto_solve_safe"),
                "ocr_ms": tel.get("ocr_ms", 0.0),
                "total_ms": tel.get("total_ms", 0.0),
                "device": tel.get("device"),
            },
        )
        return _json_safe(result)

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
            if (
                checked.get("answer") is None
                and getattr(getattr(st.engine, "backend", None), "backend_name", "mock") != "mock"
                and (norm_opts or checked.get("question_type") == "true_false")
                and hasattr(st.engine, "force_best_competition_answer")
            ):
                r_inf = route_question(stem, opts, explicit_type=explicit_type)
                fb = st.engine.force_best_competition_answer(
                    stem,
                    norm_opts,
                    r_inf,
                    {"context_text": "\n".join(c.get("snippet", "") for c in (res.get("citations") or []))},
                    res.get("fast_path"),
                    res.get("deep_path"),
                )
                if fb and fb.get("answer"):
                    checked["answer"] = fb["answer"]
                    checked["status"] = "FINAL_LOCK"
                    checked["validated"] = True
                    checked["confidence"] = fb["confidence"]
                    if isinstance(checked.get("deep_path"), dict):
                        old_r = str(checked["deep_path"].get("reasoning") or "")
                        checked["deep_path"]["reasoning"] = f"[{fb['note']}]\n{old_r}".strip()
                        if fb.get("probs"):
                            checked["deep_path"]["probs"] = fb["probs"]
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
                "router_ms": tel.get("router_ms", tel.get("route_ms", 0.0)),
                "retrieval_ms": tel.get("retrieval_ms", tel.get("total_retrieval_ms", 0.0)),
                "rerank_ms": tel.get("rerank_ms", 0.0),
                "llm_ms": round(float(tel.get("fast_ms", 0.0)) + float(tel.get("deep_ms", 0.0)), 2),
                "total_ms": tel.get("total_ms", 0.0),
            },
        )
        _append_latency_log(
            st.audit_log_path,
            _json_safe({
                "ts": datetime.now(timezone.utc).isoformat(),
                "endpoint": "/api/ask",
                "stem": result.get("stem", stem),
                "options": result.get("options", {}),
                "question_type": result.get("question_type"),
                "is_negation": result.get("is_negation"),
                "path_used": result.get("path_used"),
                "status": result.get("status"),
                "answer": result.get("answer"),
                "probs": (result.get("deep_path") or {}).get("probs") or (result.get("fast_path") or {}).get("probs"),
                "reasoning": str((result.get("deep_path") or {}).get("reasoning") or "")[:400],
                "top_citations": [
                    {
                        "chunk_id": c.get("chunk_id"),
                        "page": c.get("page_start"),
                        "rr": c.get("rerank_score"),
                    }
                    for c in (result.get("citations") or [])[:4]
                ],
                "total_ms": tel.get("total_ms", 0.0),
            }),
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
                def _step1() -> tuple[dict[str, Any], dict[str, Any], str | None]:
                    r_info = route_question(stem, opts, explicit_type=explicit_type)
                    norm_opts = r_info["options_normalized"]
                    instant_calc = (
                        st.engine.try_instant_deterministic_0b(stem, norm_opts, r_info)
                        if (
                            (not req.skip_deep)
                            and (not req.force_deep)
                            and (not req.stem_only)
                            and req.retrieval_mode == "hybrid"
                            and hasattr(st.engine, "try_instant_deterministic_0b")
                        )
                        else None
                    )
                    if instant_calc is not None:
                        r_info["_instant_calc_res"] = instant_calc
                        if req.use_rag and st.engine.retriever is not None and hasattr(st.engine.retriever, "retrieve_bm25_fast"):
                            ret_res = st.engine.retriever.retrieve_bm25_fast(stem, norm_opts, top_k=3)
                        elif req.use_rag and st.engine.retriever is not None:
                            ret_res = st.engine.retriever.retrieve(stem, norm_opts, **ret_kw)
                        else:
                            ret_res = {
                                "context_text": "",
                                "chunks": [],
                                "top1_rerank_score": 1.0,
                                "rerank_margin": 0.5,
                                "has_0b_injection": False,
                                "injected_0b_ids": [],
                                "query_embedding": None,
                                "telemetry": {"embed_ms": 0.0, "bm25_ms": 0.0, "rerank_ms": 0.0, "total_retrieval_ms": 0.0},
                            }
                        return r_info, ret_res, "deterministic_0b_instant"
                    if (
                        req.use_rag
                        and st.engine.retriever is not None
                        and getattr(st.engine.backend, "backend_name", "") == "transformers"
                        and r_info["question_type"] == "calculation"
                        and req.retrieval_mode == "hybrid"
                        and hasattr(st.engine.retriever, "retrieve_bm25_fast")
                        and not re.search(r"\b(?:bảng|hình)\s*\d", stem, re.IGNORECASE)
                        and len(re.findall(r"\d", stem)) >= 2
                    ):
                        ret_res = st.engine.retriever.retrieve_bm25_fast(stem, norm_opts, top_k=3)
                    elif req.use_rag and st.engine.retriever is not None:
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
                    gate_skip = (
                        st.engine.should_skip_fast_for_retrieval(r_info, ret_res)
                        if ((not req.skip_deep) and hasattr(st.engine, "should_skip_fast_for_retrieval"))
                        else None
                    )
                    return r_info, ret_res, gate_skip

                def _emit_error_final(err_msg: str, failed_beat: int, r_ms: float = 0.0, ret_ms_v: float = 0.0, rr_ms_v: float = 0.0, f_ms: float = 0.0) -> str:
                    tot_ms = round((time.perf_counter() - t_total0) * 1000.0, 2)
                    tel_err = {
                        "router_ms": round(r_ms, 2),
                        "retrieval_ms": round(ret_ms_v, 2),
                        "rerank_ms": round(rr_ms_v, 2),
                        "fast_ms": round(f_ms, 2),
                        "deep_ms": 0.0,
                        "llm_ms": round(f_ms, 2),
                        "total_ms": tot_ms,
                    }
                    _append_latency_log(
                        st.latency_log_path,
                        {
                            "ts": datetime.now(timezone.utc).isoformat(),
                            "endpoint": "/api/ask_stream",
                            "env_mode": st.cfg.get("runtime", {}).get("env_mode", "prod"),
                            "question_type": None,
                            "is_negation": False,
                            "path_used": "error",
                            "status": "NEEDS_HUMAN_REVIEW",
                            "answer": None,
                            "error": err_msg,
                            **tel_err,
                        },
                    )
                    return _format_sse(
                        "final",
                        {
                            "beat": 3,
                            "failed_beat": failed_beat,
                            "path_used": "error",
                            "status": "NEEDS_HUMAN_REVIEW",
                            "answer": None,
                            "validated": False,
                            "confidence": 0.0,
                            "agreement": "—",
                            "error": err_msg,
                            "telemetry": tel_err,
                        },
                    )

                try:
                    r_info, ret_res, gate_skip_reason = await asyncio.wait_for(anyio.to_thread.run_sync(_step1), timeout=timeout_sec)
                except asyncio.TimeoutError:
                    yield _emit_error_final(f"Quá thời gian truy xuất ({timeout_sec:.0f}s).", failed_beat=1)
                    return
                except Exception as exc:
                    yield _emit_error_final(f"Lỗi truy xuất (Nhịp 1): {type(exc).__name__}: {exc}", failed_beat=1)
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
                    or bool(gate_skip_reason)
                    or r_info["initial_path"] == "deep"
                    or r_info["question_type"] == "multi_choice"
                    or (r_info["question_type"] in ("single_choice", "multi_choice") and not norm_opts)
                )
                fast_res: dict[str, Any] | None = None
                fast_ms = 0.0

                if skip_fast:
                    reason = (
                        gate_skip_reason if gate_skip_reason
                        else ("stem_only_lookup" if req.stem_only or (not norm_opts and r_info["question_type"] in ("single_choice", "multi_choice"))
                        else (
                            "calculation_direct_deep" if r_info["initial_path"] == "deep"
                            else ("multi_choice_direct_deep" if r_info["question_type"] == "multi_choice" else "force_deep")
                        ))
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
                        yield _emit_error_final(
                            f"Quá thời gian Fast-Path ({timeout_sec:.0f}s).",
                            failed_beat=2,
                            r_ms=float(r_info.get("route_ms", 0.0)),
                            ret_ms_v=retrieval_ms,
                            rr_ms_v=rerank_ms,
                        )
                        return
                    except Exception as exc:
                        yield _emit_error_final(
                            f"Lỗi Fast-Path (Nhịp 2): {type(exc).__name__}: {exc}",
                            failed_beat=2,
                            r_ms=float(r_info.get("route_ms", 0.0)),
                            ret_ms_v=retrieval_ms,
                            rr_ms_v=rerank_ms,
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
                    agree_str = f"{fast_res.get('agreement', 0)}/{fast_res.get('expected_agreement', fast_res.get('total_votes', 4))}"
                    gate_ok_b2 = (
                        bool(fast_res.get("gate_passed", False))
                        and bool(fp_checked["validated"])
                        and (fp_checked["status"] == "GREEN_LOCK")
                    )
                    yield _format_sse(
                        "fast_path",
                        {
                            "beat": 2,
                            "status": "GREEN_LOCK" if gate_ok_b2 else "YELLOW_VERIFYING",
                            "answer": fp_checked["answer"] if gate_ok_b2 else None,
                            "validated": fp_checked["validated"] if gate_ok_b2 else False,
                            "confidence": round(float(fast_res.get("confidence", fast_res.get("mean_prob", 0.0))), 4)
                            if gate_ok_b2
                            else 0.0,
                            "agreement": agree_str,
                            "probs": fast_res.get("probs", {}) if gate_ok_b2 else {},
                            "gate_passed": gate_ok_b2,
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
                    t_deep0 = time.perf_counter()
                    def _step3() -> dict[str, Any]:
                        return st.engine.run_deep_path(stem, norm_opts, r_info, ret_res, fast_res or {})

                    rem = max(1.0, timeout_sec - (time.perf_counter() - t_total0))
                    try:
                        deep_res = await asyncio.wait_for(anyio.to_thread.run_sync(_step3), timeout=rem)
                    except asyncio.TimeoutError:
                        deep_res = {
                            "answer": None,
                            "status": "NEEDS_HUMAN_REVIEW",
                            "reasoning": f"Hết thời gian xử lý Deep-Path ({timeout_sec:.0f}s).",
                            "deep_ms": round((time.perf_counter() - t_deep0) * 1000.0, 2),
                        }
                    except Exception as exc:
                        deep_res = {
                            "answer": None,
                            "status": "NEEDS_HUMAN_REVIEW",
                            "reasoning": f"Lỗi Deep-Path (Nhịp 3): {type(exc).__name__}: {exc}",
                            "deep_ms": round((time.perf_counter() - t_deep0) * 1000.0, 2),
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
                                        "parent_section_id": doc.get("parent_section_id"),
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
                    final_probs = (
                        deep_res.get("probs")
                        if (final_status == "FINAL_LOCK" and isinstance(deep_res.get("probs"), dict))
                        else (
                            (fast_res or {}).get("probs")
                            if (
                                final_status in ("GREEN_LOCK", "FINAL_LOCK")
                                and (fast_res or {}).get("answer") == final_answer
                            )
                            else None
                        )
                    )
                    if final_status == "FINAL_LOCK" and r_info["question_type"] == "calculation":
                        final_conf = 1.0
                    elif deep_res.get("confidence") is not None:
                        final_conf = round(float(deep_res["confidence"]), 4)
                    elif path_used == "deep" and final_status == "FINAL_LOCK":
                        top_c_score = float(ui_cites[0].get("rerank_score", 0.88)) if ui_cites else 0.88
                        final_conf = round(max(0.85, top_c_score, float((fast_res or {}).get("confidence", (fast_res or {}).get("mean_prob", 0.0)))), 4)
                    else:
                        final_conf = round(float((fast_res or {}).get("confidence", (fast_res or {}).get("mean_prob", 0.0))), 4)
                    final_agree = (
                        f"{fast_res.get('agreement', 0)}/{fast_res.get('expected_agreement', fast_res.get('total_votes', 4))}"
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
                    final_conf = round(float((fast_res or {}).get("confidence", (fast_res or {}).get("mean_prob", 0.0))), 4)
                    final_probs = (
                        (fast_res or {}).get("probs")
                        if final_status in ("GREEN_LOCK", "FINAL_LOCK")
                        else None
                    )
                    final_agree = f"{(fast_res or {}).get('agreement', 0)}/{(fast_res or {}).get('expected_agreement', (fast_res or {}).get('total_votes', 4))}"
                    reasoning = ""

                # Bảo hiểm thi đấu 100%: TUYỆT ĐỐI không bao giờ trả answer=None ('Xem sách') khi có A/B/C/D hoặc Đúng/Sai
                if (
                    final_answer is None
                    and getattr(getattr(st.engine, "backend", None), "backend_name", "mock") != "mock"
                    and (norm_opts or r_info["question_type"] == "true_false")
                    and hasattr(st.engine, "force_best_competition_answer")
                ):
                    def _step_fb() -> dict[str, Any] | None:
                        return st.engine.force_best_competition_answer(
                            stem, norm_opts, r_info, ret_res, fast_res, deep_res
                        )

                    try:
                        rem_fb = max(2.0, timeout_sec - (time.perf_counter() - t_total0))
                        fb_res = await asyncio.wait_for(anyio.to_thread.run_sync(_step_fb), timeout=rem_fb)
                    except Exception:
                        fb_res = None
                    if fb_res and fb_res.get("answer"):
                        final_answer = fb_res["answer"]
                        final_status = "FINAL_LOCK"
                        final_valid = True
                        final_conf = float(fb_res.get("confidence", 0.55))
                        if fb_res.get("probs") is not None:
                            final_probs = fb_res["probs"]
                        fb_note = str(fb_res.get("note") or "Chốt phương án tốt nhất.")
                        reasoning = f"[{fb_note}]\n{reasoning}".strip() if reasoning else fb_note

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
                _append_latency_log(
                    st.audit_log_path,
                    _json_safe({
                        "ts": datetime.now(timezone.utc).isoformat(),
                        "endpoint": "/api/ask_stream",
                        "stem": stem,
                        "options": r_info.get("options_normalized", {}),
                        "question_type": r_info["question_type"],
                        "is_negation": r_info["is_negation"],
                        "path_used": path_used,
                        "status": final_status,
                        "answer": final_answer,
                        "confidence": final_conf,
                        "agreement": final_agree,
                        "probs": final_probs,
                        "reasoning": str(reasoning or "")[:400],
                        "top_citations": [
                            {
                                "chunk_id": c.get("chunk_id"),
                                "page": c.get("page_start"),
                                "rr": c.get("rerank_score"),
                            }
                            for c in (ui_cites or [])[:4]
                        ],
                        "total_ms": total_ms,
                    }),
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
                        "probs": final_probs,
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