"""src/generation/engine.py — Động cơ Suy luận Hai Tốc Độ (Fast-Path Logprobs + Deep-Path SymPy / 2-Hop Semantic Guard)."""
from __future__ import annotations

import json
import math
import os
import re
import time
from typing import Any

import numpy as np
import torch

from src.generation.formulas_catalog import (
    FORMULAS_CATALOG,
    execute_formula,
    get_formulas_summary,
    match_numeric_to_options,
)
from src.generation.router import route_question
from src.generation.sandbox import safe_exec_python
from src.retrieval.text_norm import normalize_nfc

SYSTEM_BOOK_RULE = (
    'Bạn là hệ thống trả lời chính xác tuyệt đối dựa trên DUY NHẤT giáo trình '
    '"Mạng truyền thông công nghiệp" (Hoàng Minh Sơn, NXB KH&KT, 2006).\n'
    "QUY TẮC BẮT BUỘC (BOOK-OVER-WORLD):\n"
    "1. Chỉ sử dụng số liệu, định nghĩa và chuẩn mực trong TÀI LIỆU THAM KHẢO (năm 2006). "
    "Tuyệt đối không dùng kiến thức hiện đại bên ngoài để suy diễn trái sách.\n"
    "2. Nếu câu hỏi hỏi về công nghệ ngoài phạm vi giáo trình 2006 và tài liệu không đề cập, không bịa đặt."
)


def _softmax_dict(logits_map: dict[str, float]) -> dict[str, float]:
    keys = list(logits_map.keys())
    if not keys:
        return {}
    vals = np.array([float(logits_map[k]) for k in keys], dtype=np.float64)
    vals = vals - np.max(vals)
    exps = np.exp(vals)
    denom = float(np.sum(exps)) or 1.0
    return {k: float(e / denom) for k, e in zip(keys, exps)}


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    """Trích xuất đối tượng JSON hợp lệ đầu tiên từ đầu ra LLM (chịu lỗi markdown code fence)."""
    text = (raw or "").strip()
    if not text:
        return None
    # Bóc code fence nếu có
    m_fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    cand = m_fence.group(1) if m_fence else text
    try:
        obj = json.loads(cand)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def _parse_first_number_from_output(output: str) -> tuple[float | str | None, str]:
    """Lấy số thực, phân số SymPy (vd: 5/6) hoặc chuỗi bit kết quả từ dòng cuối stdout của Sandbox."""
    lines = [ln.strip() for ln in (output or "").splitlines() if ln.strip()]
    if not lines:
        return None, ""
    last = lines[-1]
    # Chuỗi bit thuần (ví dụ dư CRC "100" hoặc "1011")
    if re.fullmatch(r"[01]{3,32}", last):
        return last, "bits_str"
    last_dot = last.replace(",", ".")
    unit_pat = (
        r"(kbit/s|mbit/s|gbit/s|bit/s|kb/s|mb/s|gb/s|kbps|mbps|bps|kbaud|mbaud|baud|"
        r"µs|μs|us|ms|ns|s|km|m|cm|mm|bytes?|bits?|ghz|mhz|khz|hz|kω|kΩ|ω|Ω|ohm|mA|db|%)"
    )
    # Ưu tiên bắt phân số SymPy độc lập (vd: "5/6" hoặc "5/6 ms"), không bắt nhầm "4.2 dB/100m"
    m_frac = re.search(
        rf"(?<![a-zA-Z0-9_/])(-?\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)(?![a-zA-Z0-9_/])(?:\s*({unit_pat})(?![a-zA-ZÀ-ỹ0-9_/]))?",
        last_dot,
        re.IGNORECASE,
    )
    if m_frac:
        num = float(m_frac.group(1))
        den = float(m_frac.group(2))
        if abs(den) > 1e-12:
            return num / den, (m_frac.group(3) or "").strip()
    m = re.search(
        rf"(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*(?:({unit_pat})(?![a-zA-ZÀ-ỹ0-9_/]))?",
        last_dot,
        re.IGNORECASE,
    )
    if m:
        return float(m.group(1)), (m.group(2) or "").strip()
    return None, ""


# ============================================================================
# TẦNG BACKEND LLM (vLLM | Mock | Transformers)
# ============================================================================
class BaseLLMBackend:
    backend_name: str = "base"

    def render_chat(self, messages: list[dict[str, str]]) -> str:
        parts = []
        for msg in messages:
            parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>")
        parts.append("<|im_start|>assistant\n")
        return "\n".join(parts)

    def score_first_token(self, prompts: list[str], candidate_tokens: list[str]) -> list[dict[str, float]]:
        raise NotImplementedError

    def generate_text(self, prompts: list[str], max_tokens: int = 180, temperature: float = 0.0) -> list[str]:
        raise NotImplementedError


class MockLLMBackend(BaseLLMBackend):
    """Backend giả lập 0 GB VRAM cho Laptop (DEV_LLM_BACKEND=mock) — kiểm thử trọn mọi nhánh Fast/Deep/Sandbox."""

    backend_name = "mock"

    def __init__(self, mode: str = "confident") -> None:
        # mode: "confident" (đạt GREEN_LOCK) | "ambiguous" (kích hoạt Deep-Path 2-Hop)
        self.mode = mode

    @staticmethod
    def _score_option_against_context(opt_txt: str, ctx_low: str) -> int:
        toks = [t for t in re.findall(r"[a-z0-9à-ỹ\.,-]+", opt_txt.lower()) if len(t) >= 2]
        hits = 0
        for t in toks:
            if re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", ctx_low):
                hits += 1
        return hits

    def score_first_token(self, prompts: list[str], candidate_tokens: list[str]) -> list[dict[str, float]]:
        out: list[dict[str, float]] = []
        cand_set = set(candidate_tokens)

        for p in prompts:
            if cand_set == {"Y", "N"}:
                stmt_m = re.search(r'MỆNH ĐỀ CẦN KIỂM TRA:\s*"([^"]+)"', p)
                stmt = (stmt_m.group(1) if stmt_m else p).lower()
                if "sai" in stmt or "không đúng" in stmt or "2500" in stmt or "bit 1 là mức trội" in stmt:
                    out.append({"Y": 0.04, "N": 0.96})
                elif self.mode == "ambiguous":
                    out.append({"Y": 0.56, "N": 0.44})
                else:
                    out.append({"Y": 0.95, "N": 0.05})
            else:
                opt_matches = re.findall(r"^([ABCD])\.\s*(.+)$", p, re.MULTILINE)
                ctx_part = p.split("CÂU HỎI:")[0].lower() if "CÂU HỎI:" in p else p.lower()
                best_lbl = "A"
                best_hits = -1
                for lbl, opt_txt in opt_matches:
                    hits = self._score_option_against_context(opt_txt, ctx_part)
                    if hits > best_hits:
                        best_hits = hits
                        best_lbl = lbl

                if self.mode == "ambiguous":
                    probs = {c: 0.10 for c in candidate_tokens}
                    probs[best_lbl] = 0.52
                    other = "B" if best_lbl != "B" else "C"
                    if other in probs:
                        probs[other] = 0.38
                    total = sum(probs.values())
                    out.append({k: v / total for k, v in probs.items()})
                else:
                    probs = {c: 0.01 for c in candidate_tokens}
                    probs[best_lbl] = 0.97
                    total = sum(probs.values())
                    out.append({k: v / total for k, v in probs.items()})
        return out

    def generate_text(self, prompts: list[str], max_tokens: int = 180, temperature: float = 0.0) -> list[str]:
        results: list[str] = []
        for p in prompts:
            low = p.lower()
            if "xuất json:" in low and "bài toán cần tính:" in low:
                # Chỉ đọc phần đề bài trong Prompt 3, không đọc nhầm danh sách 28 công thức
                q_part = low.split("bài toán cần tính:", 1)[1]
                if "custom" in q_part or "hai bước" in q_part:
                    results.append(json.dumps({
                        "formula_id": "custom_python",
                        "python_code": "import math\nprint(round(2 * 1200 / 2e8 * 1e6, 2))",
                    }, ensure_ascii=False))
                elif "modbus" in q_part and ("t3.5" in q_part or "t_3.5" in q_part or "khoảng lặng" in q_part):
                    results.append(json.dumps({
                        "formula_id": "calc_modbus_rtu_t35_t15",
                        "args": {"baud_rate": 9600, "bits_per_char": 11},
                    }, ensure_ascii=False))
                elif "rs-485" in q_part and ("1/4" in q_part or "tải đơn vị" in q_part):
                    results.append(json.dumps({
                        "formula_id": "calc_rs485_unit_load",
                        "args": {"unit_load_fraction": "1/4", "standard_limit": 32},
                    }, ensure_ascii=False))
                else:
                    results.append(json.dumps({
                        "formula_id": "calc_bit_duration",
                        "args": {"bit_rate_bps": "500 kbit/s"},
                    }, ensure_ascii=False))
            elif "truy vấn bổ sung hop 2 (1 dòng ngắn):" in low:
                results.append("so sánh thông số kỹ thuật chi tiết và ngoại lệ trong giáo trình")
            else:
                # Prompt 4 (Phân tích loại trừ + KET_LUAN)
                if "dạng câu hỏi: true_false" in low:
                    results.append("Đối chiếu giáo trình 2006 thấy mệnh đề không khớp quy định gốc.\nKET_LUAN: Sai")
                elif "dạng câu hỏi: multi_choice" in low:
                    results.append("Đối chiếu từng phát biểu trong tiểu mục cha thấy A và C đúng.\nKET_LUAN: A, C")
                else:
                    opt_matches = re.findall(r"^([ABCD])\.\s*(.+)$", p, re.MULTILINE)
                    chosen = opt_matches[0][0] if opt_matches else "A"
                    ctx_part = p.split("CÂU HỎI:")[0].lower() if "CÂU HỎI:" in p else low
                    best_hits = -1
                    for lbl, opt_txt in opt_matches:
                        hits = self._score_option_against_context(opt_txt, ctx_part)
                        if hits > best_hits:
                            best_hits = hits
                            chosen = lbl
                    results.append(f"Đối chiếu trực tiếp dữ liệu trong ngữ cảnh tiểu mục cha.\nKET_LUAN: {chosen}")
        return results


class VLLMBackend(BaseLLMBackend):
    """Backend vLLM chuẩn BF16/FP16 cho Docker thi đấu (A30/L40) và Kaggle T4 x2."""

    backend_name = "vllm"

    def __init__(self, cfg: dict[str, Any]) -> None:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        llm_cfg = cfg["models"]["llm"]
        self._SamplingParams = SamplingParams
        self.logprobs_k = int((cfg.get("routing") or cfg.get("inference") or {}).get("logprobs", 20))
        model_dir = str(llm_cfg["local_dir"])
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)

        llm_kwargs: dict[str, Any] = {
            "model": model_dir,
            "dtype": str(llm_cfg.get("dtype", "bfloat16")),
            "gpu_memory_utilization": float(llm_cfg.get("gpu_memory_utilization", 0.72)),
            "max_model_len": int(llm_cfg.get("max_model_len", 8192)),
            "enable_prefix_caching": bool(llm_cfg.get("enable_prefix_caching", True)),
            "enforce_eager": bool(llm_cfg.get("enforce_eager", False)),
            "tensor_parallel_size": int(llm_cfg.get("tensor_parallel_size", 1)),
            "trust_remote_code": False,
        }
        self.llm = LLM(**llm_kwargs)

    def render_chat(self, messages: list[dict[str, str]]) -> str:
        try:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

    def score_first_token(self, prompts: list[str], candidate_tokens: list[str]) -> list[dict[str, float]]:
        params = self._SamplingParams(
            max_tokens=1,
            temperature=0.0,
            logprobs=self.logprobs_k,
        )
        outputs = self.llm.generate(prompts, params, use_tqdm=False)
        cand_ids = {
            tok: self.tokenizer.encode(tok, add_special_tokens=False)[0]
            for tok in candidate_tokens
        }
        results: list[dict[str, float]] = []
        for req_out in outputs:
            step_lp = req_out.outputs[0].logprobs[0] if req_out.outputs and req_out.outputs[0].logprobs else {}
            raw_logits: dict[str, float] = {}
            for tok, tid in cand_ids.items():
                if tid in step_lp:
                    lp_obj = step_lp[tid]
                    raw_logits[tok] = float(lp_obj.logprob if hasattr(lp_obj, "logprob") else lp_obj)
                else:
                    # Tìm theo text khớp sát (phòng khoảng trắng đầu token)
                    found_lp = -30.0
                    for _k, lp_obj in step_lp.items():
                        dec = (getattr(lp_obj, "decoded_token", "") or "").strip()
                        if dec == tok:
                            found_lp = float(lp_obj.logprob)
                            break
                    raw_logits[tok] = found_lp
            results.append(_softmax_dict(raw_logits))
        return results

    def generate_text(self, prompts: list[str], max_tokens: int = 180, temperature: float = 0.0) -> list[str]:
        params = self._SamplingParams(max_tokens=max_tokens, temperature=temperature)
        outputs = self.llm.generate(prompts, params, use_tqdm=False)
        return [o.outputs[0].text.strip() if o.outputs else "" for o in outputs]


class TransformersBackend(BaseLLMBackend):
    """Backend PyTorch/Transformers Offline tùy chọn (DEV_LLM_BACKEND=transformers) để chạy LLM thật trên Windows."""

    backend_name = "transformers"

    def __init__(self, cfg: dict[str, Any]) -> None:
        from pathlib import Path
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_dir = str(cfg["models"]["llm"]["local_dir"])
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        offload_dir = Path("logs/_engine_offload")
        offload_dir.mkdir(parents=True, exist_ok=True)

        dt_key = "dtype" if tuple(int(x) for x in transformers.__version__.split(".")[:2]) >= (4, 56) else "torch_dtype"
        load_kw: dict[str, Any] = {
            dt_key: torch.bfloat16,
            "low_cpu_mem_usage": True,
            "local_files_only": True,
        }
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            free_bytes, _ = torch.cuda.mem_get_info(0)
            free_mib = int(free_bytes // (1024 * 1024))
            budget_mib = max(0, min(2400, free_mib - 900))
            if budget_mib >= 800:
                load_kw["device_map"] = "auto"
                load_kw["max_memory"] = {0: f"{budget_mib}MiB", "cpu": "14GiB"}
                load_kw["offload_folder"] = str(offload_dir)

        self.model = AutoModelForCausalLM.from_pretrained(model_dir, **load_kw).eval()
        self.in_dev = self.model.get_input_embeddings().weight.device

    def render_chat(self, messages: list[dict[str, str]]) -> str:
        try:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

    @torch.no_grad()
    def score_first_token(self, prompts: list[str], candidate_tokens: list[str]) -> list[dict[str, float]]:
        cand_ids = [self.tokenizer.encode(t, add_special_tokens=False)[0] for t in candidate_tokens]
        out: list[dict[str, float]] = []
        for p in prompts:
            enc = self.tokenizer([p], return_tensors="pt").to(self.in_dev)
            try:
                logits = self.model(**enc, use_cache=False, logits_to_keep=1).logits[0, -1, :].float()
            except TypeError:
                logits = self.model(**enc, use_cache=False).logits[0, -1, :].float()
            raw = {tok: float(logits[tid].item()) for tok, tid in zip(candidate_tokens, cand_ids)}
            out.append(_softmax_dict(raw))
        return out

    @torch.no_grad()
    def generate_text(self, prompts: list[str], max_tokens: int = 180, temperature: float = 0.0) -> list[str]:
        out: list[str] = []
        for p in prompts:
            enc = self.tokenizer([p], return_tensors="pt").to(self.in_dev)
            gen = self.model.generate(
                **enc,
                max_new_tokens=max_tokens,
                do_sample=temperature > 0.0,
                pad_token_id=self.tokenizer.eos_token_id,
            )
            new_toks = gen[0][enc["input_ids"].shape[1] :]
            out.append(self.tokenizer.decode(new_toks, skip_special_tokens=True).strip())
        return out


def build_llm_backend(cfg: dict[str, Any], backend_override: str | None = None) -> BaseLLMBackend:
    """Chọn backend LLM theo ENV_MODE / DEV_LLM_BACKEND mà không sửa configs/config.yaml."""
    runtime = cfg.get("runtime", {})
    req = (backend_override or os.getenv("DEV_LLM_BACKEND") or runtime.get("llm_backend") or "vllm").lower()
    if req == "mock":
        return MockLLMBackend(mode="confident")
    if req == "transformers":
        return TransformersBackend(cfg)
    return VLLMBackend(cfg)


# ============================================================================
# ĐỘNG CƠ SUY LUẬN HAI TỐC ĐỘ CHÍNH THỨC (TwoSpeedEngine)
# ============================================================================
class TwoSpeedEngine:
    """Động cơ Hai Tốc Độ: Fast-Path Logprobs (4 lượt / Binary) + Cổng Tự Tin Kép + Deep-Path (SymPy / 2-Hop Semantic Guard)."""

    def __init__(
        self,
        cfg: dict[str, Any],
        retriever: Any,
        backend: BaseLLMBackend | None = None,
    ) -> None:
        self.cfg = cfg
        self.retriever = retriever
        self.backend = backend or build_llm_backend(cfg)

        inf = cfg.get("routing") or cfg.get("inference") or {}
        self.conf_threshold = float(inf.get("fast_path_confidence_threshold", 0.88))
        self.rerank_min_score = float(inf.get("rerank_min_score", 0.65))
        self.rerank_min_score_with_0b = float(inf.get("rerank_min_score_with_0b", 0.55))
        self.rerank_min_margin = float(inf.get("rerank_min_margin", 0.10))
        self.semantic_guard_cosine = float(inf.get("semantic_guard_cosine", 0.985))
        self.deep_max_tokens = int(inf.get("deep_path_max_tokens", 180))
        self.sandbox_timeout = float(inf.get("sandbox_timeout_sec", 2.0))
        self.deep_word_budget = int(cfg.get("retrieval", {}).get("deep_word_budget", 2200))

    # ------------------------------------------------------------------
    # XÂY DỰNG 4 PROMPT CHUẨN (BOOK-OVER-WORLD 2006 + KHÔNG PHỦ ĐỊNH KÉP)
    # ------------------------------------------------------------------
    def _build_prompt1_single_choice(
        self,
        context_text: str,
        stem: str,
        ordered_opts: list[tuple[str, str]],
    ) -> str:
        """Prompt 1: CHỈ dùng cho single_choice khi is_negation == False (Prefix cố định tối ưu KV Cache)."""
        opts_block = "\n".join(f"{lbl}. {txt}" for lbl, txt in ordered_opts)
        msgs = [
            {
                "role": "system",
                "content": (
                    SYSTEM_BOOK_RULE
                    + "\n3. Chỉ xuất ra DUY NHẤT 1 chữ cái: A, B, C hoặc D. Không giải thích, không thêm dấu câu."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"TÀI LIỆU THAM KHẢO:\n{context_text}\n\n"
                    f"CÂU HỎI:\n{stem}\n\n"
                    f"CÁC PHƯƠNG ÁN:\n{opts_block}\n\n"
                    "Đáp án đúng nhất (chỉ ghi 1 chữ cái A, B, C hoặc D):"
                ),
            },
        ]
        return self.backend.render_chat(msgs)

    def _build_prompt2_binary_yn(
        self,
        context_text: str,
        stem: str,
        single_statement: str,
    ) -> str:
        """Prompt 2: Nhị phân Y/N — TUYỆT ĐỐI KHÔNG chèn cảnh báo phủ định (đảo chiều 1 lần ở Python)."""
        msgs = [
            {
                "role": "system",
                "content": (
                    SYSTEM_BOOK_RULE
                    + "\n3. Đối chiếu trực tiếp MỆNH ĐỀ CẦN KIỂM TRA với TÀI LIỆU THAM KHẢO. "
                    "Chỉ trả lời DUY NHẤT 1 ký tự ASCII: Y (nếu phát biểu ĐÚNG theo giáo trình 2006) "
                    "hoặc N (nếu SAI). Không thêm bất kỳ chữ hay dấu câu nào khác."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"TÀI LIỆU THAM KHẢO:\n{context_text}\n\n"
                    f"NGỮ CẢNH CÂU HỎI:\n{stem}\n\n"
                    'Phát biểu sau có ĐÚNG theo giáo trình Hoàng Minh Sơn (2006) không? Chỉ trả lời Y hoặc N.\n'
                    f'MỆNH ĐỀ CẦN KIỂM TRA: "{single_statement}"\n\n'
                    "Phán đoán (chỉ ghi 1 ký tự Y hoặc N):"
                ),
            },
        ]
        return self.backend.render_chat(msgs)

    def _build_prompt3_calculation(
        self,
        context_text: str,
        stem: str,
        options: dict[str, str],
        candidate_formulas: list[str],
    ) -> str:
        """Prompt 3: Trích tham số gọi hàm trong formulas_catalog.py hoặc sinh code Python SymPy."""
        summary = get_formulas_summary(candidate_formulas if candidate_formulas else None)
        opts_block = ""
        if options:
            opts_block = "\nCÁC PHƯƠNG ÁN:\n" + "\n".join(f"{k}. {v}" for k, v in options.items())
        msgs = [
            {
                "role": "system",
                "content": (
                    "Bạn là kỹ sư tính toán mạng truyền thông công nghiệp. Trích xuất chính xác các đại lượng từ đề bài "
                    "và xuất JSON hợp lệ để gọi đúng hàm trong DANH SÁCH HÀM CÔNG THỨC hoặc viết code Python ngắn (chỉ dùng `math`/`sympy`).\n"
                    "QUY TẮC BẮT BUỘC:\n"
                    "1. Chỉ dùng công thức và hằng số theo giáo trình Hoàng Minh Sơn (2006) trong TÀI LIỆU THAM KHẢO.\n"
                    "2. Chú ý đổi đồng nhất đơn vị (kbit/s = 1000 bit/s, Mbit/s = 10^6 bit/s, 1 byte = 8 bit, khung UART PROFIBUS = 11 bit/byte).\n"
                    '3. Xuất DUY NHẤT 1 đối tượng JSON gồm: `"formula_id"` (tên hàm hoặc `"custom_python"`), '
                    '`"args"` (từ điển tham số) hoặc `"python_code"` (chỉ dùng `math`/`sympy` và `print(result)`).'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"TÀI LIỆU THAM KHẢO:\n{context_text}\n\n"
                    f"DANH SÁCH HÀM CÔNG THỨC CÓ SẴN:\n{summary}\n\n"
                    f"BÀI TOÁN CẦN TÍNH:\n{stem}{opts_block}\n\n"
                    "Xuất JSON:"
                ),
            },
        ]
        return self.backend.render_chat(msgs)

    def _build_prompt_hop2_query(self, stem: str, top2_labels: list[str], options: dict[str, str]) -> str:
        """Sinh truy vấn bổ sung cực ngắn (Hop 2) nhắm thực thể phân biệt Top-2 phương án đang tranh chấp."""
        pair_txt = "\n".join(f"- {lbl}: {options.get(lbl, '')}" for lbl in top2_labels if lbl in options)
        msgs = [
            {
                "role": "system",
                "content": (
                    "Bạn là trợ lý tìm kiếm giáo trình kỹ thuật. Hãy viết DUY NHẤT 1 câu truy vấn ngắn (8–18 từ tiếng Việt) "
                    "nhắm đích danh thông số/khái niệm phân biệt 2 phương án đang tranh chấp. Không giải thích."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"CÂU HỎI GỐC: {stem}\n"
                    f"HAI PHƯƠNG ÁN ĐANG TRANH CHẤP:\n{pair_txt}\n\n"
                    "Truy vấn bổ sung Hop 2 (1 dòng ngắn):"
                ),
            },
        ]
        return self.backend.render_chat(msgs)

    def _build_prompt4_deep_reasoning(
        self,
        context_text: str,
        stem: str,
        options: dict[str, str],
        question_type: str,
        is_negation: bool,
    ) -> str:
        """Prompt 4: Phân tích loại trừ ngắn gọn (<= 180 tokens) và chốt dòng KET_LUAN: [...]."""
        neg_note = (
            "\nCẢNH BÁO PHỦ ĐỊNH: Đề bài yêu cầu tìm phát biểu KHÔNG ĐÚNG / SAI / NGOẠI TRỪ. "
            "Hãy đối chiếu từng phương án với giáo trình và chọn phương án MÂU THUẪN với sách."
            if is_negation
            else ""
        )
        opts_block = ""
        if options:
            opts_block = "\nCÁC PHƯƠNG ÁN:\n" + "\n".join(f"{k}. {v}" for k, v in options.items())

        if (not options) and question_type in ("single_choice", "multi_choice"):
            fmt_hint = "KET_LUAN: <câu trả lời trực tiếp, ngắn gọn và chính xác theo giáo trình>"
        else:
            fmt_hint = {
                "single_choice": "KET_LUAN: X (với X là 1 chữ cái A, B, C hoặc D)",
                "multi_choice": "KET_LUAN: A, C (liệt kê các chữ cái đúng, cách nhau dấu phẩy)",
                "true_false": "KET_LUAN: Đúng hoặc KET_LUAN: Sai",
                "calculation": "KET_LUAN: <giá trị hoặc chữ cái A/B/C/D>",
            }.get(question_type, "KET_LUAN: <đáp án>")

        msgs = [
            {
                "role": "system",
                "content": (
                    SYSTEM_BOOK_RULE
                    + neg_note
                    + "\n3. Phân tích thật ngắn gọn từng phương án theo TÀI LIỆU THAM KHẢO (tối đa 4–5 dòng), "
                    f"dòng cuối cùng BẮT BUỘC ghi đúng mẫu: {fmt_hint}"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"TÀI LIỆU THAM KHẢO (ĐÃ MỞ RỘNG TIỂU MỤC CHA):\n{context_text}\n\n"
                    f"DẠNG CÂU HỎI: {question_type}\n"
                    f"CÂU HỎI:\n{stem}{opts_block}\n\n"
                    "Phân tích ngắn và dòng KET_LUAN:"
                ),
            },
        ]
        return self.backend.render_chat(msgs)

    # ------------------------------------------------------------------
    # CỔNG TỰ TIN KÉP (ENHANCED CONFIDENCE GATE — 3 ĐIỀU KIỆN ĐỒNG THỜI)
    # ------------------------------------------------------------------
    def _evaluate_confidence_gate(
        self,
        question_type: str,
        mean_prob: float,
        agreement: int,
        expected_agreement: int,
        retrieval_res: dict[str, Any],
        is_negation: bool,
    ) -> tuple[bool, list[str]]:
        reasons: list[str] = []

        # Điều kiện 1: Loại câu hỏi
        if question_type == "calculation":
            reasons.append("calculation_requires_sympy")

        # Điều kiện 2: Đồng thuận & Xác suất LLM
        if agreement < expected_agreement:
            reasons.append(f"agreement={agreement}/{expected_agreement}")
        if mean_prob < self.conf_threshold:
            reasons.append(f"mean_prob={mean_prob:.3f}<{self.conf_threshold}")

        # Điều kiện 3: Chất lượng bằng chứng Reranker (chống LLM tự tin bịa khi thiếu bằng chứng)
        top1 = float(retrieval_res.get("top1_rerank_score", 0.0))
        margin = float(retrieval_res.get("rerank_margin", 0.0))
        has_0b = bool(retrieval_res.get("has_0b_injection", False))
        min_top1 = self.rerank_min_score_with_0b if has_0b else self.rerank_min_score

        if top1 < min_top1:
            reasons.append(f"top1_rerank={top1:.3f}<{min_top1}")
        # Khi top1 chưa bão hòa (>=0.92) và chưa có 0B, yêu cầu thêm rerank_margin >= 0.10
        if (not has_0b) and (top1 < 0.92) and (margin < self.rerank_min_margin):
            reasons.append(f"rerank_margin={margin:.3f}<{self.rerank_min_margin}")

        # Nếu là câu phủ định mà xác suất chưa thật dứt khoát, giữ cẩn trọng hơn
        if is_negation and mean_prob < max(self.conf_threshold, 0.90):
            reasons.append("negation_extra_guard")

        return (len(reasons) == 0), reasons

    # ------------------------------------------------------------------
    # NHỊP 2: LUỒNG NHANH (FAST-PATH LOGPROBS 4 LƯỢT XOAY VÒNG / NHỊ PHÂN Y/N)
    # ------------------------------------------------------------------
    def run_fast_path(
        self,
        stem: str,
        options: dict[str, str],
        route_info: dict[str, Any],
        retrieval_res: dict[str, Any],
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        q_type = route_info["question_type"]
        is_negation = bool(route_info["is_negation"])
        ctx = retrieval_res.get("context_text", "")
        opt_items = [(k, options[k]) for k in sorted(options.keys())]

        # Nếu là calculation hoặc không có phương án (câu tra cứu mở Stem-Only Shift+Enter)
        if q_type == "calculation":
            return {
                "answer": None,
                "probs": {},
                "mean_prob": 0.0,
                "agreement": 0,
                "expected_agreement": 4,
                "gate_passed": False,
                "gate_reasons": ["calculation_requires_sympy"],
                "status": "YELLOW_VERIFYING",
                "top2_labels": [k for k, _ in opt_items[:2]],
                "fast_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        # TRƯỜNG HỢP 1: single_choice KHÔNG phủ định có đúng 2–4 phương án -> Xoay vòng R lượt triệt tiêu Position Bias
        if q_type == "single_choice" and (not is_negation) and 2 <= len(opt_items) <= 4:
            n_opts = len(opt_items)
            disp_labels = ["A", "B", "C", "D"][:n_opts]
            orig_labels = [k for k, _ in opt_items]
            orig_texts = [v for _, v in opt_items]

            prompts: list[str] = []
            for r in range(n_opts):
                rotated = [(disp_labels[k], orig_texts[(k + r) % n_opts]) for k in range(n_opts)]
                prompts.append(self._build_prompt1_single_choice(ctx, stem, rotated))

            batch_probs = self.backend.score_first_token(prompts, disp_labels)

            # Ánh xạ ngược m = (k + r) mod n_opts
            agg = np.zeros(n_opts, dtype=np.float64)
            votes: list[int] = []
            for r, p_map in enumerate(batch_probs):
                round_vec = [float(p_map.get(disp_labels[k], 0.0)) for k in range(n_opts)]
                best_k = int(np.argmax(round_vec))
                votes.append((best_k + r) % n_opts)
                for m in range(n_opts):
                    k = (m - r) % n_opts
                    agg[m] += round_vec[k] / float(n_opts)

            best_m = int(np.argmax(agg))
            mean_prob = float(agg[best_m])
            agreement = sum(1 for v in votes if v == best_m)
            order_idx = list(np.argsort(-agg))
            top2_labels = [orig_labels[i] for i in order_idx[:2]]
            prob_dict = {orig_labels[i]: round(float(agg[i]), 4) for i in range(n_opts)}
            answer = orig_labels[best_m]

            gate_ok, gate_reasons = self._evaluate_confidence_gate(
                q_type, mean_prob, agreement, n_opts, retrieval_res, is_negation=False
            )
            return {
                "answer": answer,
                "probs": prob_dict,
                "mean_prob": round(mean_prob, 4),
                "agreement": agreement,
                "expected_agreement": n_opts,
                "gate_passed": gate_ok,
                "gate_reasons": gate_reasons,
                "status": "GREEN_LOCK" if gate_ok else "YELLOW_VERIFYING",
                "top2_labels": top2_labels,
                "fast_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        # TRƯỜNG HỢP 2: Batch nhị phân Y/N cho multi_choice, true_false, và single_choice PHỦ ĐỊNH (chống Double Negation)
        if q_type == "true_false" and (len(opt_items) < 2 or set(v.lower() for _, v in opt_items).issubset({"đúng", "sai", "true", "false"})):
            prompt_tf = self._build_prompt2_binary_yn(ctx, stem, stem)
            res_tf = self.backend.score_first_token([prompt_tf], ["Y", "N"])[0]
            p_yes = float(res_tf.get("Y", 0.5))
            p_no = float(res_tf.get("N", 0.5))
            answer = "Đúng" if p_yes >= p_no else "Sai"
            mean_prob = max(p_yes, p_no)
            gate_ok, gate_reasons = self._evaluate_confidence_gate(
                "true_false", mean_prob, 1, 1, retrieval_res, is_negation=False
            )
            return {
                "answer": answer,
                "probs": {"Đúng": round(p_yes, 4), "Sai": round(p_no, 4)},
                "mean_prob": round(mean_prob, 4),
                "agreement": 1,
                "expected_agreement": 1,
                "gate_passed": gate_ok,
                "gate_reasons": gate_reasons,
                "status": "GREEN_LOCK" if gate_ok else "YELLOW_VERIFYING",
                "top2_labels": ["Đúng", "Sai"],
                "fast_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        if opt_items:
            prompts = [self._build_prompt2_binary_yn(ctx, stem, txt) for _, txt in opt_items]
            yn_list = self.backend.score_first_token(prompts, ["Y", "N"])
            p_true_map = {lbl: float(yn.get("Y", 0.5)) for (lbl, _), yn in zip(opt_items, yn_list)}

            if q_type == "single_choice" and is_negation:
                # Đảo chiều DUY NHẤT 1 lần ở tầng Python: chọn phương án có P(Sai_i) = 1 - P(Đúng_i) lớn nhất
                p_false_map = {lbl: 1.0 - pt for lbl, pt in p_true_map.items()}
                ranked = sorted(p_false_map.items(), key=lambda x: (-x[1], x[0]))
                best_lbl, best_p_false = ranked[0]
                second_p_false = ranked[1][1] if len(ranked) > 1 else 0.0
                # Chỉ đồng thuận hoàn toàn khi duy nhất 1 phương án rõ ràng sai và các phương án khác nghiêng về Đúng
                distinct_ok = (best_p_false > 0.5) and (second_p_false < 0.45)
                agreement = len(opt_items) if distinct_ok else max(1, len(opt_items) - 1)
                mean_prob = best_p_false
                prob_dict = {lbl: round(val, 4) for lbl, val in p_false_map.items()}
                top2_labels = [lbl for lbl, _ in ranked[:2]]
                answer = best_lbl
            else:
                # multi_choice (đảo chiều 1 lần ở Python nếu is_negation == True)
                target_map = {lbl: (1.0 - pt if is_negation else pt) for lbl, pt in p_true_map.items()}
                picked = [lbl for lbl, val in target_map.items() if val > 0.5]
                if not picked:
                    best_lbl = max(target_map.items(), key=lambda x: x[1])[0]
                    picked = [best_lbl]
                answer = ", ".join(sorted(picked))
                # Độ tự tin là mức chắc chắn tối thiểu max(p, 1-p) trên tất cả các phát biểu
                margins = [max(v, 1.0 - v) for v in target_map.values()]
                mean_prob = float(min(margins)) if margins else 0.0
                agreement = len(opt_items) if mean_prob >= self.conf_threshold else max(1, len(opt_items) - 1)
                prob_dict = {lbl: round(val, 4) for lbl, val in target_map.items()}
                top2_labels = [lbl for lbl, _ in sorted(target_map.items(), key=lambda x: -x[1])[:2]]

            gate_ok, gate_reasons = self._evaluate_confidence_gate(
                q_type, mean_prob, agreement, len(opt_items), retrieval_res, is_negation=is_negation
            )
            return {
                "answer": answer,
                "probs": prob_dict,
                "mean_prob": round(mean_prob, 4),
                "agreement": agreement,
                "expected_agreement": len(opt_items),
                "gate_passed": gate_ok,
                "gate_reasons": gate_reasons,
                "status": "GREEN_LOCK" if gate_ok else "YELLOW_VERIFYING",
                "top2_labels": top2_labels,
                "fast_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        # Câu mở không có phương án (Stem-Only Lookup Shift+Enter) -> chuyển nhanh sang Deep-Path tóm tắt ngắn
        return {
            "answer": None,
            "probs": {},
            "mean_prob": 0.0,
            "agreement": 0,
            "expected_agreement": 1,
            "gate_passed": False,
            "gate_reasons": ["open_stem_lookup"],
            "status": "YELLOW_VERIFYING",
            "top2_labels": [],
            "fast_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    # ------------------------------------------------------------------
    # NHỊP 3: LUỒNG SÂU (DEEP-PATH: CALCULATION SYMPY/SANDBOX HOẶC 2-HOP + SEMANTIC GUARD)
    # ------------------------------------------------------------------
    def _run_deep_calculation(
        self,
        stem: str,
        options: dict[str, str],
        route_info: dict[str, Any],
        retrieval_res: dict[str, Any],
    ) -> dict[str, Any]:
        ctx = retrieval_res.get("context_text", "")
        cand_fids = route_info.get("candidate_formulas", [])
        prompt3 = self._build_prompt3_calculation(ctx, stem, options, cand_fids)
        raw_out = self.backend.generate_text([prompt3], max_tokens=self.deep_max_tokens, temperature=0.0)[0]
        parsed = _extract_json_object(raw_out)

        trace: dict[str, Any] = {"raw_llm_json": raw_out, "parsed": parsed}
        if not parsed:
            return {
                "answer": None,
                "raw_output": raw_out,
                "reasoning": f"Không trích xuất được JSON công thức hợp lệ từ LLM:\n{raw_out}",
                "calc_trace": trace,
                "status": "NEEDS_HUMAN_REVIEW",
            }

        formula_id = str(parsed.get("formula_id") or "").strip()
        computed_val: float | str | None = None
        computed_unit = ""

        if formula_id in FORMULAS_CATALOG:
            call_args = dict(parsed.get("args") or {})
            if formula_id == "calc_modbus_rtu_t35_t15" and "target" not in call_args:
                low_s = stem.lower().replace(",", ".")
                if ("1.5" in low_s or "t15" in low_s) and ("3.5" not in low_s and "t35" not in low_s):
                    call_args["target"] = "t15"
            exec_res = execute_formula(formula_id, call_args)
            trace["catalog_exec"] = exec_res
            if exec_res["ok"] and exec_res["result"] is not None:
                computed_val = exec_res["result"].get("value")
                computed_unit = str(exec_res["result"].get("unit") or "")
            else:
                return {
                    "answer": None,
                    "raw_output": raw_out,
                    "reasoning": f"Lỗi gọi công thức {formula_id}: {exec_res.get('error')}",
                    "calc_trace": trace,
                    "status": "NEEDS_HUMAN_REVIEW",
                }
        elif formula_id == "custom_python" and parsed.get("python_code"):
            raw_py = str(parsed["python_code"]).strip()
            m_f = re.search(r"^```(?:python|py)?[^\n]*\n(.*?)\n?```\s*$", raw_py, re.DOTALL | re.IGNORECASE)
            clean_py = m_f.group(1) if m_f else raw_py
            sb_res = safe_exec_python(clean_py, timeout_sec=self.sandbox_timeout)
            trace["sandbox_exec"] = sb_res
            if sb_res["ok"] and sb_res["output"]:
                computed_val, computed_unit = _parse_first_number_from_output(str(sb_res["output"]))
            else:
                return {
                    "answer": None,
                    "raw_output": raw_out,
                    "reasoning": f"Sandbox Python báo lỗi: {sb_res.get('error')}",
                    "calc_trace": trace,
                    "status": "NEEDS_HUMAN_REVIEW",
                }
        else:
            return {
                "answer": None,
                "raw_output": raw_out,
                "reasoning": f"formula_id không hợp lệ: '{formula_id}'",
                "calc_trace": trace,
                "status": "NEEDS_HUMAN_REVIEW",
            }

        if computed_val is None:
            return {
                "answer": None,
                "raw_output": raw_out,
                "reasoning": "Không đọc được giá trị tính toán từ kết quả SymPy/Sandbox.",
                "calc_trace": trace,
                "status": "NEEDS_HUMAN_REVIEW",
            }

        # Nếu có A/B/C/D -> đối chiếu theo sai số tương đối <= 1%
        val_display = f"{computed_val:.4g}" if isinstance(computed_val, float) else str(computed_val)
        unit_suffix = f" {computed_unit}" if computed_unit and computed_unit != "bits_str" else ""

        if options:
            match = match_numeric_to_options(computed_val, options, computed_unit=computed_unit, rel_tol=0.01, stem_hint=stem)
            trace["option_match"] = match
            if match["matched"] and match["label"]:
                ans = match["label"]
                reason = (
                    f"Tính bằng {formula_id}: {val_display}{unit_suffix} "
                    f"-> khớp phương án {ans} ({options[ans]}, sai số tương đối {match['rel_error']*100:.2f}%).\n"
                    f"KET_LUAN: {ans}"
                )
                return {
                    "answer": ans,
                    "raw_output": reason,
                    "reasoning": reason,
                    "calc_trace": trace,
                    "status": "DEEP_CONFIRMED",
                }
            # Không khớp sai số <= 1% với bất kỳ phương án nào -> trả NEEDS_HUMAN_REVIEW (cấm đoán mò!)
            return {
                "answer": None,
                "raw_output": f"{val_display}{unit_suffix}",
                "reasoning": (
                    f"Kết quả SymPy ({formula_id}) = {val_display}{unit_suffix}, "
                    f"nhưng lệch > 1% so với tất cả phương án A/B/C/D (sai số nhỏ nhất: {match['rel_error']}). "
                    "Đề nghị kiểm chứng tay!"
                ),
                "calc_trace": trace,
                "status": "NEEDS_HUMAN_REVIEW",
            }

        ans_str = f"{val_display}{unit_suffix}".strip()
        return {
            "answer": ans_str,
            "raw_output": f"KET_LUAN: {ans_str}",
            "reasoning": f"Kết quả tính xác định bằng {formula_id}: {ans_str}\nKET_LUAN: {ans_str}",
            "calc_trace": trace,
            "status": "DEEP_CONFIRMED",
        }

    def _run_deep_theory_2hop(
        self,
        stem: str,
        options: dict[str, str],
        route_info: dict[str, Any],
        retrieval_res: dict[str, Any],
        fast_res: dict[str, Any],
    ) -> dict[str, Any]:
        # 1. Mở rộng Small-to-Big từ parent_sections.json
        chunks = retrieval_res.get("chunks", [])
        parent_ids = [
            c["doc"].get("parent_section_id")
            for c in chunks
            if c.get("doc", {}).get("parent_section_id")
        ]
        parent_ctx = ""
        if self.retriever is not None and parent_ids:
            parent_ctx = self.retriever.get_parent_context(parent_ids, word_budget=self.deep_word_budget)
        base_ctx = parent_ctx if parent_ctx else retrieval_res.get("context_text", "")

        # 2. Sinh truy vấn Hop 2 + Chốt chặn Semantic Guard (cosine >= 0.985 thì ngắt)
        hop2_used = False
        hop2_query = ""
        hop2_cosine: float | None = None
        extra_blocks: list[str] = []

        top2 = fast_res.get("top2_labels") or []
        q_emb1 = retrieval_res.get("query_embedding")
        if self.retriever is not None and len(top2) >= 2 and options and q_emb1 is not None:
            p_hop2 = self._build_prompt_hop2_query(stem, top2, options)
            hop2_query = normalize_nfc(
                self.backend.generate_text([p_hop2], max_tokens=36, temperature=0.0)[0]
            )
            if hop2_query:
                q_emb2 = self.retriever.encode_queries([
                    "Instruct: Given a technical question about industrial communication networks "
                    f"in Vietnamese, retrieve relevant passages from the textbook.\nQuery: {hop2_query}"
                ])[0]
                sim = float(torch.dot(q_emb1.float().cpu(), q_emb2.float().cpu()).item())
                hop2_cosine = round(sim, 4)
                if sim < self.semantic_guard_cosine:
                    hop2_used = True
                    res_h2 = self.retriever.retrieve(
                        hop2_query,
                        options=None,
                        use_0b_injection=False,
                        top_k_final=2,
                    )
                    existing_ids = {c["doc"]["chunk_id"] for c in chunks}
                    for c2 in res_h2.get("chunks", []):
                        if c2["doc"]["chunk_id"] not in existing_ids:
                            extra_blocks.append(c2["doc"]["kv_context_text"])

        deep_ctx = base_ctx + ("\n\n[BẰNG CHỨNG BỔ SUNG HOP 2]\n" + "\n\n".join(extra_blocks) if extra_blocks else "")

        # 3. Chạy Prompt 4 (max_tokens = 180)
        prompt4 = self._build_prompt4_deep_reasoning(
            deep_ctx,
            stem,
            options,
            route_info["question_type"],
            bool(route_info["is_negation"]),
        )
        raw_out = self.backend.generate_text([prompt4], max_tokens=self.deep_max_tokens, temperature=0.0)[0]

        # Trích KET_LUAN (StrictValidator ở Ngày 6 sẽ hậu kiểm thêm một vòng nữa)
        m = re.search(r"KET_LUAN\s*[\*`]*\s*:\s*[\*`]*\s*(.+)$", raw_out, re.IGNORECASE | re.MULTILINE)
        extracted = m.group(1).strip(" []().*`\"'") if m else None
        status = "DEEP_CONFIRMED" if extracted else "NEEDS_HUMAN_REVIEW"

        return {
            "answer": extracted,
            "raw_output": raw_out,
            "reasoning": raw_out,
            "hop2_used": hop2_used,
            "hop2_query": hop2_query,
            "hop2_cosine": hop2_cosine,
            "status": status,
        }

    def run_deep_path(
        self,
        stem: str,
        options: dict[str, str],
        route_info: dict[str, Any],
        retrieval_res: dict[str, Any],
        fast_res: dict[str, Any],
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if route_info["question_type"] == "calculation":
            res = self._run_deep_calculation(stem, options, route_info, retrieval_res)
            res.setdefault("hop2_used", False)
            res.setdefault("hop2_cosine", None)
        else:
            res = self._run_deep_theory_2hop(stem, options, route_info, retrieval_res, fast_res)
        res["deep_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return res

    # ------------------------------------------------------------------
    # TRÍCH DẪN NGUỒN (CITATIONS) & ĐƯỜNG ỐNG ĐẦU-CUỐI (SOLVE + WARMUP)
    # ------------------------------------------------------------------
    @staticmethod
    def build_citations(retrieval_res: dict[str, Any]) -> list[dict[str, Any]]:
        cites: list[dict[str, Any]] = []
        for item in retrieval_res.get("chunks", []):
            doc = item["doc"]
            cites.append(
                {
                    "chunk_id": doc.get("chunk_id"),
                    "chunk_type": doc.get("chunk_type"),
                    "chapter": doc.get("chapter"),
                    "section_title": doc.get("section_title") or doc.get("chapter_title"),
                    "page_start": doc.get("page_start"),
                    "page_end": doc.get("page_end"),
                    "rerank_score": round(float(item.get("rerank_score", 0.0)), 4),
                    "snippet": str(doc.get("kv_context_text", ""))[:320],
                }
            )
        return cites

    def solve(
        self,
        stem: str,
        options: list[str] | dict[str, str] | None = None,
        *,
        explicit_type: str | None = None,
        use_rag: bool = True,
        retrieval_kwargs: dict[str, Any] | None = None,
        force_deep: bool = False,
        skip_deep: bool = False,
    ) -> dict[str, Any]:
        """Chạy trọn quy trình 3 nhịp (Router -> Retrieval -> Fast-Path -> Deep-Path nếu cần)."""
        t_all = time.perf_counter()
        norm_stem = normalize_nfc(stem)
        route_info = route_question(norm_stem, options=options, explicit_type=explicit_type)
        opts_norm: dict[str, str] = route_info["options_normalized"]

        # Nhịp 1: Truy xuất (hoặc bỏ qua nếu đo mốc E1 No-RAG)
        if use_rag and self.retriever is not None:
            ret_res = self.retriever.retrieve(norm_stem, opts_norm, **(retrieval_kwargs or {}))
        else:
            ret_res = {
                "context_text": "(Không cung cấp tài liệu tham khảo — Chế độ E1 No-RAG.)",
                "chunks": [],
                "top1_rerank_score": 0.0,
                "rerank_margin": 0.0,
                "has_0b_injection": False,
                "injected_0b_ids": [],
                "query_embedding": None,
                "telemetry": {"embed_ms": 0.0, "bm25_ms": 0.0, "rerank_ms": 0.0, "total_retrieval_ms": 0.0},
            }

        citations = self.build_citations(ret_res)

        # Nhịp 2: Fast-Path
        fast_res = self.run_fast_path(norm_stem, opts_norm, route_info, ret_res)

        # Quyết định có cần sang Nhịp 3 (Deep-Path) không
        need_deep = (force_deep or (not fast_res["gate_passed"])) and (not skip_deep)
        deep_res: dict[str, Any] | None = None
        if need_deep:
            deep_res = self.run_deep_path(norm_stem, opts_norm, route_info, ret_res, fast_res)
            final_answer = deep_res.get("answer")
            final_status = deep_res.get("status", "NEEDS_HUMAN_REVIEW")
            path_used = "deep"
        else:
            final_answer = fast_res.get("answer")
            final_status = fast_res.get("status", "GREEN_LOCK")
            path_used = "fast"

        total_ms = round((time.perf_counter() - t_all) * 1000.0, 1)
        return {
            "answer": final_answer,
            "status": final_status,
            "path_used": path_used,
            "question_type": route_info["question_type"],
            "is_negation": route_info["is_negation"],
            "confidence": fast_res.get("mean_prob", 0.0),
            "agreement": f"{fast_res.get('agreement', 0)}/{fast_res.get('expected_agreement', 0)}",
            "fast_path": fast_res,
            "deep_path": deep_res,
            "citations": citations,
            "injected_0b_ids": ret_res.get("injected_0b_ids", []),
            "telemetry": {
                **ret_res.get("telemetry", {}),
                "route_ms": route_info["route_ms"],
                "fast_ms": fast_res.get("fast_ms", 0.0),
                "deep_ms": deep_res.get("deep_ms", 0.0) if deep_res else 0.0,
                "total_ms": total_ms,
            },
        }

    def warmup(self) -> dict[str, Any]:
        """Khởi động nóng CUDA Graphs & Prefix Cache bằng 2 câu nháp (single_choice 4 lượt + multi_choice nhị phân)."""
        t0 = time.perf_counter()
        w1 = self.solve(
            "Chuẩn truyền dẫn RS-485 sử dụng đường truyền kiểu nào?",
            {"A": "Chênh lệch đối xứng", "B": "Không đối xứng", "C": "Sợi quang", "D": "Vô tuyến"},
            skip_deep=True,
            use_rag=False,
        )
        w2 = self.solve(
            "Chọn tất cả các phát biểu đúng về mạng CAN:",
            {"A": "Hỗ trợ đa chủ", "B": "Dùng cơ chế phân xử bit"},
            explicit_type="multi_choice",
            skip_deep=True,
            use_rag=False,
        )
        return {
            "warmup_ok": True,
            "warmup_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "sample_answers": [w1["answer"], w2["answer"]],
        }