"""src/generation/engine.py — Động cơ Suy luận Hai Tốc Độ (Fast-Path Logprobs + Deep-Path SymPy / 2-Hop Semantic Guard)."""
from __future__ import annotations

import ast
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
    _clean_latex_units,
    _infer_target_unit_from_stem,
    _normalize_decimal_spaces,
    _normalize_vn_thousands,
    _unit_group_of,
    convert_data_units,
    execute_formula,
    get_formulas_summary,
    match_numeric_to_options,
)
from src.generation.formula_dag import try_solve_via_formula_dag
from src.generation.router import route_question
from src.generation.sandbox import safe_exec_python
from src.retrieval.retriever import _truncate_lines_to_words
from src.retrieval.text_norm import from_pretrained_low_commit, normalize_nfc, normalize_query_typos, strip_vi_accents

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
    """Trích xuất đối tượng JSON hợp lệ đầu tiên từ đầu ra LLM (chịu lỗi markdown code fence và backslash LaTeX)."""
    text = (raw or "").strip()
    if not text:
        return None

    def _try_loads(s: str) -> dict[str, Any] | None:
        for candidate in (s, re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", s)):
            try:
                obj = json.loads(candidate)
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
        return None

    m_fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if m_fence:
        parsed_f = _try_loads(m_fence.group(1))
        if parsed_f is not None:
            return parsed_f
    parsed_direct = _try_loads(text)
    if parsed_direct is not None:
        return parsed_direct
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return _try_loads(text[start : end + 1])
    return None


def _parse_first_number_from_output(output: str) -> tuple[float | list[float] | str | None, str]:
    """Lấy số thực, danh sách nhiều số (vd: [256, 60]), phân số SymPy (vd: 5/6) hoặc chuỗi bit từ dòng cuối stdout của Sandbox."""
    lines = [ln.strip() for ln in (output or "").splitlines() if ln.strip()]
    if not lines:
        return None, ""
    last = lines[-1]
    # Chuỗi bit thuần (ví dụ dư CRC "100" hoặc "1011")
    if re.fullmatch(r"[01]{3,32}", last):
        return last, "bits_str"
    # Danh sách/tuple >= 2 số theo thứ tự (vd "[256, 60.0]", "(256, 60)", "256, 60", "256 thiết bị và 60 Ω")
    m_seq = re.fullmatch(
        r"[\[\(]\s*(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)+)\s*[\]\)]",
        last,
        re.IGNORECASE,
    )
    if m_seq:
        vals = [float(x.strip()) for x in m_seq.group(1).split(",") if x.strip()]
        if len(vals) >= 2:
            return vals, ""
    if re.fullmatch(r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?:\s+-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)+", last, re.IGNORECASE):
        vals = [float(x) for x in last.split()]
        if len(vals) >= 2:
            return vals, ""
    # Chỉ chuyển dấu phẩy thập phân (vd "4,95" -> "4.95"), giữ nguyên ", " phân tách 2 giá trị (vd "256, 60")
    last_dec = re.sub(r"(?<=\d),(?=\d)", ".", last)
    if not re.search(r"-?\d+(?:\.\d+)?\s*/\s*\d+(?:\.\d+)?", last_dec):
        all_nums = re.findall(r"-?\d+(?:\.\d+)?(?:e[+-]?\d+)?", last_dec, re.IGNORECASE)
        if len(all_nums) >= 2:
            return [float(x) for x in all_nums], ""
    last_dot = last_dec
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
def _truncate_prompt_to_budget(prompt: str, tokenizer: Any, max_input_tokens: int) -> str:
    """Chốt chặn cứng chống tràn max_model_len: giữ nguyên phần đầu System + phần cuối Câu hỏi/Đáp án, cắt bớt phần giữa ngữ cảnh."""
    if not prompt or tokenizer is None or max_input_tokens <= 256:
        return prompt
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    if len(ids) <= max_input_tokens:
        return prompt
    # Bảo toàn trọn vẹn phần đầu (System + Tài sản 0B + Top-1 & tiểu mục cha ưu tiên cao nhất) và phần đuôi (Câu hỏi + A/B/C/D)
    tail_n = max(128, min(480, int(max_input_tokens * 0.28)))
    head_n = max(128, max_input_tokens - tail_n - 16)
    head_txt = tokenizer.decode(ids[:head_n], skip_special_tokens=False)
    tail_txt = tokenizer.decode(ids[-tail_n:], skip_special_tokens=False)
    return head_txt + "\n...[đã rút gọn ngữ cảnh để đảm bảo giới hạn token]...\n" + tail_txt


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
                stmt_m = re.search(
                    r'(?:MỆNH ĐỀ CẦN KIỂM TRA:\s*|(?:Đánh giá|Kiểm tra riêng)\s+phương án\s+[A-F]\s*:\s*)"([^"]+)"',
                    p,
                )
                stmt = (stmt_m.group(1) if stmt_m else p).lower()
                if "sai" in stmt or "không đúng" in stmt or "2500" in stmt or "bit 1 là mức trội" in stmt:
                    out.append({"Y": 0.04, "N": 0.96})
                elif self.mode == "ambiguous":
                    out.append({"Y": 0.56, "N": 0.44})
                else:
                    out.append({"Y": 0.95, "N": 0.05})
            else:
                opt_matches = re.findall(r"^([A-F])\.\s*(.+)$", p, re.MULTILINE)
                ctx_part = p.split("CÂU HỎI:")[0].lower() if "CÂU HỎI:" in p else p.lower()
                best_lbl = candidate_tokens[0] if candidate_tokens else "A"
                best_hits = -1
                for lbl, opt_txt in opt_matches:
                    if lbl not in candidate_tokens:
                        continue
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
        self.max_model_len = int(llm_cfg.get("max_model_len", 8192))
        model_dir = str(llm_cfg["local_dir"])
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)

        llm_kwargs: dict[str, Any] = {
            "model": model_dir,
            "dtype": str(llm_cfg.get("dtype", "bfloat16")),
            "gpu_memory_utilization": float(llm_cfg.get("gpu_memory_utilization", 0.72)),
            "max_model_len": self.max_model_len,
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
        max_in = max(512, self.max_model_len - 64)
        safe_prompts = [_truncate_prompt_to_budget(p, self.tokenizer, max_in) for p in prompts]
        params = self._SamplingParams(
            max_tokens=1,
            temperature=0.0,
            logprobs=self.logprobs_k,
        )
        outputs = self.llm.generate(safe_prompts, params, use_tqdm=False)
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
        max_in = max(512, self.max_model_len - int(max_tokens) - 64)
        safe_prompts = [_truncate_prompt_to_budget(p, self.tokenizer, max_in) for p in prompts]
        params = self._SamplingParams(max_tokens=max_tokens, temperature=temperature)
        outputs = self.llm.generate(safe_prompts, params, use_tqdm=False)
        return [o.outputs[0].text.strip() if o.outputs else "" for o in outputs]


class TransformersBackend(BaseLLMBackend):
    """Backend PyTorch/Transformers Offline tùy chọn (DEV_LLM_BACKEND=transformers) để chạy LLM thật trên Windows."""

    backend_name = "transformers"

    def __init__(self, cfg: dict[str, Any]) -> None:
        from pathlib import Path
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        llm_cfg = cfg["models"]["llm"]
        env_mode = str(cfg.get("runtime", {}).get("env_mode", "local")).lower()
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.max_model_len = int(llm_cfg.get("max_model_len", 4096))
        model_dir = str(llm_cfg["local_dir"])
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        offload_dir = Path("logs/_engine_offload")
        offload_dir.mkdir(parents=True, exist_ok=True)
        self.is_gpu_resident = False

        dt_key = "dtype" if tuple(int(x) for x in transformers.__version__.split(".")[:2]) >= (4, 56) else "torch_dtype"
        load_kw: dict[str, Any] = {
            "low_cpu_mem_usage": True,
            "local_files_only": True,
        }

        use_bnb_local = False
        if env_mode == "local" and torch.cuda.is_available():
            free_bytes, total_bytes = torch.cuda.mem_get_info(0)
            total_gib = total_bytes / (1024.0 ** 3)
            # Chỉ kích hoạt NF4 trong bộ nhớ tạm khi test trên Laptop VRAM <= 10GB (tuyệt đối KHÔNG chạy ở prod/Docker!)
            if total_gib <= 10.5 and os.getenv("LOCAL_DISABLE_BNB_4BIT", "0") != "1":
                try:
                    import bitsandbytes  # noqa: F401
                    from transformers import BitsAndBytesConfig

                    compute_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                    load_kw["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_compute_dtype=compute_dt,
                    )
                    load_kw["device_map"] = {"": 0}
                    use_bnb_local = True
                except Exception:
                    use_bnb_local = False

        if not use_bnb_local:
            load_kw[dt_key] = torch.bfloat16
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
                free_bytes, _ = torch.cuda.mem_get_info(0)
                free_mib = int(free_bytes // (1024 * 1024))
                budget_mib = max(0, min(2300, free_mib - 2900))
                if budget_mib >= 800:
                    load_kw["device_map"] = "auto"
                    load_kw["max_memory"] = {0: f"{budget_mib}MiB", "cpu": "14GiB"}
                    load_kw["offload_folder"] = str(offload_dir)

        self.model = from_pretrained_low_commit(
            AutoModelForCausalLM,
            model_dir,
            low_commit=(env_mode == "local"),
            **load_kw,
        ).eval()
        self.in_dev = self.model.get_input_embeddings().weight.device
        self.is_gpu_resident = use_bnb_local or (str(self.in_dev).startswith("cuda") and not hasattr(self.model, "hf_device_map"))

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
    def _prefill_chunked(
        self,
        ids_1d: list[int],
        pkv: Any = None,
        start_pos: int = 0,
        chunk_size: int = 512,
    ) -> tuple[Any, torch.Tensor | None]:
        """Nạp ngữ cảnh theo khối 512 token qua backbone `self.model.model` (giảm đỉnh VRAM từ +1.7 GB xuống +370 MB, nhanh hơn 2x)."""
        backbone = getattr(self.model, "model", None)
        if backbone is None or not ids_1d:
            return pkv, None
        n = len(ids_1d)
        h_last: torch.Tensor | None = None
        for offset in range(0, n, chunk_size):
            piece = ids_1d[offset : offset + chunk_size]
            inp = torch.tensor([piece], dtype=torch.long, device=self.in_dev)
            pos = torch.arange(
                start_pos + offset, start_pos + offset + len(piece), dtype=torch.long, device=self.in_dev
            ).unsqueeze(0)
            out = backbone(input_ids=inp, position_ids=pos, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            h_last = out.last_hidden_state[:, -1:, :]
            del out, inp, pos
        return pkv, h_last

    @torch.no_grad()
    def _score_batched_logits(self, safe_prompts: list[str]) -> torch.Tensor:
        """Tính last-token logits: Shared-Prefix KV-Cache + Chunked Prefill 512 token + pkv.crop(-extra) (giảm 1.3 GB đỉnh VRAM, nhanh gấp 4x)."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        has_backbone = hasattr(self.model, "model") and hasattr(self.model, "lm_head")

        if self.is_gpu_resident and has_backbone and len(safe_prompts) >= 2:
            ids_list = [self.tokenizer.encode(p, add_special_tokens=False) for p in safe_prompts]
            common_len = 0
            for tup in zip(*ids_list):
                if len(set(tup)) == 1:
                    common_len += 1
                else:
                    break
            common_len = max(0, common_len - 1)
            if common_len >= 64:
                pkv = None
                try:
                    pkv, _ = self._prefill_chunked(ids_list[0][:common_len], pkv=None, start_pos=0, chunk_size=512)
                    if hasattr(pkv, "crop") and hasattr(pkv, "get_seq_length"):
                        rows_c: list[torch.Tensor] = []
                        for ids in ids_list:
                            extra = pkv.get_seq_length() - common_len
                            if extra > 0:
                                pkv.crop(-extra)
                            pkv, h_last = self._prefill_chunked(
                                ids[common_len:], pkv=pkv, start_pos=common_len, chunk_size=512
                            )
                            lg = self.model.lm_head(h_last)[0, 0, :].float().cpu()
                            rows_c.append(lg)
                            del h_last
                        del pkv
                        torch.cuda.empty_cache()
                        return torch.stack(rows_c, dim=0)
                except Exception:
                    pkv = None
                    torch.cuda.empty_cache()

        rows: list[torch.Tensor] = []
        for sp in safe_prompts:
            if self.is_gpu_resident and has_backbone:
                ids = self.tokenizer.encode(sp, add_special_tokens=False)
                pkv_s, h_last = self._prefill_chunked(ids, pkv=None, start_pos=0, chunk_size=512)
                lg = self.model.lm_head(h_last)[0, 0, :].float().cpu()
                rows.append(lg)
                del pkv_s, h_last
            else:
                enc = self.tokenizer([sp], return_tensors="pt").to(self.in_dev)
                try:
                    lg = self.model(**enc, use_cache=False, logits_to_keep=1).logits[0, -1, :].float().cpu()
                except TypeError:
                    lg = self.model(**enc, use_cache=False).logits[0, -1, :].float().cpu()
                rows.append(lg)
                del enc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return torch.stack(rows, dim=0)

    @torch.no_grad()
    def score_first_token(self, prompts: list[str], candidate_tokens: list[str]) -> list[dict[str, float]]:
        cand_ids = [self.tokenizer.encode(t, add_special_tokens=False)[0] for t in candidate_tokens]
        cap = 3100 if self.is_gpu_resident else (self.max_model_len - 64)
        max_in = max(512, min(self.max_model_len - 64, cap))
        safe_prompts = [_truncate_prompt_to_budget(p, self.tokenizer, max_in) for p in prompts]
        logits_batch = self._score_batched_logits(safe_prompts)
        out: list[dict[str, float]] = []
        for i in range(len(safe_prompts)):
            row = logits_batch[i]
            raw = {tok: float(row[tid].item()) for tok, tid in zip(candidate_tokens, cand_ids)}
            out.append(_softmax_dict(raw))
        return out

    @torch.no_grad()
    def generate_text(
        self,
        prompts: list[str],
        max_tokens: int = 180,
        temperature: float = 0.0,
        stop_on_json: bool = False,
        stop_after_open_answer: bool = False,
        json_prefix: str = "",
    ) -> list[str]:
        cap_gen = 2400
        max_in = max(512, min(self.max_model_len - int(max_tokens) - 64, cap_gen))
        max_new = min(int(max_tokens), 160)
        has_backbone = hasattr(self.model, "model") and hasattr(self.model, "lm_head")
        out: list[str] = []
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        stop_ids: set[int] = set()
        for raw_eos in (self.tokenizer.eos_token_id, getattr(self.model.config, "eos_token_id", None)):
            if isinstance(raw_eos, int):
                stop_ids.add(raw_eos)
            elif isinstance(raw_eos, (list, tuple, set)):
                stop_ids.update(int(x) for x in raw_eos if x is not None)
        im_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            stop_ids.add(im_end)

        min_json_toks = 2 if json_prefix else 8
        stop_on_fence = bool(json_prefix and json_prefix.lstrip().startswith("```"))
        for p in prompts:
            safe_p = _truncate_prompt_to_budget(p, self.tokenizer, max_in) + json_prefix
            if self.is_gpu_resident and has_backbone and temperature <= 0.0:
                ids = self.tokenizer.encode(safe_p, add_special_tokens=False)
                pkv, h_last = self._prefill_chunked(ids, pkv=None, start_pos=0, chunk_size=512)
                cur_pos = len(ids)
                gen_ids: list[int] = []
                for _ in range(max_new):
                    if h_last is None:
                        break
                    nxt_id = int(self.model.lm_head(h_last)[0, 0, :].argmax().item())
                    if nxt_id in stop_ids:
                        break
                    gen_ids.append(nxt_id)
                    if stop_on_fence and len(gen_ids) >= 6:
                        cur_body = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
                        # Không cắt sớm khi mới mở đầu ```python; chỉ dừng khi đã có câu lệnh tính toán và gặp fence đóng ```
                        if re.search(r"[=\+\-\*/\(].*\n\s*```\s*$", cur_body, re.DOTALL):
                            break
                    # Dừng sớm ngay khi đã sinh đủ đối tượng JSON hợp lệ (Prompt 3 tính toán) hoặc đã xong 2 dòng KET_LUAN + GIAI_THICH
                    elif stop_on_json and len(gen_ids) >= min_json_toks:
                        tok_piece = self.tokenizer.decode([nxt_id], skip_special_tokens=True)
                        if "}" in tok_piece:
                            cur_txt = json_prefix + self.tokenizer.decode(gen_ids, skip_special_tokens=True)
                            if _extract_json_object(cur_txt) is not None:
                                break
                    elif stop_after_open_answer and len(gen_ids) >= 4:
                        tok_piece = self.tokenizer.decode([nxt_id], skip_special_tokens=True)
                        if "\n" in tok_piece:
                            cur_txt = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
                            m_kl = re.search(r"(?:KET_LUAN|KẾT\s+LUẬN)\s*[\*`]*\s*:\s*(.+)", cur_txt, re.IGNORECASE)
                            if m_kl:
                                after_kl = cur_txt[m_kl.start(1) :]
                                if "\n" in after_kl and len(after_kl.split("\n", 1)[0].strip()) >= 1:
                                    break
                    nxt_t = torch.tensor([[nxt_id]], dtype=torch.long, device=self.in_dev)
                    pos_t = torch.tensor([[cur_pos]], dtype=torch.long, device=self.in_dev)
                    step_out = self.model.model(
                        input_ids=nxt_t, position_ids=pos_t, past_key_values=pkv, use_cache=True
                    )
                    pkv = step_out.past_key_values
                    h_last = step_out.last_hidden_state[:, -1:, :]
                    cur_pos += 1
                    del step_out, nxt_t, pos_t
                decoded_gen = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
                out.append(((json_prefix + decoded_gen) if json_prefix else decoded_gen).strip())
                del pkv, h_last
            else:
                enc = self.tokenizer([safe_p], return_tensors="pt").to(self.in_dev)
                gen_kw: dict[str, Any] = {
                    "max_new_tokens": max_new,
                    "do_sample": temperature > 0.0,
                    "pad_token_id": self.tokenizer.eos_token_id,
                    "use_cache": True,
                }
                try:
                    gen = self.model.generate(**enc, logits_to_keep=1, **gen_kw)
                except TypeError:
                    gen = self.model.generate(**enc, **gen_kw)
                new_toks = gen[0][enc["input_ids"].shape[1] :]
                decoded_gen = self.tokenizer.decode(new_toks, skip_special_tokens=True)
                out.append(((json_prefix + decoded_gen) if json_prefix else decoded_gen).strip())
                del enc, gen
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return out


class OllamaBackend(BaseLLMBackend):
    """Backend Ollama cục bộ (DEV_LLM_BACKEND=ollama) — chạy Qwen3-4B 4-bit (~2.5 GB VRAM) trên Laptop 6GB VRAM."""

    backend_name = "ollama"
    _MSGS_PREFIX = "__OLLAMA_MSGS__:"

    def __init__(self, cfg: dict[str, Any]) -> None:
        runtime = cfg.get("runtime", {})
        llm_cfg = cfg.get("models", {}).get("llm", {})
        self.base_url = str(runtime.get("ollama_base_url", "http://127.0.0.1:11434")).rstrip("/")
        self.model = str(runtime.get("ollama_model", "qwen3:4b"))
        self.max_model_len = int(llm_cfg.get("max_model_len", 4096))
        self.timeout = float((cfg.get("routing") or {}).get("request_timeout_sec", 80.0))

    def render_chat(self, messages: list[dict[str, str]]) -> str:
        """Giữ nguyên cấu trúc messages sạch cho Ollama /api/chat — tránh bọc chồng thẻ ChatML <|im_start|>."""
        return self._MSGS_PREFIX + json.dumps(messages, ensure_ascii=False)

    def _build_messages(self, prompt: str) -> list[dict[str, str]]:
        if prompt.startswith(self._MSGS_PREFIX):
            try:
                parsed = json.loads(prompt[len(self._MSGS_PREFIX) :])
                if isinstance(parsed, list) and parsed:
                    return [
                        {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
                        for m in parsed
                        if isinstance(m, dict)
                    ]
            except json.JSONDecodeError:
                pass
        return [
            {"role": "system", "content": "Trả lời chính xác, tuyệt đối tuân thủ định dạng yêu cầu. Không suy nghĩ dài dòng."},
            {"role": "user", "content": prompt},
        ]

    def _call_chat(self, prompt: str, max_tokens: int = 16, temperature: float = 0.0) -> str:
        import urllib.request
        payload = json.dumps(
            {
                "model": self.model,
                "messages": self._build_messages(prompt),
                "stream": False,
                "think": False,
                "options": {
                    "temperature": float(temperature),
                    "num_predict": int(max_tokens),
                    "num_ctx": self.max_model_len,
                },
            },
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        msg = data.get("message") or {}
        content = str(msg.get("content") or data.get("response") or "").strip()
        # Loại bỏ khối <think>...</think> nếu model Ollama vẫn sinh ra
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL | re.IGNORECASE).strip()
        return content

    def score_first_token(self, prompts: list[str], candidate_tokens: list[str]) -> list[dict[str, float]]:
        results: list[dict[str, float]] = []
        cands_up = [c.upper() for c in candidate_tokens]
        alts = "|".join(re.escape(c) for c in cands_up)
        strict_re = re.compile(rf"^(?:đáp\s+án\s*[:\-]?\s*)?[\[\(\*`]*({alts})[\]\)\*`\.\s]*$", re.IGNORECASE)
        loose_re = re.compile(rf"\b({alts})\b", re.IGNORECASE)
        for p in prompts:
            txt = self._call_chat(p, max_tokens=8, temperature=0.0).strip()
            chosen: str | None = None
            strict_match = False
            m_strict = strict_re.fullmatch(txt)
            if m_strict:
                chosen = m_strict.group(1).upper()
                strict_match = True
            else:
                # Phản hồi dài có giải thích -> không gán tự tin >= 0.88 để tránh khóa nhầm GREEN_LOCK
                m_loose = loose_re.search(txt)
                if m_loose:
                    chosen = m_loose.group(1).upper()
            if chosen is not None:
                hi = 0.94 if strict_match else 0.72
                rem = (1.0 - hi) / max(1, len(cands_up) - 1)
                results.append({c: (hi if c == chosen else rem) for c in cands_up})
            else:
                uni = 1.0 / max(1, len(cands_up))
                results.append({c: uni for c in cands_up})
        return results

    def generate_text(self, prompts: list[str], max_tokens: int = 180, temperature: float = 0.0) -> list[str]:
        return [self._call_chat(p, max_tokens=max_tokens, temperature=temperature) for p in prompts]


def build_llm_backend(cfg: dict[str, Any], backend_override: str | None = None) -> BaseLLMBackend:
    """Chọn backend LLM theo ENV_MODE / DEV_LLM_BACKEND mà không sửa configs/config.yaml."""
    runtime = cfg.get("runtime", {})
    req = (backend_override or runtime.get("llm_backend") or os.getenv("DEV_LLM_BACKEND") or "vllm").strip().lower()
    if req == "mock":
        return MockLLMBackend(mode="confident")
    if req == "transformers":
        return TransformersBackend(cfg)
    if req == "ollama":
        return OllamaBackend(cfg)
    return VLLMBackend(cfg)


# ============================================================================
# ĐỘNG CƠ SUY LUẬN HAI TỐC ĐỘ CHÍNH THỨC (TwoSpeedEngine)
# ============================================================================

def _simulate_can_arbitration_0b(stem: str, options: dict[str, str]) -> str:
    """Mô phỏng xác định 0B (< 1 ms) phân xử từng bit CAN (0=trội thắng, 1=lặn thua, DATA RTR=0 thắng REMOTE RTR=1)."""
    full_low = (stem + " " + " ".join(options.values())).lower()
    if "can" not in full_low or not any(k in full_low for k in ("phân xử", "arbitration", "rtr", "mã căn cước", "remote frame")):
        return ""

    pat_station = re.compile(r"(?:trạm|nút|node|station)\s+([A-Z0-9]{1,3})\b", re.IGNORECASE)
    matches = list(pat_station.finditer(stem))
    if len(matches) < 2:
        return ""

    stations: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for idx, m in enumerate(matches):
        name = m.group(1).upper()
        if name in seen_names:
            continue
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(stem)
        seg = stem[start:end]
        # Dừng ở dấu chấm câu hoặc câu hỏi sau cụm định nghĩa trạm cuối
        seg = re.split(r"(?:Thứ\s+tự|Hỏi|Câu\s+hỏi|\?)", seg, maxsplit=1, flags=re.IGNORECASE)[0]
        # Tìm chuỗi bit nhị phân dài nhất (cho phép cách khoảng trắng từng nhóm 3-4 bit)
        bit_runs = [re.sub(r"\s+", "", b) for b in re.findall(r"(?<![0-9])[01](?:[01\s]{3,40}[01])(?![0-9])", seg)]
        bit_runs = [b for b in bit_runs if len(b) >= 4]
        if not bit_runs:
            continue
        bits = max(bit_runs, key=len)
        seg_low = seg.lower()
        is_remote: bool | None = None
        if "remote" in seg_low or "khung yêu cầu" in seg_low:
            is_remote = True
        elif "data" in seg_low or "khung dữ liệu" in seg_low:
            is_remote = False
        stations.append({"name": name, "bits": bits, "is_remote": is_remote})
        seen_names.add(name)

    if len(stations) < 2:
        return ""
    bit_len = len(stations[0]["bits"])
    if any(len(s["bits"]) != bit_len for s in stations):
        return ""

    active = list(stations)
    steps: list[str] = []
    rank = 1
    for b_idx in range(bit_len):
        if len(active) <= 1:
            break
        vals = {s["name"]: s["bits"][b_idx] for s in active}
        if "0" in vals.values() and "1" in vals.values():
            dropped = [s["name"] for s in active if s["bits"][b_idx] == "1"]
            pos_lbl = (
                f"bit cuối (bit thứ {b_idx + 1}/{bit_len}) của mã căn cước"
                if b_idx == bit_len - 1
                else f"bit thứ {b_idx + 1}/{bit_len} của mã căn cước"
            )
            steps.append(f"{'/'.join(dropped)} thua thứ {rank} tại {pos_lbl} (phát 1 lặn, bị 0 trội lấn át)")
            active = [s for s in active if s["bits"][b_idx] == "0"]
            rank += 1

    if len(active) > 1 and all(s["is_remote"] is not None for s in active):
        if any(s["is_remote"] for s in active) and any(not s["is_remote"] for s in active):
            dropped = [s["name"] for s in active if s["is_remote"]]
            steps.append(
                f"{'/'.join(dropped)} thua thứ {rank} tại bit RTR ngay sau mã căn cước (REMOTE FRAME có RTR=1 lặn thua DATA FRAME có RTR=0 trội)"
            )
            active = [s for s in active if not s["is_remote"]]

    if not steps:
        return ""
    winners = "/".join(s["name"] for s in active)
    summary_st = "; ".join(
        f"{s['name']}({'REMOTE,RTR=1' if s['is_remote'] else ('DATA,RTR=0' if s['is_remote'] is False else '?')}, ID={s['bits']})"
        for s in stations
    )
    return (
        "[KIỂM CHỨNG PHÂN XỬ BIT CAN 0B — 0 TRỘI THẮNG 1 LẶN, SO TỪ TRÁI SANG PHẢI TRƯỚC RỒI MỚI TỚI BIT RTR]\n"
        f"- Dữ liệu trạm: {summary_st}.\n"
        f"- Thứ tự rút lui chính xác: {' -> '.join(steps)} -> {winners} thắng cuộc và tiếp tục phát bình thường."
    )


def _compute_modbus_rtu_0b(stem: str, options: dict[str, str]) -> str:
    """Tính xác định 0B (< 1 ms) các ngưỡng t1.5 & t3.5 Modbus RTU cho mọi tốc độ baud xuất hiện trong câu hỏi."""
    full_txt = _clean_latex_units(stem + " " + " ".join(options.values()))
    full_low = full_txt.lower()
    if "modbus" not in full_low or not any(k in full_low for k in ("rtu", "t1.5", "t3.5", "1,5", "3,5", "ngắt quãng", "khoảng lặng")):
        return ""

    m_bpc = re.search(r"(\d+)\s*bit\s*/\s*(?:ký\s*tự|ky\s*tu|byte|char)", full_low)
    bpc = int(m_bpc.group(1)) if m_bpc else 11
    if not (8 <= bpc <= 12):
        bpc = 11

    raw_bauds = re.findall(r"(?<![0-9])(\d{1,3}(?:[\s.,]\d{3})+|\d{3,6})\s*(?:bit\s*/\s*s|bps|baud)\b", full_txt, re.IGNORECASE)
    bauds: list[int] = []
    for rb in raw_bauds:
        cleaned_b = re.sub(r"[\s.,]", "", rb)
        if cleaned_b.isdigit():
            val = int(cleaned_b)
            if 300 <= val <= 1_000_000 and val not in bauds:
                bauds.append(val)
    if not bauds:
        return ""

    lines = [f"[KIỂM CHỨNG XÁC ĐỊNH 0B MODBUS RTU ({bpc} bit/ký tự)]"]
    for b in bauds[:5]:
        t15 = 1.5 * bpc * 1000.0 / float(b)
        t35 = 3.5 * bpc * 1000.0 / float(b)
        lines.append(f"- Ở {b} bit/s: t1.5 = {t15:.2f} ms, t3.5 = {t35:.2f} ms.")
    lines.append(
        "- Quy tắc Modbus RTU: khoảng ngắt giữa 2 byte trong cùng khung > t1.5 là LỖI đứt khung "
        "(tăng tốc độ baud làm t1.5 GIẢM xuống nên lỗi ngắt quãng càng nặng hơn, KHÔNG tự hết); "
        "khoảng lặng giữa 2 bức điện liên tiếp < t3.5 là LỖI không phân tách được ranh giới khung."
    )
    return "\n".join(lines)


def _compute_iec1158_current_0b(stem: str, options: dict[str, str]) -> str:
    """Tính & đối chiếu xác định 0B (< 1 ms) ĐẦY ĐỦ cả Bảng 2.6 (dòng + FDE 9 mA) và Bảng 2.7 (chiều dài cáp IEC 1158-2)."""
    full_txt = _clean_latex_units(stem + " " + " ".join(options.values()))
    full_low = full_txt.lower()
    if not any(k in full_low for k in ("iec 1158-2", "iec 61158-2", "profibus-pa", "mbp")) or "ma" not in full_low:
        return ""

    m_n = re.search(r"(\d+)\s*(?:cảm\s*biến|thiết\s*bị(?:\s*trường)?|trạm)", stem, re.IGNORECASE)
    m_i = re.search(r"(?:mỗi\s*(?:cảm\s*biến|thiết\s*bị|trạm)[^0-9]{0,28})(\d+(?:[.,]\d+)?)\s*ma\b", stem, re.IGNORECASE)
    if not (m_n and m_i):
        return ""
    n_dev = int(m_n.group(1))
    i_dev = float(m_i.group(1).replace(",", "."))
    if n_dev <= 0 or i_dev <= 0:
        return ""
    i_tot = n_dev * i_dev + 9.0

    # Bảng 2.6 & 2.7 (Trang 114-115): (mức Ex, I_max mA, max_dev, L_max_0.8mm2 m, L_max_1.5mm2 m)
    tbl = {
        "I": ("EEx ia/ib IIC", 110, 9, 900, 1000),
        "II": ("EEx ib IIC", 110, 9, 900, 1500),
        "III": ("EEx ib IIB", 250, 22, 400, 500),
        "IV": ("Không Ex", 500, 32, 1900, 1900),
    }

    lines = [
        "[KIỂM CHỨNG ĐA ĐIỀU KIỆN 0B IEC 1158-2 / PROFIBUS-PA (BẢNG 2.6 & BẢNG 2.7)]",
        f"- Điều kiện 1 (Dòng điện, kèm dự trữ FDE 9 mA): {n_dev} × {i_dev:g} + 9 = {i_tot:g} mA.",
        "- Bảng 2.6: Kiểu I (EEx ia/ib IIC, ≤110 mA, ≤9 trạm); Kiểu II (EEx ib IIC, ≤110 mA, ≤9 trạm); "
        "Kiểu III (EEx ib IIB, ≤250 mA, ≤22 trạm); Kiểu IV (Không Ex, ≤500 mA, ≤32 trạm).",
    ]

    # Chỉ đối chiếu điều kiện 2 (chiều dài cáp Bảng 2.7) khi đề bài có nêu tiết diện cáp PA (0,8 hoặc 1,5 mm²)
    m_area = re.search(r"(0[.,]8|1[.,]5)\s*mm", stem, re.IGNORECASE)
    m_len = re.search(r"dài\s+(\d+(?:[.,]\d+)?)\s*m\b", stem, re.IGNORECASE)
    if m_area and m_len:
        area = m_area.group(1).replace(",", ".")
        cap_len = float(m_len.group(1).replace(",", "."))
        idx_l = 3 if area == "0.8" else 4
        lines.append(
            f"- Điều kiện 2 (Chiều dài cáp tiết diện {area} mm², Bảng 2.7): đề yêu cầu dài {cap_len:g} m. "
            f"Giới hạn tối đa ở {area} mm²: Kiểu I = {tbl['I'][idx_l]} m, Kiểu II = {tbl['II'][idx_l]} m, "
            f"Kiểu III = {tbl['III'][idx_l]} m, Kiểu IV = {tbl['IV'][idx_l]} m."
        )
        m_type = re.search(r"kiểu\s+(IV|III|II|I)\b", stem, re.IGNORECASE)
        if m_type:
            t_key = m_type.group(1).upper()
            ex_lbl, i_max, _, l08, l15 = tbl[t_key]
            l_max = l08 if area == "0.8" else l15
            ok_i = i_tot <= i_max
            ok_l = cap_len <= l_max
            verdict = "ĐẠT CẢ 2 ĐIỀU KIỆN" if (ok_i and ok_l) else "KHÔNG ĐẠT (VI PHẠM RÀNG BUỘC)"
            lines.append(
                f"- Kết luận đối chiếu Kiểu {t_key} ({ex_lbl}): dòng {i_tot:g} mA {'<=' if ok_i else '>'} {i_max} mA "
                f"({'ĐẠT' if ok_i else 'KHÔNG ĐẠT'}); chiều dài {cap_len:g} m {'<=' if ok_l else '>'} {l_max} m "
                f"({'ĐẠT' if ok_l else 'KHÔNG ĐẠT'}) => {verdict}."
            )
    return "\n".join(lines)


_CH4_BUS_PREFIX_MAP: list[tuple[str, re.Pattern[str]]] = [
    ("sec_4_1", re.compile(r"\bprofibus(?:\s*[-–]?\s*(?:dp|pa|fms))?\b", re.IGNORECASE)),
    ("sec_4_2", re.compile(r"\bcan(?:\s*2\.0[ab]|\s*open|\s*bus)?\b", re.IGNORECASE)),
    ("sec_4_3", re.compile(r"\bdevicenet\b", re.IGNORECASE)),
    ("sec_4_4", re.compile(r"\bmodbus(?:\s*(?:rtu|ascii|plus|tcp))?\b", re.IGNORECASE)),
    ("sec_4_5", re.compile(r"\binterbus(?:\s*-?s)?\b", re.IGNORECASE)),
    ("sec_4_6", re.compile(r"\bas-?i\b|\bas-?interface\b", re.IGNORECASE)),
    ("sec_4_7", re.compile(r"\bfoundation\s+fieldbus\b|\bff\s*h1\b|\bhse\b", re.IGNORECASE)),
]


def _detect_sole_ch4_bus_prefix(stem: str, options: dict[str, str]) -> str | None:
    """Nếu câu hỏi chỉ nhắc đích danh DUY NHẤT 1 hệ bus Chương 4 -> trả prefix mục tương ứng (vd 'sec_4_5')."""
    txt = stem + " " + " ".join(str(v) for v in (options or {}).values())
    hits = [pref for pref, pat in _CH4_BUS_PREFIX_MAP if pat.search(txt)]
    return hits[0] if len(hits) == 1 else None


def _filter_cross_bus_noise_chunks(chunks: list[dict[str, Any]], sole_prefix: str | None) -> list[dict[str, Any]]:
    """Loại các đoạn lạc từ hệ bus Chương 4 khác khi câu hỏi chỉ hỏi duy nhất 1 hệ bus (giữ tối thiểu >=1 đoạn)."""
    if not sole_prefix or not chunks:
        return chunks
    kept: list[dict[str, Any]] = []
    for c in chunks:
        cid = str((c.get("doc") or {}).get("chunk_id") or "")
        if cid.startswith("sec_4_") and not cid.startswith(sole_prefix):
            continue
        kept.append(c)
    return kept if kept else chunks



_CH4_BUS_PREFIX_MAP: list[tuple[str, re.Pattern[str]]] = [
    ("sec_4_1", re.compile(r"\bprofibus(?:\s*[-–]?\s*(?:dp|pa|fms))?\b", re.IGNORECASE)),
    ("sec_4_2", re.compile(r"\bcan(?:\s*2\.0[ab]|\s*open|\s*bus)?\b", re.IGNORECASE)),
    ("sec_4_3", re.compile(r"\bdevicenet\b", re.IGNORECASE)),
    ("sec_4_4", re.compile(r"\bmodbus(?:\s*(?:rtu|ascii|plus|tcp))?\b", re.IGNORECASE)),
    ("sec_4_5", re.compile(r"\binterbus(?:\s*-?s)?\b", re.IGNORECASE)),
    ("sec_4_6", re.compile(r"\bas-?i\b|\bas-?interface\b", re.IGNORECASE)),
    ("sec_4_7", re.compile(r"\bfoundation\s+fieldbus\b|\bff\s*h1\b|\bhse\b", re.IGNORECASE)),
]


def _detect_sole_ch4_bus_prefix(stem: str, options: dict[str, str]) -> str | None:
    txt = stem + " " + " ".join(str(v) for v in (options or {}).values())
    hits = [pref for pref, pat in _CH4_BUS_PREFIX_MAP if pat.search(txt)]
    return hits[0] if len(hits) == 1 else None


def _filter_cross_bus_noise_chunks(chunks: list[dict[str, Any]], sole_prefix: str | None) -> list[dict[str, Any]]:
    if not sole_prefix or not chunks:
        return chunks
    kept = [
        c for c in chunks
        if not (
            str((c.get("doc") or {}).get("chunk_id") or "").startswith("sec_4_")
            and not str((c.get("doc") or {}).get("chunk_id") or "").startswith(sole_prefix)
        )
    ]
    return kept if kept else chunks


def _infer_unit_from_options(options: dict[str, str]) -> str:
    """Suy ra đơn vị đo phổ biến của các phương án số (mA, kbit/s, ms, V...) để tránh gọi nhầm hàm khác đơn vị."""
    if not options:
        return ""
    counts: dict[str, int] = {}
    for v in options.values():
        m = re.search(
            r"[\-\+]?\d+(?:[.,]\d+)?\s*(Mbit/s|kbit/s|bit/s|mA|kHz|MHz|Hz|µs|us|ms|ns|km|m|s|V|Ω|dB|%)\b",
            str(v),
            re.IGNORECASE,
        )
        if m:
            u = m.group(1)
            counts[u] = counts.get(u, 0) + 1
    if not counts:
        return ""
    best_u, best_c = max(counts.items(), key=lambda x: x[1])
    return best_u if best_c >= max(2, len(options) // 2) else ""


def _build_0b_deterministic_notes(stem: str, options: dict[str, str]) -> str:
    """Tổng hợp các kiểm chứng xác định 0B (< 1 ms, tổng quát) cho câu suy luận đa tầng."""
    parts = [
        _simulate_can_arbitration_0b(stem, options),
        _compute_modbus_rtu_0b(stem, options),
        _compute_iec1158_current_0b(stem, options),
    ]
    return "\n\n".join(p for p in parts if p)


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
        self.sandbox_timeout = float(inf.get("sandbox_timeout_sec", 4.5))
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
        lbls = [lbl for lbl, _ in ordered_opts] or ["A", "B", "C", "D"]
        lbl_str = ", ".join(lbls[:-1]) + f" hoặc {lbls[-1]}" if len(lbls) >= 2 else lbls[0]
        msgs = [
            {
                "role": "system",
                "content": (
                    SYSTEM_BOOK_RULE
                    + f"\n3. Chỉ xuất ra DUY NHẤT 1 chữ cái: {lbl_str}. Không giải thích, không thêm dấu câu."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"TÀI LIỆU THAM KHẢO:\n{context_text}\n\n"
                    f"CÂU HỎI:\n{stem}\n\n"
                    f"CÁC PHƯƠNG ÁN:\n{opts_block}\n\n"
                    f"Đáp án đúng nhất (chỉ ghi 1 chữ cái {lbl_str}):"
                ),
            },
        ]
        return self.backend.render_chat(msgs)

    @staticmethod
    def _neutralize_stem_for_yn(stem: str) -> str:
        """Khử toàn diện từ phủ định ở tiêu đề câu hỏi khi đưa vào Prompt 2 (Y/N) để triệt tiêu 100% lỗi phủ định kép."""
        s = stem
        s = re.sub(
            r"\b(?:không|chưa)\s+được\s+(sử\s+dụng|dùng|bao\s+gồm|hỗ\s+trợ|cho\s+phép|định\s+nghĩa|quy\s+định|qui\s+định)\b",
            r"được \1",
            s,
            flags=re.IGNORECASE,
        )
        s = re.sub(r"\b(?:không|chưa)\s+phải\s+là\b", "là", s, flags=re.IGNORECASE)
        s = re.sub(r"\b(?:không|chưa)\s+phải\b", "là", s, flags=re.IGNORECASE)
        s = re.sub(
            r"\b(?:(?:không|chưa)\s+(?:đúng|chính\s+xác)|là\s+sai)\b",
            "đúng",
            s,
            flags=re.IGNORECASE,
        )
        s = re.sub(r"\b(?:không|chưa)\s+thể\b", "có thể", s, flags=re.IGNORECASE)
        s = re.sub(
            r"\b(?:không|chưa)\s+(thuộc|có|sử\s+dụng|dùng|bao\s+gồm|hỗ\s+trợ|cho\s+phép|nằm\s+trong|hợp\s+lệ|được|tồn\s+tại|định\s+nghĩa|quy\s+định|qui\s+định)\b",
            r"\1",
            s,
            flags=re.IGNORECASE,
        )
        s = re.sub(
            r"\b((?:phát\s+biểu|nhận\s+định|khẳng\s+định|kết\s+luận|nội\s+dung|thông\s+tin|câu|ý|mệnh\s+đề|đặc\s+điểm|phương\s+án|đáp\s+án|lựa\s+chọn)(?:\s+nào)?(?:\s+sau\s+đây)?)\s+sai\b",
            r"\1 đúng",
            s,
            flags=re.IGNORECASE,
        )
        s = re.sub(
            r"\btrừ\s+(?:trường\s+hợp|phương\s+án|đáp\s+án|yếu\s+tố)\b",
            "",
            s,
            flags=re.IGNORECASE,
        )
        s = re.sub(r"\b(?:ngoại\s+trừ|sai)\b", "", s, flags=re.IGNORECASE)
        if strip_vi_accents(s.lower()) == s.lower():
            s = re.sub(r"\b(?:khong|chua)\s+phai(?:\s+la)?\b", "la", s, flags=re.IGNORECASE)
            s = re.sub(r"\b(?:(?:khong|chua)\s+(?:dung|chinh\s+xac)|la\s+sai)\b", "dung", s, flags=re.IGNORECASE)
            s = re.sub(
                r"\b(?:khong|chua)\s+(thuoc|co|su\s+dung|dung|bao\s+gom|ho\s+tro|cho\s+phep|nam\s+trong|hop\s+le|duoc|ton\s+tai|dinh\s+nghia|quy\s+dinh|qui\s+dinh)\b",
                r"\1",
                s,
                flags=re.IGNORECASE,
            )
            s = re.sub(r"\bngoai\s+tru\b", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s{2,}", " ", s).strip()
        return s

    def _build_prompt2_binary_yn(
        self,
        context_text: str,
        stem: str,
        single_statement: str,
    ) -> str:
        """Prompt 2: Nhị phân Y/N — TUYỆT ĐỐI KHÔNG chèn cảnh báo phủ định (đảo chiều 1 lần ở Python)."""
        stmt_clean = re.sub(
            r"^(?:câu\s*\d+\s*[\.\:\-]?\s*)?(?:\(\s*đúng\s*/\s*sai\s*\)|đúng\s*/?\s*sai|nhận định sau(?:\s+đúng\s+hay\s+sai)?)\s*[\:\-]?\s*",
            "",
            (single_statement or "").strip(),
            flags=re.IGNORECASE,
        ).strip() or single_statement
        msgs = [
            {
                "role": "system",
                "content": (
                    SYSTEM_BOOK_RULE
                    + "\n3. Đối chiếu trực tiếp MỆNH ĐỀ CẦN KIỂM TRA với NGỮ CẢNH CÂU HỎI và TÀI LIỆU THAM KHẢO. "
                    "Chấp nhận cách diễn đạt tóm tắt hoặc thuật ngữ tương đương đúng bản chất theo giáo trình 2006. "
                    "Chỉ trả lời DUY NHẤT 1 ký tự ASCII: Y (nếu phát biểu/phương án ĐÚNG theo giáo trình 2006) "
                    "hoặc N (nếu SAI / không thỏa mãn). Không thêm bất kỳ chữ hay dấu câu nào khác."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"TÀI LIỆU THAM KHẢO:\n{context_text}\n\n"
                    f"NGỮ CẢNH CÂU HỎI:\n{stem}\n\n"
                    'Đối chiếu với NGỮ CẢNH CÂU HỎI và giáo trình Hoàng Minh Sơn (2006), phát biểu/phương án sau có ĐÚNG không? Chỉ trả lời Y hoặc N.\n'
                    f'MỆNH ĐỀ CẦN KIỂM TRA: "{stmt_clean}"\n\n'
                    "Phán đoán (chỉ ghi 1 ký tự Y hoặc N):"
                ),
            },
        ]
        return self.backend.render_chat(msgs)

    def _build_prompt2_mc_contrastive(
        self,
        deep_ctx: str,
        stem: str,
        opt_items: list[tuple[str, str]],
        lbl: str,
        txt: str,
    ) -> str:
        """Prompt 2 đối chiếu dùng chung Shared-Prefix KV-Cache cho multi_choice (giảm từ chối oan diễn đạt tóm tắt)."""
        opts_block = "\n".join(f"{k}. {v}" for k, v in opt_items)
        sys_msg = (
            "Bạn là chuyên gia kiểm định đề thi trắc nghiệm Mạng truyền thông công nghiệp (giáo trình Hoàng Minh Sơn, 2006).\n"
            "Với MỖI phương án trong câu hỏi nhiều lựa chọn, hãy quyết định xem khi chấm đáp án chuẩn câu hỏi này thì phương án đó có được ĐÁNH DẤU CHỌN (Y) hay KHÔNG (N).\n"
            "QUY TẮC ĐÁNH GIÁ THEO ĐỀ THI ĐẠI HỌC:\n"
            "1. Chọn Y nếu phát biểu trong phương án ĐÚNG về mặt bản chất kỹ thuật theo giáo trình Hoàng Minh Sơn (2006) và kiến thức mạng truyền thông công nghiệp:\n"
            "   - Chấp nhận cách diễn đạt tóm tắt, khái quát hoặc ký hiệu/thuật ngữ tiếng Anh tương đương chuẩn (vd: logical ring = mạch vòng logic, deterministic = tiền định/tất định, VRC/LRC = kiểm tra chẵn lẻ hàng/cột, FDM = dồn kênh theo tần số, Baseband/Broadband = dải cơ sở/dải rộng, gọi 'lớp 1 và lớp 2' cho lớp Vật lý + MAC/LLC, gọi 'khác lớp 1' cho 'khác môi trường truyền dẫn', gọi sợi quang thủy tinh là 'miễn nhiễm nhiễu điện từ' hoặc 'cách ly điện').\n"
            "   - KHÔNG từ chối (N) một phát biểu đúng bản chất kỹ thuật chỉ vì nó nêu thêm mối liên hệ kiến trúc chuẩn (vd vị trí TCP/UDP ở Lớp 4 trên IP và LLC/MAC trong mô hình OSI 7 lớp) hoặc dùng thêm từ viết tắt tiếng Anh chuẩn.\n"
            "   - Với phương án ghép dạng 'X và Y — Mô tả (tính chất 1 và tính chất 2)', hiểu là nêu tương ứng lần lượt (X ứng với tính chất 1, Y ứng với tính chất 2), nếu cả hai đều đúng chuẩn thì chọn Y.\n"
            "   - Khi đối chiếu bảng khung bit có ký hiệu vị trí trường (vd khung 14 bit `0 CB A4 A3 A2 A1 A0 I4 I3 I2 I1 I0 P 1`), phải gióng đúng cột các bit của trường được hỏi (bỏ qua `0 CB A4..A0` ở đầu và `P 1` ở cuối; vd trong dòng `0 1 A4 A3 A2 A1 A0 0 0 0 0 0 P 1` thì `CB = 1` và 5 bit `I4..I0` chính là `0 0 0 0 0`).\n"
            "   - Với phương án nêu thông số tính toán (chu kỳ quét, slot time, chiều dài khung UART...), nếu khớp đúng số liệu sách hoặc công thức chuẩn trong mục `[CÔNG THỨC & THÔNG SỐ CHUẨN 0B]` (kể cả khác dấu chấm/phẩy thập phân) thì chọn Y.\n"
            "   - Chấp nhận cách viết tương đương chuẩn của miền địa chỉ/tốc độ (vd: 126 trạm toàn mạng ứng với địa chỉ 0..125 khi 126 là địa chỉ mặc định thiết bị mới và 127 là broadcast; dải tốc độ nối tiếp RS-485/RS-232 tiêu biểu 1,2–115,2 kbit/s là trường hợp cụ thể của 'phụ thuộc chuẩn vật lý').\n"
            "   - Chấp nhận các suy luận đại số, tỷ lệ thuận/nghịch hoặc kiểm tra bất đẳng thức rút ra trực tiếp từ công thức trong tài liệu (vd xét sự thay đổi của T_S, T_S/T_B, tốc độ baud, dung lượng kênh hoặc điều kiện l*v khi thay đổi chiều dài cáp, chiều dài khung, băng thông hay kiểu mã hóa).\n"
            "2. Chọn N NGAY khi phương án chứa sai số, mâu thuẫn dữ kiện sách hoặc khẳng định tuyệt đối sai (vd nói Parity 2 chiều phát hiện được mọi lỗi chẵn kể cả 4 bit hình chữ nhật; nói TCP luôn có độ trễ nhỏ hơn UDP; nói không cần giám sát lỗi mất token/đồng bộ; nói Broadband rẻ nhất cho AS-i; sai bit/tốc độ/lớp OSI; đồng tải nguồn trên cáp quang/DP...).\n"
            "3. Chỉ xuất DUY NHẤT 1 ký tự ASCII: Y hoặc N."
        )
        msgs = [
            {"role": "system", "content": sys_msg},
            {
                "role": "user",
                "content": (
                    f"TÀI LIỆU THAM KHẢO:\n{deep_ctx}\n\n"
                    f"CÂU HỎI NHIỀU LỰA CHỌN: {stem}\n"
                    f"CÁC PHƯƠNG ÁN:\n{opts_block}\n\n"
                    f'Đánh giá phương án {lbl}: "{txt}"\n'
                    f"Phương án {lbl} có thuộc đáp án ĐÚNG của câu hỏi này không? Chỉ ghi 1 ký tự (Y hoặc N):"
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
        """Prompt 3: Trích tham số gọi hàm trong formulas_catalog.py hoặc sinh code Python gọn (SymPy/math)."""
        if candidate_formulas:
            summary = get_formulas_summary(candidate_formulas)
        else:
            summary = (
                "(Bài toán nội suy / đại số tổng quát — không cần chọn hàm cố định trong danh mục; "
                "hãy viết trực tiếp `custom_python` 1 dòng bằng Python/math để tính chính xác từ số liệu đề bài, "
                "giữ đúng dấu âm/dương và đơn vị của các phương án.)"
            )
        clean_stem = _clean_latex_units(stem)
        opts_block = ""
        if options:
            opts_block = "\nCÁC PHƯƠNG ÁN:\n" + "\n".join(f"{k}. {_clean_latex_units(v)}" for k, v in options.items())
        msgs = [
            {
                "role": "system",
                "content": (
                    "Bạn là kỹ sư tính toán mạng truyền thông công nghiệp. Trích xuất chính xác các đại lượng từ đề bài "
                    "và xuất JSON hợp lệ để gọi đúng hàm trong DANH SÁCH HÀM CÔNG THỨC hoặc viết code Python ngắn 1 dòng.\n"
                    "QUY TẮC BẮT BUỘC:\n"
                    "1. Chỉ dùng công thức và hằng số theo giáo trình Hoàng Minh Sơn (2006) trong TÀI LIỆU THAM KHẢO.\n"
                    '2. BẮT BUỘC GIỮ NGUYÊN CHUỖI ĐƠN VỊ TỪ ĐỀ BÀI trong JSON `"args"` (vd `"bit_rate_bps": "10 Mbit/s"`, `"max_distance_m": "2500 m"`, `"bit_rate_bps": "500 kbit/s"`, `"num_bytes": 20`); '
                    "SymPy sẽ tự quy đổi chuẩn (kbit/s=1000, Mbit/s=10^6), KHÔNG tự nhân nhẩm dễ sai bậc 1000x.\n"
                    "3. BẮT BUỘC KIỂM TRA ĐƠN VỊ ĐÍCH & QUY CÁCH KHUNG:\n"
                    "   - Nếu đề hỏi THỜI GIAN (µs, ms, s) thì PHẢI gọi hàm trả về thời gian (vd `calc_frame_tx_time`), TUYỆT ĐỐI KHÔNG dừng ở hàm trung gian chỉ trả về `bit`.\n"
                    "   - Nếu đề nêu mỗi byte truyền theo khung UART 11 bit và hỏi HIỆU SUẤT truyền thực tế theo bit, PHẢI truyền `\"bits_per_byte\": 11` vào `calc_frame_efficiency` (dữ liệu hữu ích vẫn là 8 bit/byte trên tổng 11 bit/byte đường dây).\n"
                    "   - Nếu đề hỏi >= 2 đại lượng cùng lúc (vd '... và ... lần lượt là bao nhiêu?'), dùng `custom_python` in ra danh sách Python theo đúng thứ tự đề hỏi: `{\"formula_id\": \"custom_python\", \"python_code\": \"print([val1, val2])\"}`.\n"
                    '4. Xuất DUY NHẤT 1 dòng JSON gọn (không bọc ```json, KHÔNG viết comment `#`, không xuống dòng thừa trong `python_code`): '
                    '`{"formula_id": "...", "args": {...}}` hoặc `{"formula_id": "custom_python", "python_code": "import math; print(...)"}` '
                    "(ưu tiên `import math` trên 1 dòng; chỉ dùng `sympy` khi giải phương trình đại số/lôgarit)."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"TÀI LIỆU THAM KHẢO:\n{context_text}\n\n"
                    f"DANH SÁCH HÀM CÔNG THỨC CÓ SẴN:\n{summary}\n\n"
                    f"BÀI TOÁN CẦN TÍNH:\n{clean_stem}{opts_block}\n\n"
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
            # Câu hỏi tự luận / suy luận mở không có A/B/C/D: tuyệt đối KHÔNG tiêm neg_note, chốt cực gọn 1 dòng KET_LUAN:
            msgs = [
                {
                    "role": "system",
                    "content": (
                        SYSTEM_BOOK_RULE
                        + "\n3. Trả lời TRỰC TIẾP, CỰC KỲ NGẮN GỌN theo đúng số liệu/thuật ngữ trong TÀI LIỆU THAM KHẢO trên ĐÚNG 1 dòng duy nhất:\n"
                        "KET_LUAN: <chỉ ghi thẳng kết quả/thông số/danh sách cốt lõi (tối đa 25 từ, kèm đơn vị nếu có; nếu liệt kê nhiều ý thì ngăn cách bằng dấu ;). "
                        "KHÔNG lặp lại câu hỏi, KHÔNG giải thích thêm 'vì...' trừ khi đề hỏi 'tại sao/vì sao'>\n"
                        "4. Nếu công nghệ, chuẩn hoặc khái niệm chính được hỏi hoàn toàn KHÔNG xuất hiện trong TÀI LIỆU THAM KHẢO, "
                        "ghi đúng: KET_LUAN: KHONG_CO_THONG_TIN"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"TÀI LIỆU THAM KHẢO:\n{context_text}\n\n"
                        f"CÂU HỎI:\n{stem}\n\n"
                        "Xuất đúng 1 dòng ngắn gọn nhất bắt đầu bằng KET_LUAN:"
                    ),
                },
            ]
            return self.backend.render_chat(msgs)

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
                    + "\n3. Giải thích CỰC KỲ NGẮN GỌN trong ĐÚNG 1–2 câu (tối đa 40 từ, chỉ nêu bằng chứng quyết định từ TÀI LIỆU THAM KHẢO), "
                    f"sau đó xuống dòng cuối cùng BẮT BUỘC ghi đúng mẫu: {fmt_hint}\n"
                    "4. Nếu chuẩn, công nghệ hoặc khái niệm chính trong câu hỏi KHÔNG hề xuất hiện trong TÀI LIỆU THAM KHẢO, "
                    "TUYỆT ĐỐI KHÔNG suy đoán mà ghi đúng dòng cuối: KET_LUAN: KHONG_CO_THONG_TIN"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"TÀI LIỆU THAM KHẢO (ĐÃ MỞ RỘNG TIỂU MỤC CHA):\n{context_text}\n\n"
                    f"DẠNG CÂU HỎI: {question_type}\n"
                    f"CÂU HỎI:\n{stem}{opts_block}\n\n"
                    "Giải thích 1–2 câu ngắn rồi chốt dòng KET_LUAN:"
                ),
            },
        ]
        return self.backend.render_chat(msgs)

    # ------------------------------------------------------------------
    # CỔNG TỰ TIN KÉP (ENHANCED CONFIDENCE GATE — 3 ĐIỀU KIỆN ĐỒNG THỜI)
    # ------------------------------------------------------------------
    def _retrieval_gate_failures(self, question_type: str, retrieval_res: dict[str, Any]) -> list[str]:
        """Kiểm tra tiêu chuẩn bằng chứng Reranker trước khi cho phép Fast-Path khóa Xanh."""
        reasons: list[str] = []
        top1 = float(retrieval_res.get("top1_rerank_score", 0.0))
        margin = float(retrieval_res.get("rerank_margin", 0.0))
        has_0b = bool(retrieval_res.get("has_0b_injection", False))
        min_top1 = self.rerank_min_score_with_0b if has_0b else self.rerank_min_score

        if top1 < min_top1:
            reasons.append(f"top1_rerank={top1:.3f}<{min_top1}")
        if question_type == "true_false" and top1 < 0.92:
            reasons.append(f"tf_top1_rerank={top1:.3f}<0.92")
        if (not has_0b) and (top1 < 0.92) and (margin < self.rerank_min_margin):
            reasons.append(f"rerank_margin={margin:.3f}<{self.rerank_min_margin}")
        return reasons

    def should_skip_fast_for_retrieval(self, route_info: dict[str, Any], retrieval_res: dict[str, Any]) -> str | None:
        """Tránh chạy Fast-Path vô ích trên backend thật nếu bằng chứng truy xuất chắc chắn không qua cổng tự tin."""
        if self.backend.backend_name == "mock":
            return None
        q_type = str(route_info.get("question_type", "single_choice"))
        failures = self._retrieval_gate_failures(q_type, retrieval_res)
        return failures[0] if failures else None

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

        # Điều kiện 1: Loại câu hỏi cần ngữ cảnh đầy đủ hoặc tính toán xác định
        if question_type == "calculation":
            reasons.append("calculation_requires_sympy")
        elif question_type == "multi_choice":
            reasons.append("multi_choice_requires_parent_context")

        # Điều kiện 2: Đồng thuận & Xác suất LLM
        if agreement < expected_agreement:
            reasons.append(f"agreement={agreement}/{expected_agreement}")
        if mean_prob < self.conf_threshold:
            reasons.append(f"mean_prob={mean_prob:.3f}<{self.conf_threshold}")

        # Điều kiện 3: Chất lượng bằng chứng Reranker (chống LLM tự tin bịa khi thiếu bằng chứng)
        top1 = float(retrieval_res.get("top1_rerank_score", 0.0))
        reasons.extend(self._retrieval_gate_failures(question_type, retrieval_res))

        # Nếu là câu phủ định hoặc true_false (chỉ có 1 lượt đơn) mà xác suất chưa thật dứt khoát, giữ cẩn trọng để mở rộng parent_ctx
        if is_negation and mean_prob < max(self.conf_threshold, 0.90):
            reasons.append("negation_extra_guard")
        if question_type == "true_false" and mean_prob < max(self.conf_threshold, 0.94):
            reasons.append("tf_extra_guard")

        return (len(reasons) == 0), reasons

    @staticmethod
    def _has_positional_option_ref(options: dict[str, str] | list[tuple[str, str]]) -> bool:
        """Tránh xoay vòng A/B/C/D khi phương án tự tham chiếu vị trí ('Cả A và B', 'Tất cả các phương án trên')."""
        items = list(options.values()) if isinstance(options, dict) else [v for _, v in options]
        pat = re.compile(
            r"\b(?:tất\s+cả\s+(?:các\s+)?(?:phương\s+án|đáp\s+án|ý)\s+trên|cả\s+[A-F](?:\s*(?:,|và|&)\s*[A-F])+|"
            r"[A-F]\s*(?:,|và)\s*[A-F]\s+(?:đều\s+)?đúng|không\s+có\s+(?:phương\s+án|đáp\s+án)\s+nào)\b",
            re.IGNORECASE,
        )
        return any(pat.search(str(v)) for v in items)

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
        sole_bus_fp = _detect_sole_ch4_bus_prefix(stem, options)
        if sole_bus_fp and retrieval_res.get("chunks"):
            raw_fp_chunks = retrieval_res.get("chunks", [])
            filt_fp_chunks = _filter_cross_bus_noise_chunks(raw_fp_chunks, sole_bus_fp)
            if len(filt_fp_chunks) < len(raw_fp_chunks):
                raw_0b_fp = str(retrieval_res.get("zero_b_text") or "").strip()
                fp_blks = ([raw_0b_fp] if raw_0b_fp else []) + [
                    str((c.get("doc") or {}).get("kv_context_text") or "").strip() for c in filt_fp_chunks
                ]
                ctx = "\n\n".join(b for b in fp_blks if b)
        det_0b_fp = _build_0b_deterministic_notes(stem, options)
        if det_0b_fp:
            ctx = f"{det_0b_fp}\n\n{ctx}" if ctx else det_0b_fp
        opt_items = [(k, options[k]) for k in sorted(options.keys())]

        # Nếu là calculation hoặc multi_choice (trên local Transformers, cần full 0B + mục cha & đối chiếu tương phản 3a)
        if q_type == "calculation" or (q_type == "multi_choice" and self.backend.backend_name == "transformers"):
            return {
                "answer": None,
                "probs": {},
                "mean_prob": 0.0,
                "agreement": 0,
                "expected_agreement": 4,
                "gate_passed": False,
                "gate_reasons": ["calculation_requires_sympy" if q_type == "calculation" else "multi_choice_requires_deep"],
                "status": "YELLOW_VERIFYING",
                "top2_labels": [k for k, _ in opt_items[:2]],
                "fast_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        # TRƯỜNG HỢP 1: single_choice KHÔNG phủ định (hoặc CPU-offload 1 nhịp) -> Xoay vòng R lượt triệt tiêu Position Bias
        is_cpu_offload_tf = (self.backend.backend_name == "transformers") and (not getattr(self.backend, "is_gpu_resident", False))
        use_tf_fast = is_cpu_offload_tf and q_type == "single_choice" and 2 <= len(opt_items) <= 6
        if (q_type == "single_choice" and (not is_negation) and 2 <= len(opt_items) <= 6) or use_tf_fast:
            n_opts = len(opt_items)
            pos_ref = self._has_positional_option_ref(opt_items)
            n_rounds = 1 if (is_cpu_offload_tf or pos_ref) else n_opts
            disp_labels = ["A", "B", "C", "D", "E", "F"][:n_opts]
            orig_labels = [k for k, _ in opt_items]
            orig_texts = [v for _, v in opt_items]

            prompts: list[str] = []
            for r in range(n_rounds):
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
                    agg[m] += round_vec[k] / float(n_rounds)

            best_m = int(np.argmax(agg))
            mean_prob = float(agg[best_m])
            agreement = sum(1 for v in votes if v == best_m)
            order_idx = list(np.argsort(-agg))
            top2_labels = [orig_labels[i] for i in order_idx[:2]]
            prob_dict = {orig_labels[i]: round(float(agg[i]), 4) for i in range(n_opts)}
            answer = orig_labels[best_m]

            gate_ok, gate_reasons = self._evaluate_confidence_gate(
                q_type, mean_prob, agreement, n_rounds, retrieval_res, is_negation=is_negation
            )
            return {
                "answer": answer,
                "probs": prob_dict,
                "mean_prob": round(mean_prob, 4),
                "agreement": agreement,
                "expected_agreement": n_rounds,
                "gate_passed": gate_ok,
                "gate_reasons": gate_reasons,
                "status": "GREEN_LOCK" if gate_ok else "YELLOW_VERIFYING",
                "top2_labels": top2_labels,
                "fast_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        # TRƯỜNG HỢP 2: Batch nhị phân Y/N cho multi_choice, true_false, và single_choice PHỦ ĐỊNH (chống Double Negation)
        _tf_opt_words = {"đúng", "sai", "dung", "true", "false", "có", "co", "không", "khong"}
        if q_type == "true_false" and (len(opt_items) < 2 or set(v.lower().strip(" .!?:;") for _, v in opt_items).issubset(_tf_opt_words)):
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
            yn_stem = self._neutralize_stem_for_yn(stem) if is_negation else stem
            prompts = [self._build_prompt2_binary_yn(ctx, yn_stem, txt) for _, txt in opt_items]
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
                picked = sorted([lbl for lbl, val in target_map.items() if val > 0.5])
                min_picks = int(route_info.get("min_multi_choices", 1))
                if len(picked) < min_picks and len(opt_items) >= min_picks:
                    for lbl, _ in sorted(target_map.items(), key=lambda x: (-x[1], x[0])):
                        if lbl not in picked:
                            picked.append(lbl)
                        if len(picked) >= min_picks:
                            break
                    picked = sorted(picked)
                elif not picked:
                    picked = [max(target_map.items(), key=lambda x: x[1])[0]]
                answer = ", ".join(picked)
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
    @staticmethod
    def _format_calc_number(val: float | list[float] | tuple[float, ...] | str) -> str:
        """Định dạng số học sạch sẽ, tránh ký hiệu khoa học khó đọc (3.987e+04 -> 39870)."""
        if isinstance(val, (list, tuple)):
            return ", ".join(TwoSpeedEngine._format_calc_number(x) for x in val)
        if not isinstance(val, (int, float)):
            return str(val)
        f = float(val)
        if abs(f) < 1e-12:
            return "0"
        if abs(f - round(f)) < 1e-6 and abs(f) < 1e9:
            return str(int(round(f)))
        if 0.001 <= abs(f) < 1e7:
            return f"{f:.4f}".rstrip("0").rstrip(".")
        return f"{f:.4g}"

    def _exec_parsed_calc(
        self,
        parsed: dict[str, Any],
        stem: str,
        trace: dict[str, Any],
    ) -> tuple[str, float | str | None, str, str]:
        """Thực thi JSON công thức từ Prompt 3 -> (formula_id, computed_val, computed_unit, err_msg)."""
        formula_id = str(parsed.get("formula_id") or "").strip()
        if formula_id in FORMULAS_CATALOG:
            call_args = dict(parsed.get("args") or {})
            if formula_id == "calc_modbus_rtu_t35_t15" and "target" not in call_args:
                low_s = stem.lower().replace(",", ".")
                if ("1.5" in low_s or "t15" in low_s) and ("3.5" not in low_s and "t35" not in low_s):
                    call_args["target"] = "t15"
            exec_res = execute_formula(formula_id, call_args)
            trace["catalog_exec"] = exec_res
            if exec_res["ok"] and exec_res["result"] is not None:
                return formula_id, exec_res["result"].get("value"), str(exec_res["result"].get("unit") or ""), ""
            return formula_id, None, "", f"Lỗi gọi công thức {formula_id}: {exec_res.get('error')}"
        if formula_id == "custom_python" and parsed.get("python_code"):
            raw_py = str(parsed["python_code"]).strip()
            blocks = re.findall(r"```(?:python|py)?[^\n]*\n(.*?)(?:```|$)", raw_py, re.DOTALL | re.IGNORECASE)
            clean_py = raw_py
            for blk in reversed(blocks):
                stripped_blk = re.sub(r"^\s*import\s+(?:math|numpy|np|fractions|cmath)\b[^\n]*\n?", "", blk, flags=re.MULTILINE).strip()
                if stripped_blk:
                    clean_py = blk.strip()
                    break
            else:
                clean_py = re.sub(r"^```(?:python|py)?[^\n]*\n?", "", raw_py, flags=re.IGNORECASE)
                clean_py = re.sub(r"\n?```\s*$", "", clean_py).strip()

            non_import_body = re.sub(
                r"^\s*(?:from\s+\w+\s+import\s+[^\n]+|import\s+[^\n]+)\s*$",
                "",
                clean_py,
                flags=re.MULTILINE,
            ).strip()
            if not non_import_body:
                return formula_id, None, "", "LLM không sinh được khối mã Python hợp lệ."

            # Chặn LLM nhẩm miệng gán thẳng đáp án hoặc code bị cắt cụt giữa chừng trước khi kịp tính toán
            if self.backend.backend_name != "mock":
                try:
                    tree = ast.parse(clean_py)
                except SyntaxError as syn_exc:
                    return (
                        formula_id,
                        None,
                        "",
                        f"Code Python bị cắt cụt hoặc lỗi cú pháp (SyntaxError: {syn_exc.msg}).",
                    )
                wrap_fns = {"print", "list", "tuple", "float", "int", "str", "bool", "dict", "set"}
                has_calc_op = any(
                    isinstance(n, (ast.BinOp, ast.ListComp, ast.For))
                    or (
                        isinstance(n, ast.Call)
                        and not (isinstance(n.func, ast.Name) and n.func.id in wrap_fns)
                    )
                    for n in ast.walk(tree)
                )
                if not has_calc_op:
                    has_out_stmt = ("ans" in clean_py) or ("print(" in clean_py)
                    if not has_out_stmt:
                        return (
                            formula_id,
                            None,
                            "",
                            "Code Python bị cắt cụt trước khi tính toán (viết quá dài/comment, thiếu phép tính và thiếu `ans = ...`).",
                        )
                    return (
                        formula_id,
                        None,
                        "",
                        f"Code `{clean_py}` chỉ in hằng số nhẩm miệng, thiếu phép tính số học tường minh từ dữ kiện đề bài!",
                    )
            if "math." in clean_py and "import math" not in clean_py:
                clean_py = "import math\n" + clean_py
            sb_res = safe_exec_python(clean_py, timeout_sec=self.sandbox_timeout)
            if sb_res["ok"] and (not str(sb_res.get("output") or "").strip()) and ("print(" not in clean_py):
                stmts = [p.strip() for p in re.split(r"[;\n]+", clean_py) if p.strip()]
                if stmts:
                    last_s = stmts[-1]
                    m_assign = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=", last_s)
                    wrapped_py = (
                        clean_py + f"; print({m_assign.group(1)})"
                        if m_assign
                        else "; ".join(stmts[:-1] + [f"print({last_s})"])
                    )
                    sb_res = safe_exec_python(wrapped_py, timeout_sec=self.sandbox_timeout)
            trace["sandbox_exec"] = sb_res
            if sb_res["ok"] and sb_res["output"]:
                v, u = _parse_first_number_from_output(str(sb_res["output"]))
                if v is not None:
                    return formula_id, v, u, ""
                return formula_id, None, "", "Không đọc được giá trị tính toán từ stdout Sandbox."
            err_detail = str(sb_res.get("error") or "").strip()
            if not err_detail:
                err_detail = (
                    "Code chạy xong nhưng stdout rỗng (hãy gán `ans = ...` và gọi `print(ans)`)."
                    if sb_res.get("ok")
                    else "Lỗi thực thi Sandbox không xác định."
                )
            return formula_id, None, "", f"Sandbox Python báo lỗi: {err_detail}"
        return formula_id, None, "", f"formula_id không hợp lệ: '{formula_id}'"

    @staticmethod
    def _try_fast_deterministic_calc(
        stem: str,
        options: dict[str, str],
        route_info: dict[str, Any],
    ) -> tuple[str, float | list[float] | str, str] | None:
        """Tầng tính nhanh 0B (<5ms) cho 18 dạng bài toán tường minh theo formulas_catalog.py.
        Trả None nếu thiếu dữ kiện hoặc mơ hồ để rơi mượt sang LLM Prompt 3 (Zero-Regression)."""
        s_clean = _normalize_vn_thousands(_clean_latex_units(stem))
        s_clean = re.sub(r"\b(\d+(?:[.,]\d+)?)\s*[µμ]\s+s\b", r"\1 µs", s_clean)
        s_clean = re.sub(r"\b(\d{1,3})\s+(\d{3})(?=\s*(?:bit/s|bps|kbit/s|baud|hz|bit|byte)\b)", r"\1\2", s_clean, flags=re.IGNORECASE)
        low = s_clean.lower()

        def _f(num_s: str) -> float:
            s = num_s.strip().replace(" ", "")
            # Phân tách hàng nghìn kiểu Việt Nam (vd 200.000.000) khi có >= 2 nhóm .ddd
            if re.fullmatch(r"\d{1,3}(?:\.\d{3}){2,}", s):
                return float(s.replace(".", ""))
            return float(s.replace(",", "."))

        def _run(fid: str, args: dict[str, Any]) -> tuple[float | str, str] | None:
            ex = execute_formula(fid, args)
            if not ex.get("ok"):
                return None
            res = ex.get("result") or {}
            if "value" in res:
                return res["value"], str(res.get("unit", ""))
            return None

        NUM = r"(?:\d{1,3}(?:\.\d{3}){2,}|\d+(?:[.,]\d+)?)"
        is_multi_val = bool(re.search(r"lần\s+lượt", low))

        # 0a. Nội suy tuyến tính 2 điểm tổng quát: "từ y1 (tại X = x1) về/tới y2 (tại X = x2)" hỏi tại X = x3
        if re.search(r"tuyến\s+t[ií]nh|nội\s+suy", low) and not is_multi_val:
            SNUM = r"[\+\-−]?\d+(?:[.,]\d+)?"
            m_lin = re.search(
                rf"từ\s+({SNUM})\s*([A-Za-zµμΩ%/]+)\s*\([^)]*?=\s*({SNUM})\s*([A-Za-zµμΩ%/]+)\s*\)\s*"
                rf"(?:về|tới|đến)\s+({SNUM})\s*([A-Za-zµμΩ%/]+)\s*\([^)]*?=\s*({SNUM})\s*([A-Za-zµμΩ%/]+)\s*\)",
                s_clean,
                re.IGNORECASE,
            )
            if m_lin:
                y1, u_y1, x1, u_x1, y2, u_y2, x2, u_x2 = m_lin.groups()
                after_lin = s_clean[m_lin.end():]
                m_x3 = re.search(rf"(?:=|tại|mức)\s*({SNUM})\s*{re.escape(u_x1)}\b", after_lin, re.IGNORECASE)
                if m_x3 and u_y1.lower() == u_y2.lower() and u_x1.lower() == u_x2.lower():
                    fx1, fx2, fx3 = _f(x1.replace("−", "-")), _f(x2.replace("−", "-")), _f(m_x3.group(1).replace("−", "-"))
                    fy1, fy2 = _f(y1.replace("−", "-")), _f(y2.replace("−", "-"))
                    if abs(fx2 - fx1) > 1e-12:
                        fy3 = fy1 + (fy2 - fy1) * (fx3 - fx1) / (fx2 - fx1)
                        return "calc_linear_interp_0b", round(fy3, 6), u_y1

        # 0b. Quy luật tích hằng số v * l = const tổng quát (đồ thị log-log tốc độ - chiều dài cáp)
        if re.search(r"(?:tích\s+[^.,;]{1,20}không\s+đổi|giữ\s+không\s+đổi)", low) and not is_multi_val:
            rate_len_pairs = re.findall(
                rf"({NUM})\s*(kbit/s|mbit/s|kbps|mbps|bit/s|bps)\s*\(\s*({NUM})\s*(km|m)\s*\)",
                s_clean,
                re.IGNORECASE,
            )
            if rate_len_pairs:
                r0_s, ru0, l0_s, lu0 = rate_len_pairs[0]
                r_mult = {"bit/s": 1.0, "bps": 1.0, "kbit/s": 1e3, "kbps": 1e3, "mbit/s": 1e6, "mbps": 1e6}
                l_mult = {"m": 1.0, "km": 1e3}
                prod_const = _f(r0_s) * r_mult[ru0.lower()] * _f(l0_s) * l_mult[lu0.lower()]
                m_ltgt = re.search(rf"(?:dài(?:\s+đúng)?|chiều\s+dài(?:\s+là)?)\s+({NUM})\s*(km|m)\b", s_clean, re.IGNORECASE)
                if m_ltgt:
                    l_tgt = _f(m_ltgt.group(1)) * l_mult[m_ltgt.group(2).lower()]
                    if l_tgt > 0:
                        v_bps = prod_const / l_tgt
                        return "calc_inverse_product_0b", round(v_bps / 1e3, 6), "kbit/s"

                # 0c. Nyquist ngược: cho băng thông H và tốc độ truyền C -> tìm số mức tín hiệu M = 2^(C/(2*H))
        if re.search(r"nyquist|không\s+nhiễu|lý\s+tưởng", low) and re.search(r"số\s+mức|bao\s+nhiêu\s+mức|\bm\b", low) and not is_multi_val:
            m_h = re.search(rf"(?:băng\s+thông|h\s*=)[^0-9]{{0,12}}({NUM})\s*(ghz|mhz|khz|hz)\b", s_clean, re.IGNORECASE)
            m_c = re.search(rf"({NUM})\s*(gbit/s|mbit/s|kbit/s|bit/s|kbps|mbps|bps)\b", s_clean, re.IGNORECASE)
            if m_h and m_c:
                hz_m = {"hz": 1.0, "khz": 1e3, "mhz": 1e6, "ghz": 1e9}
                bps_m = {"bit/s": 1.0, "bps": 1.0, "kbit/s": 1e3, "kbps": 1e3, "mbit/s": 1e6, "mbps": 1e6, "gbit/s": 1e9}
                h_hz = _f(m_h.group(1)) * hz_m[m_h.group(2).lower()]
                c_bps = _f(m_c.group(1)) * bps_m[m_c.group(2).lower()]
                if h_hz > 0 and c_bps > 0:
                    exp_v = c_bps / (2.0 * h_hz)
                    if 0.0 < exp_v <= 20.0:
                        m_val = 2.0 ** exp_v
                        return "calc_nyquist_levels_0b", round(m_val, 4), "mức"

        # 0d. Shannon ngược: cho băng thông H và dung lượng C -> tính S/N = 2^(C/H) - 1 và/hoặc SNR(dB)
        if re.search(r"shannon|nhiễu\s+trắng", low) and re.search(r"s\s*/\s*n|snr|t[ỷỉ]\s+số\s+tín\s+hiệu", low):
            m_h = re.search(rf"(?:băng\s+thông|h\s*=)[^0-9]{{0,12}}({NUM})\s*(ghz|mhz|khz|hz)\b", s_clean, re.IGNORECASE)
            m_c = re.search(rf"({NUM})\s*(gbit/s|mbit/s|kbit/s|bit/s|kbps|mbps|bps)\b", s_clean, re.IGNORECASE)
            if m_h and m_c:
                import math as _m_sh
                hz_m = {"hz": 1.0, "khz": 1e3, "mhz": 1e6, "ghz": 1e9}
                bps_m = {"bit/s": 1.0, "bps": 1.0, "kbit/s": 1e3, "kbps": 1e3, "mbit/s": 1e6, "mbps": 1e6, "gbit/s": 1e9}
                h_hz = _f(m_h.group(1)) * hz_m[m_h.group(2).lower()]
                c_bps = _f(m_c.group(1)) * bps_m[m_c.group(2).lower()]
                if h_hz > 0 and c_bps > 0 and (c_bps / h_hz) <= 30.0:
                    sn_lin = (2.0 ** (c_bps / h_hz)) - 1.0
                    if sn_lin > 0:
                        snr_db = 10.0 * _m_sh.log10(sn_lin)
                        has_db_opt = any("db" in str(v).lower() for v in (options or {}).values())
                        has_sn_opt = any(re.search(r"s\s*/\s*n", str(v), re.IGNORECASE) for v in (options or {}).values())
                        if has_db_opt and has_sn_opt:
                            return "calc_shannon_inverse_0b", [round(sn_lin, 4), round(snr_db, 4)], ""
                        if has_db_opt or "db" in low:
                            return "calc_shannon_inverse_0b", round(snr_db, 4), "dB"
                        return "calc_shannon_inverse_0b", round(sn_lin, 4), ""

        # 0e. CAN 2.0A/2.0B số bit nhồi tối đa (worst-case stuff bits)
        if re.search(r"\bcan\b", low) and re.search(r"bit\s+nhồi|stuff\s*bit", low) and not is_multi_val:
            m_b = re.search(rf"({NUM})\s*byte\s*dữ\s*liệu|dữ\s*liệu[^0-9]{{0,12}}({NUM})\s*byte", s_clean, re.IGNORECASE)
            if m_b:
                n_bytes = int(round(_f(m_b.group(1) or m_b.group(2))))
                is_ext = bool(re.search(r"2\.0b|29\s*bit|mở\s+rộng", low))
                r_can = _run("calc_can_stuff_bits_worst", {"data_bytes": n_bytes, "is_extended": is_ext})
                if r_can:
                    return "calc_can_stuff_bits_worst", r_can[0], r_can[1]

        # 0f. CSMA/CD ràng buộc chiều dài bức điện tối thiểu: l * v < 100.000.000 * n => n_min = l * v / 1e8 (bit)
        if re.search(r"csma/cd", low) and re.search(r"chiều\s+dài[^.?!]{0,30}(?:bức\s+điện|khung)|số\s+bit", low) and not is_multi_val:
            m_rate = re.search(rf"({NUM})\s*(gbit/s|mbit/s|kbit/s|bit/s|mbps|kbps)\b", s_clean, re.IGNORECASE)
            m_len = re.search(rf"(?:chiều\s+dài\s+(?:cáp|dây)|dài(?:\s+cáp)?|l\s*=)[^0-9]{{0,14}}({NUM})\s*(km|m)\b", s_clean, re.IGNORECASE)
            if m_rate and m_len:
                r_m = {"bit/s": 1.0, "kbit/s": 1e3, "kbps": 1e3, "mbit/s": 1e6, "mbps": 1e6, "gbit/s": 1e9}
                l_m = {"m": 1.0, "km": 1e3}
                v_bps = _f(m_rate.group(1)) * r_m[m_rate.group(2).lower()]
                l_meters = _f(m_len.group(1)) * l_m[m_len.group(2).lower()]
                n_min_bits = (l_meters * v_bps) / 1e8
                if n_min_bits >= 1.0:
                    return "calc_csmacd_min_frame_0b", round(n_min_bits, 4), "bit"

        # 0g. Cặp Hiệu suất khung η (%) & Thông lượng hữu ích R_eff (kbit/s): cho m bit hữu ích + oh bit mào đầu + tốc độ v
        if re.search(r"hiệu\s+suất|\bη\b", low) and re.search(r"thông\s+lượng|\br_?eff\b", low):
            m_use = re.search(rf"({NUM})\s*bit\s*(?:dữ\s+liệu\s+)?hữu\s+ích", s_clean, re.IGNORECASE)
            m_oh = re.search(rf"({NUM})\s*bit\s*(?:mào\s+đầu|overhead|phụ\s+trợ|điều\s+khiển)", s_clean, re.IGNORECASE)
            m_rate = re.search(rf"({NUM})\s*(gbit/s|mbit/s|kbit/s|bit/s|mbps|kbps)\b", s_clean, re.IGNORECASE)
            if m_use and m_oh and m_rate:
                r_m = {"bit/s": 1.0, "kbit/s": 1e3, "kbps": 1e3, "mbit/s": 1e6, "mbps": 1e6, "gbit/s": 1e9}
                m_b, oh_b = _f(m_use.group(1)), _f(m_oh.group(1))
                v_bps = _f(m_rate.group(1)) * r_m[m_rate.group(2).lower()]
                if m_b > 0 and (m_b + oh_b) > 0 and v_bps > 0:
                    eta_pct = (m_b / (m_b + oh_b)) * 100.0
                    r_eff_kbps = (m_b / (m_b + oh_b)) * (v_bps / 1e3)
                    return "calc_eff_throughput_pair_0b", [round(eta_pct, 2), round(r_eff_kbps, 1)], ""

        # 0h. Cặp Chiều dài vật lý 1 bit trên cáp (l_bit = v_p / v) & chiều dài cáp d = k * l_bit (T_S = k * T_B)
        if re.search(r"chiều\s+dài(?:\s+vật\s+lý)?\s+(?:của\s+)?(?:1|một)\s+bit", low):
            m_vp = re.search(r"(\d+(?:[.,]\d+)?)\s*[*×x]\s*10\^(\d+)\s*m/s", s_clean, re.IGNORECASE)
            if m_vp is None and re.search(r"v_?p|lan\s+truyền|cáp", low):
                m_vp_drop = re.search(r"\b([23])\s*[*×x]\s*10\s*m/s", s_clean, re.IGNORECASE)
                if m_vp_drop:
                    vp_fixed = float(_f(m_vp_drop.group(1)) * 1e8)
                else:
                    vp_fixed = 0.0
            else:
                vp_fixed = _f(m_vp.group(1)) * (10.0 ** int(m_vp.group(2))) if m_vp else 0.0
            m_rate = re.search(rf"({NUM})\s*(gbit/s|mbit/s|kbit/s|bit/s|mbps|kbps)\b", s_clean, re.IGNORECASE)
            if vp_fixed > 0 and m_rate:
                r_m = {"bit/s": 1.0, "kbit/s": 1e3, "kbps": 1e3, "mbit/s": 1e6, "mbps": 1e6, "gbit/s": 1e9}
                v_bps = _f(m_rate.group(1)) * r_m[m_rate.group(2).lower()]
                if v_bps > 0:
                    l_bit = vp_fixed / v_bps
                    m_mult = re.search(rf"(?:bằng|bang)(?:\s+đúng)?\s+({NUM})\s*lần\s*(?:chu\s+kỳ|thời\s+gian)\s*(?:1\s*)?bit", s_clean, re.IGNORECASE)
                    if m_mult:
                        d_cable = _f(m_mult.group(1)) * l_bit
                        return "calc_bit_len_and_cable_0b", [round(l_bit, 4), round(d_cable, 4)], "m"
                    return "calc_bit_length_on_wire", round(l_bit, 4), "m"

        # 0i. Cặp khoảng cách Hamming: d_min -> e_d = d_min - 1 (phát hiện) và e_c = (d_min - 1) // 2 (sửa lỗi)
        if re.search(r"hamming|d_?min", low) and re.search(r"phát\s+hiện", low) and re.search(r"sửa\s+(?:lỗi|được)", low):
            m_dm = re.search(r"(?:d_?min|hamming[^0-9]{0,20})\s*(?:=|bằng|là)?\s*(\d+)\b", s_clean, re.IGNORECASE)
            if m_dm:
                dm = int(m_dm.group(1))
                if 2 <= dm <= 32:
                    return "calc_hamming_pair_0b", [dm - 1, (dm - 1) // 2], "bit"

        # 0j. Hiệu suất khung có xác suất/tỉ lệ lỗi bit p: E = m*(1 - p)^n / n (cặp (E_1, E_2), ghép T_S, hoặc đơn đại lượng)
        if re.search(r"(?:xác\s+suất|t[ỉỷ]\s+lệ)\s+(?:bit\s+lỗi|lỗi\s+bit)|\bp\s*=", low) and re.search(r"hiệu\s+suất|\be\s*=", low):
            m_m = re.search(rf"\bm\s*=\s*({NUM})\b|({NUM})\s*bit\s*(?:dữ\s+liệu\s+)?hữu\s+ích", s_clean, re.IGNORECASE)
            m_p_sci = re.search(r"\bp\s*=\s*(?:(\d+(?:[.,]\d+)?)\s*(?:[*×x]\s*)?)?10\s*\^\s*\{?\s*([\-\+]?\d+)\s*\}?", s_clean, re.IGNORECASE)
            m_p_dec = re.search(r"\bp\s*=\s*(0[.,]\d+)", s_clean, re.IGNORECASE)
            if m_m and (m_p_sci or m_p_dec):
                m_b = _f(m_m.group(1) or m_m.group(2))
                if m_p_sci:
                    coef = _f(m_p_sci.group(1)) if m_p_sci.group(1) else 1.0
                    p_val = coef * (10.0 ** int(m_p_sci.group(2)))
                else:
                    p_val = _f(m_p_dec.group(1))
                # Kiểm tra so sánh 2 khung n_1, n_2 -> cặp (E_1, E_2)
                n_idx_pairs = re.findall(rf"\bn_?([12])\s*=\s*({NUM})\b", s_clean, re.IGNORECASE)
                if len(n_idx_pairs) >= 2 and m_b > 0 and 0.0 <= p_val < 1.0:
                    n_map = {idx_s: _f(v_s) for idx_s, v_s in n_idx_pairs}
                    if "1" in n_map and "2" in n_map and n_map["1"] > 0 and n_map["2"] > 0:
                        e1 = m_b * ((1.0 - p_val) ** n_map["1"]) / n_map["1"]
                        e2 = m_b * ((1.0 - p_val) ** n_map["2"]) / n_map["2"]
                        opts_has_pct = any("%" in str(v) for v in (options or {}).values())
                        if opts_has_pct:
                            return "calc_eff_ber_pair_0b", [round(e1 * 100.0, 4), round(e2 * 100.0, 4)], "%"
                        return "calc_eff_ber_pair_0b", [round(e1, 6), round(e2, 6)], ""
                m_n = re.search(rf"(?:tổng\s+chiều\s+dài|chiều\s+dài)[^0-9]{{0,14}}\bn\s*=\s*({NUM})\b|\bn\s*=\s*({NUM})\s*bit", s_clean, re.IGNORECASE)
                if m_n and m_b > 0 and 0.0 <= p_val < 1.0:
                    n_b = _f(m_n.group(1) or m_n.group(2))
                    if n_b > 0:
                        e_ratio = m_b * ((1.0 - p_val) ** n_b) / n_b
                        e_pct = e_ratio * 100.0
                        m_l = re.search(rf"(?:cáp\s+dài|chiều\s+dài\s+cáp|\bl\s*=)[^0-9]{{0,10}}({NUM})\s*(km|m)\b", s_clean, re.IGNORECASE)
                        m_vp = re.search(r"(\d+(?:[.,]\d+)?)\s*\*\s*10\^(\d+)\s*m/s", s_clean, re.IGNORECASE)
                        if m_l and m_vp and re.search(r"lan\s+truyền|t_s\b", low):
                            l_m = _f(m_l.group(1)) * (1000.0 if m_l.group(2).lower() == "km" else 1.0)
                            vp = _f(m_vp.group(1)) * (10.0 ** int(m_vp.group(2)))
                            if vp > 0:
                                ts_us = (l_m / vp) * 1e6
                                return "calc_eff_ber_and_ts_0b", [round(e_pct, 2), round(ts_us, 4)], ""
                        use_ratio = (
                            bool(options)
                            and (not any("%" in str(v) for v in options.values()))
                            and any(re.search(r"\b0[.,]\d{2,}", str(v)) for v in options.values())
                        )
                        if use_ratio:
                            return "calc_eff_ber_0b", round(e_ratio, 6), ""
                        return "calc_eff_ber_0b", round(e_pct, 2), "%"

        # 0k. Tổng suy hao tín hiệu trên tuyến cáp (đơn đại lượng): alpha (dB/100m hoặc dB/km) * tổng chiều dài cáp
        if re.search(r"suy\s+hao|suy\s+giảm", low) and not is_multi_val and not re.search(r"shannon|nyquist|dung\s+lượng\s+kênh", low):
            m_alpha = re.search(rf"({NUM})\s*db\s*/\s*(?:(\d+(?:[.,]\d+)?)\s*)?(km|m)\b", s_clean, re.IGNORECASE)
            if m_alpha:
                alpha = _f(m_alpha.group(1))
                ref_num = _f(m_alpha.group(2)) if m_alpha.group(2) else 1.0
                ref_m = ref_num * (1000.0 if m_alpha.group(3).lower() == "km" else 1.0)
                m_len = re.search(rf"({NUM})\s*(km|m)\b(?!\s*/)(?!\s*\))", s_clean[m_alpha.end():], re.IGNORECASE)
                if m_len is None:
                    m_len = re.search(rf"(?:chiều\s+dài|cáp\s+dài|tuyến\s+cáp|\bl\s*=)[^0-9]{{0,12}}({NUM})\s*(km|m)\b(?!\s*/)", s_clean, re.IGNORECASE)
                if m_len and ref_m > 0:
                    l_m = _f(m_len.group(1)) * (1000.0 if m_len.group(2).lower() == "km" else 1.0)
                    if l_m > 0:
                        return "calc_cable_attenuation_0b", round(alpha * (l_m / ref_m), 4), "dB"

        # 0l. Tổng thời gian truyền N khung giống nhau trên đường bus (N * M bit / tốc độ v)
        if re.search(r"\b\d+\s*khung\b", low) and re.search(r"tổng\s+thời\s+gian|thời\s+gian\s+truyền", low) and not is_multi_val:
            m_nfr = re.search(r"\b(\d+)\s*khung\b", low)
            m_bf = re.search(rf"(?:mỗi|1)\s*khung[^.\n]{{0,50}}?({NUM})\s*bit\b", low)
            m_rt = re.search(rf"({NUM})\s*(gbit/s|gbps|mbit/s|mbps|kbit/s|kbps|bit/s|bps)\b", s_clean, re.IGNORECASE)
            if m_nfr and m_bf and m_rt:
                r_m = {"bit/s": 1.0, "bps": 1.0, "kbit/s": 1e3, "kbps": 1e3, "mbit/s": 1e6, "mbps": 1e6, "gbit/s": 1e9, "gbps": 1e9}
                v_bps = _f(m_rt.group(1)) * r_m[m_rt.group(2).lower()]
                if v_bps > 0:
                    t_s = (int(m_nfr.group(1)) * _f(m_bf.group(1))) / v_bps
                    opts_joined = " ".join(str(v) for v in (options or {}).values()).lower()
                    if "ms" in opts_joined:
                        return "calc_multi_frame_tx_time_0b", round(t_s * 1e3, 6), "ms"
                    if any(u in opts_joined for u in ("µs", "μs", "us")):
                        return "calc_multi_frame_tx_time_0b", round(t_s * 1e6, 4), "µs"
                    return "calc_multi_frame_tx_time_0b", round(t_s * 1e6, 4), "µs"

        # 0m. Thay đổi tốc độ đường truyền (từ v1 lên/xuống v2) với độ dài khung cố định B bit -> giá trị mới (µs và ms)
        m_spd_chg = re.search(
            rf"từ\s+({NUM})\s*(gbit/s|gbps|mbit/s|mbps|kbit/s|kbps|bit/s|bps)\s*(?:lên|tới|đến|sang|xuống)\s*({NUM})\s*(gbit/s|gbps|mbit/s|mbps|kbit/s|kbps|bit/s|bps)",
            s_clean,
            re.IGNORECASE,
        )
        if m_spd_chg and re.search(r"thời\s+gian\s+truyền|giá\s+trị\s+mới", low):
            m_bits = re.search(rf"({NUM})\s*bit\b", low)
            if m_bits:
                r_m = {"bit/s": 1.0, "bps": 1.0, "kbit/s": 1e3, "kbps": 1e3, "mbit/s": 1e6, "mbps": 1e6, "gbit/s": 1e9, "gbps": 1e9}
                v2_bps = _f(m_spd_chg.group(3)) * r_m[m_spd_chg.group(4).lower()]
                b_len = _f(m_bits.group(1))
                if v2_bps > 0 and b_len > 0:
                    t2_s = b_len / v2_bps
                    t2_us = round(t2_s * 1e6, 6)
                    t2_ms = round(t2_s * 1e3, 8)
                    opts_joined = " ".join(str(v) for v in (options or {}).values()).lower()
                    if ("µs" in low or "μs" in low or "us" in low) and "ms" in low and ("ms" in opts_joined):
                        return "calc_speed_change_tx_pair_0b", [t2_us, t2_ms], ""
                    if "ms" in opts_joined and not any(u in opts_joined for u in ("µs", "μs", "us")):
                        return "calc_speed_change_tx_0b", t2_ms, "ms"
                    return "calc_speed_change_tx_0b", t2_us, "µs"

        # 0n. UART tắt/bỏ bit chẵn lẻ -> số bit giảm đi & số bit còn lại mỗi ký tự
        if "uart" in low and re.search(r"(?:tắt|bỏ|không\s+dùng)[^.\n]{0,20}chẵn\s+lẻ", low):
            m_tot = re.search(r"tổng\s*(?:cộng)?\s*(\d+)\s*bit", low)
            m_data = re.search(r"(\d+)\s*bit\s*dữ\s+liệu", low)
            m_start = re.search(r"(\d+)\s*bit\s*khởi\s+đầu", low)
            m_stop = re.search(r"(\d+)\s*bit\s*(?:kết\s+thúc|dừng|stop)", low)
            new_bits = None
            if m_tot:
                new_bits = int(m_tot.group(1)) - 1
            elif m_data:
                st_b = int(m_start.group(1)) if m_start else 1
                sp_b = int(m_stop.group(1)) if m_stop else 1
                new_bits = st_b + int(m_data.group(1)) + sp_b
            if new_bits is not None and new_bits >= 6:
                if re.search(r"giảm[^.\n]{0,20}bao\s+nhiêu", low) and re.search(r"bằng\s+bao\s+nhiêu|còn\s+bao\s+nhiêu", low):
                    return "calc_uart_parity_off_pair_0b", [1, new_bits], "bit"
                return "calc_uart_parity_off_0b", new_bits, "bit"

        # 1. RS-485: 1/N tải đơn vị (UL) và/hoặc 2 điện trở đầu cuối mắc song song (đơn hoặc ghép 2 đại lượng)
        if re.search(r"rs-?485|tải\s+đơn\s+vị|\bul\b|điện\s+trở\s+đầu\s+cuối", low):
            m_ul = re.search(r"1\s*/\s*(\d+)\s*(?:ul\b|tải\s+đơn\s+vị|unit\s+load)", low)
            has_par = bool(re.search(r"song\s+song|hai\s+điện\s+trở\s+đầu\s+cuối|mắc\s+ở\s+hai\s+đầu", low))
            res_vals = re.findall(rf"({NUM})\s*(?:ω|Ω|ohm\b)", s_clean, re.IGNORECASE)
            r1 = r2 = None
            if has_par and len(res_vals) == 1 and re.search(r"\b(?:hai|2)\s+điện\s+trở|\bđều\b", low):
                r1 = r2 = _f(res_vals[0])
            elif has_par and len(res_vals) == 2:
                r1, r2 = _f(res_vals[0]), _f(res_vals[1])

            if m_ul and r1 is not None and (is_multi_val or " và " in low):
                u_out = _run("calc_rs485_unit_load", {"unit_load_fraction": f"1/{m_ul.group(1)}", "standard_limit": 32})
                r_out = _run("calc_rs485_parallel_resistance", {"r1_ohm": r1, "r2_ohm": r2})
                if u_out and r_out:
                    q_tail = low.split(".")[-1] if "." in low else low
                    p_dev = q_tail.find("thiết bị") if "thiết bị" in q_tail else q_tail.find("trạm")
                    p_res = q_tail.find("điện trở") if "điện trở" in q_tail else q_tail.find("trở kháng")
                    if p_res >= 0 and (p_dev < 0 or p_res < p_dev):
                        vals = [float(r_out[0]), float(u_out[0])]
                    else:
                        vals = [float(u_out[0]), float(r_out[0])]
                    return "calc_rs485_unit_load+calc_rs485_parallel_resistance", vals, ""
            elif m_ul and r1 is None and not is_multi_val and not re.search(r"điện\s+trở|trở\s+kháng|dòng\s+điện|điện\s+áp", low):
                u_out = _run("calc_rs485_unit_load", {"unit_load_fraction": f"1/{m_ul.group(1)}", "standard_limit": 32})
                if u_out:
                    return "calc_rs485_unit_load", u_out[0], u_out[1]
            elif r1 is not None and not m_ul and not is_multi_val and not re.search(r"thiết\s+bị|trạm|tải\s+đơn\s+vị", low):
                r_out = _run("calc_rs485_parallel_resistance", {"r1_ohm": r1, "r2_ohm": r2})
                if r_out:
                    return "calc_rs485_parallel_resistance", r_out[0], r_out[1]

        # 21. Cặp khoảng lặng Modbus RTU (t1.5 và t3.5 cùng lúc) hoặc bộ ba (t1.5, t3.5, T_tx_N_byte)
        if (
            "modbus" in low
            and "rtu" in low
            and re.search(r"t[_\s]?1[.,]5|1[.,]5\s*(?:ký\s+tự|char)?", low)
            and re.search(r"t[_\s]?3[.,]5|3[.,]5\s*(?:ký\s+tự|char)?", low)
        ):
            m_rt = re.search(rf"({NUM})\s*(kbit/s|kbps|bit/s|bps|baud|bd)\b", s_clean, re.IGNORECASE)
            if m_rt:
                u_rt = m_rt.group(2).lower()
                baud_bps = _f(m_rt.group(1)) * (1e3 if u_rt.startswith("k") else 1.0)
                m_bpc = re.search(r"(\d+)\s*bit\s*/\s*(?:ký\s+tự|byte)", low)
                m_st_sp = re.search(r"(\d+)\s*start\s*\+\s*(\d+)\s*data(?:\s*\+\s*(\d+)\s*parity)?\s*\+\s*(\d+)\s*stop", low)
                m_no_par = re.search(r"(?:không(?:\s+dùng)?|tắt|bỏ)[^.\n]{0,20}(?:chẵn\s+lẻ|parity)", low)
                if m_bpc:
                    bpc = int(m_bpc.group(1))
                elif m_st_sp:
                    bpc = int(m_st_sp.group(1)) + int(m_st_sp.group(2)) + int(m_st_sp.group(3) or 0) + int(m_st_sp.group(4))
                elif m_no_par:
                    bpc = 10
                else:
                    bpc = 11
                m_fb = re.search(r"khung\s*(\d+)\s*byte\b", low) or re.search(r"(\d+)\s*byte\b", low)
                if m_fb and baud_bps > 0 and re.search(r"bộ\s+ba|khung\s*\d+\s*byte|thời\s+gian\s+truyền\s+xong", low):
                    n_bytes_mb = int(m_fb.group(1))
                    if n_bytes_mb > 0:
                        t15_ms = 0.75 if baud_bps > 19200.0 else (1.5 * bpc / baud_bps) * 1000.0
                        t35_ms = 1.75 if baud_bps > 19200.0 else (3.5 * bpc / baud_bps) * 1000.0
                        tx_ms = (n_bytes_mb * bpc / baud_bps) * 1000.0
                        return "calc_modbus_rtu_t15_t35_tx_triple_0b", [t15_ms, t35_ms, tx_ms], "ms"
                if 0 < baud_bps <= 19200.0:
                    t15_ms = (1.5 * bpc / baud_bps) * 1000.0
                    t35_ms = (3.5 * bpc / baud_bps) * 1000.0
                    pos15 = low.find("1.5") if "1.5" in low else low.find("1,5")
                    pos35 = low.find("3.5") if "3.5" in low else low.find("3,5")
                    pair_ms = [t35_ms, t15_ms] if (0 <= pos35 < pos15) else [t15_ms, t35_ms]
                    return "calc_modbus_rtu_t15_t35_pair", pair_ms, "ms"

        # 22. Cặp thời gian 1 bit (T_B) và chiều dài vật lý 1 bit trên dây dẫn (hỗ trợ cả bit/s lẫn tốc độ điều biến R_s Baud + M mức)
        if (
            re.search(r"thời\s+gian\s+(?:truyền\s+)?(?:1|một)\s*bit|chu\s+kỳ\s+(?:của\s+)?(?:1|một)\s*bit|\bt_?b\b", low)
            and re.search(r"chiều\s+dài\s+(?:vật\s+lý\s+)?(?:của\s+)?(?:1|một)\s*bit|\bl_?b\b", low)
        ):
            import math as _m_tb

            v_bps = 0.0
            m_rt = re.search(rf"({NUM})\s*(gbit/s|gbps|mbit/s|mbps|kbit/s|kbps|bit/s|bps)\b", s_clean, re.IGNORECASE)
            if m_rt:
                u_rt = m_rt.group(2).lower()
                mult_rt = 1e9 if u_rt.startswith("g") else (1e6 if u_rt.startswith("m") else (1e3 if u_rt.startswith("k") else 1.0))
                v_bps = _f(m_rt.group(1)) * mult_rt
            else:
                m_bd = re.search(rf"({NUM})\s*(mbaud|kbaud|baud|mbd|kbd|bd)\b", s_clean, re.IGNORECASE)
                m_lv = re.search(r"(?:m\s*=\s*|có\s+)?(\d+)\s*mức(?:\s*tín\s*hiệu)?", low)
                if m_bd:
                    u_bd = m_bd.group(2).lower()
                    mult_bd = 1e6 if u_bd.startswith("m") else (1e3 if u_bd.startswith("k") else 1.0)
                    r_baud = _f(m_bd.group(1)) * mult_bd
                    bits_per_sym = _m_tb.log2(int(m_lv.group(1))) if (m_lv and int(m_lv.group(1)) >= 2) else 1.0
                    v_bps = r_baud * bits_per_sym
            if v_bps > 0:
                vp = 2e8
                m_vp_sci = re.search(rf"({NUM})\s*(?:[*×x]\s*10\^?\s*([+-]?\d+)|e([+-]?\d+))\s*m\s*/\s*s\b", s_clean, re.IGNORECASE)
                if m_vp_sci:
                    vp = _f(m_vp_sci.group(1)) * (10.0 ** int(m_vp_sci.group(2) or m_vp_sci.group(3)))
                tb_s = 1.0 / v_bps
                l_bit_m = vp * tb_s
                opts_joined = " ".join(str(v) for v in (options or {}).values()).lower()
                if any(u in opts_joined for u in ("ns",)):
                    tb_val = tb_s * 1e9
                elif any(u in opts_joined for u in ("µs", "μs", "us")):
                    tb_val = tb_s * 1e6
                elif "ms" in opts_joined:
                    tb_val = tb_s * 1e3
                else:
                    tb_val = tb_s
                l_val = (l_bit_m / 1000.0) if re.search(r"\bkm\b", opts_joined) else l_bit_m
                return "calc_tb_and_bit_length_pair", [tb_val, l_val], ""

        # 23. Cặp tổng số bit HOẶC hiệu suất UART (data_bits / bpc) và thời gian truyền bức điện
        if (
            re.search(r"thời\s+gian\s+truyền", low)
            and re.search(r"tổng\s+số\s+bit|hiệu\s+suất", low)
            and re.search(r"\bbyte\b", low)
            and not re.search(r"shannon|nyquist|\bsnr\b", low)
        ):
            m_by = re.search(rf"({NUM})\s*byte\b", low)
            m_rt = re.search(rf"({NUM})\s*(gbit/s|gbps|mbit/s|mbps|kbit/s|kbps|bit/s|bps)\b", s_clean, re.IGNORECASE)
            if m_by and m_rt:
                n_bytes = _f(m_by.group(1))
                m_bpc = re.search(r"(\d+)\s*bit\s*/\s*(?:byte|ký\s+tự)", low)
                m_st_sp = re.search(r"(\d+)\s*start\s*\+\s*(\d+)\s*data\s*\+\s*(\d+)\s*parity\s*\+\s*(\d+)\s*stop", low)
                m_no_par = re.search(r"(?:không(?:\s+dùng)?|tắt|bỏ)[^.\n]{0,20}(?:chẵn\s+lẻ|parity)", low)
                if m_bpc:
                    bpc = int(m_bpc.group(1))
                    data_b = 8
                elif m_st_sp:
                    st_b, d_b, p_b, sp_b = int(m_st_sp.group(1)), int(m_st_sp.group(2)), int(m_st_sp.group(3)), int(m_st_sp.group(4))
                    bpc = st_b + d_b + p_b + sp_b
                    data_b = d_b
                elif m_no_par:
                    bpc = 10
                    data_b = 8
                else:
                    bpc = 11 if ("uart" in low or "profibus" in low) else 8
                    data_b = 8
                u_rt = m_rt.group(2).lower()
                mult_rt = 1e9 if u_rt.startswith("g") else (1e6 if u_rt.startswith("m") else (1e3 if u_rt.startswith("k") else 1.0))
                v_bps = _f(m_rt.group(1)) * mult_rt
                if n_bytes > 0 and v_bps > 0 and bpc > 0:
                    total_bits = n_bytes * bpc
                    tx_s = total_bits / v_bps
                    opts_joined = " ".join(str(v) for v in (options or {}).values()).lower()
                    if any(u in opts_joined for u in ("µs", "μs", "us")):
                        tx_val = tx_s * 1e6
                    elif "ms" in opts_joined:
                        tx_val = tx_s * 1e3
                    else:
                        tx_val = tx_s
                    if "hiệu suất" in low:
                        eff_pct = (data_b / float(bpc)) * 100.0
                        p_tx = low.find("thời gian truyền")
                        p_ef = low.find("hiệu suất")
                        pair_ue = [eff_pct, tx_val] if (0 <= p_ef < p_tx) else [tx_val, eff_pct]
                        return "calc_uart_tx_time_and_eff_pair", pair_ue, ""
                    return "calc_uart_bits_and_tx_time_pair", [total_bits, tx_val], ""

        # 24. Cặp số bit lỗi phát hiện tối đa và sửa tối đa theo khoảng cách Hamming d_min (S21)
        if (
            re.search(r"hamming|\bd_?min\b|\bhd\b", low)
            and re.search(r"phát\s+hiện", low)
            and re.search(r"\bsửa\b", low)
        ):
            m_hd = re.search(r"(?:d_?min|hd|hamming[^.\n]{0,20}?)\s*(?:=|bằng|là)\s*(\d+)", low)
            if m_hd:
                d_min = int(m_hd.group(1))
                if d_min >= 2:
                    det_max = d_min - 1
                    cor_max = (d_min - 1) // 2
                    p_det = low.find("phát hiện")
                    p_cor = low.find("sửa")
                    pair_hc = [cor_max, det_max] if (0 <= p_cor < p_det) else [det_max, cor_max]
                    return "calc_hamming_detect_correct_pair", pair_hc, ""

        # 25. Tốc độ điều biến (Baud) cho mã hóa Manchester: Baud = 2 * BitRate (S18)
        if "manchester" in low and re.search(r"baud|tốc\s+độ\s+điều\s+biến", low) and not re.search(r"hiệu\s+suất|chiều\s+dài", low):
            m_rt = re.search(rf"({NUM})\s*(gbit/s|gbps|mbit/s|mbps|kbit/s|kbps|bit/s|bps)\b", s_clean, re.IGNORECASE)
            if m_rt:
                u_rt = m_rt.group(2).lower()
                mult_rt = 1e9 if u_rt.startswith("g") else (1e6 if u_rt.startswith("m") else (1e3 if u_rt.startswith("k") else 1.0))
                baud_bd = 2.0 * _f(m_rt.group(1)) * mult_rt
                opts_joined = " ".join(str(v) for v in (options or {}).values()).lower()
                if "mbd" in opts_joined or "mbaud" in opts_joined:
                    return "calc_manchester_baud_rate_0b", baud_bd / 1e6, ""
                if "kbd" in opts_joined or "kbaud" in opts_joined:
                    return "calc_manchester_baud_rate_0b", baud_bd / 1e3, ""
                return "calc_manchester_baud_rate_0b", baud_bd, "Bd"

        # 15b. Cặp thời gian lan truyền T_S và chiều dài khung tối thiểu n_min của CSMA/CD
        if (
            re.search(r"csma\s*/\s*cd", low)
            and re.search(r"thời\s+gian\s+lan\s+truyền|\bt_?s\b", low)
            and re.search(r"(?:chiều\s+dài|kích\s+thước)\s+(?:bức\s+điện|khung|gói)\s+tối\s+thiểu|\bn_?min\b", low)
        ):
            m_rt = re.search(rf"({NUM})\s*(gbit/s|gbps|mbit/s|mbps|kbit/s|kbps|bit/s|bps)\b", s_clean, re.IGNORECASE)
            m_len = re.search(rf"({NUM})\s*(km|m)\b(?!\s*/)", s_clean, re.IGNORECASE)
            if m_rt and m_len:
                l_m = _f(m_len.group(1)) * (1000.0 if m_len.group(2).lower() == "km" else 1.0)
                u_rt = m_rt.group(2).lower()
                mult_rt = 1e9 if u_rt.startswith("g") else (1e6 if u_rt.startswith("m") else (1e3 if u_rt.startswith("k") else 1.0))
                v_bps = _f(m_rt.group(1)) * mult_rt
                vp = 2e8
                m_vp_sci = re.search(rf"({NUM})\s*(?:[*×x]\s*10\^?\s*([+-]?\d+)|e([+-]?\d+))\s*m\s*/\s*s\b", s_clean, re.IGNORECASE)
                if m_vp_sci:
                    exp_s = m_vp_sci.group(2) or m_vp_sci.group(3)
                    vp = _f(m_vp_sci.group(1)) * (10.0 ** int(exp_s))
                ts_s = l_m / vp
                n_min = 2.0 * ts_s * v_bps
                opts_joined = " ".join(str(v) for v in (options or {}).values()).lower()
                if any(u in opts_joined for u in ("µs", "μs", "us")):
                    ts_val = ts_s * 1e6
                elif "ms" in opts_joined:
                    ts_val = ts_s * 1e3
                else:
                    ts_val = ts_s
                return "calc_csma_cd_ts_and_min_frame", [ts_val, n_min], ""

        # 0o. Thời gian trung bình giữa hai lần lỗi không phát hiện được: T_MTBF = n / (v * R)
        if re.search(r"mtbf|giữa\s+hai\s+lần\s+lỗi|t[ỉỷ]\s+lệ\s+lỗi\s+còn\s+lại", low) and not is_multi_val:
            m_n_mtbf = re.search(rf"\bn\s*=\s*({NUM})\s*(byte|bit)?\b|(?:chiều\s+dài|bức\s+điện|khung)[^.\n]{{0,30}}?({NUM})\s*(byte|bit)\b", s_clean, re.IGNORECASE)
            m_v_mtbf = re.search(rf"({NUM})\s*(gbit/s|gbps|mbit/s|mbps|kbit/s|kbps|bit/s|bps)\b", s_clean, re.IGNORECASE)
            m_r_sci = re.search(r"\br\s*=\s*(?:(\d+(?:[.,]\d+)?)\s*(?:[*×x]\s*)?)?10\s*\^\s*\{?\s*([\-\+]?\d+)\s*\}?", s_clean, re.IGNORECASE)
            m_r_dec = re.search(r"\br\s*=\s*(0[.,]\d+(?:e[\-\+]?\d+)?)\b", s_clean, re.IGNORECASE)
            if m_n_mtbf and m_v_mtbf:
                n_raw = _f(m_n_mtbf.group(1) or m_n_mtbf.group(3))
                n_unit = (m_n_mtbf.group(2) or m_n_mtbf.group(4) or "bit").lower()
                bpb_mtbf = (11.0 if "uart" in low else 8.0) if n_unit == "byte" else 1.0
                n_bits = n_raw * bpb_mtbf
                u_rt = m_v_mtbf.group(2).lower()
                mult_rt = 1e9 if u_rt.startswith("g") else (1e6 if u_rt.startswith("m") else (1e3 if u_rt.startswith("k") else 1.0))
                v_bps = _f(m_v_mtbf.group(1)) * mult_rt
                r_val = None
                if m_r_sci:
                    coef = _f(m_r_sci.group(1)) if m_r_sci.group(1) else 1.0
                    r_val = coef * (10.0 ** int(m_r_sci.group(2)))
                elif m_r_dec:
                    r_val = _f(m_r_dec.group(1))
                if r_val is not None and r_val > 0 and n_bits > 0 and v_bps > 0:
                    t_mtbf_s = n_bits / (v_bps * r_val)
                    return "calc_mtbf_residual_error_0b", t_mtbf_s, "s"

        # 0r. Suy hao tuyến cáp (dB) + Dung lượng Shannon tại đầu thu (SNR_rx dB)
        if re.search(r"suy\s+hao", low) and re.search(r"shannon", low):
            import math as _m_att_sh

            m_alpha = re.search(rf"({NUM})\s*db\s*/\s*(?:(\d+(?:[.,]\d+)?)\s*)?(km|m)\b", s_clean, re.IGNORECASE)
            m_bw = re.search(rf"({NUM})\s*(ghz|mhz|khz|hz)\b", s_clean, re.IGNORECASE)
            m_snr_final = re.search(r"(?:còn(?:\s+lại)?|tại\s+đầu\s+thu)[^.\n]{0,20}\bsnr\s*=\s*(-?\d+(?:[.,]\d+)?)\s*db\b", low)
            snr_all = re.findall(rf"(-?{NUM})\s*db\b", low)
            if m_alpha and m_bw:
                alpha = _f(m_alpha.group(1))
                ref_num = _f(m_alpha.group(2)) if m_alpha.group(2) else 1.0
                ref_m = ref_num * (1000.0 if m_alpha.group(3).lower() == "km" else 1.0)
                rest_att = s_clean[: m_alpha.start()] + " " + s_clean[m_alpha.end() :]
                m_len = re.search(rf"({NUM})\s*(km|m)\b(?!\s*/)", rest_att, re.IGNORECASE)
                if m_len and ref_m > 0:
                    l_m = _f(m_len.group(1)) * (1000.0 if m_len.group(2).lower() == "km" else 1.0)
                    loss_db = alpha * (l_m / ref_m)
                    hz_m = {"hz": 1.0, "khz": 1e3, "mhz": 1e6, "ghz": 1e9}
                    b_hz = _f(m_bw.group(1)) * hz_m[m_bw.group(2).lower()]
                    snr_rx_db = None
                    if m_snr_final:
                        snr_rx_db = float(m_snr_final.group(1).replace(",", "."))
                    else:
                        m_init = re.search(rf"({NUM})\s*db\s*ban\s*đầu", low)
                        if m_init:
                            snr_rx_db = _f(m_init.group(1)) - loss_db
                        elif snr_all:
                            snr_rx_db = float(snr_all[-1].replace(",", "."))
                    if snr_rx_db is not None and b_hz > 0:
                        c_bps = b_hz * _m_att_sh.log2(1.0 + (10.0 ** (snr_rx_db / 10.0)))
                        opts_joined = " ".join(str(v) for v in (options or {}).values()).lower()
                        if "mbit/s" in opts_joined or "mbps" in opts_joined:
                            c_val = c_bps / 1e6
                        elif "kbit/s" in opts_joined or "kbps" in opts_joined:
                            c_val = c_bps / 1e3
                        else:
                            c_val = c_bps
                        return "calc_attenuation_and_shannon_pair_0b", [loss_db, c_val], ""

        # 0s. Dung lượng Shannon + Thời gian truyền gói tin N byte/bit ở tốc độ dung lượng C
        if "shannon" in low and re.search(r"truyền[^.\n]{0,30}(?:gói|bức\s+điện|khung)|thời\s+gian\s+(?:cần\s+thiết|truyền)", low) and not is_multi_val:
            import math as _m_sh_tx

            m_bw = re.search(rf"({NUM})\s*(ghz|mhz|khz|hz)\b", s_clean, re.IGNORECASE)
            m_snr = re.search(rf"(?:snr\.?|s/n)[^0-9\-]{{0,10}}(-?{NUM})\s*db\b", low) or re.search(rf"(-?{NUM})\s*db\b", low)
            m_pkt = re.search(rf"({NUM})\s*(byte|bit)\b", low)
            if m_bw and m_snr and m_pkt:
                hz_m = {"hz": 1.0, "khz": 1e3, "mhz": 1e6, "ghz": 1e9}
                b_hz = _f(m_bw.group(1)) * hz_m[m_bw.group(2).lower()]
                snr_db = float(m_snr.group(1).replace(",", "."))
                pkt_bits = _f(m_pkt.group(1)) * (8.0 if m_pkt.group(2).lower() == "byte" else 1.0)
                if b_hz > 0 and pkt_bits > 0:
                    c_bps = b_hz * _m_sh_tx.log2(1.0 + (10.0 ** (snr_db / 10.0)))
                    if c_bps > 0:
                        return "calc_shannon_packet_tx_time_0b", pkt_bits / c_bps, "s"

        # 0p. Bộ giải SymPy tổng quát an toàn (< 2ms) khi đề bài cho sẵn phương trình tường minh LHS = RHS và gán đủ biến
        if options and len(options) >= 2:
            eq_hit = TwoSpeedEngine._try_explicit_equation_sympy_0b(s_clean, options)
            if eq_hit is not None:
                return eq_hit

        if is_multi_val:
            return None

        # 2. Modbus RTU khoảng lặng t3.5 / t1.5
        if "modbus" in low:
            has_35 = bool(re.search(r"t\s*3[.,]5|3[.,]5\s*ký\s*tự", low))
            has_15 = bool(re.search(r"t\s*1[.,]5|1[.,]5\s*ký\s*tự", low))
            if has_35 ^ has_15:
                m_rt = re.search(rf"({NUM})\s*(kbit/s|kbps|kb/s|bit/s|bps|baud)\b", s_clean, re.IGNORECASE)
                if m_rt:
                    m_bpc = re.search(r"(\d+)\s*bit\s*/\s*(?:ký\s*tự|byte)", low)
                    bpc = int(m_bpc.group(1)) if m_bpc else 11
                    out = _run(
                        "calc_modbus_rtu_t35_t15",
                        {"baud_rate": f"{_f(m_rt.group(1))} {m_rt.group(2)}", "bits_per_char": bpc, "target": "t35" if has_35 else "t15"},
                    )
                    if out:
                        return "calc_modbus_rtu_t35_t15", out[0], out[1]

        # 3. Chu kỳ quét AS-i (tôn trọng công thức T_cycle ≈ 156 µs*(N_slave + 1) nếu đề ghi tường minh)
        if re.search(r"\bas-?i\b", low) and "chu kỳ" in low:
            m_sl = re.search(r"(?:n_?slave\s*=\s*|có\s+)?(\d+)\s*(?:slave|trạm\s*tớ|thiết\s*bị)", low)
            if m_sl:
                ext = bool(re.search(r"v\s*2[.,]1|mở\s+rộng", low))
                m_tus = re.search(rf"({NUM})\s*(?:µs|μs|us)\b", s_clean, re.IGNORECASE)
                if m_tus and not ext:
                    add_k = 1 if re.search(r"(?:n_?slave|\bn)\s*\+\s*1\b", low) else 2
                    t_ms = (int(m_sl.group(1)) + add_k) * _f(m_tus.group(1)) / 1000.0
                    return "calc_asi_cycle_time_explicit", t_ms, "ms"
                out = _run("calc_asi_cycle_time", {"num_slaves": int(m_sl.group(1)), "is_extended_v21": ext})
                if out:
                    return "calc_asi_cycle_time", out[0], out[1]

        # 4. Ethernet slot time (512 bit)
        if re.search(r"slot\s*time|thời\s*gian\s*khe", low) and not re.search(r"chiều\s+dài|khoảng\s+cách|cáp", low):
            m_rt = re.search(rf"({NUM})\s*(gbit/s|gbps|mbit/s|mbps|kbit/s|kbps|bit/s|bps)\b", s_clean, re.IGNORECASE)
            if m_rt:
                out = _run("calc_ethernet_slot_time", {"bit_rate_bps": f"{_f(m_rt.group(1))} {m_rt.group(2)}", "slot_bits": 512})
                if out:
                    return "calc_ethernet_slot_time", out[0], out[1]

        # 5. Tốc độ baud mã hóa Manchester
        if "manchester" in low and re.search(r"tốc\s+độ\s+(?:baud|tín\s+hiệu|điều\s+biến)", low):
            m_rt = re.search(rf"({NUM})\s*(gbit/s|gbps|mbit/s|mbps|kbit/s|kbps|bit/s|bps)\b", s_clean, re.IGNORECASE)
            if m_rt:
                out = _run("calc_manchester_baud_rate", {"bit_rate_bps": f"{_f(m_rt.group(1))} {m_rt.group(2)}"})
                if out:
                    return "calc_manchester_baud_rate", out[0], out[1]

        # 6a. Nhồi bit xác định 0B (Bit Stuffing — HDLC/chuẩn giáo trình Tr. 90 & CAN)
        if re.search(r"nhồi\s+bit|bit\s+stuffing|chèn\s+thêm\s+(?:một\s+|1\s+)?bit\s+0", low) and re.search(r"chuỗi\s+bit|dãy\s+bit|sau\s+khi\s+nhồi", low):
            m_bs_data = re.search(r"(?:chuỗi\s+dữ\s+liệu(?:\s+gốc)?|dữ\s+liệu(?:\s+gốc)?|dãy\s+bit(?:\s+gốc)?|chuỗi\s+bit(?:\s+gốc)?)\s*(?:=|là|:)?\s*([01]{6,})\b", low)
            if m_bs_data:
                raw_bits = m_bs_data.group(1)
                m_run = re.search(r"(\d+)\s*bit\s*(?:1|giống\s+nhau)\s*liên\s+tiếp", low)
                run_k = int(m_run.group(1)) if m_run else 5
                is_same_rule = bool(re.search(r"giống\s+nhau\s+liên\s+tiếp|\bcan\b", low)) and not re.search(r"bit\s+1\s+liên\s+tiếp", low)
                if 2 <= run_k <= 16:
                    out_b: list[str] = []
                    if is_same_rule:
                        prev_c = ""
                        cnt = 0
                        for ch in raw_bits:
                            out_b.append(ch)
                            cnt = (cnt + 1) if ch == prev_c else 1
                            prev_c = ch
                            if cnt == run_k:
                                out_b.append("0" if ch == "1" else "1")
                                prev_c = out_b[-1]
                                cnt = 1
                    else:
                        cnt1 = 0
                        for ch in raw_bits:
                            out_b.append(ch)
                            if ch == "1":
                                cnt1 += 1
                                if cnt1 == run_k:
                                    out_b.append("0")
                                    cnt1 = 0
                            else:
                                cnt1 = 0
                    return "calc_bit_stuffing_0b", "".join(out_b), "bits_str"

        # 6b. Chia mạng con IPv4 đều & VLSM xác định 0B (ipaddress chuẩn Python, < 1ms)
        m_cidr = re.search(r"\b(\d{1,3}(?:\.\d{1,3}){3}/\d{1,2})\b", s_clean)
        if m_cidr and re.search(r"\b(?:vlsm|subnet|mạng\s+con|broadcast)\b", low):
            import ipaddress as _ipaddr
            import math as _m_ip

            try:
                base_net = _ipaddr.ip_network(m_cidr.group(1), strict=False)
            except Exception:
                base_net = None
            if base_net is not None:
                # Dạng 1: VLSM từ lớn đến nhỏ cho nhiều phòng/nhánh (multi_choice)
                if "vlsm" in low and options:
                    host_reqs = [int(x) for x in re.findall(r"\(\s*(\d+)\s*host\s*\)", low)]
                    if len(host_reqs) >= 2:
                        host_reqs_sorted = sorted(host_reqs, reverse=True)
                        cur_ip = int(base_net.network_address)
                        allocs: list[tuple[str, int]] = []
                        ok_vlsm = True
                        for h_need in host_reqs_sorted:
                            h_bits = max(2, int(_m_ip.ceil(_m_ip.log2(h_need + 2))))
                            pref = 32 - h_bits
                            blk_sz = 1 << h_bits
                            if cur_ip % blk_sz != 0:
                                cur_ip = ((cur_ip // blk_sz) + 1) * blk_sz
                            sub_n = _ipaddr.IPv4Network((cur_ip, pref), strict=True)
                            if not sub_n.subnet_of(base_net):
                                ok_vlsm = False
                                break
                            allocs.append((str(sub_n), blk_sz - 2))
                            cur_ip += blk_sz
                        if ok_vlsm and allocs:
                            alloc_map = dict(allocs)
                            true_lbls: list[str] = []
                            for lbl in sorted(options.keys()):
                                o_txt = str(options[lbl])
                                m_oc = re.search(r"\b(\d{1,3}(?:\.\d{1,3}){3}/\d{1,2})\b", o_txt)
                                if not m_oc:
                                    continue
                                oc = m_oc.group(1)
                                if oc not in alloc_map:
                                    continue
                                m_oh = re.search(r"\(\s*(\d+)\s*host", o_txt, re.IGNORECASE)
                                if m_oh and int(m_oh.group(1)) != alloc_map[oc]:
                                    continue
                                true_lbls.append(lbl)
                            if true_lbls:
                                return "calc_vlsm_0b", true_lbls, "multi_labels"
                # Dạng 2: Chia thành N subnet bằng nhau -> hỏi Broadcast / Network / Host của subnet thứ k
                m_nsub = re.search(r"thành\s+(\d+)\s*subnet(?:\s+bằng\s+nhau)?", low)
                ksub_hits = re.findall(r"subnet\s+thứ\s+(\d+)", low)
                if m_nsub and ksub_hits:
                    n_sub = int(m_nsub.group(1))
                    k_sub = int(ksub_hits[-1])
                    if n_sub >= 2 and (n_sub & (n_sub - 1)) == 0 and 1 <= k_sub <= n_sub:
                        diff = int(_m_ip.log2(n_sub))
                        if base_net.prefixlen + diff <= 30:
                            subs = list(base_net.subnets(prefixlen_diff=diff))
                            tgt_sub = subs[k_sub - 1]
                            if "broadcast" in low:
                                return "calc_ipv4_subnet_0b", str(tgt_sub.broadcast_address), "exact_str"
                            if re.search(r"địa\s+chỉ\s+mạng|network\s+address", low):
                                return "calc_ipv4_subnet_0b", str(tgt_sub.network_address), "exact_str"
                            if re.search(r"host\s+đầu|đầu\s+tiên", low):
                                return "calc_ipv4_subnet_0b", str(tgt_sub.network_address + 1), "exact_str"
                            if re.search(r"host\s+cuối|cuối\s+cùng", low):
                                return "calc_ipv4_subnet_0b", str(tgt_sub.broadcast_address - 1), "exact_str"

        # 6. Phần dư CRC chia đa thức nhị phân (+ khung bit hoàn chỉnh ghép FCS + bài ghép Hamming d_min + CRC + đa thức G(x))
        if ("crc" in low or "đa thức sinh" in low or "fcs" in low) and re.search(r"phần\s+dư|dư|chuỗi\s+kiểm\s+tra|fcs|khung\s+bit\s+hoàn\s+chỉnh|được\s+phát\s+đi", low):
            m_d = re.search(r"(?:dữ\s+liệu(?:\s+cần\s+truyền)?|khung|tin|\bd\s*=|\bi\s*=|\bm\s*=)[^01\n]{0,30}\b([01]{4,})\b", low)
            m_g = re.search(
                r"(?:đa\s+thức(?:\s+sinh|\s+phát)?|g(?:\(x\))?\s*=)[^\n]{0,75}?(?:\(\s*(?:g\s*=\s*)?([01]{3,})\s*\)|\bg\s*=\s*([01]{3,})\b)",
                low,
            ) or re.search(
                r"(?:đa\s+thức(?:\s+sinh|\s+phát)?|g(?:\(x\))?\s*=)[^01\n]{0,25}\b([01]{3,})\b",
                low,
            )
            gen_bits: str | None = (m_g.group(1) or (m_g.group(2) if m_g.lastindex and m_g.lastindex >= 2 else None)) if m_g else None
            if gen_bits is None:
                m_poly = re.search(r"g\s*\(\s*x\s*\)\s*=\s*([x0-9\^\+\s]+)", low)
                if m_poly:
                    poly_s = m_poly.group(1)
                    degs: set[int] = set()
                    for m_pow in re.finditer(r"x\s*\^\s*(\d+)", poly_s):
                        degs.add(int(m_pow.group(1)))
                    if re.search(r"(?<!\^)\bx\b(?!\s*\^)", poly_s):
                        degs.add(1)
                    if re.search(r"(?:^|\+)\s*1\b", poly_s):
                        degs.add(0)
                    if degs and max(degs) >= 2 and max(degs) <= 32:
                        max_d = max(degs)
                        gen_bits = "".join("1" if d in degs else "0" for d in range(max_d, -1, -1))
            if m_d and gen_bits and m_d.group(1) != gen_bits:
                data_bits_val = m_d.group(1)
                out = _run("calc_crc_remainder", {"data_bits_str": data_bits_val, "generator_poly_str": gen_bits})
                if out:
                    crc_bits = str(out[0])
                    m_dm_crc = re.search(r"(?:khoảng\s+cách\s+hamming(?:\s+tối\s+thiểu)?|d_?min|\bhd\b)\s*(?:=|bằng|là|:)?\s*(\d+)", low)
                    if m_dm_crc and re.search(r"e_?d|e_?c|phát\s+hiện|sửa", low):
                        dm_v = int(m_dm_crc.group(1))
                        if 2 <= dm_v <= 64:
                            return "calc_hamming_crc_0b", [dm_v - 1, (dm_v - 1) // 2, crc_bits], "hamming_crc"
                    want_full_frame = bool(re.search(r"khung\s+bit\s+hoàn\s+chỉnh|ghép\s+với\s+phần\s+dư|được\s+phát\s+đi|được\s+truyền\s+đi|sau\s+khi\s+thêm[^.\n]{0,20}(?:fcs|dư)", low))
                    if want_full_frame:
                        return "calc_crc_frame_0b", data_bits_val + crc_bits, "bits_str"
                    return "calc_crc_remainder", crc_bits, out[1]

        # 7. Thời gian truyền 1 khung UART theo số byte & bits_per_byte tường minh
        if re.search(r"thời\s+gian\s+truyền", low) and not re.search(r"\b(?:1|một)\s+bit|chu\s+kỳ|hiệu\s+suất|trễ\s+lan\s+truyền|tổng\s+thời\s+gian|slave|trạm\s+tớ|\bcan\b|rỗi|đồng\s+bộ", low):
            m_by = re.search(rf"({NUM})\s*byte\b", low)
            m_rt = re.search(rf"({NUM})\s*(gbit/s|gbps|mbit/s|mbps|kbit/s|kbps|bit/s|bps)\b", s_clean, re.IGNORECASE)
            m_bpb = re.search(r"(\d+)\s*bit(?:\s*/\s*(?:byte|ký\s*tự)|\b[^.\n]{0,20}uart)", low)
            if m_by and m_rt and m_bpb:
                out = _run(
                    "calc_frame_tx_time",
                    {"num_bytes": _f(m_by.group(1)), "bits_per_byte": int(m_bpb.group(1)), "bit_rate_bps": f"{_f(m_rt.group(1))} {m_rt.group(2)}"},
                )
                if out:
                    return "calc_frame_tx_time", out[0], out[1]

        # 8. Khoảng cách Hamming d_min (phát hiện lỗi HOẶC sửa lỗi — phủ cả 'số bit lỗi tối đa có thể tự động sửa được')
        m_hd = re.search(r"(?:khoảng\s+cách\s+hamming|d_?min|\bhd\b)\s*(?:=|bằng|là|:)?\s*(\d+)", low)
        if m_hd:
            want_det = bool(re.search(r"phát\s+hiện", low))
            want_cor = bool(re.search(r"(?:tự\s+động\s+)?sửa(?:\s+được|\s+lỗi|\s+tối\s+đa)|khắc\s+phục\s+lỗi", low))
            if want_det and not want_cor:
                out = _run("calc_hamming_error_detect", {"d_min": int(m_hd.group(1))})
                if out:
                    return "calc_hamming_error_detect", out[0], out[1]
            elif want_cor and not want_det:
                out = _run("calc_hamming_error_correct", {"d_min": int(m_hd.group(1))})
                if out:
                    return "calc_hamming_error_correct", out[0], out[1]

        # 9. Suy hao cáp (dB/100m)
        if "suy hao" in low:
            m_att = re.search(rf"({NUM})\s*db\s*/\s*100\s*m", low)
            if m_att:
                rest = s_clean[: m_att.start()] + " " + s_clean[m_att.end() :]
                m_len = re.search(rf"({NUM})\s*(km|m)\b(?!\s*/)", rest, re.IGNORECASE)
                if m_len:
                    out = _run(
                        "calc_cable_attenuation_db",
                        {"attenuation_per_100m": _f(m_att.group(1)), "length_m": f"{_f(m_len.group(1))} {m_len.group(2)}"},
                    )
                    if out:
                        return "calc_cable_attenuation_db", out[0], out[1]

        # 10. Nyquist / Shannon đơn đại lượng
        if "nyquist" in low and "shannon" not in low:
            m_bw = re.search(rf"({NUM})\s*(ghz|mhz|khz|hz)\b", s_clean, re.IGNORECASE)
            m_lv = re.search(r"(\d+)\s*(?:mức|trạng\s*thái)", low)
            if m_bw and m_lv:
                out = _run("calc_nyquist_capacity", {"bandwidth_hz": f"{_f(m_bw.group(1))} {m_bw.group(2)}", "levels_M": int(m_lv.group(1))})
                if out:
                    return "calc_nyquist_capacity", out[0], out[1]
        if "shannon" in low and "nyquist" not in low:
            m_bw = re.search(rf"({NUM})\s*(ghz|mhz|khz|hz)\b", s_clean, re.IGNORECASE)
            m_snr = re.search(rf"({NUM})\s*db\b", s_clean, re.IGNORECASE)
            if m_bw and m_snr:
                out = _run("calc_shannon_capacity", {"bandwidth_hz": f"{_f(m_bw.group(1))} {m_bw.group(2)}", "snr_db": _f(m_snr.group(1))})
                if out:
                    return "calc_shannon_capacity", out[0], out[1]

        # 11. Hiệu suất khung truyền (data_bytes + overhead_bytes, hỗ trợ UART 11 bit/byte)
        if "hiệu suất" in low and not re.search(r"tốc\s+độ\s+hiệu\s+dụng|thông\s+lượng|tỉ\s+lệ\s+bit\s+lỗi|tỷ\s+lệ\s+bit\s+lỗi|\bp\s*=", low):
            m_db = re.search(rf"({NUM})\s*byte\s+(?:dữ\s+liệu|thông\s+tin|tải)", low)
            m_ob = re.search(rf"({NUM})\s*byte\s+(?:mào\s+đầu|overhead|điều\s+khiển|kiểm\s+soát|phụ|kết\s+thúc)", low)
            m_bpb = re.search(r"(\d+)\s*bit(?:\s*/\s*(?:byte|ký\s*tự)|\b[^.\n]{0,20}uart)", low)
            if m_db and m_ob:
                bpb = int(m_bpb.group(1)) if m_bpb else (11 if "uart" in low else 8)
                out = _run(
                    "calc_frame_efficiency",
                    {"data_bytes": _f(m_db.group(1)), "overhead_bytes": _f(m_ob.group(1)), "bits_per_byte": bpb},
                )
                if out:
                    return "calc_frame_efficiency", out[0], out[1]

        # 12. Thời gian truyền 1 bit (T_B)
        if re.search(r"thời\s+gian\s+(?:truyền\s+)?(?:1|một)\s+bit|\bt_?b\b|độ\s+rộng\s+(?:1|một)\s+bit", low) and not re.search(
            r"t_?s|lan\s+truyền|tỷ\s*lệ|tỉ\s*lệ|chiều\s+dài\s+(?:1|một)\s+bit|khung|byte|chu\s+kỳ|hiệu\s+suất", low
        ):
            m_rt = re.search(rf"({NUM})\s*(gbit/s|gbps|mbit/s|mbps|kbit/s|kbps|kb/s|bit/s|bps)\b", s_clean, re.IGNORECASE)
            if m_rt:
                out = _run("calc_bit_duration", {"bit_rate_bps": f"{_f(m_rt.group(1))} {m_rt.group(2)}"})
                if out:
                    return "calc_bit_duration", out[0], out[1]

        # 13. Thời gian lan truyền tín hiệu (T_S)
        if re.search(r"(?:thời\s+gian|trễ)\s+lan\s+truyền|\bt_?s\b", low) and not re.search(
            r"t_?b|tỷ\s*lệ|tỉ\s*lệ|csma|chiều\s+dài\s+(?:khung|bức\s+điện)|tổng\s+thời\s+gian", low
        ):
            m_len = re.search(rf"({NUM})\s*(km|m)\b(?!\s*/)", s_clean, re.IGNORECASE)
            if m_len:
                m_spd = re.search(rf"({NUM})\s*m\s*/\s*s\b", s_clean, re.IGNORECASE)
                args_ts: dict[str, Any] = {"distance_m": f"{_f(m_len.group(1))} {m_len.group(2)}"}
                if m_spd:
                    args_ts["propagation_speed"] = _f(m_spd.group(1))
                else:
                    m_eps = re.search(rf"(?:hằng\s+số\s+điện\s+môi|epsilon|ε)\s*(?:=|≈|bằng|là|:)?\s*({NUM})", low)
                    if m_eps:
                        args_ts["epsilon"] = _f(m_eps.group(1))
                out = _run("calc_propagation_delay", args_ts)
                if out:
                    return "calc_propagation_delay", out[0], out[1]

        # 14. Quy đổi đơn vị lượng thông tin chuẩn 2006 (bit, byte, kbit, kB/kByte, Mbit, MB/MByte, Gbit, GB/GByte)
        if re.search(r"tương\s+đương|quy\s+đổi|đổi\s+sang|bằng\s+bao\s+nhiêu\s+(?:bit|byte|kbit|kbyte|kb|mbit|mbyte|mb|gbit|gbyte|gb)\b", low) and not re.search(
            r"bit/s|bps|baud|hz|thời\s+gian|hiệu\s+suất|khung|uart|\bcan\b|chu\s+kỳ", low
        ):
            no_paren = re.sub(r"\([^)]*\)", " ", s_clean)
            unit_du = r"GByte|Gbyte|MByte|Mbyte|kByte|kbyte|Gbit|Mbit|kbit|GB|MB|kB|byte|Byte|bit"
            m_from = re.search(rf"({NUM})\s*({unit_du})\b", no_paren)
            m_to = re.search(rf"(?:bao\s+nhiêu|sang|thành|đơn\s+vị)\s+({unit_du})\b", no_paren)
            if m_from and m_to and m_from.group(2).lower() != m_to.group(1).lower():
                out = _run("convert_data_units", {"value": _f(m_from.group(1)), "from_unit": m_from.group(2), "to_unit": m_to.group(1)})
                if out:
                    return "convert_data_units", out[0], out[1]

        # 15. Tốc độ bit từ tốc độ điều chế Baud & số mức/trạng thái tín hiệu M
        if re.search(r"\bbaud\b", low) and re.search(r"tốc\s+độ\s+(?:truyền\s+)?bit", low) and not re.search(r"manchester|nyquist|shannon|modbus", low):
            m_bd = re.search(rf"({NUM})\s*(mbaud|kbaud|baud)\b", s_clean, re.IGNORECASE)
            m_lv = re.search(r"(\d+)\s*(?:mức|trạng\s*thái)", low)
            if m_bd and m_lv:
                u_bd = m_bd.group(2).lower()
                bd_val = _f(m_bd.group(1)) * (1e6 if u_bd == "mbaud" else 1e3 if u_bd == "kbaud" else 1.0)
                out = _run("calc_bit_rate_from_baud", {"baud_rate": bd_val, "levels_M": int(m_lv.group(1))})
                if out:
                    return "calc_bit_rate_from_baud", out[0], out[1]

        # 16. Chiều dài khung / bức điện tối thiểu CSMA/CD
        if re.search(r"csma\s*/\s*cd", low) and re.search(r"(?:chiều\s+dài|kích\s+thước)\s+(?:bức\s+điện|khung|gói)\s+tối\s+thiểu", low):
            m_rt = re.search(rf"({NUM})\s*(gbit/s|gbps|mbit/s|mbps|kbit/s|kbps|bit/s|bps)\b", s_clean, re.IGNORECASE)
            m_len = re.search(rf"({NUM})\s*(km|m)\b(?!\s*/)", s_clean, re.IGNORECASE)
            if m_rt and m_len:
                m_spd = re.search(rf"({NUM})\s*m\s*/\s*s\b", s_clean, re.IGNORECASE)
                args_csma: dict[str, Any] = {
                    "max_distance_m": f"{_f(m_len.group(1))} {m_len.group(2)}",
                    "bit_rate_bps": f"{_f(m_rt.group(1))} {m_rt.group(2)}",
                }
                if m_spd:
                    args_csma["prop_speed"] = _f(m_spd.group(1))
                out = _run("calc_csma_cd_min_frame", args_csma)
                if out:
                    return "calc_csma_cd_min_frame", out[0], out[1]

        # 17. Tổng số bit khung PROFIBUS / UART 11 bit/byte trên đường dây
        if re.search(r"tổng\s+số\s+bit", low) and "uart" in low and re.search(r"11\s*bit", low) and not re.search(r"thời\s+gian|hiệu\s+suất|chu\s+kỳ|\bcan\b", low):
            m_by = re.search(rf"({NUM})\s*byte\b", low)
            if m_by:
                out = _run("calc_profibus_uart_frame_bits", {"num_bytes": _f(m_by.group(1))})
                if out:
                    return "calc_profibus_uart_frame_bits", out[0], out[1]

        # 18. Tổng số bit khung dữ liệu CAN 2.0A / 2.0B
        if re.search(r"\bcan\b", low) and re.search(r"tổng\s+số\s+bit", low) and not re.search(r"thời\s+gian|chu\s+kỳ|hiệu\s+suất", low):
            m_by = re.search(r"(\d+)\s*byte\s+dữ\s+liệu", low)
            if m_by:
                is_ext = bool(re.search(r"2[.,]0b|mở\s+rộng|29\s*bit", low))
                no_stuff = bool(re.search(r"(?:không|chưa)\s+tính\s+bit\s+nhồi", low))
                has_worst = bool(re.search(r"xấu\s+nhất|tối\s+đa\s+bit\s+nhồi|có\s+tính\s+bit\s+nhồi", low)) and not no_stuff
                has_explicit_ifs = bool(re.search(r"(?:có|gồm|tính(?:\s+cả)?)\s*(?:3\s*bit\s*)?ifs\b", low))
                no_ifs = bool(re.search(r"(?:không|chưa)\s+tính[^.,;\)\n]{0,25}ifs\b", low))
                inc_ifs = True if has_explicit_ifs else (not no_ifs)
                out = _run(
                    "calc_can_frame_total_bits",
                    {"data_bytes": int(m_by.group(1)), "is_extended": is_ext, "worst_case_stuff": has_worst, "include_ifs": inc_ifs},
                )
                if out:
                    return "calc_can_frame_total_bits", out[0], out[1]

        # 19. Hiệu suất truyền tin có xét xác suất lỗi bit: E = m * (1 - p)^n / n
        if "hiệu suất" in low and re.search(r"lỗi\s+bit|xác\s+suất\s+lỗi|1\s*-\s*p", low):
            m_n = re.search(rf"\bn\s*=\s*({NUM})\b|tổng\s+chiều\s+dài[^.\n]{{0,25}}?({NUM})\s*bit\b", low)
            m_m = re.search(rf"\bm\s*=\s*({NUM})\b|({NUM})\s*bit\s*(?:dữ\s+liệu\s+)?hữu\s+ích", low)
            m_p_sci = re.search(r"\bp\s*=\s*(?:(\d+(?:[.,]\d+)?)\s*[*×x]\s*)?10\^?\s*([+-]?\d+)", low)
            m_p_dec = re.search(rf"\bp\s*=\s*(0[.,]\d+)\b", low)
            if m_n and m_m and (m_p_sci or m_p_dec):
                n_val = _f(m_n.group(1) or m_n.group(2))
                m_val = _f(m_m.group(1) or m_m.group(2))
                if m_p_sci:
                    coef = _f(m_p_sci.group(1)) if m_p_sci.group(1) else 1.0
                    p_val = coef * (10.0 ** int(m_p_sci.group(2)))
                else:
                    p_val = _f(m_p_dec.group(1))
                if n_val > 0 and 0 < m_val <= n_val and 0 < p_val < 0.5:
                    eff_pct = (m_val * ((1.0 - p_val) ** n_val) / n_val) * 100.0
                    return "calc_efficiency_with_ber", eff_pct, "%"

        # 20. Ràng buộc tốc độ tối đa CSMA/CA: l * v < 10^8 (v_p = 2*10^8 m/s, 1/v > 2*T_S)
        if re.search(r"csma\s*/\s*ca", low) and re.search(r"tốc\s+độ\s+truyền", low) and re.search(r"chiều\s+dài|\bl\s*=", low):
            m_len = re.search(rf"({NUM})\s*(km|m)\b(?!\s*/)", s_clean, re.IGNORECASE)
            if m_len:
                l_m = _f(m_len.group(1)) * (1000.0 if m_len.group(2).lower() == "km" else 1.0)
                if l_m > 0:
                    return "calc_csma_ca_max_rate", 1e8 / l_m, "bit/s"

        return None

    @staticmethod
    def _try_explicit_equation_sympy_0b(
        s_clean: str,
        options: dict[str, str],
    ) -> tuple[str, float | list[float], str] | None:
        """Đánh giá an toàn công thức tường minh `LHS = RHS` ghi ngay trên đề bài bằng SymPy + math (< 2ms).
        Chỉ trả kết quả khi khớp duy nhất 1 phương án A/B/C/D với sai số <= 1% (không bao giờ đoán mò)."""
        if "=" not in s_clean or not options:
            return None
        try:
            import sympy as sp

            si_scale = {
                "gbit/s": 1e9, "gbps": 1e9, "mbit/s": 1e6, "mbps": 1e6, "kbit/s": 1e3, "kbps": 1e3, "bit/s": 1.0, "bps": 1.0,
                "ghz": 1e9, "mhz": 1e6, "khz": 1e3, "hz": 1.0,
                "km": 1e3, "m": 1.0, "cm": 1e-2, "mm": 1e-3,
                "ngày": 86400.0, "giờ": 3600.0, "phút": 60.0, "min": 60.0, "giây": 1.0, "sec": 1.0, "s": 1.0,
                "ms": 1e-3, "µs": 1e-6, "μs": 1e-6, "us": 1e-6, "ns": 1e-9,
                "kω": 1e3, "kΩ": 1e3, "kohm": 1e3, "ω": 1.0, "Ω": 1.0, "ohm": 1.0,
                "%": 0.01,
            }
            var_map: dict[str, float] = {}
            assign_re = re.compile(
                r"\b([A-Za-zη][A-Za-z0-9_]{0,10})\s*=\s*"
                r"(?:(-?\d+(?:[.,]\d+)?)\s*(?:\*|×|x|X)\s*10\s*\^\s*\{?\s*([+-]?\d+)\s*\}?"
                r"|10\s*\^\s*\{?\s*([+-]?\d+)\s*\}?"
                r"|(-?\d+(?:[.,]\d+)?))"
                r"(?:\s*(gbit/s|gbps|mbit/s|mbps|kbit/s|kbps|bit/s|bps|ghz|mhz|khz|hz|km|cm|mm|ngày|giờ|phút|min|giây|sec|ms|µs|μs|us|ns|s|m|kω|kΩ|kohm|ω|Ω|ohm|bit|byte|%)(?![A-Za-zÀ-ỹ0-9_/]))?",
                re.IGNORECASE,
            )
            for m in assign_re.finditer(s_clean):
                vname = m.group(1)
                if m.group(2) is not None and m.group(3) is not None:
                    val = float(m.group(2).replace(",", ".")) * (10.0 ** int(m.group(3)))
                elif m.group(4) is not None:
                    val = 10.0 ** int(m.group(4))
                elif m.group(5) is not None:
                    tail_ch = s_clean[m.end() : m.end() + 4].lstrip()
                    if tail_ch and tail_ch[0] in ("*", "/", "^", "(") and not m.group(6):
                        continue
                    val = float(m.group(5).replace(",", "."))
                else:
                    continue
                u_tok = (m.group(6) or "").strip().lower()
                if u_tok in si_scale:
                    val *= si_scale[u_tok]
                var_map[vname] = val

            if not var_map:
                return None

            _fn_names = {"log", "log2", "log10", "ln", "sqrt", "exp", "sin", "cos"}
            clauses = re.split(r"[,;\?\!\n]+|\.(?=\s|$)", s_clean)
            eq_re = re.compile(r"\b([A-Za-zη][A-Za-z0-9_]{0,12})\s*=\s*(.{3,64})")
            for clause in clauses:
                for m_eq in eq_re.finditer(clause):
                    lhs, rhs_raw = m_eq.group(1), m_eq.group(2).strip().rstrip(".")
                    rhs_raw = re.split(
                        r"\s+(?:trong\s+đó|với|khi|thì|nên|và|cặp|thời\s+gian|tốc\s+độ|hiệu\s+suất|độ\s+sẵn\s+sàng)\b",
                        rhs_raw,
                        maxsplit=1,
                    )[0].strip()
                    while rhs_raw.endswith(")") and rhs_raw.count(")") > rhs_raw.count("("):
                        rhs_raw = rhs_raw[:-1].strip()
                    if not re.search(r"[\+\-\*/\^]", rhs_raw) or not re.search(r"[A-Za-z]", rhs_raw):
                        continue
                    rhs = rhs_raw.replace("×", "*").replace("−", "-").replace("^", "**")
                    rhs = re.sub(r"(\d)([A-Za-z\(])", r"\1*\2", rhs)
                    rhs = re.sub(r"\)\s*\(", ")*(", rhs)
                    rhs = re.sub(r"\)\s*([A-Za-z])", r")*\1", rhs)
                    rhs = re.sub(
                        r"\b([A-Za-zη][A-Za-z0-9_]*)\s*\(",
                        lambda mm: f"{mm.group(1)}(" if mm.group(1) in _fn_names else f"{mm.group(1)}*(",
                        rhs,
                    )
                    if not re.fullmatch(r"[A-Za-z0-9_η\+\-\*/\(\)\.,\s]+", rhs):
                        continue
                    sym_tokens = {
                        tok for tok in re.findall(r"\b[A-Za-zη][A-Za-z0-9_]*\b", rhs) if tok not in _fn_names
                    }
                    if not sym_tokens or lhs in sym_tokens:
                        continue
                    sym_objs = {nm: sp.Symbol(nm) for nm in sym_tokens}
                    local_ns: dict[str, Any] = {
                        **sym_objs,
                        "log2": lambda x: sp.log(x, 2),
                        "log10": lambda x: sp.log(x, 10),
                        "ln": sp.log,
                        "log": sp.log,
                        "sqrt": sp.sqrt,
                        "exp": sp.exp,
                    }
                    expr = sp.sympify(rhs, locals=local_ns)
                    sym_list = sorted([str(s) for s in expr.free_symbols])
                    if not sym_list:
                        continue
                    fn = sp.lambdify([sym_objs[nm] for nm in sym_list], expr, modules="math")
                    missing = [nm for nm in sym_list if nm not in var_map]
                    cand_results: list[tuple[float | list[float], str]] = []
                    if not missing:
                        val_out = float(fn(*(var_map[nm] for nm in sym_list)))
                        if math.isfinite(val_out):
                            cand_results.append((val_out, "s" if lhs.lower().startswith("t") else ""))
                            cand_results.append((val_out, ""))
                            if 0.0 < val_out <= 1.0 and any("%" in str(v) for v in options.values()):
                                cand_results.append((val_out * 100.0, "%"))
                    elif len(missing) == 1:
                        miss_nm = missing[0]
                        k1 = f"{miss_nm}_1" if f"{miss_nm}_1" in var_map else (f"{miss_nm}1" if f"{miss_nm}1" in var_map else "")
                        k2 = f"{miss_nm}_2" if f"{miss_nm}_2" in var_map else (f"{miss_nm}2" if f"{miss_nm}2" in var_map else "")
                        if k1 and k2:
                            env1 = {**var_map, miss_nm: var_map[k1]}
                            env2 = {**var_map, miss_nm: var_map[k2]}
                            v1 = float(fn(*(env1[nm] for nm in sym_list)))
                            v2 = float(fn(*(env2[nm] for nm in sym_list)))
                            if math.isfinite(v1) and math.isfinite(v2):
                                cand_results.append(([v1, v2], ""))
                                if 0.0 < v1 <= 1.0 and 0.0 < v2 <= 1.0 and any("%" in str(v) for v in options.values()):
                                    cand_results.append(([v1 * 100.0, v2 * 100.0], "%"))
                    for c_val, c_unit in cand_results:
                        m_opt = match_numeric_to_options(c_val, options, computed_unit=c_unit, rel_tol=0.01, stem_hint=s_clean)
                        if m_opt["matched"] and m_opt["label"] and not m_opt.get("ambiguous_tie"):
                            return "calc_explicit_formula_sympy_0b", c_val, c_unit
        except Exception:
            return None
        return None

    def _format_deterministic_0b_result(
        self,
        fast_hit: tuple[str, float | list[float] | str, str],
        stem: str,
        options: dict[str, str],
    ) -> dict[str, Any] | None:
        """Đóng gói kết quả giải toán xác định 0B khi khớp duy nhất <= 1% (hoặc tự luận có giá trị)."""
        f_id, f_val, f_unit = fast_hit
        stem_tgt = _infer_target_unit_from_stem(stem)
        if not f_unit and stem_tgt:
            f_unit = stem_tgt
        if (not options) and isinstance(f_val, (int, float)) and f_unit and stem_tgt:
            g_cur = _unit_group_of(f_unit)
            g_tgt = _unit_group_of(stem_tgt)
            if g_cur and g_cur == g_tgt and f_unit.lower() != stem_tgt.lower():
                try:
                    conv = convert_data_units(f_val, f_unit, stem_tgt)
                    f_val, f_unit = conv["value"], stem_tgt
                except Exception:
                    pass
        val_disp = self._format_calc_number(f_val)
        u_suf = f" {f_unit}" if f_unit and f_unit != "bits_str" else ""
        f_trace: dict[str, Any] = {
            "fast_deterministic_0b": True,
            "formula_id": f_id,
            "computed_value": f_val,
            "computed_unit": f_unit,
        }
        if options:
            if f_unit == "multi_labels" and isinstance(f_val, list) and f_val:
                ans = ", ".join(sorted(str(x) for x in f_val))
                reason = f"Tính xác định 0B bằng {f_id} -> các phương án khớp chính xác: {ans}.\nKET_LUAN: {ans}"
                f_trace["option_match"] = {"matched": True, "label": ans, "rel_error": 0.0}
                return {
                    "answer": ans,
                    "confidence": 1.0,
                    "raw_output": reason,
                    "reasoning": reason,
                    "formula_id": f_id,
                    "computed_value": ans,
                    "computed_unit": "",
                    "calc_trace": f_trace,
                    "status": "DEEP_CONFIRMED",
                }
            if f_unit == "exact_str" and isinstance(f_val, str) and f_val:
                ex_hits = [lbl for lbl, o_txt in options.items() if re.search(rf"(?<![0-9.]){re.escape(f_val)}(?![0-9.])", str(o_txt))]
                if len(ex_hits) == 1:
                    ans = ex_hits[0]
                    reason = f"Tính xác định 0B bằng {f_id}: {f_val} -> khớp phương án {ans} ({options[ans]}).\nKET_LUAN: {ans}"
                    f_trace["option_match"] = {"matched": True, "label": ans, "rel_error": 0.0}
                    return {
                        "answer": ans,
                        "confidence": 1.0,
                        "raw_output": reason,
                        "reasoning": reason,
                        "formula_id": f_id,
                        "computed_value": f_val,
                        "computed_unit": "",
                        "calc_trace": f_trace,
                        "status": "DEEP_CONFIRMED",
                    }
                return None
            if f_unit == "hamming_crc" and isinstance(f_val, list) and len(f_val) == 3:
                ed_v, ec_v, crc_s = int(f_val[0]), int(f_val[1]), str(f_val[2])
                hc_hits: list[str] = []
                for lbl, o_txt in options.items():
                    o_cl = _clean_latex_units(str(o_txt))
                    has_crc = bool(re.search(rf"(?<![01]){re.escape(crc_s)}(?![01])", o_cl))
                    if not has_crc:
                        continue
                    m_ed_o = re.search(r"e_?d\s*=\s*(\d+)", o_cl, re.IGNORECASE)
                    m_ec_o = re.search(r"e_?c\s*=\s*(\d+)", o_cl, re.IGNORECASE)
                    if m_ed_o and m_ec_o:
                        if int(m_ed_o.group(1)) == ed_v and int(m_ec_o.group(1)) == ec_v:
                            hc_hits.append(lbl)
                    else:
                        nums_o = [int(x) for x in re.findall(r"(?<![01\d])\d+(?![01\d])", re.sub(rf"(?<![01]){re.escape(crc_s)}(?![01])", " ", o_cl))]
                        if len(nums_o) >= 2 and nums_o[0] == ed_v and nums_o[1] == ec_v:
                            hc_hits.append(lbl)
                if len(hc_hits) == 1:
                    ans = hc_hits[0]
                    reason = (
                        f"Tính xác định 0B bằng {f_id}: e_d={ed_v}, e_c={ec_v}, CRC={crc_s} "
                        f"-> khớp phương án {ans} ({options[ans]}, sai số tương đối 0.00%).\n"
                        f"KET_LUAN: {ans}"
                    )
                    f_trace["option_match"] = {"matched": True, "label": ans, "rel_error": 0.0}
                    return {
                        "answer": ans,
                        "confidence": 1.0,
                        "raw_output": reason,
                        "reasoning": reason,
                        "formula_id": f_id,
                        "computed_value": f_val,
                        "computed_unit": "",
                        "calc_trace": f_trace,
                        "status": "DEEP_CONFIRMED",
                    }
                return None
            m_fast = match_numeric_to_options(f_val, options, computed_unit=f_unit, rel_tol=0.01, stem_hint=stem)
            f_trace["option_match"] = m_fast
            if m_fast["matched"] and m_fast["label"] and not m_fast.get("ambiguous_tie"):
                ans = m_fast["label"]
                reason = (
                    f"Tính xác định 0B bằng {f_id}: {val_disp}{u_suf} "
                    f"-> khớp phương án {ans} ({options[ans]}, sai số tương đối {m_fast['rel_error']*100:.2f}%).\n"
                    f"KET_LUAN: {ans}"
                )
                return {
                    "answer": ans,
                    "confidence": 1.0,
                    "raw_output": reason,
                    "reasoning": reason,
                    "formula_id": f_id,
                    "computed_value": f_val,
                    "computed_unit": f_unit,
                    "calc_trace": f_trace,
                    "status": "DEEP_CONFIRMED",
                }
            return None
        ans_str = f"{val_disp}{u_suf}".strip()
        return {
            "answer": ans_str,
            "confidence": 1.0,
            "raw_output": f"KET_LUAN: {ans_str}",
            "reasoning": f"Kết quả tính xác định 0B bằng {f_id}: {ans_str}\nKET_LUAN: {ans_str}",
            "formula_id": f_id,
            "computed_value": f_val,
            "computed_unit": f_unit,
            "calc_trace": f_trace,
            "status": "DEEP_CONFIRMED",
        }

    def try_instant_deterministic_0b(
        self,
        stem: str,
        options: dict[str, str],
        route_info: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Giải tính toán 0B (< 1ms) TRƯỚC khi gọi Embedding/Reranker GPU khi đáp án khớp chắc chắn."""
        if self.backend.backend_name not in ("transformers", "vllm", "ollama"):
            return None
        q_type = str(route_info.get("question_type", "single_choice"))
        if q_type not in ("calculation", "single_choice", "multi_choice"):
            return None
        dag_res = try_solve_via_formula_dag(stem, options)
        if dag_res is not None:
            dag_res["deep_ms"] = 0.5
            dag_res.setdefault("hop2_used", False)
            dag_res.setdefault("hop2_cosine", None)
            return dag_res
        fast_hit = self._try_fast_deterministic_calc(stem, options, route_info)
        if fast_hit is None:
            return None
        res = self._format_deterministic_0b_result(fast_hit, stem, options)
        if res is not None:
            res["deep_ms"] = 0.5
            res.setdefault("hop2_used", False)
            res.setdefault("hop2_cosine", None)
        return res

    def _run_deep_calculation(
        self,
        stem: str,
        options: dict[str, str],
        route_info: dict[str, Any],
        retrieval_res: dict[str, Any],
    ) -> dict[str, Any]:
        stem = _normalize_decimal_spaces(stem)
        if options:
            options = {k: _normalize_decimal_spaces(str(v)) for k, v in options.items()}

        # Tầng tính nhanh 0B: ưu tiên Formula-DAG (< 2ms), rồi tới bộ giải chuyên biệt (chỉ chốt khi khớp duy nhất)
        if self.backend.backend_name in ("transformers", "vllm", "ollama"):
            dag_res = try_solve_via_formula_dag(stem, options)
            if dag_res is not None:
                return dag_res
            fast_hit = self._try_fast_deterministic_calc(stem, options, route_info)
            if fast_hit is not None:
                res_0b = self._format_deterministic_0b_result(fast_hit, stem, options)
                if res_0b is not None:
                    return res_0b

        def _extract_python_code_from_raw(raw_txt: str) -> dict[str, Any] | None:
            parsed_obj = _extract_json_object(raw_txt)
            if parsed_obj:
                return parsed_obj
            fences = re.findall(r"```(?:python|py)?\s*(.*?)(?:```|$)", raw_txt, re.DOTALL | re.IGNORECASE)
            for blk in reversed(fences):
                body = re.sub(r"^\s*(?:import|from)\s+[^\n]+\s*$", "", blk, flags=re.MULTILINE).strip()
                if body:
                    return {"formula_id": "custom_python", "python_code": blk.strip()}
            stripped = raw_txt.strip()
            if stripped and ("=" in stripped or "print(" in stripped) and "{" not in stripped:
                return {"formula_id": "custom_python", "python_code": stripped}
            return None

        ctx = retrieval_res.get("context_text", "")
        cand_fids = list(route_info.get("candidate_formulas", []))
        opt_unit_hint = _infer_unit_from_options(options)
        if opt_unit_hint and opt_unit_hint.lower() in ("ma", "v", "kbit/s", "mbit/s", "bit/s", "ms", "µs", "us", "khz", "mhz", "hz", "ω"):
            cand_fids = [f for f in cand_fids if f != "calc_rs485_unit_load"]
        if isinstance(self.backend, TransformersBackend):
            # Prompt tối giản ép sinh ~30-50 token thuần không comment, cấp trần 224 token để không bao giờ bị cắt cụt
            clean_st_tf = _clean_latex_units(stem)
            opts_tf = "\n".join(f"{k}. {_clean_latex_units(v)}" for k, v in sorted(options.items())) if options else ""
            fids_tf = get_formulas_summary(cand_fids[:2]) if cand_fids else ""
            ctx_tf = _truncate_lines_to_words(ctx, 85) if ctx else ""
            fast_calc_msgs = [
                {
                    "role": "system",
                    "content": (
                        "Kỹ sư tính toán mạng truyền thông công nghiệp (Hoàng Minh Sơn, 2006: UART PROFIBUS = 11 bit/byte, "
                        "kbit/s = 1000 bit/s, Mbit/s = 10^6 bit/s, v_p ≈ 2e8 m/s). Đã có sẵn `math` và `np`.\n"
                        "QUY TẮC THÉP:\n"
                        "1. TUYỆT ĐỐI KHÔNG viết comment (`#`), KHÔNG viết `import`, KHÔNG giải thích.\n"
                        "2. Chỉ viết 2–6 dòng phép tính thuần dùng biến ngắn (`n, t1, t2...`), CẤM tự nhẩm miệng gán thẳng kết quả.\n"
                        "3. Kết thúc bằng `ans = ...` (1 số hoặc `[v1, v2]`) đúng đơn vị phương án rồi đóng ```.\n"
                        "Ví dụ:\n"
                        "bits = 512\n"
                        "t1 = bits / 10e6\n"
                        "t2 = bits / 100e6\n"
                        "ans = [t1 * 1e6, t2 * 1e6, (t1 - t2) * 1e3]"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        (f"THAM KHẢO:\n{ctx_tf}\n" if ctx_tf else "")
                        + (f"CÔNG THỨC:\n{fids_tf}\n" if fids_tf else "")
                        + f"ĐỀ BÀI:\n{clean_st_tf}\n{opts_tf}\nCode Python:"
                    ),
                },
            ]
            p3_tf = self.backend.render_chat(fast_calc_msgs)
            raw_out = self.backend.generate_text(
                [p3_tf],
                max_tokens=224,
                temperature=0.0,
                json_prefix="```python\n",
            )[0]
        else:
            prompt3 = self._build_prompt3_calculation(ctx, stem, options, cand_fids)
            calc_max_tok = max(self.deep_max_tokens, 320)
            raw_out = self.backend.generate_text([prompt3], max_tokens=calc_max_tok, temperature=0.0)[0]
        parsed = _extract_python_code_from_raw(raw_out)

        trace: dict[str, Any] = {"raw_llm_json": raw_out, "parsed": parsed}
        calc_t0 = time.perf_counter()
        is_local_tf = isinstance(self.backend, TransformersBackend)

        def _try_repair_custom_python(reason_fail: str) -> tuple[str, float | list[float] | str | None, str, str]:
            if is_local_tf and (time.perf_counter() - calc_t0) > 38.0:
                return formula_id, computed_val, computed_unit, f"{reason_fail} (vượt ngân sách 38s trên local)"
            clean_st = _clean_latex_units(stem)
            opts_str = "\n".join(f"{k}. {_clean_latex_units(v)}" for k, v in sorted(options.items())) if options else ""
            rep_fids = get_formulas_summary(cand_fids[:4]) if cand_fids else ""
            rep_ctx = _truncate_lines_to_words(ctx, 120) if ctx else ""
            ctx_block = f"TÀI LIỆU THAM KHẢO:\n{rep_ctx}\n\n" if rep_ctx else ""
            fid_block = f"CÔNG THỨC LIÊN QUAN:\n{rep_fids}\n\n" if rep_fids else ""
            if is_local_tf:
                rep_sys = (
                    "Code trước bị cụt hoặc lỗi do viết dài/comment. Đã có sẵn `math`, `np`.\n"
                    "Viết lại KHÔNG comment (`#`), KHÔNG `import`, tối đa 5 dòng phép tính thuần dùng biến ngắn, "
                    "KHÔNG nhẩm miệng, kết thúc bằng `ans = ...` đúng đơn vị phương án rồi đóng ```."
                )
                rep_usr = f"{fid_block}BÀI TOÁN:\n{clean_st}\n{opts_str}\n\nLỖI LẦN TRƯỚC: {reason_fail}\nCode Python ngắn gọn:"
            else:
                rep_sys = (
                    "Code trước bị cụt/lỗi do viết dài/comment. "
                    'Hãy xuất DUY NHẤT 1 dòng JSON `{"formula_id":"custom_python","python_code":"...; ans = ..."}` '
                    "(KHÔNG comment `#`, KHÔNG import, tối đa 5 dòng phép tính tường minh từ dữ kiện gốc, kết thúc bằng `ans = ...`)."
                )
                rep_usr = (
                    f"{ctx_block}{fid_block}BÀI TOÁN:\n{clean_st}\n{opts_str}\n\n"
                    f"LỖI LẦN TRƯỚC: {reason_fail}\n"
                    "Xuất JSON custom_python ngắn gọn:"
                )
            rep_msgs = [{"role": "system", "content": rep_sys}, {"role": "user", "content": rep_usr}]
            rep_p = self.backend.render_chat(rep_msgs)
            if is_local_tf:
                rep_raw = self.backend.generate_text(
                    [rep_p],
                    max_tokens=224,
                    temperature=0.0,
                    json_prefix="```python\n",
                )[0]
            else:
                rep_raw = self.backend.generate_text([rep_p], max_tokens=320, temperature=0.0)[0]
            trace.setdefault("repair_attempts", []).append({"reason": reason_fail, "raw": rep_raw})
            trace["repair_raw_json"] = rep_raw
            rep_parsed = _extract_python_code_from_raw(rep_raw)
            if not rep_parsed:
                return formula_id, computed_val, computed_unit, f"LLM sửa code nhưng chưa ra khối Python/JSON hợp lệ ({reason_fail})."
            return self._exec_parsed_calc(rep_parsed, stem, trace)

        if not parsed:
            formula_id, computed_val, computed_unit, err_msg = (
                "custom_python",
                None,
                "",
                "LLM không sinh được khối mã Python/JSON hợp lệ ở lần thử đầu.",
            )
        else:
            formula_id, computed_val, computed_unit, err_msg = self._exec_parsed_calc(parsed, stem, trace)

        # Tự sửa (Self-Correction Retry: tối đa 1 lần trên local GPU trong ngân sách 38s, tối đa 2 lần trên vLLM prod)
        max_repairs = 1 if is_local_tf else 2
        for _attempt in range(max_repairs):
            if computed_val is not None:
                break
            if is_local_tf and (time.perf_counter() - calc_t0) > 38.0:
                break
            r_fid, r_val, r_unit, r_err = _try_repair_custom_python(err_msg)
            formula_id, computed_val, computed_unit = r_fid, r_val, r_unit
            if r_err:
                err_msg = r_err

        def _fallback_direct_calc_verifier(reason_fail: str) -> dict[str, Any] | None:
            if self.backend.backend_name == "mock" or len(options) < 2:
                return None
            if is_local_tf and (time.perf_counter() - calc_t0) > 42.0:
                return None
            opts_str = "\n".join(f"{k}. {_clean_latex_units(v)}" for k, v in sorted(options.items()))
            fids_s = get_formulas_summary(cand_fids[:2]) if cand_fids else ""
            ver_msgs = [
                {
                    "role": "system",
                    "content": (
                        "Kỹ sư tính toán mạng truyền thông công nghiệp (Hoàng Minh Sơn, 2006). "
                        "Đọc đề bài và áp dụng đúng công thức để tính từng bước thật ngắn gọn (tối đa 4 dòng), "
                        "sau đó chọn phương án số học gần nhất ở dòng cuối cùng dưới dạng `UNG_VIEN: <A/B/C/D>`."
                    ),
                },
                {
                    "role": "user",
                    "content": (f"CÔNG THỨC:\n{fids_s}\n\n" if fids_s else "") + f"ĐỀ BÀI:\n{_clean_latex_units(stem)}\n{opts_str}\n\nTính nhanh và chốt `UNG_VIEN:`:",
                },
            ]
            ver_p = self.backend.render_chat(ver_msgs)
            v_raw = self.backend.generate_text([ver_p], max_tokens=(96 if is_local_tf else 160), temperature=0.0)[0]
            trace["direct_calc_verifier_raw"] = v_raw
            m_uv = re.search(r"UNG_VIEN\s*:\s*([A-F])\b", v_raw, re.IGNORECASE)
            if not m_uv:
                m_uv = re.search(r"(?:KET_LUAN|chọn|đáp\s*án)\s*[:\*]*\s*([A-F])\b", v_raw, re.IGNORECASE)
            cand_lbl = m_uv.group(1).upper() if m_uv else ""
            if cand_lbl in options:
                return {
                    "answer": cand_lbl,
                    "fallback_answer": cand_lbl,
                    "confidence": 0.65,
                    "raw_output": v_raw,
                    "reasoning": f"[Tính từng bước trực tiếp ({reason_fail}) — chốt phương án tốt nhất: {cand_lbl}]\n{v_raw}",
                    "calc_trace": trace,
                    "status": "NEEDS_HUMAN_REVIEW",
                }
            return None

        if computed_val is None:
            fb_ver = _fallback_direct_calc_verifier(err_msg)
            if fb_ver is not None:
                return fb_ver
            return {
                "answer": None,
                "raw_output": raw_out,
                "reasoning": err_msg or "Không đọc được giá trị tính toán từ kết quả SymPy/Sandbox.",
                "calc_trace": trace,
                "status": "NEEDS_HUMAN_REVIEW",
            }

        # Tự suy luận đơn vị đích từ thân câu hỏi khi custom_python không in đơn vị (vd val_109: '4.95' -> '4.95 ms')
        raw_computed_unit = computed_unit
        opt_unit_fallback = _infer_unit_from_options(options)
        stem_target_unit = opt_unit_fallback or _infer_target_unit_from_stem(stem)
        if not computed_unit and stem_target_unit:
            computed_unit = stem_target_unit
        # Nếu câu tính toán không có A/B/C/D và đề yêu cầu rõ đơn vị cùng nhóm vật lý (vd hỏi kbit/s hoặc µs) -> tự quy đổi chuẩn
        if (not options) and isinstance(computed_val, (int, float)) and computed_unit and stem_target_unit:
            g_cur = _unit_group_of(computed_unit)
            g_tgt = _unit_group_of(stem_target_unit)
            if g_cur and g_cur == g_tgt and computed_unit.lower() != stem_target_unit.lower():
                try:
                    conv = convert_data_units(computed_val, computed_unit, stem_target_unit)
                    computed_val = conv["value"]
                    computed_unit = stem_target_unit
                except Exception:
                    pass

        if options:
            match = match_numeric_to_options(computed_val, options, computed_unit=computed_unit, rel_tol=0.01, stem_hint=stem)
            if not (match["matched"] and match["label"]) and not raw_computed_unit:
                # Tự thử quy đổi bội số đơn vị SI/%, chỉ chốt khi có duy nhất 1 phương án khớp <= 1.5%
                for scale_f in (1e-3, 1e3, 1e-6, 1e6, 100.0, 0.01):
                    if isinstance(computed_val, (int, float)):
                        scaled_v: float | list[float] = float(computed_val) * scale_f
                    elif isinstance(computed_val, list) and all(isinstance(x, (int, float)) for x in computed_val):
                        scaled_v = [float(x) * scale_f for x in computed_val]
                    else:
                        continue
                    m_sc = match_numeric_to_options(scaled_v, options, computed_unit="", rel_tol=0.015, stem_hint=stem)
                    if m_sc["matched"] and m_sc["label"] and not m_sc.get("ambiguous_tie"):
                        others = {k: v for k, v in options.items() if k != m_sc["label"]}
                        m_oth = match_numeric_to_options(scaled_v, others, computed_unit="", rel_tol=0.08, stem_hint=stem)
                        if not m_oth["matched"]:
                            computed_val = scaled_v
                            match = m_sc
                            break
                # Hỗ trợ bộ nhiều đại lượng khác đơn vị SI (vd [33291.05 bit/s, 16 mức] vs '33,29 kbit/s và M = 16 mức')
                if (
                    not (match["matched"] and match["label"])
                    and isinstance(computed_val, list)
                    and 2 <= len(computed_val) <= 3
                    and all(isinstance(x, (int, float)) for x in computed_val)
                ):
                    from itertools import product as _iter_prod

                    si_factors = (1.0, 1e-3, 1e3, 1e-6, 1e6, 100.0, 0.01)
                    per_elem_hits: list[tuple[list[float], dict[str, Any]]] = []
                    for f_tuple in _iter_prod(si_factors, repeat=len(computed_val)):
                        if all(f == 1.0 for f in f_tuple):
                            continue
                        cand_v = [float(computed_val[i]) * f_tuple[i] for i in range(len(computed_val))]
                        m_pe = match_numeric_to_options(cand_v, options, computed_unit="", rel_tol=0.015, stem_hint=stem)
                        if m_pe["matched"] and m_pe["label"] and not m_pe.get("ambiguous_tie"):
                            others = {k: v for k, v in options.items() if k != m_pe["label"]}
                            m_oth = match_numeric_to_options(cand_v, others, computed_unit="", rel_tol=0.08, stem_hint=stem)
                            if not m_oth["matched"]:
                                per_elem_hits.append((cand_v, m_pe))
                                if len({h[1]["label"] for h in per_elem_hits}) > 1:
                                    break
                    if per_elem_hits and len({h[1]["label"] for h in per_elem_hits}) == 1:
                        best_pe = min(per_elem_hits, key=lambda h: float(h[1].get("rel_error") or 1.0))
                        computed_val = best_pe[0]
                        match = best_pe[1]
            if not (match["matched"] and match["label"]):
                # Cho phép sai số làm tròn/xấp xỉ (tối đa 3.5%, hoặc 5.0% khi đề/đáp án có 'xấp xỉ/gần bằng/≈')
                # CHỈ KHI có duy nhất 1 phương án khớp và MỌI phương án khác lệch ít nhất max(10%, 4x sai số phương án thắng)
                _ap_hint = bool(re.search(r"xấp\s+xỉ|gần\s+bằng|khoảng|≈|~", (stem + " " + " ".join(options.values())).lower()))
                _ap_tol = 0.05 if _ap_hint else 0.035
                m2 = match_numeric_to_options(computed_val, options, computed_unit=computed_unit, rel_tol=_ap_tol, stem_hint=stem)
                if m2["matched"] and m2["label"]:
                    _w_err = float(m2.get("rel_error") or 0.0)
                    _g_tol = max(0.10, 4.0 * _w_err)
                    _other_hit = any(
                        match_numeric_to_options(computed_val, {k: v}, computed_unit=computed_unit, rel_tol=_g_tol, stem_hint=stem).get("matched")
                        for k, v in options.items()
                        if k != m2["label"]
                    )
                    if not _other_hit:
                        match = m2
            if not (match["matched"] and match["label"]):
                val_d0 = self._format_calc_number(computed_val)
                u0 = f" {computed_unit}" if computed_unit and computed_unit != "bits_str" else ""
                tie_note = (
                    f" (nhiều phương án cùng chứa {val_d0} — BẮT BUỘC giữ nguyên số {val_d0} đã tính từ {formula_id}, TUYỆT ĐỐI KHÔNG đổi {val_d0} sang số khác; chỉ tính thêm đại lượng thứ 2 rồi in `print([{val_d0}, val2])`)"
                    if match.get("ambiguous_tie")
                    else ""
                )
                r_fid, r_val, r_unit, _ = _try_repair_custom_python(
                    f"Công thức {formula_id} trả về {val_d0}{u0}, không khớp duy nhất 1 phương án A/B/C/D{tie_note}."
                )
                if r_val is not None:
                    if not r_unit and stem_target_unit:
                        r_unit = stem_target_unit
                    r_match = match_numeric_to_options(r_val, options, computed_unit=r_unit, rel_tol=0.015, stem_hint=stem)
                    if not (r_match["matched"] and r_match["label"]):
                        _ap_hint_r = bool(re.search(r"xấp\s+xỉ|gần\s+bằng|khoảng|≈|~", (stem + " " + " ".join(options.values())).lower()))
                        _ap_tol_r = 0.05 if _ap_hint_r else 0.035
                        rm2 = match_numeric_to_options(r_val, options, computed_unit=r_unit, rel_tol=_ap_tol_r, stem_hint=stem)
                        if rm2["matched"] and rm2["label"]:
                            _rw_err = float(rm2.get("rel_error") or 0.0)
                            _rg_tol = max(0.10, 4.0 * _rw_err)
                            _rother_hit = any(
                                match_numeric_to_options(r_val, {k: v}, computed_unit=r_unit, rel_tol=_rg_tol, stem_hint=stem).get("matched")
                                for k, v in options.items()
                                if k != rm2["label"]
                            )
                            if not _rother_hit:
                                r_match = rm2
                    if r_match["matched"] and r_match["label"]:
                        formula_id, computed_val, computed_unit = r_fid, r_val, r_unit
                        match = r_match

            val_display = self._format_calc_number(computed_val)
            unit_suffix = f" {computed_unit}" if computed_unit and computed_unit != "bits_str" else ""
            trace["formula_id"] = formula_id
            trace["computed_value"] = computed_val
            trace["computed_unit"] = computed_unit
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
                    "formula_id": formula_id,
                    "computed_value": computed_val,
                    "computed_unit": computed_unit,
                    "calc_trace": trace,
                    "status": "DEEP_CONFIRMED",
                }
            reason_no_match = (
                f"Kết quả SymPy ({formula_id}) = {val_display}{unit_suffix}, "
                f"nhưng nhiều phương án cùng khớp giá trị này (trùng phương án ở bước đầu, cần tính đủ cặp giá trị)!"
                if match.get("ambiguous_tie")
                else (
                    f"Kết quả SymPy ({formula_id}) = {val_display}{unit_suffix}, "
                    f"nhưng lệch > 1% so với tất cả phương án A/B/C/D (sai số nhỏ nhất: {match['rel_error']}). "
                    "Đề nghị kiểm chứng tay!"
                )
            )
            fb_ver_nomatch = _fallback_direct_calc_verifier(reason_no_match)
            if fb_ver_nomatch is not None:
                return fb_ver_nomatch
            return {
                "answer": None,
                "raw_output": f"{val_display}{unit_suffix}",
                "reasoning": reason_no_match,
                "formula_id": formula_id,
                "computed_value": computed_val,
                "computed_unit": computed_unit,
                "calc_trace": trace,
                "status": "NEEDS_HUMAN_REVIEW",
            }

        val_display = self._format_calc_number(computed_val)
        unit_suffix = f" {computed_unit}" if computed_unit and computed_unit != "bits_str" else ""
        trace["formula_id"] = formula_id
        trace["computed_value"] = computed_val
        trace["computed_unit"] = computed_unit
        ans_str = f"{val_display}{unit_suffix}".strip()
        return {
            "answer": ans_str,
            "raw_output": f"KET_LUAN: {ans_str}",
            "reasoning": f"Kết quả tính xác định bằng {formula_id}: {ans_str}\nKET_LUAN: {ans_str}",
            "formula_id": formula_id,
            "computed_value": computed_val,
            "computed_unit": computed_unit,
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
        # Xếp parent_ids theo thứ tự điểm rerank cao nhất để tiểu mục trúng nhất không bị cắt ngân sách
        scored_chunks = sorted(chunks, key=lambda c: float(c.get("rerank_score", 0.0)), reverse=True)
        parent_ids = [
            c["doc"].get("parent_section_id")
            for c in scored_chunks
            if c.get("doc", {}).get("parent_section_id")
        ]
        parent_ctx = ""
        if self.retriever is not None and parent_ids:
            is_gpu_res_tf = (self.backend.backend_name == "transformers") and bool(getattr(self.backend, "is_gpu_resident", False))
            if self.backend.backend_name == "transformers":
                eff_word_budget = min(self.deep_word_budget, 950 if is_gpu_res_tf else 820)
            else:
                eff_word_budget = self.deep_word_budget
            parent_ctx = self.retriever.get_parent_context(parent_ids, word_budget=eff_word_budget)
        raw_fast_ctx = str(retrieval_res.get("context_text", ""))
        raw_0b = retrieval_res.get("zero_b_text")
        if raw_0b is None:
            # Bảo toàn trọn vẹn mọi đoạn nội bộ có \n\n thuộc khối [TÀI SẢN 0B / [THẺ TRI THỨC (vd: bảng master_bus_matrix.md)
            kept_0b: list[str] = []
            in_0b = False
            for blk in raw_fast_ctx.split("\n\n"):
                st = blk.strip()
                if not st:
                    continue
                if st.startswith("[TÀI SẢN 0B") or st.startswith("[THẺ TRI THỨC"):
                    in_0b = True
                    kept_0b.append(st)
                elif st.startswith("["):
                    in_0b = False
                elif in_0b:
                    kept_0b.append(st)
            prefix_0b_body = "\n\n".join(kept_0b)
        else:
            prefix_0b_body = str(raw_0b).strip()

        # Bảo toàn các Thẻ Tri Thức (parent_section_id=None) đã thắng Top-4 trực tiếp ở Reranker (tránh bị rơi khi thay bằng parent_ctx)
        top_card_blocks: list[str] = []
        for c in chunks:
            doc = c.get("doc") or {}
            if not doc.get("parent_section_id"):
                kv_txt = str(doc.get("kv_context_text", "")).strip()
                if kv_txt and kv_txt not in prefix_0b_body:
                    top_card_blocks.append(kv_txt)
        if top_card_blocks:
            prefix_0b_body = "\n\n".join([b for b in [prefix_0b_body, *top_card_blocks] if b])

        if parent_ctx:
            # Trên local Transformers 6GB, luôn giữ tối đa 2 chunk/bảng điểm rerank cao nhất ở đầu để không bị cắt khi nén mục cha
            top1_anchor = ""
            if self.backend.backend_name == "transformers" and scored_chunks:
                anchor_parts: list[str] = []
                for sc in scored_chunks[:2]:
                    t_txt = _truncate_lines_to_words(
                        str((sc.get("doc") or {}).get("kv_context_text", "")).strip(), 180
                    )
                    if t_txt and t_txt not in prefix_0b_body and t_txt not in anchor_parts:
                        anchor_parts.append(t_txt)
                if anchor_parts:
                    top1_anchor = "\n\n".join(anchor_parts) + "\n\n"
            prefix_0b = (prefix_0b_body + "\n\n") if prefix_0b_body else ""
            base_ctx = prefix_0b + top1_anchor + parent_ctx
        else:
            base_ctx = raw_fast_ctx

        # 2. Sinh truy vấn Hop 2 + Chốt chặn Semantic Guard (cosine >= 0.985 thì ngắt)
        hop2_used = False
        hop2_chunks: list[dict[str, Any]] = []
        hop2_query = ""
        hop2_cosine: float | None = None
        hop2_top1 = 0.0
        extra_blocks: list[str] = []

        top2 = (fast_res or {}).get("top2_labels") or []
        if len(top2) < 2 and len(options) >= 2:
            top2 = sorted(options.keys())[:2]
        q_emb1 = retrieval_res.get("query_embedding")
        is_local_tf = self.backend.backend_name == "transformers"
        is_cpu_offload_tf = is_local_tf and (not getattr(self.backend, "is_gpu_resident", False))
        top1_h1 = float(retrieval_res.get("top1_rerank_score", 0.0))
        skip_hop2_high_conf = (
            (route_info["question_type"] == "multi_choice" and top1_h1 >= 0.92)
            or (is_local_tf and top1_h1 >= 0.74)
        )
        if self.retriever is not None and len(top2) >= 2 and options and q_emb1 is not None and (not skip_hop2_high_conf):
            if is_local_tf:
                # Trên Laptop local, tạo truy vấn Hop-2 tức thì từ thân đề + 2 phương án cạnh tranh (0ms thay vì sinh 36 token)
                t2_a = str(options.get(top2[0], "")).strip()
                t2_b = str(options.get(top2[1], "")).strip()
                hop2_query = normalize_nfc(f"{stem} {t2_a} {t2_b}".strip())
            else:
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
                    hop2_top1 = float(res_h2.get("top1_rerank_score", 0.0))
                    hop2_chunks = list(res_h2.get("chunks", []))
                    existing_ids = {c["doc"]["chunk_id"] for c in chunks}
                    for c2 in res_h2.get("chunks", []):
                        if c2["doc"]["chunk_id"] not in existing_ids:
                            extra_blocks.append(c2["doc"]["kv_context_text"])

        # Chốt chặn OOS bằng chứng quá yếu: khi Reranker đã chạy thực tế nhưng cả Hop 1 & Hop 2 đều < ngưỡng -> từ chối trả lời (Abstain).
        # Ngoại lệ có kiểm soát: câu đối chiếu chéo >= 2 bus giáo trình đã tiêm bảng 0B master_bus_matrix (không có 1 chunk đơn lẻ nào
        # chứa cả 3-4 bus nên top1_rerank tự nhiên thấp hơn, hạ sàn xuống 0.15; câu OOS thật không khớp >= 2 bus giáo trình vẫn giữ 0.35).
        rerank_ran = bool(chunks) and float((retrieval_res.get("telemetry") or {}).get("rerank_ms", 0.0)) > 0.0
        max_rr_score = max(float(retrieval_res.get("top1_rerank_score", 0.0)), hop2_top1)
        inj_ids = list(retrieval_res.get("injected_0b_ids") or [])
        has_explicit_cross_bus_0b = any(
            str(x).startswith("master_bus_matrix:") and (not str(x).endswith("all_buses"))
            for x in inj_ids
        )
        oos_floor = 0.15 if has_explicit_cross_bus_0b else 0.35
        if rerank_ran and max_rr_score < oos_floor:
            if (
                self.backend.backend_name != "mock"
                and (bool(route_info.get("is_calculation")) or (self._try_fast_deterministic_calc(stem, options, route_info) is not None))
            ):
                return self._run_deep_calculation(stem, options, route_info, retrieval_res)
            msg_oos = (
                f"Không tìm thấy bằng chứng đủ độ tin cậy trong giáo trình 2006 "
                f"(top1_rerank={max_rr_score:.3f} < {oos_floor:.2f}). Cần chuyên gia kiểm chứng."
            )
            return {
                "answer": None,
                "raw_output": msg_oos,
                "reasoning": msg_oos,
                "hop2_used": hop2_used,
                "hop2_chunks": hop2_chunks,
                "hop2_query": hop2_query,
                "hop2_cosine": hop2_cosine,
                "status": "NEEDS_HUMAN_REVIEW",
            }

        deep_ctx = base_ctx + ("\n\n[BẰNG CHỨNG BỔ SUNG HOP 2]\n" + "\n\n".join(extra_blocks) if extra_blocks else "")

        # 3a. Riêng multi_choice có phương án: bảo toàn nguyên vẹn ma trận 0B + thẻ tri thức + mục cha + các đoạn top-4 bị rơi khỏi mục cha dài,
        #     chuẩn hóa chú thích trường bit (nếu có bảng khung 14 bit `0 CB A4..A0 I4..I0 P 1`), rồi chấm đối chiếu tương phản qua Shared-Prefix KV-Cache (~4-6s).
        det_0b_dp = _build_0b_deterministic_notes(stem, options)
        if det_0b_dp:
            deep_ctx = f"{det_0b_dp}\n\n{deep_ctx}" if deep_ctx else det_0b_dp
        if route_info["question_type"] == "multi_choice" and options:
            opt_items = [(k, options[k]) for k in sorted(options.keys())]
            mc_parts: list[str] = []
            mc_seen: list[str] = []
            if det_0b_dp:
                mc_parts.append(det_0b_dp)
                mc_seen.append(det_0b_dp)

            def _mc_body_only(kv_text: str) -> str:
                lns = kv_text.strip().splitlines()
                if lns and lns[0].startswith("[") and lns[0].endswith("]"):
                    return "\n".join(lns[1:]).strip()
                return kv_text.strip()

            def _add_mc_part(txt: str) -> None:
                t = (txt or "").strip()
                if t and t not in mc_seen:
                    mc_parts.append(t)
                    mc_seen.append(t)

            cand_mc_fids = list(route_info.get("candidate_formulas") or [])
            mc_full_low_hint = (stem + " " + " ".join(v for _, v in opt_items)).lower()
            if "manchester" in mc_full_low_hint and "calc_manchester_baud_rate" not in cand_mc_fids:
                cand_mc_fids.append("calc_manchester_baud_rate")
            if ("t_s" in mc_full_low_hint or "lan truyền" in mc_full_low_hint) and "calc_propagation_delay" not in cand_mc_fids:
                cand_mc_fids.append("calc_propagation_delay")
            if ("t_s" in mc_full_low_hint and "t_b" in mc_full_low_hint) and "calc_ts_tb_ratio" not in cand_mc_fids:
                cand_mc_fids.append("calc_ts_tb_ratio")
            if cand_mc_fids and (
                sum(1 for _, v in opt_items if re.search(r"\d", _clean_latex_units(str(v)))) >= 2
                or any(k in mc_full_low_hint for k in ("t_s", "t_b", "baud", "nyquist", "shannon", "csma/", "t1.5", "t3.5"))
            ):
                f_sum = get_formulas_summary(cand_mc_fids[:6])
                if f_sum:
                    _add_mc_part("[CÔNG THỨC & THÔNG SỐ CHUẨN 0B]\n" + f_sum)
            raw_0b_clean = str(raw_0b).strip() if raw_0b is not None else prefix_0b_body
            if raw_0b_clean:
                raw_0b_cap = 960 if has_explicit_cross_bus_0b else 720
                _add_mc_part(_truncate_lines_to_words(raw_0b_clean, raw_0b_cap))

            sole_bus_mc = _detect_sole_ch4_bus_prefix(stem, options)
            mc_chunks_use = _filter_cross_bus_noise_chunks(chunks, sole_bus_mc)
            for c_item in mc_chunks_use[:4]:
                kv_c = str((c_item.get("doc") or {}).get("kv_context_text", "")).strip()
                if kv_c and kv_c not in raw_0b_clean:
                    _add_mc_part(_truncate_lines_to_words(kv_c, 210))

            if self.retriever is not None:
                _stop_vi = {
                    "trong", "những", "được", "không", "nhưng", "hoặc", "bằng", "cùng", "theo", "phải",
                    "trên", "dưới", "giữa", "nhiều", "nhất", "hơn", "của", "cho", "với", "các", "một",
                    "hai", "mọi", "khi", "nếu", "nên", "thì", "vào", "lên", "còn", "như", "sau", "đây",
                    "nào", "đúng", "tính", "cách", "thể", "việc", "loại", "dùng", "dạng", "gồm", "nhờ",
                }
                full_mc_low = "\n".join(mc_parts).lower()
                missing_opts: list[str] = []
                _ascii_stop = {"bit", "byte", "bus", "all", "and", "the", "for", "with", "max", "min"}
                for _, o_txt in opt_items:
                    raw_o = str(o_txt or "").strip()
                    toks = [
                        t for t in re.findall(r"[a-zà-ỹ0-9][a-zà-ỹ0-9\-/]{2,}", raw_o.lower())
                        if t not in _stop_vi and not t.isdigit()
                    ]
                    uniq = list(dict.fromkeys(toks))
                    # Thuật ngữ tiếng Anh / mã chuẩn kỹ thuật (vd: simple variable, domain, event, logical ring, FDM, CAN)
                    tech_terms = [
                        t for t in re.findall(r"\b[a-zA-Z][a-zA-Z0-9\-\.]{2,}\b", raw_o)
                        if t.lower() not in _ascii_stop
                    ]
                    missing_tech = [t for t in tech_terms if t.lower() not in full_mc_low]
                    low_cov = bool(uniq) and ((sum(1 for t in uniq if t in full_mc_low) / len(uniq)) < 0.40)
                    if low_cov or len(missing_tech) >= 2:
                        missing_opts.append(" ".join(missing_tech[:4]) if missing_tech else raw_o)
                if missing_opts:
                    stem_anchors = re.findall(r"\b(?:PROFIBUS(?:-[A-Z]+)?|CAN(?:\s*2\.0[AB])?|Modbus(?:\s*(?:RTU|ASCII|TCP))?|INTERBUS|AS-i|DeviceNet|Foundation\s+Fieldbus|CSMA/C[DA]|Token\s+Passing|TDMA|Parity|CRC|TCP|UDP|RS-\d+)\b", stem, re.IGNORECASE)
                    anchor_pref = " ".join(dict.fromkeys(stem_anchors[:2]))
                    existing_mc_ids = {str((c.get("doc") or {}).get("chunk_id") or "") for c in mc_chunks_use}
                    for mq in missing_opts[:4]:
                        q_sub = f"{anchor_pref} {mq}".strip() if anchor_pref else mq
                        try:
                            if is_local_tf and hasattr(self.retriever, "retrieve_bm25_fast"):
                                er = self.retriever.retrieve_bm25_fast(q_sub, options=None, top_k=1, use_0b_injection=False)
                            else:
                                er = self.retriever.retrieve(q_sub, options=None, use_0b_injection=False, top_k_final=1)
                            for ec in er.get("chunks", [])[:1]:
                                edoc = ec.get("doc") or {}
                                ecid = str(edoc.get("chunk_id") or "")
                                kv_ec = str(edoc.get("kv_context_text", "")).strip()
                                if kv_ec and ecid not in existing_mc_ids:
                                    _add_mc_part(_truncate_lines_to_words(kv_ec, 180))
                                    hop2_chunks.append(ec)
                                    existing_mc_ids.add(ecid)
                                    hop2_used = True
                        except Exception:
                            pass

            cur_w = sum(len(p.split()) for p in mc_parts)
            mc_budget_cap = (1120 if has_explicit_cross_bus_0b else 880) if is_local_tf else (1480 if has_explicit_cross_bus_0b else 1220)
            rem_w = max(240, mc_budget_cap - cur_w)
            if self.retriever is not None and parent_ids:
                mc_pctx = self.retriever.get_parent_context(parent_ids[:2], word_budget=rem_w)
                if mc_pctx:
                    _add_mc_part(mc_pctx)
            elif parent_ctx:
                _add_mc_part(_truncate_lines_to_words(parent_ctx, rem_w))

            is_neg = bool(route_info["is_negation"])
            yn_stem = self._neutralize_stem_for_yn(stem) if is_neg else stem
            clean_yn_stem = _clean_latex_units(yn_stem)
            clean_opt_items = [(k, _clean_latex_units(v)) for k, v in opt_items]

            mc_final_cap = (1180 if has_explicit_cross_bus_0b else 900) if is_local_tf else (1540 if has_explicit_cross_bus_0b else 1280)
            mc_ctx = _truncate_lines_to_words("\n\n".join(mc_parts), mc_final_cap) if mc_parts else deep_ctx

            # Chống nhiễu chéo giao thức cho câu nhiều đáp án ma trận bus (vd A: PA+FF H1, B: DP, C: AS-i, D: Modbus):
            # lọc đúng dòng thông số của riêng giao thức trong từng phương án để tránh dòng "DP: Không cấp nguồn" làm nhiễu "PA: Có cấp nguồn".
            per_opt_ctx: dict[str, str] = {}
            if has_explicit_cross_bus_0b and raw_0b_clean:
                bus_kv_rows = [ln.strip() for ln in raw_0b_clean.splitlines() if ln.strip().startswith("- [")]
                if len(bus_kv_rows) >= 2:
                    from src.retrieval.retriever import BUS_PATTERNS as _BUS_PATS

                    opt_matched_rows: dict[str, list[str]] = {}
                    for lbl, txt in clean_opt_items:
                        low_o = txt.lower()
                        o_buses = [bn for bn, bp in _BUS_PATS if bp.search(low_o)]
                        o_exp: list[str] = []
                        for ob in o_buses:
                            if ob == "profibus":
                                sub_o: list[str] = []
                                if re.search(r"profibus[\s\-]*dp|\bdp[\s\-]*v[012]\b", low_o):
                                    sub_o.append("profibus-dp")
                                if re.search(r"profibus[\s\-]*pa", low_o):
                                    sub_o.append("profibus-pa")
                                if re.search(r"profibus[\s\-]*fms", low_o):
                                    sub_o.append("profibus-fms")
                                o_exp.extend(sub_o if sub_o else ["profibus"])
                            else:
                                o_exp.append(ob)
                        matched_r = [
                            ln for ln in bus_kv_rows
                            if any(b in ln.split("]:", 1)[0].lower() for b in o_exp)
                        ]
                        if matched_r and len(matched_r) < len(bus_kv_rows):
                            opt_matched_rows[lbl] = matched_r

                    distinct_sets = {tuple(v) for v in opt_matched_rows.values()}
                    if len(distinct_sets) >= 2:
                        header_0b = "[TÀI SẢN 0B — THÔNG SỐ BUS ĐỐI CHIẾU TRỰC TIẾP]\n"
                        for lbl, _ in clean_opt_items:
                            if lbl in opt_matched_rows:
                                per_opt_ctx[lbl] = header_0b + "\n".join(opt_matched_rows[lbl])

            mc_prompts = [
                self._build_prompt2_mc_contrastive(
                    per_opt_ctx.get(lbl, mc_ctx),
                    clean_yn_stem,
                    [(lbl, txt)] if lbl in per_opt_ctx else clean_opt_items,
                    lbl,
                    txt,
                )
                for lbl, txt in clean_opt_items
            ]
            yn_list = self.backend.score_first_token(mc_prompts, ["Y", "N"])
            p_true_map = {lbl: float(yn.get("Y", 0.5)) for (lbl, _), yn in zip(opt_items, yn_list)}
            target_map = {lbl: (1.0 - pt if is_neg else pt) for lbl, pt in p_true_map.items()}
            picked = sorted([lbl for lbl, val in target_map.items() if val > 0.5])
            min_picks = int(route_info.get("min_multi_choices", 1))
            explicit_multi = (
                route_info.get("explicit_type") == "multi_choice"
                or bool(re.search(r"nhiều\s+đáp\s+án|chọn\s+(?:tất\s+cả|2|3|4|hai|ba|bốn)", stem.lower()))
            )
            if len(picked) < min_picks and len(opt_items) >= min_picks:
                for lbl, score_v in sorted(target_map.items(), key=lambda x: (-x[1], x[0])):
                    if lbl not in picked:
                        # Nếu là auto-detect (không ép F2 / không ghi 'Chọn 2 đáp án') và đã có 1 phương án >50% rõ rệt,
                        # KHÔNG ép nhét thêm phương án rác xác suất < 20% (vd A=3% vs B=100% ở câu RS-485 60mA)!
                        if (not explicit_multi) and len(picked) >= 1 and score_v < 0.20:
                            break
                        picked.append(lbl)
                    if len(picked) >= min_picks:
                        break
                picked = sorted(picked)
            elif not picked:
                picked = [max(target_map.items(), key=lambda x: x[1])[0]]
            ans_mc = ", ".join(picked)
            margins_mc = [max(v, 1.0 - v) for v in target_map.values()]
            mc_conf = round(float(sum(margins_mc) / len(margins_mc)) if margins_mc else 0.0, 4)
            mc_probs = {lbl: round(float(val), 4) for lbl, val in target_map.items()}
            score_summary = ", ".join(f"{lbl}={target_map[lbl]*100:.0f}%" for lbl, _ in opt_items)
            reason_mc = f"Đối chiếu từng phương án trên toàn bộ tiểu mục cha & thẻ tri thức ({score_summary}).\nKET_LUAN: {ans_mc}"
            return {
                "answer": ans_mc,
                "probs": mc_probs,
                "confidence": mc_conf,
                "raw_output": reason_mc,
                "reasoning": reason_mc,
                "hop2_used": hop2_used,
                "hop2_chunks": hop2_chunks,
                "hop2_query": hop2_query,
                "hop2_cosine": hop2_cosine,
                "status": "DEEP_CONFIRMED",
            }

        # 3a-bis. Trên Laptop local (TransformersBackend không có vLLM), chấm logprobs Shared-Prefix trực tiếp trên toàn bộ
        #         deep_ctx (0B + Thẻ + Mục cha + Hop-2) trong ~2s thay vì sinh tự do 150-320 token mất >15s.
        #         Trên môi trường thi đấu prod (vLLM) & kaggle (vLLM), nhánh này KHÔNG chạy — giữ nguyên 100% Prompt 4 CoT (94.55% E7)!
        if is_local_tf:
            q_type_tf = route_info["question_type"]
            is_neg_tf = bool(route_info["is_negation"])
            _tf_opt_words_d = {"đúng", "sai", "dung", "true", "false", "có", "co", "không", "khong"}
            if q_type_tf == "true_false" and (
                len(options) < 2
                or set(v.lower().strip(" .!?:;") for v in options.values()).issubset(_tf_opt_words_d)
            ):
                p_tf = self._build_prompt2_binary_yn(deep_ctx, stem, stem)
                yn = self.backend.score_first_token([p_tf], ["Y", "N"])[0]
                p_y, p_n = float(yn.get("Y", 0.5)), float(yn.get("N", 0.5))
                ans_tf = "Đúng" if p_y >= p_n else "Sai"
                reason_tf = (
                    f"Kiểm chứng sâu trên toàn bộ tiểu mục cha & Hop-2: Đúng={p_y*100:.1f}%, Sai={p_n*100:.1f}%.\n"
                    f"KET_LUAN: {ans_tf}"
                )
                return {
                    "answer": ans_tf,
                    "probs": {"Đúng": round(p_y, 4), "Sai": round(p_n, 4)},
                    "confidence": round(max(p_y, p_n), 4),
                    "raw_output": reason_tf,
                    "reasoning": reason_tf,
                    "hop2_used": hop2_used,
                    "hop2_chunks": hop2_chunks,
                    "hop2_query": hop2_query,
                    "hop2_cosine": hop2_cosine,
                    "status": "DEEP_CONFIRMED",
                }
            if q_type_tf == "single_choice" and options:
                opt_items = [(k, options[k]) for k in sorted(options.keys())]
                if is_neg_tf and not is_cpu_offload_tf:
                    yn_stem = self._neutralize_stem_for_yn(stem)
                    sc_prompts = [self._build_prompt2_binary_yn(deep_ctx, yn_stem, txt) for _, txt in opt_items]
                    yn_list = self.backend.score_first_token(sc_prompts, ["Y", "N"])
                    score_map = {lbl: 1.0 - float(yn.get("Y", 0.5)) for (lbl, _), yn in zip(opt_items, yn_list)}
                    ranked_neg = sorted(score_map.items(), key=lambda x: (-x[1], x[0]))
                    if len(ranked_neg) >= 2 and abs(ranked_neg[0][1] - ranked_neg[1][1]) <= 0.02:
                        tied_items = [(k, options[k]) for k, v in ranked_neg if abs(v - ranked_neg[0][1]) <= 0.02]
                        if 2 <= len(tied_items) <= len(opt_items):
                            t_disp = ["A", "B", "C", "D", "E", "F"][: len(tied_items)]
                            t_prompt = self._build_prompt1_single_choice(
                                deep_ctx, stem, [(t_disp[i], tied_items[i][1]) for i in range(len(tied_items))]
                            )
                            t_dist = self.backend.score_first_token([t_prompt], t_disp)[0]
                            for i, (tk, _) in enumerate(tied_items):
                                score_map[tk] = round(min(0.9999, score_map[tk] + 0.005 * float(t_dist.get(t_disp[i], 0.0))), 6)
                else:
                    n_opts = len(opt_items)
                    pos_ref_tf = self._has_positional_option_ref(opt_items)
                    n_r = 1 if (is_cpu_offload_tf or pos_ref_tf) else n_opts
                    disp_labels = ["A", "B", "C", "D", "E", "F"][:n_opts]
                    orig_labels = [k for k, _ in opt_items]
                    orig_texts = [v for _, v in opt_items]
                    sc_prompts = [
                        self._build_prompt1_single_choice(
                            deep_ctx, stem, [(disp_labels[k], orig_texts[(k + r) % n_opts]) for k in range(n_opts)]
                        )
                        for r in range(n_r)
                    ]
                    dist_list = self.backend.score_first_token(sc_prompts, disp_labels)
                    agg_sc = {lbl: 0.0 for lbl in orig_labels}
                    for r, p_map in enumerate(dist_list):
                        for m in range(n_opts):
                            k_idx = (m - r) % n_opts
                            agg_sc[orig_labels[m]] += float(p_map.get(disp_labels[k_idx], 0.0)) / float(n_r)
                    score_map = agg_sc
                best_lbl = max(score_map.items(), key=lambda x: (x[1], -ord(x[0][0])))[0]
                score_str = ", ".join(f"{k}={score_map[k]*100:.1f}%" for k, _ in opt_items)
                reason_sc = (
                    f"Kiểm chứng sâu trên tiểu mục cha, thẻ 0B & Hop-2 ({score_str}).\n"
                    f"KET_LUAN: {best_lbl}"
                )
                return {
                    "answer": best_lbl,
                    "probs": {k: round(float(v), 4) for k, v in score_map.items()},
                    "confidence": round(float(score_map[best_lbl]), 4),
                    "raw_output": reason_sc,
                    "reasoning": reason_sc,
                    "hop2_used": hop2_used,
                    "hop2_chunks": hop2_chunks,
                    "hop2_query": hop2_query,
                    "hop2_cosine": hop2_cosine,
                    "status": "DEEP_CONFIRMED",
                }

        # 3b. Chạy Prompt 4 (câu mở: đặt Top-2 đoạn khớp nhất lên đầu + bảo toàn bảng đa dòng + dừng ngay khi chốt xong dòng KET_LUAN:)
        is_open_ended = (not options) and route_info["question_type"] in ("single_choice", "multi_choice")
        p4_ctx = deep_ctx
        if is_local_tf and is_open_ended:
            oe_parts: list[str] = []
            seen_oe: set[str] = set()
            for c_item in chunks[:2]:
                kv_c = str((c_item.get("doc") or {}).get("kv_context_text", "")).strip()
                if kv_c and kv_c not in seen_oe:
                    oe_parts.append(kv_c)
                    seen_oe.add(kv_c)
            if prefix_0b_body:
                z_cut = _truncate_lines_to_words(prefix_0b_body, 220).strip()
                if z_cut and z_cut not in seen_oe:
                    oe_parts.append(z_cut)
                    seen_oe.add(z_cut)
            if parent_ctx:
                p_cut = _truncate_lines_to_words(parent_ctx, 250).strip()
                if p_cut and p_cut not in seen_oe:
                    oe_parts.append(p_cut)
            assembled_oe = "\n\n".join(oe_parts) if oe_parts else deep_ctx
            p4_ctx = _truncate_lines_to_words(assembled_oe, 620)
        prompt4 = self._build_prompt4_deep_reasoning(
            p4_ctx,
            stem,
            options,
            route_info["question_type"],
            bool(route_info["is_negation"]) and bool(options),
        )
        if is_cpu_offload_tf:
            p4_max_tok = min(self.deep_max_tokens, 64)
        elif is_local_tf and is_open_ended:
            needs_longer_oe = bool(re.search(r"\b(?:tại\s+sao|vì\s+sao|giải\s+thích|so\s+sánh|phân\s+biệt)\b", stem.lower()))
            p4_max_tok = min(self.deep_max_tokens, 68 if needs_longer_oe else 48)
        elif is_local_tf and route_info["question_type"] == "multi_choice":
            p4_max_tok = min(self.deep_max_tokens, 160)
        else:
            p4_max_tok = self.deep_max_tokens
        if isinstance(self.backend, TransformersBackend) and is_open_ended:
            raw_out = self.backend.generate_text(
                [prompt4], max_tokens=p4_max_tok, temperature=0.0, stop_after_open_answer=True
            )[0]
        else:
            raw_out = self.backend.generate_text([prompt4], max_tokens=p4_max_tok, temperature=0.0)[0]

        # Trích KET_LUAN / KẾT LUẬN (StrictValidator ở Ngày 6 sẽ hậu kiểm thêm một vòng nữa)
        kl_pat = r"(?:KET_LUAN|KẾT\s+LUẬN)\s*[\*`]*\s*:\s*[\*`]*\s*(.+)$"
        kl_matches = list(re.finditer(kl_pat, raw_out, re.IGNORECASE | re.MULTILINE))

        # Chốt an toàn chống cắt cụt (FmtErr -> 0%): nếu Prompt 4 chưa kịp in dòng KET_LUAN:, gọi thêm 1 nhịp chốt 24 token
        if not kl_matches and raw_out.strip():
            q_type = route_info["question_type"]
            opts_str = "\n".join(f"{k}. {v}" for k, v in sorted(options.items())) if options else ""
            fmt_hint = {
                "single_choice": "KET_LUAN: X (1 chữ cái A/B/C/D)",
                "multi_choice": "KET_LUAN: A, C",
                "true_false": "KET_LUAN: Đúng hoặc KET_LUAN: Sai",
            }.get(q_type, "KET_LUAN: <đáp án>")
            fin_msgs = [
                {
                    "role": "system",
                    "content": (
                        f"Dựa vào phần phân tích đã có, xuất DUY NHẤT 1 dòng đúng mẫu: {fmt_hint} "
                        "(hoặc KET_LUAN: KHONG_CO_THONG_TIN nếu tài liệu không đề cập). Không giải thích thêm."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"CÂU HỎI: {stem}\n{opts_str}\n\n"
                        f"PHÂN TÍCH ĐÃ CÓ:\n{raw_out.strip()}\n\n"
                        "Chốt 1 dòng duy nhất:"
                    ),
                },
            ]
            fin_out = self.backend.generate_text([self.backend.render_chat(fin_msgs)], max_tokens=24, temperature=0.0)[0]
            if fin_out.strip():
                raw_out = raw_out.rstrip() + "\n" + fin_out.strip()
                kl_matches = list(re.finditer(kl_pat, raw_out, re.IGNORECASE | re.MULTILINE))

        extracted = kl_matches[-1].group(1).strip(" .*`\"'") if kl_matches else None
        if extracted:
            if extracted.startswith("[") and extracted.endswith("]"):
                extracted = extracted[1:-1].strip()
            elif extracted.startswith("(") and extracted.endswith(")") and "(" not in extracted[1:-1]:
                extracted = extracted[1:-1].strip()
        if extracted and re.search(
            r"(?:khong_co_thong_tin|không\s+có\s+thông\s+tin|không\s+đề\s+cập|ngoài\s+phạm\s+vi|abstain)",
            extracted,
            re.IGNORECASE,
        ):
            extracted = None
        status = "DEEP_CONFIRMED" if extracted else "NEEDS_HUMAN_REVIEW"

        reasoning_out = raw_out
        if is_open_ended and extracted and chunks:
            top_doc = chunks[0].get("doc") or {}
            ch_no = top_doc.get("chapter")
            sec_t = top_doc.get("section_title") or ""
            pg_s = top_doc.get("page_start")
            src_bits = [x for x in [f"Chương {ch_no}" if ch_no else "", sec_t, f"Trang {pg_s}" if pg_s else ""] if x]
            if src_bits:
                reasoning_out = f"Đối chiếu giáo trình ({' · '.join(src_bits)}, độ khớp {top1_h1*100:.0f}%).\nKET_LUAN: {extracted}"

        return {
            "answer": extracted,
            "raw_output": raw_out,
            "reasoning": reasoning_out,
            "hop2_used": hop2_used,
            "hop2_chunks": hop2_chunks,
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
        cached_0b = route_info.pop("_instant_calc_res", None)
        if cached_0b is not None:
            cached_0b["deep_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            return cached_0b
        is_calc_mcq_in_single = (
            route_info["question_type"] in ("single_choice", "multi_choice")
            and len(options) >= 2
            and self.backend.backend_name != "mock"
            and (
                (route_info["question_type"] == "single_choice" and bool(route_info.get("is_calculation")))
                or (
                    route_info["question_type"] == "multi_choice"
                    and (self._try_fast_deterministic_calc(stem, options, route_info) is not None)
                )
            )
        )
        if route_info["question_type"] == "calculation" or is_calc_mcq_in_single:
            res = self._run_deep_calculation(stem, options, route_info, retrieval_res)
            res.setdefault("hop2_used", False)
            res.setdefault("hop2_cosine", None)
            if (
                res.get("status") == "NEEDS_HUMAN_REVIEW"
                and self.backend.backend_name != "mock"
                and len(options) >= 2
                and is_calc_mcq_in_single
                and route_info["question_type"] != "calculation"
                and not retrieval_res.get("rerank_skipped")
                and float(retrieval_res.get("top1_rerank_score", 0.0)) >= 0.45
            ):
                fb_route = {**route_info, "question_type": "single_choice", "is_calculation": False}
                fb_res = self._run_deep_theory_2hop(stem, options, fb_route, retrieval_res, fast_res)
                if fb_res.get("status") == "DEEP_CONFIRMED" and fb_res.get("answer"):
                    fb_res["reasoning"] = (
                        f"[SymPy chưa chốt ({res.get('reasoning', '')}) — chuyển sang đối chiếu giáo trình]\n"
                        + str(fb_res.get("reasoning", ""))
                    )
                    res = fb_res
        else:
            res = self._run_deep_theory_2hop(stem, options, route_info, retrieval_res, fast_res)
        res["deep_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return res

    def force_best_competition_answer(
        self,
        stem: str,
        options: dict[str, str],
        route_info: dict[str, Any],
        retrieval_res: dict[str, Any],
        fast_res: dict[str, Any] | None = None,
        deep_res: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Bảo hiểm thi đấu 100%: TUYỆT ĐỐI không trả 'Xem sách' (answer=None) khi câu có A/B/C/D hoặc Đúng/Sai."""
        q_type = str(route_info.get("question_type") or "single_choice")
        if not options and q_type != "true_false":
            return None

        deep_d = deep_res or {}
        fast_d = fast_res or {}
        valid_labels = sorted(options.keys()) if options else []

        # Ưu tiên 1: Nếu Deep-Path / Verifier đã có sẵn ứng viên hợp lệ (trước khi bị NEEDS_HUMAN_REVIEW xóa trắng)
        from src.validation.validator import validate_answer as _val_ans

        for cand_k in ("fallback_answer", "answer"):
            cand_raw = deep_d.get(cand_k)
            if cand_raw:
                chk = _val_ans(q_type, cand_raw, valid_labels=valid_labels)
                if chk.get("valid") and chk.get("answer"):
                    conf = float(deep_d.get("confidence") or 0.65)
                    return {
                        "answer": chk["answer"],
                        "confidence": round(max(0.55, min(0.95, conf)), 4),
                        "probs": deep_d.get("probs") if isinstance(deep_d.get("probs"), dict) else None,
                        "note": "Chốt theo phương án ứng viên tốt nhất từ bộ suy luận sâu.",
                    }

        # Ưu tiên 2: Câu tính toán đã có computed_value -> chọn phương án số học gần nhất (kể cả sai số làm tròn lớn)
        comp_val = deep_d.get("computed_value")
        comp_unit = str(deep_d.get("computed_unit") or "")
        if comp_val is not None and options and q_type in ("calculation", "single_choice"):
            best_lbl: str | None = None
            best_err = float("inf")
            scales = (1.0,) if comp_unit else (1.0, 1e-3, 1e3, 1e-6, 1e6, 100.0, 0.01)
            for sc in scales:
                try:
                    if isinstance(comp_val, (int, float)):
                        v_try: Any = float(comp_val) * sc
                    elif isinstance(comp_val, (list, tuple)) and all(isinstance(x, (int, float)) for x in comp_val):
                        v_try = [float(x) * sc for x in comp_val]
                    else:
                        v_try = comp_val
                except Exception:
                    continue
                for lbl, opt_txt in options.items():
                    m_one = match_numeric_to_options(v_try, {lbl: opt_txt}, computed_unit=comp_unit, rel_tol=10.0, stem_hint=stem)
                    err_v = m_one.get("rel_error")
                    if err_v is not None and float(err_v) < best_err:
                        best_err = float(err_v)
                        best_lbl = lbl
            if best_lbl is not None and best_err <= 0.50:
                conf = max(0.55, min(0.95, 0.95 - best_err))
                return {
                    "answer": best_lbl,
                    "confidence": round(conf, 4),
                    "probs": None,
                    "note": f"Chốt phương án số học gần nhất ({best_lbl}, sai số tương đối {best_err*100:.2f}%).",
                }

        # Ưu tiên 3: Dùng xác suất đã tính sẵn ở Fast-Path hoặc Deep-Path
        for src_probs in (deep_d.get("probs"), fast_d.get("probs")):
            if isinstance(src_probs, dict) and src_probs:
                if q_type == "multi_choice" and options:
                    min_m = max(2, int(route_info.get("min_multi_choices") or 2))
                    ranked = sorted(
                        [(k, float(v)) for k, v in src_probs.items() if k in options],
                        key=lambda x: (-x[1], x[0]),
                    )
                    if ranked:
                        chosen = [k for k, v in ranked if v >= 0.50]
                        if len(chosen) < min_m:
                            chosen = [k for k, _ in ranked[:min_m]]
                        chosen_sorted = sorted(set(chosen))
                        avg_c = sum(float(src_probs.get(k, 0.5)) for k in chosen_sorted) / max(1, len(chosen_sorted))
                        return {
                            "answer": ", ".join(chosen_sorted),
                            "confidence": round(max(0.50, min(0.95, avg_c)), 4),
                            "probs": {k: round(float(v), 4) for k, v in src_probs.items()},
                            "note": "Chốt tổ hợp phương án có xác suất cao nhất.",
                        }
                else:
                    valid_keys = set(options.keys()) if options else {"Đúng", "Sai"}
                    ranked = sorted(
                        [(k, float(v)) for k, v in src_probs.items() if k in valid_keys],
                        key=lambda x: (-x[1], x[0]),
                    )
                    if ranked:
                        win_k, win_p = ranked[0]
                        return {
                            "answer": win_k,
                            "confidence": round(max(0.50, min(0.95, win_p)), 4),
                            "probs": {k: round(float(v), 4) for k, v in src_probs.items()},
                            "note": f"Chốt phương án có xác suất cao nhất ({win_k}: {win_p*100:.1f}%).",
                        }

        # Ưu tiên 4: Chạy nhanh Fast-Path chấm logprob trực tiếp (kể cả khi top1_rerank thấp / câu ngoài sách 2006)
        if self.backend.backend_name != "mock":
            try:
                if q_type == "multi_choice" and options:
                    min_m = max(2, int(route_info.get("min_multi_choices") or 2))
                    ctx_s = str(retrieval_res.get("context_text") or "")[:1800]
                    mc_scores: dict[str, float] = {}
                    prompts_mc: list[str] = []
                    opt_keys = sorted(options.keys())
                    for k in opt_keys:
                        msgs = [
                            {
                                "role": "system",
                                "content": (
                                    "Chuyên gia mạng truyền thông công nghiệp và mạng máy tính. "
                                    "Đánh giá phương án sau là Đúng hay Sai dựa trên tài liệu (nếu có) và kiến thức kỹ thuật chuẩn. "
                                    "Chỉ trả lời ĐÚNG 1 chữ cái: Y (nếu Đúng) hoặc N (nếu Sai)."
                                ),
                            },
                            {
                                "role": "user",
                                "content": (f"Tài liệu tham khảo:\n{ctx_s}\n\n" if ctx_s else "")
                                + f"Câu hỏi: {stem}\nPhương án {k}: {options[k]}\nĐáp án (Y hoặc N):",
                            },
                        ]
                        prompts_mc.append(self.backend.render_chat(msgs))
                    scored_list = self.backend.score_first_token(prompts_mc, ["Y", "N"])
                    for k, sc_d in zip(opt_keys, scored_list):
                        mc_scores[k] = float(sc_d.get("Y", 0.5))
                    ranked = sorted(mc_scores.items(), key=lambda x: (-x[1], x[0]))
                    chosen = [k for k, v in ranked if v >= 0.50]
                    if len(chosen) < min_m:
                        chosen = [k for k, _ in ranked[:min_m]]
                    chosen_sorted = sorted(set(chosen))
                    avg_c = sum(mc_scores[k] for k in chosen_sorted) / max(1, len(chosen_sorted))
                    return {
                        "answer": ", ".join(chosen_sorted),
                        "confidence": round(max(0.50, min(0.95, avg_c)), 4),
                        "probs": {k: round(v, 4) for k, v in mc_scores.items()},
                        "note": "Chốt trực tiếp bằng đối chiếu kiến thức chuẩn cho từng phương án.",
                    }
                else:
                    fb_qtype = "true_false" if q_type == "true_false" else "single_choice"
                    fb_route = {**route_info, "question_type": fb_qtype, "is_calculation": False}
                    fb_fast = self.run_fast_path(stem, options, fb_route, retrieval_res)
                    fb_probs = fb_fast.get("probs") or {}
                    fb_ans = fb_fast.get("answer")
                    if not fb_ans and fb_probs:
                        fb_ans = max(fb_probs.items(), key=lambda kv: float(kv[1]))[0]
                    if fb_ans:
                        fb_c = float(fb_fast.get("mean_prob") or fb_probs.get(fb_ans, 0.55))
                        return {
                            "answer": str(fb_ans),
                            "confidence": round(max(0.50, min(0.95, fb_c)), 4),
                            "probs": {k: round(float(v), 4) for k, v in fb_probs.items()} if fb_probs else None,
                            "note": "Chốt trực tiếp bằng suy luận xác suất của mô hình (khi bằng chứng giáo trình yếu hoặc câu mở rộng).",
                        }
            except Exception:
                pass

        # Ưu tiên 5: Khóa an toàn cuối cùng — không bao giờ trả None
        if q_type == "true_false":
            return {"answer": "Đúng", "confidence": 0.5, "probs": None, "note": "Chốt dự phòng mặc định."}
        if q_type == "multi_choice" and valid_labels:
            min_m = max(2, int(route_info.get("min_multi_choices") or 2))
            return {
                "answer": ", ".join(valid_labels[:min_m]),
                "confidence": 0.5,
                "probs": None,
                "note": "Chốt dự phòng mặc định.",
            }
        if valid_labels:
            return {"answer": valid_labels[0], "confidence": 0.5, "probs": None, "note": "Chốt dự phòng mặc định."}
        return None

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
                    "parent_section_id": doc.get("parent_section_id"),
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
        norm_stem = normalize_query_typos(normalize_nfc(_clean_latex_units(stem)))
        route_info = route_question(norm_stem, options=options, explicit_type=explicit_type)
        opts_norm: dict[str, str] = {k: _clean_latex_units(v) for k, v in route_info["options_normalized"].items()}

        # Nhịp 1: Kiểm tra giải tính toán xác định 0B (< 1ms) TRƯỚC khi gọi GPU Embedding/Reranker
        instant_calc = (
            self.try_instant_deterministic_0b(norm_stem, opts_norm, route_info)
            if (not skip_deep and not force_deep and (retrieval_kwargs or {}).get("mode", "hybrid") == "hybrid")
            else None
        )
        if instant_calc is not None:
            route_info["_instant_calc_res"] = instant_calc
            if use_rag and self.retriever is not None and hasattr(self.retriever, "retrieve_bm25_fast"):
                ret_res = self.retriever.retrieve_bm25_fast(norm_stem, opts_norm, top_k=3)
            elif use_rag and self.retriever is not None:
                ret_res = self.retriever.retrieve(norm_stem, opts_norm, **(retrieval_kwargs or {}))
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
        elif (
            use_rag
            and self.retriever is not None
            and self.backend.backend_name == "transformers"
            and route_info["question_type"] == "calculation"
            and (retrieval_kwargs or {}).get("mode", "hybrid") == "hybrid"
            and hasattr(self.retriever, "retrieve_bm25_fast")
            and not re.search(r"\b(?:bảng|hình)\s*\d", norm_stem, re.IGNORECASE)
            and len(re.findall(r"\d", norm_stem)) >= 2
        ):
            ret_res = self.retriever.retrieve_bm25_fast(norm_stem, opts_norm, top_k=3)
        elif use_rag and self.retriever is not None:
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

        # Nhịp 2: Fast-Path (bỏ qua nếu tính toán 0B đã chốt, hoặc calculation MCQ, hoặc retrieval gate chắc chắn không đạt GREEN_LOCK)
        gate_skip_reason = (
            None if skip_deep else self.should_skip_fast_for_retrieval(route_info, ret_res)
        )
        bypass_fast_for_calc_mcq = (
            (instant_calc is not None)
            or (
                (not skip_deep)
                and (gate_skip_reason is not None)
            )
            or (
                (not skip_deep)
                and route_info["question_type"] == "single_choice"
                and bool(route_info.get("is_calculation"))
                and len(opts_norm) >= 2
                and self.backend.backend_name != "mock"
            )
        )
        if bypass_fast_for_calc_mcq:
            bypass_reason = (
                "deterministic_0b_instant"
                if instant_calc is not None
                else (gate_skip_reason or "calculation_mcq_requires_sympy")
            )
            fast_res = {
                "answer": None,
                "probs": {},
                "mean_prob": 0.0,
                "agreement": 0,
                "expected_agreement": len(opts_norm),
                "gate_passed": False,
                "gate_reasons": [bypass_reason],
                "status": "YELLOW_VERIFYING",
                "top2_labels": sorted(opts_norm.keys())[:2],
                "fast_ms": 0.0,
            }
        else:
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
        if (
            path_used == "deep"
            and (route_info["question_type"] == "calculation" or bool((deep_res or {}).get("formula_id")))
            and final_status == "DEEP_CONFIRMED"
        ):
            final_conf = 1.0
        elif path_used == "deep" and deep_res and deep_res.get("confidence") is not None:
            final_conf = round(float(deep_res["confidence"]), 4)
        elif path_used == "deep" and final_status == "DEEP_CONFIRMED":
            final_conf = round(max(0.85, float(ret_res.get("top1_rerank_score", 0.85)), float(fast_res.get("mean_prob", 0.0))), 4)
        else:
            final_conf = fast_res.get("mean_prob", 0.0)
        return {
            "answer": final_answer,
            "status": final_status,
            "path_used": path_used,
            "question_type": route_info["question_type"],
            "is_negation": route_info["is_negation"],
            "confidence": final_conf,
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
        """Khởi động nóng CUDA Graphs, Retrieval Handoff & Prefix Cache bằng 2 câu nháp."""
        t0 = time.perf_counter()
        if self.retriever is not None and hasattr(self.retriever, "retrieve"):
            try:
                self.retriever.retrieve(
                    "Chuẩn truyền dẫn RS-485 sử dụng đường truyền kiểu nào?",
                    ["Chênh lệch đối xứng", "Không đối xứng"],
                    top_k_final=2,
                )
            except Exception:
                pass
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