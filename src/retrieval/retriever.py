"""src/retrieval/retriever.py — Bộ Truy xuất Lai GPU VRAM (< 0.35s trên A30/L40)."""
from __future__ import annotations

import json
import os
import pickle
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from src.retrieval.text_norm import (
    from_pretrained_low_commit,
    last_token_pool,
    normalize_nfc,
    normalize_query_typos,
    strip_vi_accents,
    tokenize_tech_vi,
)

INSTRUCT_EMB = (
    "Instruct: Given a technical question about industrial communication networks "
    "in Vietnamese, retrieve relevant passages from the textbook.\nQuery: "
)

# Khớp tên hệ Bus theo ranh giới từ để không bắt nhầm ("can" trong "cạnh tranh", "asi" trong "basic")
BUS_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("profibus", re.compile(r"(?<![a-z0-9])profibus(?:-(?:dp|pa|fms))?(?![a-z0-9])")),
    ("can", re.compile(r"(?<![a-z0-9])can(?:open|\s*2\.0[ab])?(?![a-z0-9])")),
    ("devicenet", re.compile(r"(?<![a-z0-9])devicenet(?![a-z0-9])")),
    ("modbus", re.compile(r"(?<![a-z0-9])modbus(?:\s*(?:rtu|ascii|plus))?(?![a-z0-9])")),
    ("interbus", re.compile(r"(?<![a-z0-9])interbus(?:-s|-loop)?(?![a-z0-9])")),
    ("as-i", re.compile(r"(?<![a-z0-9])(?:as-i|as-interface|asi)(?![a-z0-9])")),
    ("foundation fieldbus", re.compile(r"(?<![a-z0-9])(?:foundation\s+fieldbus|ff\s*h1|hse)(?![a-z0-9])")),
    ("ethernet", re.compile(r"(?<![a-z0-9])(?:industrial\s+)?(?:fast\s+)?ethernet(?![a-z0-9])")),
]

COMPARE_TRIGGERS = [
    "so sánh",
    "khác nhau",
    "khác biệt",
    "hệ thống nào",
    "hệ bus nào",
    "chuẩn nào",
    "bus nào",
    "mạng nào",
    "nhanh nhất",
    "chậm nhất",
    "nhiều trạm nhất",
    "xa nhất",
    "dài nhất",
]

DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def _dtype_kwarg(dtype: torch.dtype) -> dict[str, Any]:
    """Tương thích sạch cả transformers 4.51+ lẫn bản mới không in cảnh báo deprecation."""
    try:
        parts = tuple(int(x) for x in transformers.__version__.split(".")[:2])
        if parts >= (4, 56):
            return {"dtype": dtype}
    except Exception:
        pass
    return {"torch_dtype": dtype}


def _resolve_device_and_dtype(req_device: str, req_dtype: str) -> tuple[str, torch.dtype]:
    dev = str(req_device or "cpu").lower()
    dt_name = str(req_dtype or "float32").lower()

    if dev.startswith("cuda") and torch.cuda.is_available():
        if ":" in dev:
            gpu_idx = int(dev.split(":")[1])
            dev = dev if gpu_idx < torch.cuda.device_count() else "cuda:0"
        dtype = DTYPE_MAP.get(dt_name, torch.bfloat16)
        if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            dtype = torch.float16
        return dev, dtype

    return "cpu", torch.float32


import unicodedata

_TERM_RE_CACHE: dict[str, re.Pattern[str]] = {}


def _strip_vi_accents(text: str) -> str:
    """Bỏ dấu tiếng Việt (kể cả đ/Đ) để hỗ trợ thí sinh gõ siêu nhanh không dấu dưới áp lực 90s."""
    s = unicodedata.normalize("NFD", text or "")
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return s.replace("đ", "d").replace("Đ", "D")


def _match_whole_term(term: str, text_low: str, text_ascii: str | None = None) -> bool:
    """Khớp thuật ngữ/trigger theo ranh giới từ đầy đủ — chặn khớp chuỗi con ('ed' trong 'speed', 'las' trong 'class')."""
    t = (term or "").strip().lower()
    if not t:
        return False
    pat = _TERM_RE_CACHE.get(t)
    if pat is None:
        pat = re.compile(rf"(?<![a-z0-9à-ỹ_]){re.escape(t)}(?![a-z0-9à-ỹ_])")
        _TERM_RE_CACHE[t] = pat
    if pat.search(text_low):
        return True
    if text_ascii is not None and len(t) >= 4:
        t_asc = _strip_vi_accents(t)
        if t_asc != t:
            pat_asc = _TERM_RE_CACHE.get(f"__asc__:{t_asc}")
            if pat_asc is None:
                pat_asc = re.compile(rf"(?<![a-z0-9_]){re.escape(t_asc)}(?![a-z0-9_])")
                _TERM_RE_CACHE[f"__asc__:{t_asc}"] = pat_asc
            return bool(pat_asc.search(text_ascii))
    return False


def _truncate_lines_to_words(text: str, max_words: int, suffix: str = " ... [rút gọn theo ngân sách ngữ cảnh]") -> str:
    """Cắt văn bản theo giới hạn từ nhưng ưu tiên ranh giới dòng để không làm bẹp bảng Markdown."""
    if max_words <= 0 or len(text.split()) <= max_words:
        return text
    kept_lines: list[str] = []
    used = 0
    for ln in text.splitlines():
        w = len(ln.split())
        if used + w <= max_words:
            kept_lines.append(ln)
            used += w
        else:
            if not kept_lines:
                kept_lines.append(" ".join(ln.split()[:max_words]))
            break
    return "\n".join(kept_lines).rstrip() + "\n" + suffix.strip()


class HybridGPURetriever:
    """Bộ truy xuất lai GPU VRAM (Dense + BM25 + RRF + Batched Reranker + MMR + 0B Injection)."""

    def __init__(self, cfg: dict[str, Any], load_reranker: bool = True) -> None:
        self.cfg = cfg
        if cfg.get("project", {}).get("offline_mode", cfg.get("system", {}).get("offline_mode", True)):
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

        emb_cfg = cfg["models"]["embedding"]
        rr_cfg = cfg["models"]["reranker"]

        self.emb_device, self.emb_dtype = _resolve_device_and_dtype(
            emb_cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"),
            emb_cfg.get("dtype", "bfloat16"),
        )
        self.rr_device, self.rr_dtype = _resolve_device_and_dtype(
            rr_cfg.get("device", self.emb_device),
            rr_cfg.get("dtype", "bfloat16"),
        )
        self.rr_batch_size = max(1, int(rr_cfg.get("batch_size", 16)))
        self.rr_max_length = int(rr_cfg.get("max_length", 2048))
        self.emb_max_length = min(512, int(emb_cfg.get("max_length", 1024)))

        idx_dir = Path(cfg["paths"]["indexes_dir"])
        proc_dir = Path(cfg["paths"]["processed_dir"])

        # 1. Nạp sẵn vectors.pt lên đúng device/dtype của Embedding
        self.vectors = (
            torch.load(idx_dir / "vectors.pt", map_location=self.emb_device, weights_only=True)
            .to(self.emb_dtype)
            .contiguous()
        )
        with (idx_dir / "bm25.pkl").open("rb") as f:
            self.bm25 = pickle.load(f)

        self.docstore: list[dict[str, Any]] = []
        with (idx_dir / "docstore.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.docstore.append(json.loads(line))

        self.parents: dict[str, Any] = json.loads(
            (proc_dir / "parent_sections.json").read_text(encoding="utf-8")
        )
        self.cards: list[dict[str, Any]] = json.loads(
            (proc_dir / "knowledge_cards.json").read_text(encoding="utf-8")
        )
        self.synonyms: dict[str, list[str]] = json.loads(
            (proc_dir / "synonyms.json").read_text(encoding="utf-8")
        )
        self.bus_matrix_text: str = (proc_dir / "master_bus_matrix.md").read_text(encoding="utf-8")
        self._bus_table_section, self._bus_kv_lines = self._parse_bus_matrix(self.bus_matrix_text)

        # 2. Nạp Embedding 100% Offline (padding_side="left" bắt buộc cho last_token_pool)
        runtime_cfg = cfg.get("runtime", {})
        is_local_tf = (
            str(runtime_cfg.get("env_mode", "prod")).lower() == "local"
            and str(runtime_cfg.get("llm_backend", "")).lower() == "transformers"
            and torch.cuda.is_available()
        )
        bnb_cfg = None
        total_gb = 24.0
        if is_local_tf:
            _, total_bytes = torch.cuda.mem_get_info(0)
            total_gb = total_bytes / (1024.0 ** 3)
            # Trên Laptop local <= 7.5GB (RTX 3050 6GB / 12GB RAM): giữ Reranker ở 4-bit NF4 (~510 MiB VRAM, 0 MB System RAM
            # chống tràn SSD Pagefile 48s), còn Embedding-0.6B chạy FP16 CPU<->CUDA handoff (~0 MiB VRAM nhàn rỗi).
            # Nhờ đó đỉnh VRAM lúc chạy Batched-Strip VLM giữ ~4.8 GB, truy xuất chỉ ~1.1s và không còn cú giật pagefile.
            allow_bnb_helpers = os.getenv("LOCAL_DISABLE_BNB_HELPERS", "0") != "1"
            if allow_bnb_helpers and total_gb <= 10.5 and os.getenv("LOCAL_DISABLE_BNB_4BIT", "0") != "1":
                try:
                    import bitsandbytes  # noqa: F401
                    from transformers import BitsAndBytesConfig

                    compute_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                    bnb_cfg = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_compute_dtype=compute_dt,
                    )
                except Exception:
                    bnb_cfg = None

        use_emb_gpu = self.emb_device.startswith("cuda")
        emb_bnb = (bnb_cfg is not None) and use_emb_gpu and (total_gb > 7.5)
        self._emb_handoff = is_local_tf and use_emb_gpu and (not emb_bnb)
        self._rr_handoff = is_local_tf and (bnb_cfg is None) and self.rr_device.startswith("cuda")
        self._rr_is_bnb = (bnb_cfg is not None) and self.rr_device.startswith("cuda")
        if self._rr_is_bnb:
            self.rr_max_length = min(self.rr_max_length, 1024)
        elif self._rr_handoff:
            self.rr_max_length = min(self.rr_max_length, 560)

        if is_local_tf and use_emb_gpu:
            self.emb_device = "cuda"
            self.emb_dtype = torch.bfloat16 if (emb_bnb and torch.cuda.is_bf16_supported()) else torch.float16
            self.vectors = self.vectors.to(self.emb_device, dtype=self.emb_dtype)
        elif is_local_tf and not use_emb_gpu:
            self.emb_device = "cpu"
            self.emb_dtype = torch.float32
            self.vectors = self.vectors.to("cpu", dtype=torch.float32)

        env_mode = str(runtime_cfg.get("env_mode", "prod")).lower()
        use_low_commit = env_mode == "local"

        emb_dir = str(emb_cfg["local_dir"])
        self.emb_tok = AutoTokenizer.from_pretrained(emb_dir, padding_side="left", local_files_only=True)
        if emb_bnb:
            self.emb_model = from_pretrained_low_commit(
                AutoModel,
                emb_dir,
                low_commit=use_low_commit,
                local_files_only=True,
                quantization_config=bnb_cfg,
                device_map={"": 0},
            ).eval()
        else:
            init_emb_dev = "cpu" if self._emb_handoff else self.emb_device
            self.emb_model = (
                from_pretrained_low_commit(
                    AutoModel,
                    emb_dir,
                    low_commit=use_low_commit,
                    local_files_only=True,
                    **_dtype_kwarg(self.emb_dtype),
                )
                .to(init_emb_dev)
                .eval()
            )

        # 3. Nạp Reranker 100% Offline (tách device/dtype theo cfg cho Laptop/Kaggle/Prod)
        self.rr_tok = None
        self.rr_model = None
        self.yes_id = -1
        self.no_id = -1
        if load_reranker:
            rr_dir = str(rr_cfg["local_dir"])
            self.rr_tok = AutoTokenizer.from_pretrained(rr_dir, padding_side="left", local_files_only=True)
            if bnb_cfg is not None:
                self.rr_model = from_pretrained_low_commit(
                    AutoModelForCausalLM,
                    rr_dir,
                    low_commit=use_low_commit,
                    local_files_only=True,
                    quantization_config=bnb_cfg,
                    device_map={"": 0},
                ).eval()
            else:
                init_rr_dev = "cpu" if self._rr_handoff else self.rr_device
                self.rr_model = (
                    from_pretrained_low_commit(
                        AutoModelForCausalLM,
                        rr_dir,
                        low_commit=use_low_commit,
                        local_files_only=True,
                        **_dtype_kwarg(self.rr_dtype),
                    )
                    .to(init_rr_dev)
                    .eval()
                )
            self.yes_id = self.rr_tok.convert_tokens_to_ids("yes")
            self.no_id = self.rr_tok.convert_tokens_to_ids("no")

    @staticmethod
    def _parse_bus_matrix(text: str) -> tuple[str, list[tuple[str, str]]]:
        """Tách riêng phần Bảng tổng hợp và từng dòng Key-Value của master_bus_matrix.md."""
        parts = text.split("## Phiên bản Key-Value chống trượt cột", maxsplit=1)
        table_sec = parts[0].strip()
        kv_lines: list[tuple[str, str]] = []
        if len(parts) == 2:
            for ln in parts[1].splitlines():
                st = ln.strip()
                if st.startswith("- ["):
                    key_lower = st.split("]:", maxsplit=1)[0].lower()
                    kv_lines.append((key_lower, st))
        return table_sec, kv_lines

    def _select_bus_matrix_snippet(self, low_q: str) -> tuple[str | None, list[str]]:
        matched_buses = [name for name, pat in BUS_PATTERNS if pat.search(low_q)]
        low_asc = _strip_vi_accents(low_q)
        has_compare = any((tr in low_q) or (_strip_vi_accents(tr) in low_asc) for tr in COMPARE_TRIGGERS)

        if len(matched_buses) >= 2:
            expanded_buses: list[str] = []
            for b in matched_buses:
                if b == "profibus":
                    sub_pb: list[str] = []
                    if re.search(r"profibus[\s\-]*dp|\bdp[\s\-]*v[012]\b", low_q):
                        sub_pb.append("profibus-dp")
                    if re.search(r"profibus[\s\-]*pa", low_q):
                        sub_pb.append("profibus-pa")
                    if re.search(r"profibus[\s\-]*fms", low_q):
                        sub_pb.append("profibus-fms")
                    expanded_buses.extend(sub_pb if sub_pb else ["profibus"])
                else:
                    expanded_buses.append(b)
            picked = [
                ln for key_l, ln in self._bus_kv_lines
                if any(b in key_l for b in expanded_buses)
            ]
            if picked:
                return "[TÀI SẢN 0B — ĐỐI CHIẾU BUS LIÊN QUAN]\n" + "\n".join(picked), matched_buses
            return "[TÀI SẢN 0B — MA TRẬN ĐỐI CHIẾU BUS]\n" + self._bus_table_section, matched_buses

        has_bus_topic = bool(matched_buses) or bool(
            re.search(
                r"\b(?:bus\s+trường|hệ\s+thống\s+bus|mạng\s+bus|fieldbus|chuẩn\s+bus|giao\s+thức\s+bus|"
                r"so\s+sánh\s+các\s+(?:bus|chuẩn)|đối\s+chiếu\s+các\s+(?:bus|chuẩn))\b",
                low_q,
            )
        )
        _non_bus_compare_re = re.compile(
            r"\b(?:dải\s+cơ\s+sở|dải\s+mang|dải\s+rộng|baseband|carrierband|broadband|parity|crc|tcp|udp|tdma|token\s+passing|cáp\s+quang|nyquist|shannon)\b"
        )
        if has_compare and has_bus_topic and (not _non_bus_compare_re.search(low_q)):
            return "[TÀI SẢN 0B — MA TRẬN ĐỐI CHIẾU BUS]\n" + self._bus_table_section, ["all_buses"]

        if len(matched_buses) == 1 and (not _non_bus_compare_re.search(low_q)):
            if re.search(r"kbit/s|mbit/s|baud|chiều\s+dài|tốc\s+độ|độ\s+dài|cáp|trở|trạm|bộ\s+lặp|cấu\s+trúc|mã\s+hóa|bảng|địa\s+chỉ", low_q):
                bus_name = matched_buses[0]
                if bus_name == "profibus":
                    if "pa" in low_q and "fms" not in low_q:
                        targets = ["profibus-pa"]
                    elif "fms" in low_q:
                        targets = ["profibus-fms"]
                    else:
                        targets = ["profibus-dp"]
                else:
                    targets = [bus_name]
                picked = [
                    ln for key_l, ln in self._bus_kv_lines
                    if any(t in key_l for t in targets)
                ]
                if picked:
                    return "[TÀI SẢN 0B — THÔNG SỐ BUS LIÊN QUAN]\n" + "\n".join(picked[:2]), targets

        return None, []

    def _expand_bm25_query(self, text: str, use_synonyms: bool = True) -> list[str]:
        norm = normalize_nfc(text).lower()
        if not use_synonyms:
            return tokenize_tech_vi(norm)
        norm_asc = _strip_vi_accents(norm)
        is_unaccented = norm_asc == norm
        extra: list[str] = []
        for vi_term, en_list in self.synonyms.items():
            if _match_whole_term(vi_term, norm, text_ascii=norm_asc if is_unaccented else None):
                extra.extend(en_list)
                if is_unaccented:
                    extra.append(vi_term)
        return tokenize_tech_vi(norm + (" " + " ".join(extra) if extra else ""))

    @torch.no_grad()
    def encode_queries(self, texts: list[str], *, release_cuda: bool = True) -> torch.Tensor:
        if self._emb_handoff:
            self.emb_model.to(self.emb_device)
        try:
            enc = self.emb_tok(
                texts,
                padding=True,
                truncation=True,
                max_length=self.emb_max_length,
                return_tensors="pt",
            ).to(self.emb_device)
            try:
                out = self.emb_model(**enc, use_cache=False)
            except TypeError:
                out = self.emb_model(**enc)
            emb = last_token_pool(out.last_hidden_state, enc["attention_mask"])
            emb = F.normalize(emb.float(), p=2, dim=-1)
            return emb.to(self.emb_dtype)
        finally:
            if self._emb_handoff:
                self.emb_model.to("cpu")
                if release_cuda and torch.cuda.is_available():
                    torch.cuda.empty_cache()

    @torch.no_grad()
    def rerank_batch(self, query_text: str, cand_indices: list[int]) -> list[tuple[int, float]]:
        if not cand_indices or self.rr_model is None or self.rr_tok is None:
            return [(idx, 0.0) for idx in cand_indices]

        prompts: list[str] = []
        for idx in cand_indices:
            doc_text = self.docstore[idx]["kv_context_text"]
            p = (
                "<|im_start|>system\n"
                "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
                "Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
                "<|im_start|>user\n"
                "<Instruct>: Given a Vietnamese technical question about industrial communication networks, "
                "retrieve the textbook passage that directly answers or verifies the options.\n"
                f"<Query>: {query_text}\n"
                f"<Document>: {doc_text}<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
            prompts.append(p)

        probs: list[float] = []
        if self._rr_handoff:
            self.rr_model.to(self.rr_device)
        try:
            for start in range(0, len(prompts), self.rr_batch_size):
                sub_prompts = prompts[start : start + self.rr_batch_size]
                enc = self.rr_tok(
                    sub_prompts,
                    padding=True,
                    truncation=True,
                    max_length=self.rr_max_length,
                    return_tensors="pt",
                ).to(self.rr_device)
                if hasattr(self.rr_model, "model") and hasattr(self.rr_model, "lm_head") and hasattr(self.rr_model.lm_head, "weight") and not getattr(self.rr_model.lm_head.weight, "quant_state", None):
                    hidden = self.rr_model.model(**enc, use_cache=False).last_hidden_state[:, -1, :]
                    idx_pair = torch.tensor([self.no_id, self.yes_id], device=hidden.device)
                    w_pair = self.rr_model.lm_head.weight.index_select(0, idx_pair)
                    b_raw = getattr(self.rr_model.lm_head, "bias", None)
                    b_pair = b_raw.index_select(0, idx_pair) if b_raw is not None else None
                    pair = F.linear(hidden, w_pair, b_pair).float()
                    del hidden
                else:
                    logits = self.rr_model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1, :]
                    pair = torch.stack([logits[:, self.no_id], logits[:, self.yes_id]], dim=-1).float()
                    del logits
                probs.extend(F.softmax(pair, dim=-1)[:, 1].cpu().tolist())
                del enc, pair
        finally:
            if self._rr_handoff:
                self.rr_model.to("cpu")
            if (self._rr_handoff or self._rr_is_bnb) and torch.cuda.is_available():
                torch.cuda.empty_cache()

        return sorted(zip(cand_indices, probs), key=lambda x: (-x[1], x[0]))

    def retrieve(
        self,
        stem: str,
        options: list[str] | dict[str, str] | None = None,
        *,
        mode: str = "hybrid",
        use_reranker: bool = True,
        use_synonyms: bool = True,
        use_option_aware: bool = True,
        use_0b_injection: bool = True,
        use_mmr: bool = True,
        top_k_final: int | None = None,
    ) -> dict[str, Any]:
        """Truy xuất lai hoàn chỉnh (hỗ trợ cả chế độ Ablation E2–E6 qua các cờ tùy chọn)."""
        t_start = time.perf_counter()
        r_cfg = self.cfg["retrieval"]

        norm_stem = normalize_query_typos(normalize_nfc(stem))
        if isinstance(options, dict):
            raw_opts = [f"{k}. {v}" for k, v in options.items() if str(v).strip()]
        else:
            raw_opts = list(options or [])
        norm_opts = [normalize_query_typos(normalize_nfc(o)) for o in raw_opts if normalize_nfc(o)]
        full_query = norm_stem + (" " + " ".join(norm_opts) if norm_opts else "")

        # 1. Nhánh Dense (Option-Aware Single-Batch GPU Embedding)
        t_emb0 = time.perf_counter()
        if use_option_aware and norm_opts:
            batch_texts = [INSTRUCT_EMB + norm_stem] + [
                INSTRUCT_EMB + norm_stem + " " + opt for opt in norm_opts
            ]
        else:
            batch_texts = [INSTRUCT_EMB + norm_stem]

        q_embs = self.encode_queries(batch_texts, release_cuda=not (use_reranker and self._rr_handoff))
        sim_matrix = torch.matmul(q_embs, self.vectors.T)  # [1+M, N_docs]
        if use_option_aware and norm_opts:
            dense_scores = (
                0.5 * sim_matrix[0] + 0.5 * sim_matrix[1:].max(dim=0).values
            ).float().cpu().numpy()
        else:
            dense_scores = sim_matrix[0].float().cpu().numpy()
        embed_ms = (time.perf_counter() - t_emb0) * 1000.0

        top_dense = np.argsort(-dense_scores, kind="stable")[: int(r_cfg["top_k_dense"])]

        # 2. Nhánh BM25 Lexical (Mở rộng đồng nghĩa 0B)
        t_bm0 = time.perf_counter()
        bm25_tokens = self._expand_bm25_query(full_query, use_synonyms=use_synonyms)
        bm25_scores = self.bm25.get_scores(bm25_tokens) if bm25_tokens else np.zeros(len(self.docstore))
        top_bm25 = np.argsort(-bm25_scores, kind="stable")[: int(r_cfg["top_k_bm25"])]
        bm25_ms = (time.perf_counter() - t_bm0) * 1000.0

        # 3. Hợp nhất ứng viên (Dense-only / BM25-only / Deterministic RRF)
        top_k_rerank = int(r_cfg["top_k_rerank"])
        if mode == "dense":
            candidates = [int(i) for i in top_dense[:top_k_rerank]]
            pre_scores = {int(i): float(dense_scores[int(i)]) for i in candidates}
        elif mode == "bm25":
            candidates = [int(i) for i in top_bm25[:top_k_rerank]]
            pre_scores = {int(i): float(bm25_scores[int(i)]) for i in candidates}
        else:
            rrf_k = int(r_cfg["rrf_k"])
            rrf: dict[int, float] = {}
            for rank, idx in enumerate(top_dense):
                i_idx = int(idx)
                rrf[i_idx] = rrf.get(i_idx, 0.0) + 1.0 / (rrf_k + rank + 1)
            for rank, idx in enumerate(top_bm25):
                i_idx = int(idx)
                rrf[i_idx] = rrf.get(i_idx, 0.0) + 1.0 / (rrf_k + rank + 1)
            ranked_rrf = sorted(rrf.items(), key=lambda x: (-x[1], x[0]))[:top_k_rerank]
            candidates = [idx for idx, _ in ranked_rrf]
            pre_scores = dict(ranked_rrf)

        # 3.5 Neo ứng viên Bảng/Hình khi câu hỏi nêu đích danh "Bảng X.Y" hoặc "Hình X.Y" (chỉ bật ở E6/E7)
        explicit_tf_refs: list[re.Pattern[str]] = []
        if use_0b_injection or use_mmr:
            for ref_txt in re.findall(r"\b(?:bảng|hình)\s+\d+(?:\.\d+)*\b", norm_stem, re.IGNORECASE):
                pat = re.compile(rf"(?<!\w){re.escape(ref_txt.strip())}(?!\d|\.\d)", re.IGNORECASE)
                explicit_tf_refs.append(pat)
            if explicit_tf_refs:
                cand_set = set(candidates)
                for idx_doc, doc in enumerate(self.docstore):
                    if idx_doc in cand_set:
                        continue
                    if doc.get("chunk_type") not in ("table", "figure"):
                        continue
                    head_txt = normalize_nfc((doc.get("kv_context_text") or "")[:260])
                    if any(p.search(head_txt) for p in explicit_tf_refs):
                        candidates.append(idx_doc)
                        pre_scores[idx_doc] = pre_scores.get(idx_doc, 0.0)
                        cand_set.add(idx_doc)

        # 4. Batched Cross-Encoder Reranking (Qwen3-Reranker-0.6B)
        t_rr0 = time.perf_counter()
        if use_reranker and self.rr_model is not None:
            reranked = self.rerank_batch(full_query, candidates)
        else:
            reranked = [(idx, pre_scores.get(idx, 0.0)) for idx in candidates]
        rerank_ms = (time.perf_counter() - t_rr0) * 1000.0

        top1_score = float(reranked[0][1]) if reranked else 0.0
        top5_score = float(reranked[min(4, len(reranked) - 1)][1]) if reranked else 0.0
        rerank_margin = top1_score - top5_score

        # 5. Chọn Top-K cuối: Dedupe theo parent_section_id + MMR nhẹ (lambda=0.75)
        k_final = int(top_k_final or r_cfg["top_k_final"])
        max_per_parent = int(r_cfg["max_chunks_per_parent"])
        lam = float(r_cfg["mmr_lambda"])

        selected: list[tuple[int, float]] = []
        parent_counts: dict[str, int] = {}
        remaining = list(reranked)

        # Ưu tiên giữ chunk bảng/hình khớp nhãn "Bảng X.Y" / "Hình X.Y" trước khi văn xuôi lấp đầy quota max_chunks_per_parent
        if explicit_tf_refs and remaining:
            anchored: list[tuple[int, float]] = []
            rest_after_anchor: list[tuple[int, float]] = []
            for item_pair in remaining:
                doc_idx, r_score = item_pair
                doc = self.docstore[doc_idx]
                head_txt = normalize_nfc((doc.get("kv_context_text") or "")[:260])
                is_ref_hit = (
                    doc.get("chunk_type") in ("table", "figure")
                    and any(p.search(head_txt) for p in explicit_tf_refs)
                    and ((not use_reranker) or r_score >= max(0.85, top1_score - 0.15))
                )
                if is_ref_hit and len(anchored) < min(2, k_final):
                    p_id = doc.get("parent_section_id") or str(doc_idx)
                    if parent_counts.get(p_id, 0) < max_per_parent:
                        anchored.append(item_pair)
                        parent_counts[p_id] = parent_counts.get(p_id, 0) + 1
                        continue
                rest_after_anchor.append(item_pair)
            selected.extend(anchored)
            remaining = rest_after_anchor

        if use_mmr:
            while remaining and len(selected) < k_final:
                best_pos: int | None = None
                best_mmr = -1e9
                for i, (doc_idx, r_score) in enumerate(remaining):
                    p_id = self.docstore[doc_idx].get("parent_section_id") or str(doc_idx)
                    if parent_counts.get(p_id, 0) >= max_per_parent:
                        continue
                    if not selected:
                        mmr_val = r_score
                    else:
                        sel_vecs = self.vectors[[s[0] for s in selected]]
                        max_sim = float(torch.matmul(self.vectors[doc_idx], sel_vecs.T).float().max().item())
                        mmr_val = lam * r_score - (1.0 - lam) * max_sim
                    if mmr_val > best_mmr:
                        best_mmr = mmr_val
                        best_pos = i
                if best_pos is None:
                    break
                chosen_idx, chosen_score = remaining.pop(best_pos)
                p_id = self.docstore[chosen_idx].get("parent_section_id") or str(chosen_idx)
                parent_counts[p_id] = parent_counts.get(p_id, 0) + 1
                selected.append((chosen_idx, chosen_score))
        else:
            for doc_idx, r_score in remaining:
                p_id = self.docstore[doc_idx].get("parent_section_id") or str(doc_idx)
                if parent_counts.get(p_id, 0) >= max_per_parent:
                    continue
                parent_counts[p_id] = parent_counts.get(p_id, 0) + 1
                selected.append((doc_idx, r_score))
                if len(selected) >= k_final:
                    break

        return self._assemble_retrieval_output(
            full_query=full_query,
            selected=selected,
            top1_score=top1_score,
            rerank_margin=rerank_margin,
            query_embedding=q_embs[0].detach(),
            embed_ms=embed_ms,
            bm25_ms=bm25_ms,
            rerank_ms=rerank_ms,
            t_start=t_start,
            word_budget=int(r_cfg["fast_word_budget"]),
            use_0b_injection=use_0b_injection,
        )

    def retrieve_bm25_fast(
        self,
        stem: str,
        options: list[str] | dict[str, str] | None = None,
        *,
        top_k: int = 3,
        use_0b_injection: bool = True,
    ) -> dict[str, Any]:
        """Truy xuất BM25 + Tài sản 0B thuần CPU (~15ms, 0 CUDA) cho bài toán tính toán xác định hoặc cứu thiếu ý."""
        t_start = time.perf_counter()
        r_cfg = self.cfg["retrieval"]
        norm_stem = normalize_query_typos(normalize_nfc(stem))
        if isinstance(options, dict):
            raw_opts = [f"{k}. {v}" for k, v in options.items() if str(v).strip()]
        else:
            raw_opts = list(options or [])
        norm_opts = [normalize_query_typos(normalize_nfc(o)) for o in raw_opts if normalize_nfc(o)]
        full_query = norm_stem + (" " + " ".join(norm_opts) if norm_opts else "")

        t_bm0 = time.perf_counter()
        bm25_tokens = self._expand_bm25_query(full_query, use_synonyms=True)
        bm25_scores = self.bm25.get_scores(bm25_tokens) if bm25_tokens else np.zeros(len(self.docstore))
        top_bm25 = np.argsort(-bm25_scores, kind="stable")[: max(top_k * 3, 6)]
        bm25_ms = (time.perf_counter() - t_bm0) * 1000.0

        max_per_parent = int(r_cfg["max_chunks_per_parent"])
        selected: list[tuple[int, float]] = []
        parent_counts: dict[str, int] = {}
        top_raw = float(bm25_scores[int(top_bm25[0])]) if len(top_bm25) else 1.0
        norm_div = top_raw if top_raw > 1e-6 else 1.0
        for idx in top_bm25:
            i_idx = int(idx)
            p_id = self.docstore[i_idx].get("parent_section_id") or str(i_idx)
            if parent_counts.get(p_id, 0) >= max_per_parent:
                continue
            parent_counts[p_id] = parent_counts.get(p_id, 0) + 1
            sc = round(min(0.45, max(0.20, 0.25 + 0.20 * (float(bm25_scores[i_idx]) / norm_div))), 4)
            selected.append((i_idx, sc))
            if len(selected) >= top_k:
                break

        return self._assemble_retrieval_output(
            full_query=full_query,
            selected=selected,
            top1_score=0.0,
            rerank_margin=0.0,
            rerank_skipped=True,
            query_embedding=None,
            embed_ms=0.0,
            bm25_ms=bm25_ms,
            rerank_ms=0.0,
            t_start=t_start,
            word_budget=int(r_cfg["fast_word_budget"]),
            use_0b_injection=use_0b_injection,
        )

    def _assemble_retrieval_output(
        self,
        *,
        full_query: str,
        selected: list[tuple[int, float]],
        top1_score: float,
        rerank_margin: float,
        rerank_skipped: bool = False,
        query_embedding: torch.Tensor | None,
        embed_ms: float,
        bm25_ms: float,
        rerank_ms: float,
        t_start: float,
        word_budget: int,
        use_0b_injection: bool,
    ) -> dict[str, Any]:
        # 6. Tiêm Tài sản 0B (Bus Matrix & Knowledge Cards) + Chống trùng thẻ + Giữ ngân sách từ (0B <= 60%)
        zero_b_budget = max(250, int(word_budget * 0.60))
        zero_b_blocks: list[str] = []
        zero_b_words = 0
        context_blocks: list[str] = []
        injected_0b_ids: list[str] = []
        selected_chunk_ids = {self.docstore[idx]["chunk_id"] for idx, _ in selected}

        if use_0b_injection:
            low_q = full_query.lower()
            matrix_block, bus_tags = self._select_bus_matrix_snippet(low_q)
            if matrix_block:
                matrix_cap = max(zero_b_budget, 960) if (len(bus_tags) >= 2 or bus_tags == ["all_buses"]) else zero_b_budget
                if len(matrix_block.split()) > matrix_cap:
                    matrix_block = _truncate_lines_to_words(matrix_block, matrix_cap)
                zero_b_blocks.append(matrix_block)
                context_blocks.append(matrix_block)
                zero_b_words += len(matrix_block.split())
                injected_0b_ids.append("master_bus_matrix:" + ",".join(bus_tags))

            injected_cards = 0
            low_q_asc = _strip_vi_accents(low_q)
            q_is_unaccented = low_q_asc == low_q
            for card in self.cards:
                if card["card_id"] in selected_chunk_ids:
                    injected_0b_ids.append(card["card_id"])
                    continue
                if any(_match_whole_term(tr, low_q, text_ascii=low_q_asc if q_is_unaccented else None) for tr in card.get("triggers", [])):
                    card_blk = f"[THẺ TRI THỨC | Trang {card['page']}]\n{card['content']}"
                    rem_0b = zero_b_budget - zero_b_words
                    if rem_0b < 80 and zero_b_blocks:
                        break
                    if len(card_blk.split()) > max(80, rem_0b):
                        card_blk = _truncate_lines_to_words(card_blk, max(80, rem_0b))
                    zero_b_blocks.append(card_blk)
                    context_blocks.append(card_blk)
                    zero_b_words += len(card_blk.split())
                    injected_0b_ids.append(card["card_id"])
                    injected_cards += 1
                    if injected_cards >= 2:
                        break

        chunks_out: list[dict[str, Any]] = []
        chunk_budget = word_budget
        chunk_words = 0
        for doc_idx, score in selected:
            doc = self.docstore[doc_idx]
            text = doc["kv_context_text"]
            w = len(text.split())
            if chunk_words + w > chunk_budget and chunks_out:
                break
            context_blocks.append(text)
            chunk_words += w
            chunks_out.append({"doc": doc, "rerank_score": float(score)})

        total_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "context_text": "\n\n".join(context_blocks),
            "zero_b_text": "\n\n".join(zero_b_blocks),
            "chunks": chunks_out,
            "top1_rerank_score": top1_score,
            "rerank_margin": rerank_margin,
            "rerank_skipped": bool(rerank_skipped),
            "has_0b_injection": bool(injected_0b_ids),
            "injected_0b_ids": injected_0b_ids,
            "query_embedding": query_embedding,
            "telemetry": {
                "embed_ms": round(embed_ms, 1),
                "bm25_ms": round(bm25_ms, 1),
                "rerank_ms": round(rerank_ms, 1),
                "total_retrieval_ms": round(total_ms, 1),
            },
        }

    @staticmethod
    def _compact_oversized_tables(body: str, max_table_lines: int = 4) -> str:
        """Thu gọn bảng Markdown/ma trận ví dụ dài để không cắt cụt đoạn văn giải thích & kết luận."""
        lines = body.splitlines()
        out: list[str] = []
        tbl_run = 0
        for ln in lines:
            st = ln.strip()
            is_tbl = st.startswith("|") or (st.startswith("- Hàng ") and " | " in st)
            if is_tbl:
                tbl_run += 1
                if tbl_run <= max_table_lines:
                    out.append(ln)
                elif tbl_run == max_table_lines + 1:
                    out.append("  ...(rút gọn các dòng ví dụ lặp trong bảng)...")
            else:
                tbl_run = 0
                out.append(ln)
        return "\n".join(out)

    def get_parent_context(self, section_ids: list[str], word_budget: int = 2200) -> str:
        """Nạp tiểu mục cha tuần tự: nén bảng dài trước khi cắt cuối, tuyệt đối không chặt mất đoạn giữa."""
        blocks: list[str] = []
        used = 0
        budget = max(240, int(word_budget))
        for sid in dict.fromkeys(s for s in section_ids if s):
            sec = self.parents.get(sid)
            if not sec:
                continue
            hdr = f"[{sec['title']} | Trang {sec['page_start']}-{sec['page_end']}]\n"
            body = str(sec.get("content", "")).strip()
            txt = hdr + body
            w = len(txt.split())
            if used + w > budget and hasattr(self, "_compact_oversized_tables"):
                compact_txt = hdr + self._compact_oversized_tables(body, max_table_lines=4)
                cw = len(compact_txt.split())
                if cw < w:
                    txt, w = compact_txt, cw
            if used + w <= budget:
                blocks.append(txt)
                used += w
            else:
                rem = budget - used
                if rem >= 150 or not blocks:
                    cut = max(180, rem) if not blocks else rem
                    blocks.append(_truncate_lines_to_words(txt, cut))
                    used += cut
                break
        return "\n\n".join(blocks)

    def get_parent_context(self, section_ids: list[str], word_budget: int = 2200) -> str:
        """Nạp tiểu mục cha tuần tự theo ưu tiên: nén bảng ví dụ quá dài trước khi cắt cuối, tuyệt đối không chặt mất đoạn giữa."""
        blocks: list[str] = []
        used = 0
        budget = max(240, int(word_budget))
        for sid in dict.fromkeys(s for s in section_ids if s):
            sec = self.parents.get(sid)
            if not sec:
                continue
            hdr = f"[{sec['title']} | Trang {sec['page_start']}-{sec['page_end']}]\n"
            body = str(sec.get("content", "")).strip()
            txt = hdr + body
            w = len(txt.split())
            if used + w > budget:
                compact_txt = hdr + self._compact_oversized_tables(body, max_table_lines=4)
                cw = len(compact_txt.split())
                if cw < w:
                    txt, w = compact_txt, cw
            if used + w <= budget:
                blocks.append(txt)
                used += w
            else:
                rem = budget - used
                if rem >= 150 or not blocks:
                    cut = max(180, rem) if not blocks else rem
                    blocks.append(_truncate_lines_to_words(txt, cut))
                    used += cut
                break
        return "\n\n".join(blocks)

    def get_parent_context(self, section_ids: list[str], word_budget: int = 2200) -> str:
        """Nạp tiểu mục cha cho Luồng Sâu: nén bảng dài & chia ngân sách công bằng tránh 1 mục cha chiếm hết ngữ cảnh."""
        unique_sids = [s for s in dict.fromkeys(s for s in section_ids if s) if s in self.parents]
        if not unique_sids:
            return ""
        blocks: list[str] = []
        used = 0
        budget = max(240, int(word_budget))
        n_sec = len(unique_sids)
        for idx, sid in enumerate(unique_sids):
            sec = self.parents[sid]
            hdr = f"[{sec['title']} | Trang {sec['page_start']}-{sec['page_end']}]\n"
            body = str(sec.get("content", "")).strip()
            txt = hdr + body
            rem_total = budget - used
            if rem_total < 120 and blocks:
                break
            rem_secs = max(1, n_sec - idx)
            # Khi có nhiều mục cha (vd so sánh 2-3 khái niệm), giới hạn mỗi mục để các mục sau không bị cắt sạch
            fair_cap = rem_total if rem_secs == 1 else max(300, int(rem_total * (0.58 if rem_secs == 2 else 0.45)))
            w = len(txt.split())
            if w > fair_cap:
                compact_txt = hdr + self._compact_oversized_tables(body, max_table_lines=5)
                if len(compact_txt.split()) < w:
                    txt = compact_txt
                    w = len(txt.split())
            if w <= fair_cap:
                blocks.append(txt)
                used += w
            else:
                # Giữ 65% phần đầu + 35% phần cuối (kết luận của mục) thay vì chặt cụt hoàn toàn phần cuối
                head_w = max(140, int(fair_cap * 0.65))
                tail_w = max(80, fair_cap - head_w)
                head_part = _truncate_lines_to_words(txt, head_w)
                tail_lines = [ln for ln in body.splitlines() if ln.strip()]
                tail_acc: list[str] = []
                tw = 0
                for ln in reversed(tail_lines):
                    lw = len(ln.split())
                    if tw + lw > tail_w and tail_acc:
                        break
                    tail_acc.append(ln)
                    tw += lw
                tail_part = "\n".join(reversed(tail_acc)).strip()
                if tail_part and tail_part[:60] not in head_part:
                    merged = head_part + "\n...\n" + tail_part
                else:
                    merged = head_part
                blocks.append(merged)
                used += len(merged.split())
        return "\n\n".join(blocks)