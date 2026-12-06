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

from src.retrieval.text_norm import last_token_pool, normalize_nfc, tokenize_tech_vi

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
        emb_dir = str(emb_cfg["local_dir"])
        self.emb_tok = AutoTokenizer.from_pretrained(emb_dir, padding_side="left", local_files_only=True)
        self.emb_model = (
            AutoModel.from_pretrained(emb_dir, local_files_only=True, **_dtype_kwarg(self.emb_dtype))
            .to(self.emb_device)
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
            self.rr_model = (
                AutoModelForCausalLM.from_pretrained(
                    rr_dir, local_files_only=True, **_dtype_kwarg(self.rr_dtype)
                )
                .to(self.rr_device)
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
        has_compare = any(tr in low_q for tr in COMPARE_TRIGGERS)

        if len(matched_buses) >= 2:
            picked = [
                ln for key_l, ln in self._bus_kv_lines
                if any(b in key_l for b in matched_buses)
            ]
            if picked:
                return "[TÀI SẢN 0B — ĐỐI CHIẾU BUS LIÊN QUAN]\n" + "\n".join(picked), matched_buses
            return "[TÀI SẢN 0B — MA TRẬN ĐỐI CHIẾU BUS]\n" + self._bus_table_section, matched_buses

        if has_compare:
            return "[TÀI SẢN 0B — MA TRẬN ĐỐI CHIẾU BUS]\n" + self._bus_table_section, ["all_buses"]

        return None, []

    def _expand_bm25_query(self, text: str, use_synonyms: bool = True) -> list[str]:
        norm = normalize_nfc(text).lower()
        if not use_synonyms:
            return tokenize_tech_vi(norm)
        extra: list[str] = []
        for vi_term, en_list in self.synonyms.items():
            if vi_term in norm:
                extra.extend(en_list)
        return tokenize_tech_vi(norm + (" " + " ".join(extra) if extra else ""))

    @torch.no_grad()
    def encode_queries(self, texts: list[str]) -> torch.Tensor:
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
        for start in range(0, len(prompts), self.rr_batch_size):
            sub_prompts = prompts[start : start + self.rr_batch_size]
            enc = self.rr_tok(
                sub_prompts,
                padding=True,
                truncation=True,
                max_length=self.rr_max_length,
                return_tensors="pt",
            ).to(self.rr_device)
            if hasattr(self.rr_model, "model") and hasattr(self.rr_model, "lm_head"):
                hidden = self.rr_model.model(**enc, use_cache=False).last_hidden_state[:, -1, :]
                idx_pair = torch.tensor([self.no_id, self.yes_id], device=hidden.device)
                w_pair = self.rr_model.lm_head.weight.index_select(0, idx_pair)
                b_raw = getattr(self.rr_model.lm_head, "bias", None)
                b_pair = b_raw.index_select(0, idx_pair) if b_raw is not None else None
                pair = F.linear(hidden, w_pair, b_pair).float()
            else:
                logits = self.rr_model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1, :]
                pair = torch.stack([logits[:, self.no_id], logits[:, self.yes_id]], dim=-1).float()
            probs.extend(F.softmax(pair, dim=-1)[:, 1].cpu().tolist())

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

        norm_stem = normalize_nfc(stem)
        if isinstance(options, dict):
            raw_opts = [f"{k}. {v}" for k, v in options.items() if str(v).strip()]
        else:
            raw_opts = list(options or [])
        norm_opts = [normalize_nfc(o) for o in raw_opts if normalize_nfc(o)]
        full_query = norm_stem + (" " + " ".join(norm_opts) if norm_opts else "")

        # 1. Nhánh Dense (Option-Aware Single-Batch GPU Embedding)
        t_emb0 = time.perf_counter()
        if use_option_aware and norm_opts:
            batch_texts = [INSTRUCT_EMB + norm_stem] + [
                INSTRUCT_EMB + norm_stem + " " + opt for opt in norm_opts
            ]
        else:
            batch_texts = [INSTRUCT_EMB + norm_stem]

        q_embs = self.encode_queries(batch_texts)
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

        # 6. Tiêm Tài sản 0B (Bus Matrix & Knowledge Cards) + Chống trùng thẻ + Giữ ngân sách từ
        context_blocks: list[str] = []
        injected_0b_ids: list[str] = []
        selected_chunk_ids = {self.docstore[idx]["chunk_id"] for idx, _ in selected}

        if use_0b_injection:
            low_q = full_query.lower()
            matrix_block, bus_tags = self._select_bus_matrix_snippet(low_q)
            if matrix_block:
                context_blocks.append(matrix_block)
                injected_0b_ids.append("master_bus_matrix:" + ",".join(bus_tags))

            injected_cards = 0
            for card in self.cards:
                if card["card_id"] in selected_chunk_ids:
                    injected_0b_ids.append(card["card_id"])
                    continue
                if any(tr in low_q for tr in card.get("triggers", [])):
                    context_blocks.append(f"[THẺ TRI THỨC | Trang {card['page']}]\n{card['content']}")
                    injected_0b_ids.append(card["card_id"])
                    injected_cards += 1
                    if injected_cards >= 2:
                        break

        chunks_out: list[dict[str, Any]] = []
        word_budget = int(r_cfg["fast_word_budget"])
        chunk_words = 0
        for doc_idx, score in selected:
            doc = self.docstore[doc_idx]
            text = doc["kv_context_text"]
            w = len(text.split())
            if chunk_words + w > word_budget and chunks_out:
                break
            context_blocks.append(text)
            chunk_words += w
            chunks_out.append({"doc": doc, "rerank_score": float(score)})

        total_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "context_text": "\n\n".join(context_blocks),
            "chunks": chunks_out,
            "top1_rerank_score": top1_score,
            "rerank_margin": rerank_margin,
            "has_0b_injection": bool(injected_0b_ids),
            "injected_0b_ids": injected_0b_ids,
            "query_embedding": q_embs[0].detach(),
            "telemetry": {
                "embed_ms": round(embed_ms, 1),
                "bm25_ms": round(bm25_ms, 1),
                "rerank_ms": round(rerank_ms, 1),
                "total_retrieval_ms": round(total_ms, 1),
            },
        }

    def get_parent_context(self, section_ids: list[str], word_budget: int | None = None) -> str:
        """Nạp trọn vẹn tiểu mục cha từ parent_sections.json cho Luồng Sâu (Deep-Path)."""
        budget = int(word_budget or self.cfg["retrieval"].get("deep_word_budget", 2200))
        blocks: list[str] = []
        used = 0
        for sid in dict.fromkeys(s for s in section_ids if s):
            sec = self.parents.get(sid)
            if not sec:
                continue
            txt = f"[{sec['title']} | Trang {sec['page_start']}-{sec['page_end']}]\n{sec['content']}"
            w = len(txt.split())
            if used + w > budget and blocks:
                break
            blocks.append(txt)
            used += w
        return "\n\n".join(blocks)