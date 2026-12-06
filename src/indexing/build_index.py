"""src/indexing/build_index.py — Tạo bộ chỉ mục lai đồng bộ (vectors.pt BF16, faiss.index, bm25.pkl, docstore.jsonl, metadata.json)."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
import torch
import torch.nn.functional as F
from tqdm import tqdm
import transformers
from transformers import AutoModel, AutoTokenizer

from src.config_loader import load_config
from src.retrieval.text_norm import last_token_pool, normalize_nfc, tokenize_tech_vi


def _sha256_short(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.exists() else "MISSING"


def load_all_docs(chunks_path: Path, cards_path: Path) -> tuple[list[dict], int, int]:
    docs: list[dict] = []
    num_chunks = 0
    num_cards = 0

    if chunks_path.exists():
        with chunks_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    rec["search_text"] = normalize_nfc(rec["search_text"])
                    rec["kv_context_text"] = rec.get("kv_context_text") or rec["search_text"]
                    docs.append(rec)
                    num_chunks += 1

    if cards_path.exists():
        cards = json.loads(cards_path.read_text(encoding="utf-8"))
        for c in cards:
            text = normalize_nfc(
                f"[Thẻ Tri thức: {c['topic']} | Chương {c['chapter']} | Trang {c['page']}] {c['content']}"
            )
            docs.append(
                {
                    "chunk_id": normalize_nfc(c["card_id"]),
                    "chunk_type": "knowledge_card",
                    "chapter": int(c["chapter"]),
                    "chapter_title": f"Chương {c['chapter']}",
                    "section_title": normalize_nfc(c["topic"]),
                    "parent_section_id": None,
                    "page_start": int(c["page"]),
                    "page_end": int(c["page"]),
                    "table_title": None,
                    "search_text": text,
                    "kv_context_text": text,
                    "raw_markdown": None,
                }
            )
            num_cards += 1

    return docs, num_chunks, num_cards


def resolve_device_and_dtype(emb_cfg: dict) -> tuple[str, torch.dtype]:
    req_dev = str(emb_cfg.get("device", "cuda"))
    if req_dev.startswith("cuda") and torch.cuda.is_available():
        if ":" in req_dev:
            gpu_idx = int(req_dev.split(":")[1])
            device = req_dev if gpu_idx < torch.cuda.device_count() else "cuda:0"
        else:
            device = "cuda"
        req_dtype = str(emb_cfg.get("dtype", "bfloat16")).lower()
        if req_dtype == "bfloat16" and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        else:
            dtype = torch.float16
    else:
        device = "cpu"
        dtype = torch.float32
    return device, dtype


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    t0 = time.perf_counter()
    cfg = load_config()
    runtime = cfg["runtime"]
    emb_cfg = cfg["models"]["embedding"]

    proc_dir = Path(cfg["paths"]["processed_dir"])
    index_dir = Path(cfg["paths"]["indexes_dir"])
    model_dir = Path(emb_cfg["local_dir"])
    chunks_path = proc_dir / "chunks.jsonl"
    cards_path = proc_dir / "knowledge_cards.json"

    assert model_dir.exists(), f"Không tìm thấy thư mục model embedding: {model_dir}"
    docs, num_chunks, num_cards = load_all_docs(chunks_path, cards_path)
    assert len(docs) > 0, "Không có tài liệu nào trong chunks.jsonl / knowledge_cards.json!"

    index_dir.mkdir(parents=True, exist_ok=True)
    device, dtype = resolve_device_and_dtype(emb_cfg)
    batch_size = int(emb_cfg.get("batch_size", 8))
    max_length = int(emb_cfg.get("max_length", 1024))

    print(
        f"[BUILD_INDEX] ENV_MODE={runtime['env_mode']} | device={device} | "
        f"compute_dtype={dtype} | save_dtype=torch.bfloat16 | batch_size={batch_size} | docs={len(docs)} ({num_chunks} chunks + {num_cards} cards)"
    )

    # 1. Nạp Qwen3-Embedding-0.6B 100% Offline (padding_side="left" bắt buộc cho last_token_pool)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), padding_side="left", local_files_only=True)
    _dt_key = 'dtype' if tuple(int(x) for x in transformers.__version__.split('.')[:2]) >= (4, 56) else 'torch_dtype'
    model = AutoModel.from_pretrained(str(model_dir), local_files_only=True, **{_dt_key: dtype}).to(device)
    model.eval()

    # Asymmetric Retrieval: Document KHÔNG gắn tiền tố Instruct:
    texts = [normalize_nfc(d["search_text"]) for d in docs]
    all_embs: list[torch.Tensor] = []

    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc="Encoding docs"):
            batch = texts[i : i + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            out = model(**enc)
            emb = last_token_pool(out.last_hidden_state, enc["attention_mask"])
            emb = F.normalize(emb.float(), p=2, dim=-1)
            all_embs.append(emb.to(torch.bfloat16).cpu())

    vectors_bf16 = torch.cat(all_embs, dim=0).contiguous()
    assert vectors_bf16.dtype == torch.bfloat16, f"Sai dtype lưu đĩa: {vectors_bf16.dtype}"
    assert vectors_bf16.shape == (len(docs), int(emb_cfg.get("dim", 1024))), f"Sai shape: {vectors_bf16.shape}"
    assert torch.isfinite(vectors_bf16).all().item(), "Phát hiện NaN/Inf trong vectors.pt!"

    # Kiểm tra chuẩn L2 xấp xỉ 1.0
    norms = vectors_bf16.float().norm(dim=-1)
    assert float(norms.min()) > 0.98 and float(norms.max()) < 1.02, f"Lệch chuẩn L2: [{norms.min()}, {norms.max()}]"

    # 2. Lưu vectors.pt (BF16)
    torch.save(vectors_bf16, index_dir / "vectors.pt")

    # 3. Build & lưu FAISS IndexFlatIP (float32) dự phòng CPU/RAM
    vectors_fp32 = np.ascontiguousarray(vectors_bf16.to(torch.float32).numpy(), dtype=np.float32)
    faiss_index = faiss.IndexFlatIP(vectors_fp32.shape[1])
    faiss_index.add(vectors_fp32)
    faiss.write_index(faiss_index, str(index_dir / "faiss.index"))

    # 4. Build & lưu BM25Okapi dùng chung tokenize_tech_vi()
    tokenized_corpus = [tokenize_tech_vi(t) for t in texts]
    bm25 = BM25Okapi(tokenized_corpus)
    with (index_dir / "bm25.pkl").open("wb") as f:
        pickle.dump(bm25, f)

    # 5. Lưu docstore.jsonl (UTF-8 NFC, khớp 1-1 doc_idx)
    with (index_dir / "docstore.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for idx, d in enumerate(docs):
            d["doc_idx"] = idx
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    # 6. Lưu metadata.json
    meta = {
        "num_docs": len(docs),
        "num_chunks": num_chunks,
        "num_cards": num_cards,
        "embedding_dim": int(vectors_bf16.shape[1]),
        "dtype": "bfloat16",
        "embedding_model": emb_cfg.get("repo_id", "Qwen/Qwen3-Embedding-0.6B"),
        "tokenizer": "tokenize_tech_vi_nfc",
        "built_with_env_mode": runtime["env_mode"],
        "source_sha256": {
            "chunks.jsonl": _sha256_short(chunks_path),
            "knowledge_cards.json": _sha256_short(cards_path),
        },
    }
    (index_dir / "metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    elapsed = time.perf_counter() - t0
    print(
        f"BUILD_INDEX DONE in {elapsed:.1f}s | docs={len(docs)} | "
        f"vectors.pt={tuple(vectors_bf16.shape)} ({vectors_bf16.dtype}) | "
        f"faiss.ntotal={faiss_index.ntotal} | bm25.corpus={bm25.corpus_size}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
