"""Audit LoTrinh_RAG_AI4Industry_2026_GiaiNhat_v2.1.docx against v2.1 rules."""
from __future__ import annotations

from pathlib import Path
import re
import sys

from docx import Document

DOCX_PATH = Path(r"D:\RAG_AI4I\LoTrinh_RAG_AI4Industry_2026_GiaiNhat_v2.3.docx")


def extract_all_text(doc: Document) -> tuple[str, list[list[list[str]]]]:
    chunks: list[str] = [p.text for p in doc.paragraphs if p.text]
    tables_data: list[list[list[str]]] = []
    for tbl in doc.tables:
        t_rows: list[list[str]] = []
        for row in tbl.rows:
            r_cells = [c.text.strip() for c in row.cells]
            t_rows.append(r_cells)
            chunks.extend(r_cells)
        tables_data.append(t_rows)
    return "\n".join(chunks), tables_data


def main() -> int:
    if not DOCX_PATH.exists():
        print(f"ERROR: File not found: {DOCX_PATH}", file=sys.stderr)
        return 1

    doc = Document(str(DOCX_PATH))
    full_text, tables = extract_all_text(doc)
    errors: list[str] = []

    # 1. Forbidden display/LaTeX/path artifacts (v2.1 + v2.2 C3)
    forbidden_display = [
        "≤ftarrow",
        "≤ftrightarrow",
        r"\frac",
        r"\sim",
        r"\_",
        r"D:\RAG_AI4I",
        "viết ở Chương 5",
        r"\quad",
        r"\bmod",
        r"\haty_i",
    ]
    for token in forbidden_display:
        if token in full_text:
            errors.append(f"[Check 1] Found forbidden string: {token!r}")

    # 2. Forbidden legacy filenames
    legacy_files = [
        "hybrid_retriever.py",
        "reranker.py",
        "fast_path.py",
        "deep_path.py",
        "eval_golden.py",
        "data/processed/formulas_catalog.py",
    ]
    for lf in legacy_files:
        if lf in full_text:
            errors.append(f"[Check 2] Found legacy filename: {lf!r}")

    # 3. Pooling fix in retriever.py & build_index.py
    ret_idx = full_text.find("class HybridGPURetriever:")
    if ret_idx == -1:
        errors.append("[Check 3] Missing class HybridGPURetriever in retriever.py")
    else:
        ret_block = full_text[ret_idx : ret_idx + 5000]
        if 'seq_len = enc["attention_mask"].sum(dim=1) - 1' in ret_block:
            errors.append("[Check 3] Found buggy seq_len pooling inside retriever.py")
        if "last_token_pool(" not in ret_block:
            errors.append("[Check 3] Missing last_token_pool() call inside retriever.py")

    if "from src.retrieval.text_norm import last_token_pool" not in full_text:
        errors.append("[Check 3] Missing last_token_pool import in build_index.py / retriever.py")

    # 4. MMR best_pos = None & get_parent_context in retriever.py
    if "best_pos, best_mmr = None, -1e9" not in full_text or "if best_pos is None:" not in full_text:
        errors.append("[Check 4] Missing MMR best_pos = None guard in retriever.py")
    if "def get_parent_context(" not in full_text:
        errors.append("[Check 4] Missing get_parent_context() in retriever.py")

    # 5. .dockerignore & --network none vs -p 8000:8000 separation
    if "data/processed/raw_ocr.md" not in full_text or "data/processed/clean_ocr.md" not in full_text:
        errors.append("[Check 5] .dockerignore missing raw_ocr.md or clean_ocr.md")
    if re.search(r"docker run[^\n]*--network none[^\n]*-p\s+8000:8000", full_text):
        errors.append("[Check 5] Found conflicting 'docker run ... --network none -p 8000:8000'")
    if "-p 127.0.0.1:8000:8000" not in full_text:
        errors.append("[Check 5] Missing live UI command with '-p 127.0.0.1:8000:8000'")

    # 6. Table 6.2 row #7 and Table 7.2 row #5 have 4 non-empty columns
    found_t62_r7 = False
    found_t72_r5 = False
    for t in tables:
        for row in t:
            if len(row) == 4 and row[0].strip() == "7" and "cột bên cạnh" in row[1]:
                found_t62_r7 = all(bool(c.strip()) for c in row)
            if len(row) == 4 and row[0].strip() == "[ ] 5" and "0% API ngoài" in row[1]:
                found_t72_r5 = all(bool(c.strip()) for c in row)
    if not found_t62_r7:
        errors.append("[Check 6] Table 6.2 row #7 missing or has empty column(s)")
    if not found_t72_r5:
        errors.append("[Check 6] Table 7.2 row #5 missing or has empty column(s)")

    # 7. Golden dataset unified to 120 questions
    if "≥ 150 câu" in full_text or "150+ câu" in full_text or "ge 150" in full_text:
        errors.append("[Check 7] Found outdated 150+ question count")
    if "120 câu" not in full_text:
        errors.append("[Check 7] Missing 120 câu Golden Dataset")

    # 8. v2.2 checks (A7, A8, B7, B8, B9, B10)
    forbidden_v22 = [
        "ai4i-rag:latest",
        "os.sys.argv",
        "logprobs=5",
        "batch_size <= 8",
        "retriever.py     # GPU Tensor vectors.pt + BM25 + RRF",
        "engine.py            # vLLM Prefix-Cached Logprobs",
    ]
    for tok in forbidden_v22:
        if tok in full_text:
            errors.append(f"[Check 8] Found forbidden v2.2 string: {tok!r}")

    if "chỉ ghi 1 ký tự Y hoặc N" not in full_text:
        errors.append("[Check 8] Prompt 2 missing Y/N single-ASCII instruction")
    if "import argparse" not in full_text:
        errors.append("[Check 8] audit_ocr.py missing argparse")
    if 'self.cfg["retrieval"]' not in full_text:
        errors.append("[Check 8] retriever.py missing self.cfg['retrieval']")
    if "1 ≤ft" in full_text:
        errors.append("[Check 8] Found broken LaTeX")

    # 9. v2.3 checks (7 final patches)
    forbidden_v23 = [
        "Top-8 đoạn",
        "(hoặc Đúng/Sai)",
        "lambda: (lambda: urllib.request",
    ]
    for tok in forbidden_v23:
        if tok in full_text:
            errors.append(f"[Check 9] Found forbidden v2.3 string: {tok!r}")

    p1_idx = full_text.find("Prompt 1: Luồng Nhanh")
    p2_idx = full_text.find("Prompt 2: Luồng Nhanh")
    if p1_idx == -1 or p2_idx == -1:
        errors.append("[Check 9] Missing Prompt 1 or Prompt 2 section")
    elif "{NEGATION_WARNING}" in full_text[p1_idx:p2_idx]:
        errors.append("[Check 9] Prompt 1 still contains {NEGATION_WARNING}")

    required_v23 = [
        "COPY src/config_loader.py /app/src/config_loader.py",
        "is_bf16_supported",
        "self.emb_device",
        "self.rr_device",
        ".wslconfig",
        "ENV_MODE=kaggle",
        "truyền thông, đào tạo, nghiên cứu phi lợi nhuận",
    ]
    for req in required_v23:
        if req not in full_text:
            errors.append(f"[Check 9] Missing required v2.3 string: {req!r}")

    if errors:
        print(f"AUDIT FAILED ({len(errors)} errors):")
        for err in errors:
            print(" -", err)
        return 1

    print("ALL CHECKS PASSED (0 errors)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
