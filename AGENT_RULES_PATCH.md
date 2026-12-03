# AGENT_RULES_PATCH.md — Đính chính Kỹ thuật & Khóa Chuẩn Duy Nhất (v2.3)

Tài liệu này có hiệu lực **GHI ĐÈ** mọi xung đột trong các phiên bản playbook trước đó. Toàn bộ mã nguồn, cấu hình và tài liệu Word bắt buộc tuân thủ 100% các bản vá dưới đây.

---

## A. VÁ 11 LỖI KỸ THUẬT NGHIÊM TRỌNG (CRITICAL BUG FIXES)

### 1. Sửa lỗi sai công thức Last-Token Pooling trong `src/retrieval/retriever.py`
- Đặt hàm `last_token_pool(last_hidden_states, attention_mask)` trong `src/retrieval/text_norm.py` và import dùng chung cho **CẢ** `src/indexing/build_index.py` lẫn `src/retrieval/retriever.py`.

### 2. Chống lỗi Phủ định kép (Double Negation) cho câu `multi_choice` / `true_false` / `single_choice`
- Prompt 1 chỉ dùng khi `is_negation == False` (KHÔNG chứa `{NEGATION_WARNING}`).
- Prompt 2 (Batch nhị phân `Y`/`N`): KHÔNG chèn cảnh báo phủ định vào Prompt 2. Đảo chiều duy nhất 1 lần ở tầng Python (`is_negation == True` $\rightarrow$ chọn phương án có `P(Sai_i) = 1 - P(Đúng_i) > 0.5`, hoặc `argmax P(Sai_i)` cho `single_choice` phủ định).

### 3. Sửa lỗi vòng lặp MMR và kích hoạt `parent_sections.json` trong `src/retrieval/retriever.py`
- Khởi tạo `best_pos = None`; nếu `best_pos is None: break`.
- Fast-Path nạp `kv_context_text` của Top-4 chunk (`fast_word_budget: 1100`); Deep-Path gọi `retriever.get_parent_context(section_ids, word_budget=self.cfg["retrieval"]["deep_word_budget"])` đọc từ `self.parents`.

### 4. Sửa Regex xóa nhầm tiêu đề chương & bảo vệ file sửa tay trong `src/ingestion/audit_ocr.py`
- Chỉ xóa `"Mạng truyền thông công nghiệp"` hoặc số trang đứng một mình `^\d{1,3}$` trong phạm vi 2 dòng không rỗng sát `<!-- PAGE: X -->`. TUYỆT ĐỐI KHÔNG xóa `Chương X`.
- Dùng `import sys` + `argparse` (`--input`, `--from-raw`, `--force`). Mặc định kiểm toán trên `clean_ocr.md` nếu đã tồn tại và không ghi đè.

### 5. Sửa `Dockerfile` và `.dockerignore`
- `.dockerignore` chặn thêm `data/processed/raw_ocr.md`, `data/processed/clean_ocr.md`, `data/processed/ocr_pages/`.
- `Dockerfile` cài thêm `build-essential`, hỗ trợ dự phòng CUDA 12.1 / `vllm/vllm-openai`, copy `src/config_loader.py` và `src/generation/` (chứa `formulas_catalog.py`).

### 6. Vá lỗi lệnh Docker `--network none` xung đột với `-p 8000:8000` & Lệnh chờ `/health` an toàn
- **Kiểm định 100% Offline bên trong container (`--network none`):**
  ```bash
  docker run --rm --network none ai4i-rag:2026 python tests/check_params.py
  docker run -d --name test-offline --gpus all --network none -v $(pwd)/tests:/app/tests:ro ai4i-rag:2026
  docker exec test-offline python -c "import sys, time, urllib.request
for _ in range(45):
    try:
        if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200:
            print('HEALTH OK'); sys.exit(0)
    except Exception:
        time.sleep(2)
sys.exit(1)"
  docker exec test-offline python tests/run_ablation.py --exp E7 --limit 20 --base-url http://127.0.0.1:8000
  ```
- **Vận hành Giao diện Web UI ngày thi (máy trạm đã rút dây mạng / tắt Wi-Fi):**
  ```bash
  docker run -d --name ai4i-live --gpus all -p 127.0.0.1:8000:8000 ai4i-rag:2026
  ```

### 7. Sửa lỗi BPE đa token ở Prompt 2 (`max_tokens=1`)
- Prompt 2 xuất đúng **1 ký tự ASCII**: `Y` hoặc `N`. Tính `P(Đúng_i) = exp(l_{Y,i}) / [exp(l_{Y,i}) + exp(l_{N,i})]` từ `logprobs=10`, rồi ánh xạ `Y -> "Đúng"`, `N -> "Sai"`.

### 8. Sửa `src/ingestion/audit_ocr.py` đọc mặc định `clean_ocr.md`
- Xem Mục A.4 ở trên.

### 9. Sửa hardcode `device`/`dtype` trong `src/retrieval/retriever.py` (Tương thích Kaggle T4 x2)
- Trong `HybridGPURetriever.__init__`, đọc động `emb_device`, `rr_device`, `emb_dtype`, `rr_dtype` từ `cfg["models"]` qua `DTYPE_MAP` (`bfloat16`, `float16`, `float32`). Không hardcode `self.device = "cuda"` hay `self.dtype = torch.bfloat16`.
- `encode_queries()` dùng `self.emb_device`; `rerank_batch()` dùng `self.rr_device`.

### 10. Sửa `src/indexing/build_index.py` tương thích cả Tesla T4 (`sm_75`) và A30/L40
- Chọn kiểu tính toán forward pass:
  `dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if device == "cuda" else torch.float32)`
- Luôn ép `.to(torch.bfloat16).cpu()` khi lưu `vectors.pt` xuống đĩa.

### 11. Quy trình phát triển song song Laptop (i5 + RTX 3050 + 12GB RAM) ↔ Kaggle T4 x2 (`src/config_loader.py`)
- Thiết lập `.wslconfig` (`memory=6GB`, `processors=4`, `swap=16GB`, `autoMemoryReclaim=gradual`) và Windows Pagefile (`16384–24576 MB`).
- Không sửa tay `configs/config.yaml`; dùng `src/config_loader.py` điều khiển qua biến `ENV_MODE`:
  - `ENV_MODE=local`: Laptop RTX 3050 + 12GB RAM (`DEV_LLM_BACKEND=mock` hoặc `ollama` 4-bit; hỗ trợ `cpu` / `batch_size=8` cho Embedding/Reranker nếu VRAM 4GB).
  - `ENV_MODE=kaggle`: Kaggle T4 x2 (32GB VRAM) — `dtype="float16"`, `max_model_len=4096`, vLLM trên `cuda:0` (`gpu_memory_utilization=0.85`), `Embedding-0.6B` + `Reranker-0.6B` + `vectors.pt` trên `cuda:1`.
  - `ENV_MODE=prod` (mặc định Docker): Giữ nguyên 100% `configs/config.yaml` (`bfloat16`, `gpu_memory_utilization=0.72`, `max_model_len=8192`, `cuda:0` cho A30/L40).

---

## B. KHÓA CHUẨN DUY NHẤT & ĐỒNG BỘ TOÀN TÀI LIỆU

1. **Tên file thống nhất:** `src/config_loader.py`, `src/retrieval/text_norm.py`, `src/retrieval/retriever.py`, `src/generation/router.py`, `src/generation/formulas_catalog.py`, `src/generation/sandbox.py`, `src/generation/engine.py`, `src/validation/validator.py`, `tests/check_params.py`, `tests/run_ablation.py`, `data/processed/clean_ocr.md`.
2. **Tham số `configs/config.yaml`:** `top_k_dense: 30`, `top_k_bm25: 30`, `rrf_k: 60`, `top_k_rerank: 15`, `top_k_final: 4`, `mmr_lambda: 0.75`, `max_chunks_per_parent: 2`, `fast_word_budget: 1100`, `deep_word_budget: 2200`, `fast_path_confidence_threshold: 0.88`, `rerank_min_score: 0.65`, `rerank_min_score_with_0b: 0.55`, `rerank_min_margin: 0.10`, `semantic_guard_cosine: 0.985`, `fast_path_max_tokens: 1`, `deep_path_max_tokens: 180`, `batch_size <= 16`, `logprobs=20`.
3. **Endpoints FastAPI:** `POST /api/ask_stream`, `POST /api/ask`, `GET /health`.
4. **Bộ đề Vàng & Lịch trình:** Khóa **120 câu** (`tests/val_dataset.json`); lịch trình 6.3 ghi rõ `[Laptop]` / `[Kaggle T4 x2]` / `[GPU 24GB BF16]`.
5. **Quy định bản quyền & chống gian lận (Bảng 1.2 #3):** Cấm tuyệt đối phá hoại/sao chép mã nguồn của đội khác; mã nguồn và báo cáo thuộc quyền sở hữu của đội nhưng BTC có quyền sử dụng cho mục đích truyền thông, đào tạo, nghiên cứu phi lợi nhuận.
6. **Sửa sạch hiển thị Word:** Không còn `\quad`, `\bmod`, `\haty_i`, `{NEGATION_WARNING}` trong Prompt 1, `Top-8 đoạn`, `(hoặc Đúng/Sai)`, `formulas_catalog.py` trong `data/processed/`, hay `lambda: (lambda: urllib.request`.
