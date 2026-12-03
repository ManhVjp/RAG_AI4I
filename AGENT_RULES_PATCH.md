# AGENT_RULES_PATCH.md — Đính chính Kỹ thuật & Khóa Chuẩn Duy Nhất (v2.2)

Tài liệu này có hiệu lực **GHI ĐÈ** mọi xung đột trong các phiên bản playbook trước đó. Toàn bộ mã nguồn, cấu hình và tài liệu Word bắt buộc tuân thủ 100% các bản vá dưới đây.

---

## A. VÁ 8 LỖI KỸ THUẬT NGHIÊM TRỌNG (CRITICAL BUG FIXES)

### 1. Sửa lỗi sai công thức Last-Token Pooling trong `src/retrieval/retriever.py`
- **Lỗi cũ:** Dùng `padding_side="left"` nhưng `encode_queries()` lại tính `seq_len = enc["attention_mask"].sum(dim=1) - 1`, làm trỏ sai vào token pad hoặc giữa câu khi batch có độ dài khác nhau.
- **Chuẩn bắt buộc:** Đặt hàm `last_token_pool(last_hidden_states, attention_mask)` trong `src/retrieval/text_norm.py` và import dùng chung cho **CẢ** `src/indexing/build_index.py` lẫn `src/retrieval/retriever.py`:
```python
def last_token_pool(last_hidden_states, attention_mask):
    import torch
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch.arange(batch_size, device=last_hidden_states.device),
        sequence_lengths,
    ]
```

### 2. Chống lỗi Phủ định kép (Double Negation) cho câu `multi_choice` / `true_false` / `single_choice`
- **Prompt 2 (Batch nhị phân Y/N):** TUYỆT ĐỐI KHÔNG chèn cảnh báo đảo chiều phủ định vào Prompt 2. Prompt 2 luôn chỉ hỏi 1 câu cố định kiểm chứng tính Đúng theo giáo trình 2006.
- **Logic Python sau Prompt 2:** Chỉ xử lý đảo chiều duy nhất 1 lần ở tầng Python:
  - Nếu `is_negation == False`: chọn các phương án có `P(Đúng_i) > 0.5`.
  - Nếu `is_negation == True`: chọn các phương án có `P(Sai_i) = 1 - P(Đúng_i) > 0.5`.
- **Với `single_choice` có `is_negation == True`:** Chuyển toàn bộ sang Prompt 2 chấm `P(Đúng_i)` độc lập cho 4 phương án A/B/C/D rồi chọn phương án có `P(Sai_i)` lớn nhất (triệt tiêu confirmation bias của LLM 4B và loại bỏ hoàn toàn nguy cơ phủ định kép).

### 3. Sửa lỗi vòng lặp MMR và kích hoạt `parent_sections.json` trong `src/retrieval/retriever.py`
- **Vá vòng lặp MMR:** Khởi tạo `best_pos = None` (KHÔNG gán `0`). Nếu vòng lặp không tìm thấy ứng viên hợp lệ (`if best_pos is None: break`), dừng ngay để không phá vỡ giới hạn `max_chunks_per_parent`.
- **Sử dụng đúng `self.parents` (`parent_sections.json`):**
  - Luồng Nhanh (Fast-Path): Chỉ nạp `kv_context_text` của Top-4 chunk (giữ gọn trong `fast_word_budget: 1100`, khoảng ~1.450 token).
  - Luồng Sâu (Deep-Path): Gọi `retriever.get_parent_context(section_ids, word_budget=self.cfg["retrieval"]["deep_word_budget"])` đọc từ `self.parents` để cung cấp trọn vẹn tiểu mục cha (Small-to-Big) khi câu hỏi rơi vào `YELLOW_VERIFYING`.

### 4. Sửa Regex xóa nhầm tiêu đề chương & bảo vệ file sửa tay trong `src/ingestion/audit_ocr.py`
- Tách kiểm tra header/footer theo vị trí: CHỈ xóa dòng `"Mạng truyền thông công nghiệp"` hoặc số trang đứng một mình `re.compile(r"^\d{1,3}$")` khi nằm trong phạm vi 2 dòng không rỗng ngay sau `<!-- PAGE: X -->` hoặc ngay trước `<!-- PAGE: X+1 -->`. TUYỆT ĐỐI KHÔNG xóa dòng `Chương X`.
- Chỉ ghi file `data/processed/clean_ocr.md` khi tệp chưa tồn tại hoặc người dùng truyền rõ cờ `--force` / `--from-raw`, tránh ghi đè công sức rà soát thủ công Tầng 3.

### 5. Sửa `Dockerfile` và `.dockerignore` (Tránh lọt file nháp & lỗi build)
- `.dockerignore` bắt buộc bổ sung: `data/processed/raw_ocr.md`, `data/processed/clean_ocr.md`, `data/processed/ocr_pages/`.
- `Dockerfile`: Cài thêm `build-essential` trong `apt-get install` nếu dùng base image `nvidia/cuda:12.4.1-runtime-ubuntu22.04` (hoặc `vllm/vllm-openai`, kèm dự phòng CUDA 12.1 cho driver R530+); copy `src/generation/formulas_catalog.py` cùng thư mục `src/generation/`.

### 6. Vá lỗi lệnh Docker `--network none` xung đột với `-p 8000:8000` (Chương 6 & Chương 7)
- **Kiểm định chứng minh 100% Offline (bên trong container với `--network none`):**
  ```bash
  docker run --rm --network none ai4i-rag:2026 python tests/check_params.py
  docker run -d --name test-offline --gpus all --network none -v $(pwd)/tests:/app/tests:ro ai4i-rag:2026
  docker exec test-offline python tests/run_ablation.py --exp E7 --limit 20 --base-url http://127.0.0.1:8000
  ```
- **Vận hành Giao diện Web UI ngày thi (máy trạm đã rút dây mạng / tắt Wi-Fi):**
  ```bash
  docker run -d --name ai4i-live --gpus all -p 127.0.0.1:8000:8000 ai4i-rag:2026
  ```

### 7. Sửa lỗi BPE đa token ở Prompt 2 (`max_tokens=1`)
- Trong Prompt 2 (`multi_choice`, `true_false`, và `single_choice` khi `is_negation == True`), KHÔNG yêu cầu LLM xuất chữ `"Đúng"` / `"Sai"` (vì `"Đúng"` có thể tách thành nhiều token trong BPE của Qwen3, làm hỏng việc đọc xác suất ở `max_tokens=1`).
- Đổi yêu cầu đầu ra của Prompt 2 thành đúng **1 ký tự ASCII đơn**: `Y` (nếu Đúng theo giáo trình 2006) hoặc `N` (nếu Sai).
- Công thức tính xác suất: `P(Đúng_i) = exp(l_{Y,i}) / [exp(l_{Y,i}) + exp(l_{N,i})]` (lấy logprob từ `Y` / `" Y"` và `N` / `" N"` trong `logprobs=10`), sau đó ánh xạ `Y -> "Đúng"`, `N -> "Sai"` ở tầng Python.

### 8. Sửa lỗi `src/ingestion/audit_ocr.py` luôn đọc cứng `raw_ocr.md`
- Bỏ `os.sys.argv`, dùng `import sys` và `argparse` với các cờ `--input`, `--from-raw`, `--force`.
- Hành vi mặc định: nếu `data/processed/clean_ocr.md` đã tồn tại và KHÔNG truyền `--from-raw`, script tự động kiểm toán trực tiếp trên `clean_ocr.md` (và không ghi đè) để phản ánh đúng các chỗ người dùng đã sửa tay Tầng 3. Chỉ đọc `raw_ocr.md` và ghi `clean_ocr.md` khi chưa có `clean_ocr.md` hoặc có cờ `--from-raw` / `--force`.

---

## B. KHÓA CHUẨN DUY NHẤT CHO 10 ĐIỂM ĐỒNG BỘ GIỮA CÁC CHƯƠNG

1. **Tên file thống nhất toàn dự án:** `src/retrieval/text_norm.py`, `src/retrieval/retriever.py`, `src/generation/router.py`, `src/generation/formulas_catalog.py`, `src/generation/sandbox.py`, `src/generation/engine.py`, `src/validation/validator.py`, `tests/check_params.py`, `tests/run_ablation.py`, `data/processed/clean_ocr.md`.
2. **Tham số `configs/config.yaml` chuẩn duy nhất:**
   - `retrieval`: `top_k_dense: 30`, `top_k_bm25: 30`, `rrf_k: 60`, `top_k_rerank: 15`, `top_k_final: 4`, `mmr_lambda: 0.75`, `max_chunks_per_parent: 2`, `fast_word_budget: 1100`, `deep_word_budget: 2200`
   - `routing`: `fast_path_confidence_threshold: 0.88`, `rerank_min_score: 0.65`, `rerank_min_score_with_0b: 0.55`, `rerank_min_margin: 0.10`, `semantic_guard_cosine: 0.985`, `fast_path_max_tokens: 1`, `deep_path_max_tokens: 180`, `temperature: 0.0`, `request_timeout_sec: 80`
3. **Endpoints FastAPI thống nhất:** `POST /api/ask_stream`, `POST /api/ask`, `GET /health`.
4. **Quy mô Bộ đề Vàng & Lịch trình thống nhất:** Khóa đúng **120 câu** (`tests/val_dataset.json`). Mốc ngày dương lịch: `03/12 = Ngày 1`; Tầng 1 xong `08/12` (Ngày 6); Tầng 2 xong `11/12` (Ngày 9); QLoRA tùy chọn `12/12` (Ngày 10); Docker Offline `13/12` (Ngày 11); Nộp bài `16/12` (Ngày 14); Tổng duyệt `17/12` (Ngày 15); Thi chính thức `18/12` (Ngày 16).
5. **Luồng chạy `multi_choice` thống nhất:** Chạy ngay ở Fast-Path bằng Batch N prompt nhị phân `Y`/`N` (Logprobs), chỉ leo thang sang Deep-Path khi trượt Cổng Tự Tin.
6. **Chi tiết nhỏ:** `Dockerfile (viết ở Chương 6)` trong cây thư mục Chương 3; đường dẫn tương đối `scripts/download_models.py`.
7. **Dọn sạch cây thư mục & bảng mục 3.1.2, 3.4.2:** Xóa dòng trùng lặp của `retriever.py` và `engine.py` trong cây thư mục 3.1.2; bổ sung đầy đủ `router.py` và `sandbox.py` vào `src/generation/`; bỏ `formulas_catalog.py` khỏi `data/processed/`.
8. **Đồng bộ tham số Chương 1–2 khớp với `config.yaml` & Chương 4:** Mục 1.1.1, sơ đồ 2.1, Bảng 2.2.1 & 2.2.2 dùng `Top-30 / Top-15 / Top-4` và `batch_size <= 16`; Mục 2.3 (#5) dùng `logprobs=20`.
9. **Khớp nối Prompt 1–2, đọc `cfg` trong `retriever.py` & gọi `get_parent_context()` ở Deep-Path:**
   - Prompt 1 chỉ dùng khi `is_negation == False`; khi `is_negation == True`, chuyển toàn bộ `single_choice` sang Prompt 2 (`Y`/`N`).
   - `retriever.py` đọc toàn bộ tham số từ `self.cfg["retrieval"]` thay vì hardcode.
   - Deep-Path nhánh lý thuyết bẫy gọi `retriever.get_parent_context(section_ids, word_budget=cfg["retrieval"]["deep_word_budget"])` trước khi chạy Prompt 4.
10. **Sửa chi tiết Docker & `validator.py`:** Đổi tag `ai4i-rag:latest` thành `ai4i-rag:2026`; thêm lệnh chờ `/health` sẵn sàng bên trong container trước khi gọi `run_ablation.py`; `validator.py` nhánh `true_false` ưu tiên kiểm tra `KET_LUAN:\s*\[?(Đúng|Sai|Y|N|True|False)\]?` trước khi quét `"đúng"`/`"sai"` toàn chuỗi.

---

## C. VÁ 3 LỖI HIỂN THỊ TRONG FILE WORD (.docx)

1. **Khôi phục 2 dòng bảng bị vỡ cột:** Bảng 6.2 dòng #7 và Bảng 7.2 dòng #5 đủ 4 cột không rỗng.
2. **Làm sạch 100% công thức LaTeX v2.1:** Không còn `≤ftarrow`, `≤ftrightarrow`, `\frac`, `\sim`, `\_`.
3. **Sửa sạch 4 ký tự LaTeX sót v2.2:** Thay `\quad` $\rightarrow$ khoảng trắng thường; `\bmod` $\rightarrow$ `mod`; `\haty_i` $\rightarrow$ `ŷ_i`; bọc đúng ngoặc nhọn cho các tập hợp `{dense, bm25}`, `{0, 1, 2, 3}`, `{1, 2, 3, 4}`, `{A, B, C, D}`, `{1..M}`.
