# AGENT_RULES.md — QUY TẮC BẮT BUỘC HỆ THỐNG RAG AI4INDUSTRY CHALLENGE 2026

> **[QUAN TRỌNG] Luôn áp dụng đồng thời và ưu tiên ghi đè theo [AGENT_RULES_PATCH.md](file:///D:/RAG_AI4I/AGENT_RULES_PATCH.md) (v2.1).**

Tài liệu này khóa cứng **7 luật bất biến** cho toàn bộ quá trình phát triển, đóng gói và vận hành hệ thống RAG tranh Giải Nhất cuộc thi **AI4Industry Challenge 2026** (Trường CNTT&TT – ĐHCN Hà Nội). Mọi bước triển khai về sau tuyệt đối không được vi phạm.

---

## 1. Dữ liệu gốc (Closed-Book Textbook)
- **Nguồn tri thức duy nhất:** 1 cuốn giáo trình đóng — *Mạng truyền thông công nghiệp* (Hoàng Minh Sơn, NXB KH&KT, 2006), ~271 trang bản scan, gồm 5 chương (cơ sở kỹ thuật, thành phần mạng, các hệ thống bus tiêu biểu: PROFIBUS, CAN, Modbus, AS-i, Foundation Fieldbus, Ethernet..., tích hợp hệ thống), chứa nhiều bảng biểu, công thức và hình vẽ.

## 2. Đề thi & Thể thức thi đấu
- **Định dạng đầu vào:** 100% câu hỏi dạng văn bản (không có ảnh đầu vào).
- **4 dạng câu hỏi:**
  1. Một đáp án (A/B/C/D)
  2. Nhiều đáp án
  3. Đúng/Sai
  4. Tính toán
- **Thể thức đối kháng trực tiếp 2 đội:** Tối đa 90 giây/câu — đội nào trả lời đúng trước ghi điểm ngay, trả lời sai mất lượt.
- **Yêu cầu hiệu năng:** Tối ưu tốc độ **Luồng Nhanh (Fast Path) < 1 giây** và độ chính xác cực cao (tránh trả lời sai mất lượt).

## 3. Trần tham số cứng (<= 7.0B thực)
- **Giới hạn tuyệt đối:** TỔNG tham số của TOÀN BỘ mô hình nạp lên khi suy luận (`Embedding + Reranker + LLM`) bắt buộc `<= 7,000,000,000` tham số thực.
- **Cấm lách luật:** Không che giấu kích thước bằng quantization từ model lớn hơn.
- **Bộ mô hình chốt (100% Apache 2.0 / MIT, tổng ~5.20B):**
  - Embedding: `Qwen/Qwen3-Embedding-0.6B` (~0.60B)
  - Reranker: `Qwen/Qwen3-Reranker-0.6B` (~0.60B)
  - LLM: `Qwen/Qwen3-4B` (~4.00B)
  - Lexical + Rules + Python Sandbox: `0B`

## 4. 100% Offline & Zero CDN
- **Không Internet khi thi:** Tuyệt đối không gọi API thương mại/cloud (OpenAI, Google, Anthropic...) và không tải bất kỳ tài nguyên mạng nào khi chạy thi.
- **Zero CDN:** Giao diện Web (`src/ui/`) bắt buộc 100% HTML/CSS/JS thuần cục bộ, KHÔNG nhúng bất kỳ link CDN nào (fonts, CSS frameworks, JS libraries, icons...).

## 5. Phần cứng thi đấu & Kiểu dữ liệu
- **GPU mục tiêu:** NVIDIA A30 (24GB VRAM, Ampere `sm_80`) hoặc NVIDIA L40 (48GB VRAM, Ada `sm_89`).
- **Precision bắt buộc:** Dùng chuẩn `bfloat16` (BF16).
- **Cấm FP8:** TUYỆT ĐỐI KHÔNG dùng FP8 vì GPU A30 (`sm_80`) không hỗ trợ phần cứng FP8.

## 6. Tối giản kiến trúc (Zero Heavy Frameworks)
- **Cấm dùng:** LangChain, LlamaIndex, Milvus, Qdrant.
- **Stack duy nhất được phép:** Python thuần, PyTorch, FAISS, `rank-bm25`, `sympy`, `vLLM`, `FastAPI` và HTML/CSS/JS thuần.

## 7. Tách rạch ròi Luồng A (Offline Prep) và Luồng B (Docker Runtime)
- **Luồng A (chỉ chạy ở nhà để tạo kho tri thức từ PDF scan — KHÔNG đóng vào Docker):**
  - `data/raw/`
  - `src/ingestion/`
  - `src/preprocessing/`
  - `src/indexing/`
- **Luồng B (bắt buộc đóng trọn bộ vào Docker để mang đi thi):**
  - `data/processed/`
  - `data/indexes/`
  - `models/`
  - `src/retrieval/`
  - `src/generation/`
  - `src/validation/`
  - `src/ui/`
  - `src/app.py`
  - `configs/`
