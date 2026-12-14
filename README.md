# RAGPEAK — Hệ thống Hỏi–Đáp RAG & Slide OCR 100% Offline (AI4Industry Challenge 2026)

Hệ thống trợ lý thi đấu đối kháng tốc độ cao cho giáo trình ***Mạng truyền thông công nghiệp*** (Hoàng Minh Sơn, NXB Khoa học và Kỹ thuật, 2006), thiết kế tuân thủ tuyệt đối luật thi **AI4Industry Challenge 2026**:

- **100% Offline:** `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, không gọi bất kỳ API hay CDN ngoài nào.
- **Tổng tham số ≤ 7.0B:** Đã kiểm chứng tự động bằng `tests/check_params.py` (**`6.014B`** theo torch-meta).
- **Chuẩn độ chính xác `bfloat16` trên server thi đấu (`ENV_MODE=prod`, vLLM, cấm FP8/Float8).**
- **Tích hợp OCR dán ảnh (`Ctrl+V`) trực tiếp trên Web UI** → tự động nhận diện đề, công thức toán LaTeX, đáp án A/B/C/D và chốt đáp án trong vài giây.

---

## 1. Cấu trúc mô hình & Ngân sách tham số (`≤ 7.0B`)

| Vai trò | Mô hình | Thư mục cục bộ | Tham số (`torch-meta`) |
| --- | --- | --- | ---: |
| Embedding | Qwen3-Embedding-0.6B | `models/embedding` | 0.596B |
| Reranker | Qwen3-Reranker-0.6B | `models/reranker` | 0.596B |
| LLM | Qwen3-4B | `models/llm` | 4.022B |
| Slide OCR (VLM) | PaddleOCR-VL-1.8 | `models/ocr` | 0.800B |
| **Tổng cộng** | **4 mô hình** | *(Giới hạn: 7.000B)* | **6.014B (PASS)** |

*(Lớp OCR siêu tốc dự phòng `FastTesseractOCR` dùng `tesseract-ocr` + `models/tessdata/` = 0B tham số, 0 MB VRAM).*

---

## 2. Kiến trúc lõi (Two-Speed RAG + Formula DAG 0B)

1. **Tầng OCR Slide (`src/ocr/`):**
   - Server thi đấu (`ENV_MODE=prod`, L40S 48GB / A30 24GB): chạy thẳng `PaddleOCR-VL-1.8` `bfloat16` (~1–2s/slide).
   - Laptop phát triển (`ENV_MODE=local`, RTX 3050 6GB): `FastTesseractOCR` (`< 1s`) cho slide lý thuyết thuần chữ, tự động leo thang sang `PaddleOCR-VL-1.8` `bfloat16` cắt dải song song cho mọi slide tính toán, công thức hoặc bảng bit nhị phân.
   - `slide_parser.py` chuẩn hóa ký hiệu LaTeX (`\frac`, `\sqrt`, `\varepsilon`, `\approx`, `\mu s`), ghép số thập phân tách khoảng trắng và bóc sạch phương án A/B/C/D.
2. **Tầng Định tuyến & Truy hồi (`src/generation/router.py`, `src/retrieval/retriever.py`):**
   - Nhận diện tự động 4 dạng câu hỏi (`1 đáp án`, `nhiều đáp án`, `đúng/sai`, `tính toán`) + phát hiện câu phủ định + Single-Protocol Guard chống nhiễu giữa các bus Chương 4.
   - Hybrid Retrieval: FAISS Dense + BM25 + Qwen3-Reranker-0.6B + Thẻ tri thức 0B (`data/processed/knowledge_cards.json`).
3. **Tầng Tính toán Xác định 3 Lớp (`src/generation/formula_dag.py`, `formulas_catalog.py`, `sandbox.py`):**
   - **Lớp 1 — Formula DAG (0B, `< 5 ms`):** Đồ thị lan truyền tiến theo thứ nguyên SI phủ 38+ dạng bài toán giáo trình (Nyquist/Shannon xuôi–ngược & nối chuỗi `M = 2^k`, CSMA/CD 4 ẩn, CSMA/CA, Ethernet Slot Time, PROFIBUS 33-bit rỗi đồng bộ / SD2 / chu kỳ quét / Bảng 4.1 loại A, CAN 2.0A/2.0B bit nhồi & IFS, Modbus RTU `t1.5/t3.5` kẹp ngưỡng `> 19.200 bit/s`, AS-i, DeviceNet, RS-485, Hamming, CRC, MTBF, Token Passing), kèm chống bẫy hoán vị thứ tự `"lần lượt"`.
   - **Lớp 2 — 29 hàm SymPy chuẩn (`formulas_catalog.py`).**
   - **Lớp 3 — Sandbox Python an toàn (`sandbox.py`):** AST whitelist + timeout + tự sửa lỗi khi gặp đề tổ hợp ngoài danh mục.
4. **Web UI F1 Cockpit (`src/ui/`, `src/app.py`):**
   - FastAPI + SSE streaming (`/api/ocr`, `/api/ask`, `/api/ask_stream`, `/health`), 0 CDN ngoài, hỗ trợ phím tắt `Ctrl+V` dán ảnh, `Ctrl+Enter` chốt đáp án, `F1–F5` chọn chế độ.

---

## 3. Cấu trúc thư mục chính

```text
RAG_AI4I/
├── configs/config.yaml              # Cấu hình chuẩn thi đấu (prod: vLLM, bfloat16, 0.72, 8192)
├── src/
│   ├── app.py                       # FastAPI server (port 8000 bên trong container)
│   ├── config_loader.py             # Bộ nạp đa môi trường (local | kaggle | prod)
│   ├── ocr/                         # PaddleOCR-VL-1.8, FastTesseractOCR, slide_parser
│   ├── retrieval/                   # FAISS + BM25 + Reranker + chuẩn hóa tiếng Việt
│   ├── generation/                  # Router, Formula DAG, 29 SymPy formulas, Sandbox, Engine
│   ├── validation/                  # Bộ hậu kiểm trích dẫn & độ khớp
│   └── ui/                          # Giao diện Web 100% offline (zero-CDN)
├── data/processed/                  # Thẻ tri thức & từ điển âm tiết tiếng Việt
├── data/indexes/                    # Chỉ mục FAISS + docstore (đóng vào Docker image, không đẩy Git)
├── models/                          # 4 mô hình offline + tessdata (đóng vào Docker image, không đẩy Git)
├── tests/                           # 90 kiểm thử tự động + check_params.py
├── Dockerfile                       # Đóng gói image Linux GPU gọn nhẹ (python:3.12-slim + vLLM 0.11.2 BF16)
├── docker-compose.yml               # File triển khai nộp BTC (Port 9001:8000)
├── requirements_docker.txt          # Phụ thuộc Python trong container
└── run_local.bat                    # Khởi chạy nhanh 1 chạm trên Windows local
```

---

## 4. Triển khai Docker (Nộp BTC — Đội RAGPEAK, Port `9001`)

### Bước 1: Build và đẩy image lên Docker Hub
```bash
docker login
docker build -t manhvjp/ragpeak-ai4i:2026 .
docker push manhvjp/ragpeak-ai4i:2026
```

### Bước 2: Kiểm định cắt mạng tuyệt đối (`--network none`)
```bash
docker run --rm --network none manhvjp/ragpeak-ai4i:2026 python3 -c "import shutil, vllm, einops; from src.config_loader import load_config; cfg=load_config(env_mode='prod'); assert cfg['runtime']['env_mode']=='prod' and cfg['runtime']['llm_backend']=='vllm' and shutil.which('tesseract'); print('OFFLINE_SMOKE: OK', cfg['runtime'])"
```

### Bước 3: Khởi chạy trên server GPU của BTC
Cập nhật đúng tên `image:` trong `docker-compose.yml`, sau đó BTC chỉ cần chạy:

```bash
docker-compose up -d
```

Dịch vụ lắng nghe tại **`http://<server-ip>:9001`** (endpoint kiểm tra sức khỏe: `/health`).

---

## 5. Tái dựng từ mã nguồn GitHub & Chạy thử cục bộ (Windows Local)

*(GitHub không lưu trực tiếp tệp trọng số > 100 MB; bản Docker Image trên Docker Hub đã đóng gói sẵn 100% 4 mô hình và chỉ mục để chạy offline. Nếu clone từ GitHub về tự dựng mới, tải 4 mô hình gốc từ Hugging Face vào đúng 4 thư mục cục bộ):*

```powershell
# Tải 4 mô hình gốc (chỉ làm 1 lần khi dựng mới từ GitHub)
huggingface-cli download Qwen/Qwen3-Embedding-0.6B --local-dir models/embedding
huggingface-cli download Qwen/Qwen3-Reranker-0.6B --local-dir models/reranker
huggingface-cli download Qwen/Qwen3-4B-Instruct-2507 --local-dir models/llm
huggingface-cli download PaddlePaddle/PaddleOCR-VL-1.8 --local-dir models/ocr
```

```powershell
# Khởi chạy Web UI cục bộ (http://127.0.0.1:8000)
.\run_local.bat

# Bộ kiểm định bắt buộc
python src/config_loader.py --check-all
python tests/check_params.py
python -m pytest -q
```
