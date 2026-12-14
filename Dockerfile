# Dockerfile gọn nhẹ chuẩn thi đấu AI4Industry Challenge 2026 (Linux GPU A30 24GB / L40S 48GB)
# Bắt buộc: 100% Offline, vLLM 0.11.2 + BF16 (CẤM FP8), <= 7.0B params (6.014B), port 8000, workers=1
# Dùng python:3.12-slim + vllm==0.11.2 giúp giữ nguyên 100% vLLM/BF16/4 mô hình nhưng loại bỏ ~16GB JIT cache thừa (H100/B200)
FROM python:3.12-slim

WORKDIR /app

# Cài runtime hệ thống cho Triton/vLLM (gcc, g++, libgomp1, libnuma1) và Tesseract 5 dự phòng (<1s, 0MB VRAM)
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    python3-dev \
    libgomp1 \
    libnuma1 \
    libgl1 \
    libglib2.0-0 \
    tesseract-ocr \
    tesseract-ocr-vie \
    tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

COPY requirements_docker.txt /app/requirements_docker.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir vllm==0.11.2 -r /app/requirements_docker.txt

# Copy cấu hình, mã nguồn runtime, dữ liệu chỉ mục
COPY configs/ /app/configs/
COPY src/ /app/src/
COPY data/processed/ /app/data/processed/
COPY data/indexes/ /app/data/indexes/
COPY tests/check_params.py /app/tests/check_params.py

# Tách 5 lớp model nhỏ để docker push an toàn, dễ tiếp tục nếu mạng chập chờn
COPY models/tessdata/ /app/models/tessdata/
COPY models/embedding/ /app/models/embedding/
COPY models/reranker/ /app/models/reranker/
COPY models/ocr/ /app/models/ocr/
COPY models/llm/ /app/models/llm/

# Khóa 100% Offline & Production BF16
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    ENV_MODE=prod \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    VLLM_NO_USAGE_STATS=1 \
    VLLM_USAGE_STATS=0 \
    DO_NOT_TRACK=1 \
    TOKENIZERS_PARALLELISM=false \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

RUN python3 tests/check_params.py \
    && python3 -c "import shutil, vllm, transformers, torchvision, einops, faiss, sympy; from transformers import AutoProcessor; from src.config_loader import load_config; cfg=load_config(env_mode='prod'); assert cfg['runtime']['llm_backend']=='vllm' and cfg['models']['llm']['dtype']=='bfloat16' and shutil.which('tesseract'); AutoProcessor.from_pretrained('models/ocr', local_files_only=True, trust_remote_code=True); print('DOCKER_BUILD_VERIFY: OK', vllm.__version__, cfg['runtime'])"

EXPOSE 8000

ENTRYPOINT []
CMD ["python3", "-m", "uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--log-level", "info"]
