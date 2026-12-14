# Dockerfile cho server thi đấu AI4Industry Challenge 2026 (Linux GPU A30 24GB / L40 48GB)
# Bắt buộc: 100% Offline, BF16 (CẤM FP8), <= 7.0B params (5.21B/6.17B), port 8000, workers=1
FROM vllm/vllm-openai:v0.11.2

WORKDIR /app

# Cài Tesseract 5 + gói tiếng Việt tối giản làm lớp OCR siêu tốc dự phòng (<1s, 0MB VRAM)
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-vie \
    tesseract-ocr-eng \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements_docker.txt /app/requirements_docker.txt
RUN pip install --no-cache-dir -r /app/requirements_docker.txt

# Copy cấu hình, mã nguồn runtime, dữ liệu chỉ mục và 4 mô hình offline
COPY configs/ /app/configs/
COPY src/ /app/src/
COPY data/processed/ /app/data/processed/
COPY data/indexes/ /app/data/indexes/
COPY models/ /app/models/
COPY tests/check_params.py /app/tests/check_params.py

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
    && python3 -c "import shutil, vllm, transformers, torchvision, einops; from transformers import AutoProcessor; from src.config_loader import load_config; cfg=load_config(env_mode='prod'); assert cfg['runtime']['llm_backend']=='vllm' and shutil.which('tesseract'); AutoProcessor.from_pretrained('models/ocr', local_files_only=True, trust_remote_code=True); print('DOCKER_BUILD_VERIFY: OK', cfg['runtime'])"

EXPOSE 8000

ENTRYPOINT []
CMD ["python3", "-m", "uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--log-level", "info"]
