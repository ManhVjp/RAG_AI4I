"""src/config_loader.py — Bộ nạp cấu hình đa môi trường (local | kaggle | prod).

Nguyên tắc bất biến (Playbook v2.3 Mục 3.1.5 & AGENT_RULES_PATCH.md #11):
- Không sửa tay configs/config.yaml khi chuyển máy.
- ENV_MODE=prod   (mặc định Docker A30/L40): giữ nguyên 100% configs/config.yaml (bfloat16, 0.72, 8192).
- ENV_MODE=kaggle (Kaggle T4 x2, sm_75): ép float16, max_model_len=4096, vLLM trên cuda:0 (0.85),
  Embedding + Reranker + vectors.pt trên cuda:1 (hỗ trợ KAGGLE_SINGLE_GPU=1 cho Colab T4 1 GPU).
- ENV_MODE=local  (Laptop i5 + RTX 3050 4GB + 12GB RAM): DEV_LLM_BACKEND=mock|ollama,
  embedding.batch_size=8, reranker.batch_size=4, tách device tránh tràn 4GB VRAM.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("configs/config.yaml")
VALID_ENV_MODES = ("local", "kaggle", "prod")
VALID_LOCAL_LLM_BACKENDS = ("mock", "transformers", "ollama", "vllm")
FORBIDDEN_DTYPE_TOKENS = ("fp8", "float8")


def _parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _apply_offline_env_vars() -> None:
    """Khóa các biến môi trường chống kết nối mạng ngoài cho chế độ prod/offline."""
    offline_vars = {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "VLLM_NO_USAGE_STATS": "1",
        "VLLM_USAGE_STATS": "0",
        "DO_NOT_TRACK": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    for key, val in offline_vars.items():
        os.environ.setdefault(key, val)


def _validate_no_fp8(cfg: dict[str, Any]) -> None:
    """Chặn tuyệt đối mọi cấu hình FP8/Float8 theo AGENT_RULES."""
    models = cfg.get("models", {})
    for role in ("embedding", "reranker", "llm", "ocr"):
        dtype = str(models.get(role, {}).get("dtype", "")).strip().lower()
        if any(tok in dtype for tok in FORBIDDEN_DTYPE_TOKENS):
            raise ValueError(
                f"Vi phạm chuẩn kiến trúc: models.{role}.dtype='{dtype}' không được phép dùng FP8."
            )


def _validate_prod_invariants(cfg: dict[str, Any]) -> None:
    """Kiểm định các khóa cứng bắt buộc của môi trường thi đấu A30/L40."""
    models = cfg["models"]
    roles_req = ("embedding", "reranker", "llm", "ocr") if "ocr" in models and models["ocr"].get("enabled", True) else ("embedding", "reranker", "llm")
    for role in roles_req:
        dtype = str(models[role].get("dtype", "")).strip().lower()
        if dtype != "bfloat16":
            raise ValueError(
                f"ENV_MODE=prod yêu cầu models.{role}.dtype='bfloat16', hiện thấy '{dtype}'."
            )
    if int(cfg.get("server", {}).get("workers", 1)) != 1:
        raise ValueError("ENV_MODE=prod bắt buộc server.workers=1 để tránh OOM VRAM.")


def load_config(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    env_mode: str | None = None,
) -> dict[str, Any]:
    """Nạp configs/config.yaml và áp dụng lớp ghi đè theo ENV_MODE."""
    cfg_path = Path(config_path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp cấu hình: {cfg_path.resolve()}")

    with cfg_path.open("r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f)

    if not isinstance(raw_cfg, dict):
        raise ValueError(f"Tệp cấu hình không hợp lệ: {cfg_path}")

    cfg: dict[str, Any] = copy.deepcopy(raw_cfg)
    mode = (env_mode if env_mode is not None else os.getenv("ENV_MODE", "prod")).strip().lower()
    if mode not in VALID_ENV_MODES:
        raise ValueError(f"ENV_MODE='{mode}' không hợp lệ. Chỉ chấp nhận: {VALID_ENV_MODES}")

    emb_cfg = cfg["models"]["embedding"]
    rr_cfg = cfg["models"]["reranker"]
    llm_cfg = cfg["models"]["llm"]
    ocr_cfg = cfg["models"].get("ocr")

    if mode == "prod":
        llm_cfg.setdefault("device", "cuda:0")
        if isinstance(ocr_cfg, dict):
            ocr_cfg.setdefault("device", "cuda:0")
            ocr_cfg["offload_after_call"] = _parse_bool_env("PROD_OCR_OFFLOAD", bool(ocr_cfg.get("offload_after_call", False)))
            ocr_cfg["lazy_load"] = _parse_bool_env("PROD_OCR_LAZY", bool(ocr_cfg.get("lazy_load", False)))
        _validate_prod_invariants(cfg)
        if cfg.get("project", {}).get("offline_mode", True):
            _apply_offline_env_vars()
        cfg["runtime"] = {
            "env_mode": "prod",
            "llm_backend": "vllm",
            "vectors_save_dtype": "bfloat16",
            "offline_enforced": True,
        }

    elif mode == "kaggle":
        # Kaggle T4 x2 (32GB VRAM, sm_75): vLLM trên cuda:0, Embedding + Reranker + vectors.pt trên cuda:1
        # Nếu chạy dự phòng trên Colab T4 (1 GPU 16GB), đặt KAGGLE_SINGLE_GPU=1
        single_gpu = _parse_bool_env("KAGGLE_SINGLE_GPU", default=False)
        aux_device = "cuda:0" if single_gpu else os.getenv("KAGGLE_AUX_DEVICE", "cuda:1").strip()

        emb_cfg["dtype"] = "float16"
        emb_cfg["device"] = aux_device
        emb_cfg["batch_size"] = int(os.getenv("KAGGLE_EMB_BATCH_SIZE", "32"))

        rr_cfg["dtype"] = "float16"
        rr_cfg["device"] = aux_device
        rr_cfg["batch_size"] = int(os.getenv("KAGGLE_RR_BATCH_SIZE", "16"))

        llm_cfg["dtype"] = "float16"
        llm_cfg["device"] = "cuda:0"
        llm_cfg["gpu_memory_utilization"] = float(os.getenv("KAGGLE_GPU_MEM_UTIL", "0.85"))
        llm_cfg["max_model_len"] = int(os.getenv("KAGGLE_MAX_MODEL_LEN", "4096"))
        if isinstance(ocr_cfg, dict):
            ocr_cfg["dtype"] = "float16"
            ocr_cfg["device"] = aux_device
            ocr_cfg["offload_after_call"] = bool(single_gpu)
            ocr_cfg["lazy_load"] = bool(single_gpu)

        cfg["runtime"] = {
            "env_mode": "kaggle",
            "llm_backend": os.getenv("KAGGLE_LLM_BACKEND", "vllm").strip().lower(),
            "vectors_save_dtype": "bfloat16",
            "single_gpu_fallback": single_gpu,
            "offline_enforced": False,
        }

    elif mode == "local":
        # Laptop i5 + RTX 3050 (4GB VRAM) + 12GB RAM
        llm_backend = os.getenv("DEV_LLM_BACKEND", "mock").strip().lower()
        if llm_backend not in VALID_LOCAL_LLM_BACKENDS:
            raise ValueError(
                f"DEV_LLM_BACKEND='{llm_backend}' không hợp lệ. Chỉ chấp nhận: {VALID_LOCAL_LLM_BACKENDS}"
            )

        # Khi chạy LLM thật trên Laptop 6GB VRAM, dùng GPU CUDA (tự động FP16 handoff ở retriever
        # để dành ~2.5GB VRAM trống cho PaddleOCR-VL BF16) và top_k_rerank=8 / batch_size=8 (< 2s).
        default_emb_dev = "cuda"
        emb_device = os.getenv("LOCAL_EMB_DEVICE", default_emb_dev).strip().lower()
        rr_device = os.getenv("LOCAL_RR_DEVICE", "cuda").strip().lower()

        emb_cfg["device"] = emb_device
        emb_cfg["dtype"] = "float16" if "cuda" in emb_device else "float32"
        emb_cfg["batch_size"] = int(os.getenv("LOCAL_EMB_BATCH_SIZE", "8"))

        rr_cfg["device"] = rr_device
        rr_cfg["dtype"] = "float16" if "cuda" in rr_device else "float32"
        default_rr_bs = "3" if rr_device.startswith("cuda") else "4"
        rr_cfg["batch_size"] = int(os.getenv("LOCAL_RR_BATCH_SIZE", default_rr_bs))

        if llm_backend == "transformers":
            cfg["retrieval"]["top_k_rerank"] = int(os.getenv("LOCAL_TOP_K_RERANK", "5"))
            cfg["retrieval"]["fast_word_budget"] = int(os.getenv("LOCAL_FAST_WORD_BUDGET", "680"))

        llm_cfg["dtype"] = "float16"
        llm_cfg["device"] = "cuda:0" if llm_backend == "vllm" else "cpu"
        llm_cfg["max_model_len"] = int(os.getenv("LOCAL_MAX_MODEL_LEN", "4096"))
        llm_cfg["gpu_memory_utilization"] = float(os.getenv("LOCAL_GPU_MEM_UTIL", "0.60"))
        if isinstance(ocr_cfg, dict):
            ocr_dev = os.getenv("LOCAL_OCR_DEVICE", "cuda").strip().lower()
            ocr_cfg["device"] = ocr_dev
            ocr_cfg["dtype"] = os.getenv("LOCAL_OCR_DTYPE", "bfloat16" if "cuda" in ocr_dev else "float32").strip().lower()
            ocr_cfg["offload_after_call"] = _parse_bool_env("LOCAL_OCR_OFFLOAD", True)
            ocr_cfg["lazy_load"] = _parse_bool_env("LOCAL_OCR_LAZY", True)
            ocr_cfg["use_4bit_local"] = _parse_bool_env("LOCAL_OCR_USE_4BIT", False)
            if "engine" not in os.environ and os.getenv("AI4I_OCR_BACKEND") is None:
                ocr_cfg["local_default_engine"] = "auto"
        default_to = "75" if llm_backend == "transformers" else str(cfg["routing"].get("request_timeout_sec", 80))
        cfg["routing"]["request_timeout_sec"] = int(os.getenv("LOCAL_REQUEST_TIMEOUT_SEC", default_to))

        cfg["runtime"] = {
            "env_mode": "local",
            "llm_backend": llm_backend,
            "ollama_base_url": os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip(),
            "ollama_model": os.getenv("OLLAMA_MODEL", "qwen3:4b").strip(),
            "vectors_save_dtype": "bfloat16",
            "offline_enforced": False,
        }

    _validate_no_fp8(cfg)
    return cfg


def resolve_torch_dtype(dtype_name: str) -> Any:
    """Ánh xạ chuỗi dtype trong config sang torch.dtype (import lười để không cần torch trên máy nhẹ)."""
    import torch

    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    key = dtype_name.strip().lower()
    if key not in mapping:
        raise ValueError(f"dtype='{dtype_name}' không được hỗ trợ. Chỉ chấp nhận: {tuple(mapping)}")
    return mapping[key]


def _summarize(cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "env_mode": cfg["runtime"]["env_mode"],
        "llm_backend": cfg["runtime"]["llm_backend"],
        "vectors_save_dtype": cfg["runtime"]["vectors_save_dtype"],
        "embedding": {
            "device": cfg["models"]["embedding"]["device"],
            "dtype": cfg["models"]["embedding"]["dtype"],
            "batch_size": cfg["models"]["embedding"]["batch_size"],
        },
        "reranker": {
            "device": cfg["models"]["reranker"]["device"],
            "dtype": cfg["models"]["reranker"]["dtype"],
            "batch_size": cfg["models"]["reranker"]["batch_size"],
        },
        "llm": {
            "device": cfg["models"]["llm"].get("device"),
            "dtype": cfg["models"]["llm"]["dtype"],
            "gpu_memory_utilization": cfg["models"]["llm"]["gpu_memory_utilization"],
            "max_model_len": cfg["models"]["llm"]["max_model_len"],
        },
        "ocr": {
            "device": (cfg["models"].get("ocr") or {}).get("device"),
            "dtype": (cfg["models"].get("ocr") or {}).get("dtype"),
            "offload_after_call": (cfg["models"].get("ocr") or {}).get("offload_after_call"),
            "enabled": (cfg["models"].get("ocr") or {}).get("enabled", False),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Kiểm tra bộ nạp cấu hình đa môi trường.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--mode", type=str, default=None, choices=VALID_ENV_MODES)
    parser.add_argument("--check-all", action="store_true", help="Kiểm định đồng thời cả 3 chế độ.")
    args = parser.parse_args()

    if args.check_all:
        report = {}
        for mode in VALID_ENV_MODES:
            cfg = load_config(args.config, env_mode=mode)
            report[mode] = _summarize(cfg)

        # Kiểm định các bất biến cốt lõi của 3 chế độ
        assert report["prod"]["llm"]["dtype"] == "bfloat16"
        assert report["prod"]["llm"]["gpu_memory_utilization"] == 0.72
        assert report["prod"]["llm"]["max_model_len"] == 8192
        assert report["kaggle"]["llm"]["dtype"] == "float16"
        assert report["kaggle"]["llm"]["device"] == "cuda:0"
        assert report["kaggle"]["embedding"]["device"] == "cuda:1"
        assert report["kaggle"]["reranker"]["device"] == "cuda:1"
        assert report["kaggle"]["embedding"]["batch_size"] == 32
        assert report["local"]["embedding"]["batch_size"] == 8
        assert report["local"]["llm_backend"] == "mock"
        assert all(report[m]["vectors_save_dtype"] == "bfloat16" for m in VALID_ENV_MODES)

        print(json.dumps(report, ensure_ascii=False, indent=2))
        print("CONFIG_LOADER_CHECK: PASS (prod | kaggle | local)")
        return 0

    cfg = load_config(args.config, env_mode=args.mode)
    print(json.dumps(_summarize(cfg), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
