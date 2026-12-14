"""Verify offline model parameter counts against the <= 7.0B hard cap.

Counts real parameters from local `models/` directories in strict offline mode
using either PyTorch meta-device instantiation (`sum(p.numel() for p in model.parameters())`)
or direct `.safetensors` header metadata inspection (zero GPU/VRAM required).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import struct
import sys
from typing import Dict, List, Tuple

# Enforce strict offline mode before any HF/Transformers imports
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT_DIR = Path(__file__).resolve().parent.parent
MAX_PARAMS_LIMIT = 7_000_000_000

MODEL_DIRS: Dict[str, Path] = {
    "embedding": ROOT_DIR / "models" / "embedding",
    "reranker": ROOT_DIR / "models" / "reranker",
    "llm": ROOT_DIR / "models" / "llm",
    "ocr": ROOT_DIR / "models" / "ocr",
}


def count_params_from_safetensors(model_dir: Path) -> Tuple[int, str]:
    """Read exact tensor shapes from `.safetensors` file headers without loading weights."""
    index_file = model_dir / "model.safetensors.index.json"
    if index_file.exists():
        with index_file.open("r", encoding="utf-8") as f:
            index_data = json.load(f)
        shard_names = sorted(set(index_data.get("weight_map", {}).values()))
        safetensor_files = [model_dir / name for name in shard_names]
    else:
        safetensor_files = sorted(model_dir.glob("*.safetensors"))

    if not safetensor_files:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

    total_params = 0
    seen_tensors = set()

    for sf_path in safetensor_files:
        if not sf_path.exists():
            raise FileNotFoundError(f"Missing shard file: {sf_path}")
        with sf_path.open("rb") as f:
            header_len_bytes = f.read(8)
            if len(header_len_bytes) < 8:
                raise ValueError(f"Corrupted safetensors header in {sf_path}")
            header_len = struct.unpack("<Q", header_len_bytes)[0]
            header = json.loads(f.read(header_len).decode("utf-8"))

        for tensor_name, meta in header.items():
            if tensor_name == "__metadata__" or tensor_name in seen_tensors:
                continue
            seen_tensors.add(tensor_name)
            shape = meta.get("shape", [])
            if shape:
                total_params += math.prod(shape)

    return total_params, "safetensors-header"


def count_params_from_transformers_meta(model_dir: Path, role: str) -> Tuple[int, str]:
    """Instantiate model on PyTorch `meta` device from local config and sum parameters."""
    import torch
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

    use_trc = role == "ocr"
    try:
        cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
        trc_flag = False
    except Exception:
        cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=use_trc)
        trc_flag = use_trc

    with torch.device("meta"):
        if role == "ocr":
            try:
                from transformers import AutoModelForImageTextToText
                model = AutoModelForImageTextToText.from_config(cfg, trust_remote_code=trc_flag)
            except Exception:
                model = AutoModel.from_config(cfg, trust_remote_code=trc_flag)
        elif role in ("llm", "reranker"):
            try:
                model = AutoModelForCausalLM.from_config(cfg)
            except Exception:
                model = AutoModel.from_config(cfg)
        else:
            model = AutoModel.from_config(cfg)

    total_params = sum(p.numel() for p in model.parameters())
    return total_params, "torch-meta"


def inspect_model_params(model_dir: Path, role: str) -> Tuple[int, str]:
    """Count exact parameters for a local model directory in offline mode."""
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory does not exist: {model_dir}")

    # Prefer safetensors header when weights are downloaded (exact stored parameters),
    # or torch-meta if transformers + torch are installed.
    has_safetensors = any(model_dir.glob("*.safetensors"))
    if has_safetensors:
        try:
            return count_params_from_transformers_meta(model_dir, role)
        except ImportError:
            return count_params_from_safetensors(model_dir)
    return count_params_from_transformers_meta(model_dir, role)


def verify_all_models() -> Tuple[List[Tuple[str, Path, int, str]], int]:
    """Inspect all 3 models and assert total parameters <= 7,000,000,000."""
    results: List[Tuple[str, Path, int, str]] = []
    total_params = 0

    for role, model_dir in MODEL_DIRS.items():
        params, method = inspect_model_params(model_dir, role)
        results.append((role, model_dir, params, method))
        total_params += params

    print("=" * 78)
    print(f"{'Role':<12} {'Directory':<26} {'Parameters':>16} {'Billions':>10} {'Method':<12}")
    print("-" * 78)
    for role, model_dir, params, method in results:
        rel_dir = str(model_dir.relative_to(ROOT_DIR))
        print(f"{role:<12} {rel_dir:<26} {params:>16,} {params / 1e9:>9.3f}B {method:<12}")
    print("-" * 78)
    print(
        f"{'TOTAL':<12} {'(Limit: 7,000,000,000)':<26} "
        f"{total_params:>16,} {total_params / 1e9:>9.3f}B"
    )
    print("=" * 78)

    assert total_params <= MAX_PARAMS_LIMIT, (
        f"VIOLATION: Total parameters ({total_params:,}) exceed hard limit ({MAX_PARAMS_LIMIT:,})!"
    )
    print(f"PASS: Total parameters ({total_params:,}) <= {MAX_PARAMS_LIMIT:,} (7.0B).")
    return results, total_params


def test_total_parameters_under_limit() -> None:
    """Pytest entry point to assert parameter count compliance."""
    _, total_params = verify_all_models()
    assert total_params <= MAX_PARAMS_LIMIT


if __name__ == "__main__":
    try:
        verify_all_models()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
    sys.exit(0)
