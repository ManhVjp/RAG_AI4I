"""Download the 3 pinned models for AI4Industry Challenge 2026 (Luồng B).

Models (total ~5.20B <= 7.0B hard cap, Apache 2.0 / MIT):
- Embedding: Qwen/Qwen3-Embedding-0.6B -> models/embedding
- Reranker:  Qwen/Qwen3-Reranker-0.6B  -> models/reranker
- LLM:       Qwen/Qwen3-4B             -> models/llm
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Dict

from huggingface_hub import snapshot_download
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT_DIR / "configs" / "config.yaml"

DEFAULT_MODELS: Dict[str, Dict[str, str]] = {
    "embedding": {
        "repo_id": "Qwen/Qwen3-Embedding-0.6B",
        "local_dir": "models/embedding",
    },
    "reranker": {
        "repo_id": "Qwen/Qwen3-Reranker-0.6B",
        "local_dir": "models/reranker",
    },
    "llm": {
        "repo_id": "Qwen/Qwen3-4B",
        "local_dir": "models/llm",
    },
}


def load_model_specs(config_path: Path) -> Dict[str, Dict[str, str]]:
    """Load model repo IDs and target directories from config.yaml."""
    if not config_path.exists():
        return DEFAULT_MODELS

    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    models_cfg = cfg.get("models", {})
    specs: Dict[str, Dict[str, str]] = {}
    for key, defaults in DEFAULT_MODELS.items():
        entry = models_cfg.get(key, {})
        specs[key] = {
            "repo_id": entry.get("repo_id", defaults["repo_id"]),
            "local_dir": entry.get("local_dir", defaults["local_dir"]),
        }
    return specs


def download_all(specs: Dict[str, Dict[str, str]], only: str | None = None) -> None:
    """Download selected or all models into local directories."""
    targets = {only: specs[only]} if only else specs

    for role, info in targets.items():
        repo_id = info["repo_id"]
        target_dir = (ROOT_DIR / info["local_dir"]).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)

        print(f"[{role.upper()}] Downloading {repo_id} -> {target_dir} ...")
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(target_dir),
        )
        print(f"[{role.upper()}] Completed: {target_dir}\n")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download Embedding, Reranker, and LLM models for offline inference."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Path to configs/config.yaml",
    )
    parser.add_argument(
        "--only",
        choices=["embedding", "reranker", "llm"],
        default=None,
        help="Download only a single model role.",
    )
    args = parser.parse_args()

    specs = load_model_specs(args.config)
    download_all(specs, only=args.only)
    print("All requested models downloaded successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
