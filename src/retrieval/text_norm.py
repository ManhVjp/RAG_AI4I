"""src/retrieval/text_norm.py — Chuẩn hóa NFC, Tokenizer kỹ thuật và Last-Token Pooling dùng chung."""

from __future__ import annotations

import re
import unicodedata

# Giữ nguyên các cụm mã kỹ thuật có dấu gạch nối, dấu chấm hoặc dấu gạch chéo bên trong:
# Ví dụ: RS-485, 10BASE-T, PROFIBUS-DP, 4-20mA, 31.25, 2.0A, kbit/s, IEEE-802.3
TECH_TOKEN_RE = re.compile(
    r"[a-zA-ZÀ-ỹ0-9]+(?:[-./][a-zA-ZÀ-ỹ0-9]+)*",
    re.UNICODE,
)


def normalize_nfc(text: str) -> str:
    """Chuẩn hóa toàn bộ chuỗi về Unicode NFC và gom khoảng trắng thừa về 1 dòng."""
    if not text:
        return ""
    normalized = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", normalized).strip()


def tokenize_tech_vi(text: str) -> list[str]:
    """Tokenizer duy nhất cho BM25: chuẩn hóa NFC, hạ chữ thường, giữ nguyên mã chuẩn kỹ thuật."""
    clean = normalize_nfc(text).lower()
    if not clean:
        return []
    tokens = TECH_TOKEN_RE.findall(clean)
    return [tok.strip(".-/") for tok in tokens if tok.strip(".-/")]


def last_token_pool(last_hidden_states, attention_mask):
    """Lấy vector biểu diễn token cuối hợp lệ cho Qwen3-Embedding (hỗ trợ cả left/right padding)."""
    import torch

    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch.arange(batch_size, device=last_hidden_states.device),
        sequence_lengths,
    ]