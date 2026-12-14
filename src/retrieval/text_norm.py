"""src/retrieval/text_norm.py — Chuẩn hóa NFC, Tokenizer kỹ thuật và Last-Token Pooling dùng chung."""

from __future__ import annotations

import difflib
import re
import unicodedata

# Giữ nguyên các cụm mã kỹ thuật có dấu gạch nối, dấu chấm hoặc dấu gạch chéo bên trong:
# Ví dụ: RS-485, 10BASE-T, PROFIBUS-DP, 4-20mA, 31.25, 2.0A, kbit/s, IEEE-802.3
TECH_TOKEN_RE = re.compile(
    r"[a-zA-ZÀ-ỹ0-9]+(?:[-./][a-zA-ZÀ-ỹ0-9]+)*",
    re.UNICODE,
)
VI_DECIMAL_RE = re.compile(r"(?<=\d),(?=\d)")

_EXACT_TECH_TYPOS: dict[str, str] = {
    "proffibus": "PROFIBUS",
    "profbus": "PROFIBUS",
    "porfibus": "PROFIBUS",
    "pofibus": "PROFIBUS",
    "profibuss": "PROFIBUS",
    "proffibus-dp": "PROFIBUS-DP",
    "profbus-dp": "PROFIBUS-DP",
    "proffibus-pa": "PROFIBUS-PA",
    "profbus-pa": "PROFIBUS-PA",
    "devicnet": "DeviceNet",
    "divicenet": "DeviceNet",
    "devicneet": "DeviceNet",
    "interbuss": "INTERBUS",
    "intebus": "INTERBUS",
    "interbs": "INTERBUS",
    "modbuss": "Modbus",
    "modbs": "Modbus",
    "mobus": "Modbus",
    "ethenet": "Ethernet",
    "ethrenet": "Ethernet",
    "ethernat": "Ethernet",
    "ethernt": "Ethernet",
    "foudation": "Foundation",
    "fondation": "Foundation",
    "foundaton": "Foundation",
    "fieldbuss": "Fieldbus",
    "feildbus": "Fieldbus",
    "mancheter": "Manchester",
    "machester": "Manchester",
    "manchest": "Manchester",
    "haming": "Hamming",
    "hammimg": "Hamming",
    "nyquits": "Nyquist",
    "nyqist": "Nyquist",
    "shanon": "Shannon",
    "shanoon": "Shannon",
    "csmacd": "CSMA/CD",
    "csmaca": "CSMA/CA",
    "rs485": "RS-485",
    "rs232": "RS-232",
    "rs422": "RS-422",
    "pbdp": "PROFIBUS-DP",
    "pbpa": "PROFIBUS-PA",
    "mbrtu": "Modbus RTU",
    "feth": "Fast Ethernet",
    "ko": "không",
    "khogn": "không",
    "khnog": "không",
    "khongg": "không",
    "dugn": "đúng",
}

_CANONICAL_TECH_WORDS: dict[str, str] = {
    "profibus": "PROFIBUS",
    "devicenet": "DeviceNet",
    "interbus": "INTERBUS",
    "modbus": "Modbus",
    "ethernet": "Ethernet",
    "foundation": "Foundation",
    "fieldbus": "Fieldbus",
    "manchester": "Manchester",
    "hamming": "Hamming",
    "nyquist": "Nyquist",
    "shannon": "Shannon",
    "repeater": "Repeater",
    "gateway": "Gateway",
    "bridge": "Bridge",
    "router": "Router",
    "switch": "Switch",
    "polling": "Polling",
    "parity": "Parity",
    "stuffing": "stuffing",
    "broadcast": "broadcast",
    "duplex": "duplex",
    "simplex": "simplex",
    "canopen": "CANopen",
    "profinet": "PROFINET",
    "ethercat": "EtherCAT",
}
_CANONICAL_KEYS = list(_CANONICAL_TECH_WORDS.keys())
_ASCII_WORD_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9\-]{1,20})\b")


def strip_vi_accents(text: str) -> str:
    """Bỏ dấu tiếng Việt (kể cả đ/Đ) để hỗ trợ so khớp nhanh khi thí sinh gõ không dấu."""
    s = unicodedata.normalize("NFD", text or "")
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return s.replace("đ", "d").replace("Đ", "D")


def normalize_query_typos(text: str) -> str:
    """Sửa lỗi chính tả gõ nhanh 0B (< 0.3ms) cho các thuật ngữ giao thức/kỹ thuật phổ biến mà không làm lệch nghĩa câu hỏi."""
    if not text:
        return ""

    def _repl(m: re.Match[str]) -> str:
        tok = m.group(1)
        low = tok.lower()
        if low in _EXACT_TECH_TYPOS:
            return _EXACT_TECH_TYPOS[low]
        if low in _CANONICAL_TECH_WORDS:
            return tok
        # Fuzzy nhẹ chỉ cho token thuần chữ cái ASCII >= 6 ký tự (tránh sửa nhầm từ tiếng Việt hoặc mã chuẩn)
        if len(low) >= 6 and low.isalpha():
            hit = difflib.get_close_matches(low, _CANONICAL_KEYS, n=1, cutoff=0.84)
            if hit:
                return _CANONICAL_TECH_WORDS[hit[0]]
        return tok

    return _ASCII_WORD_RE.sub(_repl, text)


def normalize_nfc(text: str) -> str:
    """Chuẩn hóa toàn bộ chuỗi về Unicode NFC và gom khoảng trắng thừa về 1 dòng."""
    if not text:
        return ""
    normalized = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", normalized).strip()


def tokenize_tech_vi(text: str) -> list[str]:
    """Tokenizer duy nhất cho BM25: NFC, đồng bộ số thập phân ','->'.', giữ mã kỹ thuật & tách nhánh '/'."""
    clean = normalize_nfc(text).lower()
    if not clean:
        return []
    # Đồng bộ dấu phẩy thập phân tiếng Việt (31,25 -> 31.25; 187,5 -> 187.5) để khớp câu hỏi dấu chấm
    clean = VI_DECIMAL_RE.sub(".", clean)
    raw_tokens = TECH_TOKEN_RE.findall(clean)
    out: list[str] = []
    for tok in raw_tokens:
        t = tok.strip(".-/")
        if not t:
            continue
        out.append(t)
        # Nếu token chứa '/' (VD: 3000/6000/12000, csma/cd, 9.6/19.2), phát sinh thêm sub-token để không trượt BM25
        if "/" in t:
            for part in t.split("/"):
                p = part.strip(".-")
                if p and p != t:
                    out.append(p)
    return out


def last_token_pool(last_hidden_states, attention_mask):
    """Lấy vector biểu diễn token cuối hợp lệ cho Qwen3-Embedding (hỗ trợ cả left/right padding)."""
    import torch

    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = (attention_mask.sum(dim=1) - 1).clamp(min=0)
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch.arange(batch_size, device=last_hidden_states.device),
        sequence_lengths,
    ]


def from_pretrained_low_commit(loader_cls, model_dir: str, *, low_commit: bool = False, **load_kw):
    """Nạp safetensors từng tensor theo yêu cầu trên Windows local (tránh cấp phát nguyên shard 3.7GB gây lỗi pagefile 1455)."""
    import sys

    if (not low_commit) or (sys.platform != "win32"):
        return loader_cls.from_pretrained(model_dir, **load_kw)

    import gc
    import json
    import struct
    import threading
    import torch
    import transformers.modeling_layers as _ml
    import transformers.modeling_utils as _mu

    dtype_map = {
        "BOOL": torch.bool,
        "U8": torch.uint8,
        "I8": torch.int8,
        "I16": torch.int16,
        "U16": torch.uint16,
        "I32": torch.int32,
        "I64": torch.int64,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "F32": torch.float32,
        "F64": torch.float64,
    }

    class _LazySafeSlice:
        def __init__(self, path: str, data_offset: int, begin: int, end: int, dtype_str: str, shape: list[int]) -> None:
            self._path = path
            self._data_offset = data_offset
            self._begin = begin
            self._end = end
            self._dtype_str = dtype_str
            self._shape = tuple(shape)

        def get_dtype(self) -> str:
            return self._dtype_str

        def get_shape(self) -> list[int]:
            return list(self._shape)

        def _read_full(self):
            dt = dtype_map[self._dtype_str]
            size = self._end - self._begin
            if size == 0:
                return torch.empty(self._shape, dtype=dt)
            buf = bytearray(size)
            with open(self._path, "rb") as fp:
                fp.seek(self._data_offset + self._begin)
                n_read = fp.readinto(buf)
            if n_read != size:
                raise EOFError(f"Safetensors truncated read ({n_read} != {size}): {self._path}")
            return torch.frombuffer(buf, dtype=dt).reshape(self._shape)

        def __getitem__(self, item):
            t = self._read_full()
            return t if item in (Ellipsis, slice(None)) else t[item]

    class _LazySafeOpen:
        def __init__(self, filename, framework="pt", device="cpu", backend=None) -> None:
            self._path = str(filename)
            with open(self._path, "rb") as fp:
                hdr_len = struct.unpack("<Q", fp.read(8))[0]
                hdr = json.loads(fp.read(hdr_len).decode("utf-8"))
            self._data_offset = 8 + hdr_len
            self._meta = hdr.get("__metadata__") or {}
            self._tensors = {k: v for k, v in hdr.items() if k != "__metadata__"}

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            return False

        def metadata(self):
            return dict(self._meta)

        def keys(self):
            return list(self._tensors.keys())

        def get_slice(self, key: str):
            info = self._tensors[key]
            b, e = info["data_offsets"]
            return _LazySafeSlice(self._path, self._data_offset, b, e, info["dtype"], info["shape"])

        def get_tensor(self, key: str):
            return self.get_slice(key)[...]

    lock = getattr(from_pretrained_low_commit, "_lock", None)
    if lock is None:
        lock = threading.Lock()
        setattr(from_pretrained_low_commit, "_lock", lock)

    with lock:
        orig_mu = _mu.safe_open
        orig_ml = _ml.safe_open
        _mu.safe_open = _LazySafeOpen
        _ml.safe_open = _LazySafeOpen
        try:
            model = loader_cls.from_pretrained(model_dir, **load_kw)
        finally:
            _mu.safe_open = orig_mu
            _ml.safe_open = orig_ml
            gc.collect()
    return model
