"""src/validation/validator.py — Kiểm định chặt chẽ đầu ra 4 dạng câu hỏi (Format Error Rate = 0%, cấm đoán mò)."""
from __future__ import annotations

import math
import re
from typing import Any

from src.retrieval.text_norm import normalize_nfc

VALID_DEFAULT_LABELS = ["A", "B", "C", "D"]
_ERROR_RE = re.compile(
    r"(?:^|\b)(?:lỗi\s+(?:cú\s+pháp|thực\s+thi|hệ\s+thống|sandbox|truy\s+xuất|fast-path|deep-path|tính\s+toán|kết\s+nối|timeout)|"
    r"error|timeout|blocked|exception|traceback|nan|inf|infinity|không\s+tính\s+được|chưa\s+xác\s+định)\b",
    re.IGNORECASE,
)


_TECH_EN_ERROR_TERMS_RE = re.compile(
    r"\b(?:(?:bit|frame|crc|parity|bus)\s+error|error\s+(?:frame|rate|control|check|detection|correction|flag|passive|active)|watchdog\s+timeout)\b",
    re.IGNORECASE,
)


def _strip_outer_wrappers(text: str) -> str:
    s = text.strip(" *`\"'")
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1].strip()
    elif s.startswith("(") and s.endswith(")") and "(" not in s[1:-1]:
        s = s[1:-1].strip()
    return s


def _extract_ket_luan_tail(text: str) -> str | None:
    """Trích phần nội dung sau dòng KET_LUAN: / KẾT LUẬN: cuối cùng (chịu được Markdown đậm/code)."""
    matches = list(
        re.finditer(
            r"(?:KET_LUAN|KẾT\s+LUẬN)\s*[\*`]*\s*:\s*[\*`]*\s*(.+)$",
            text,
            re.IGNORECASE | re.MULTILINE,
        )
    )
    if not matches:
        return None
    return matches[-1].group(1).strip(" *`\"'")


_ABSTAIN_RE = re.compile(
    r"(?:khong_co_thong_tin|không\s+có\s+thông\s+tin|không\s+đề\s+cập|ngoài\s+phạm\s+vi|abstain)",
    re.IGNORECASE,
)


def validate_answer(
    question_type: str,
    raw_output: Any,
    valid_labels: list[str] | None = None,
) -> dict[str, Any]:
    """Kiểm định và chuẩn hóa câu trả lời thô; tuyệt đối không đoán mò khi đầu ra hỏng hoặc bị cắt cụt."""
    if raw_output is None:
        return {"valid": False, "answer": None, "status": "NEEDS_HUMAN_REVIEW"}
    if isinstance(raw_output, float) and not math.isfinite(raw_output):
        return {"valid": False, "answer": None, "status": "NEEDS_HUMAN_REVIEW"}

    text = normalize_nfc(str(raw_output)).strip()
    if not text:
        return {"valid": False, "answer": None, "status": "NEEDS_HUMAN_REVIEW"}

    stem_only = (valid_labels is not None) and (len(valid_labels) == 0)
    allowed = (
        set()
        if stem_only
        else {str(lbl).strip().upper() for lbl in (valid_labels or VALID_DEFAULT_LABELS) if str(lbl).strip()}
    )
    tail = _extract_ket_luan_tail(text)
    if tail is not None and _ABSTAIN_RE.search(tail):
        return {"valid": False, "answer": None, "status": "NEEDS_HUMAN_REVIEW"}

    # Chế độ tra nhanh / câu hỏi mở không có phương án A/B/C/D
    if stem_only and question_type in ("single_choice", "multi_choice"):
        cand = _strip_outer_wrappers(tail if tail is not None else text)
        cand_for_err = _TECH_EN_ERROR_TERMS_RE.sub("", cand)
        if cand and len(cand) <= 450 and not _ERROR_RE.search(cand_for_err):
            return {"valid": True, "answer": cand, "status": "OK"}
        return {"valid": False, "answer": None, "status": "NEEDS_HUMAN_REVIEW"}

    if question_type == "single_choice":
        if tail is not None:
            cleaned = re.sub(r"^(?:đáp\s+án\s*[:\-]?\s*)", "", tail, flags=re.IGNORECASE).strip(" *`\"'")
            # Chặn tình huống trả về nhiều đáp án cho câu hỏi 1 đáp án (vd: "A, B" hoặc "A hoặc B")
            if re.search(r"^[A-Fa-f]\s*(?:[,;/]|và|hoặc)\s*[A-Fa-f]\b", cleaned, re.IGNORECASE):
                return {"valid": False, "answer": None, "status": "NEEDS_HUMAN_REVIEW"}
            m = re.match(r"^[\[\(\*`]*([A-Fa-f])(?:[\]\)\*`\.]|\s|$)", cleaned, re.IGNORECASE)
        else:
            m = re.fullmatch(
                r"(?:đáp\s+án\s*[:\-]?\s*)?[\[\(\*`]*([A-Fa-f])[\]\)\*`\.\)]*",
                text,
                re.IGNORECASE,
            )
        if m and m.group(1).upper() in allowed:
            return {"valid": True, "answer": m.group(1).upper(), "status": "OK"}
        return {"valid": False, "answer": None, "status": "NEEDS_HUMAN_REVIEW"}

    if question_type == "multi_choice":
        if tail is not None:
            target = tail
        else:
            cleaned = re.sub(r"^(?:đáp\s+án\s*[:\-]?\s*)", "", text, flags=re.IGNORECASE).strip()
            if not re.fullmatch(
                r"[\[\(\*`\s]*[A-Fa-f](?:\s*(?:[,;/&\s]+|\bvà\b)\s*[A-Fa-f])*[\]\)\*`\.\s]*",
                cleaned,
                re.IGNORECASE,
            ):
                return {"valid": False, "answer": None, "status": "NEEDS_HUMAN_REVIEW"}
            target = cleaned

        found = sorted(
            {
                ch.upper()
                for ch in re.findall(r"(?<![A-Za-zÀ-ỹ0-9_])([A-Fa-f])(?![A-Za-zÀ-ỹ0-9_])", target, re.IGNORECASE)
                if ch.upper() in allowed
            }
        )
        if found:
            return {"valid": True, "answer": ", ".join(found), "status": "OK"}
        return {"valid": False, "answer": None, "status": "NEEDS_HUMAN_REVIEW"}

    if question_type == "true_false":
        target = tail if tail is not None else text
        low = re.sub(r"^(?:đáp\s+án\s*[:\-]?\s*)", "", target.lower()).strip(" .[]()*`\"'")
        if low in ("y", "yes", "true", "đúng", "có"):
            return {"valid": True, "answer": "Đúng", "status": "OK"}
        if low in ("n", "no", "false", "sai", "không"):
            return {"valid": True, "answer": "Sai", "status": "OK"}

        max_len = 40 if tail is not None else 30
        if len(low) <= max_len:
            has_t = bool(re.search(r"(?<![a-zà-ỹ])(đúng|true)(?![a-zà-ỹ])", low))
            has_f = bool(re.search(r"(?<![a-zà-ỹ])(sai|false)(?![a-zà-ỹ])", low))
            if has_t and not has_f:
                return {"valid": True, "answer": "Đúng", "status": "OK"}
            if has_f and not has_t:
                return {"valid": True, "answer": "Sai", "status": "OK"}
        return {"valid": False, "answer": None, "status": "NEEDS_HUMAN_REVIEW"}

    if question_type == "calculation":
        cand = _strip_outer_wrappers(tail if tail is not None else text)
        if not cand or _ERROR_RE.search(cand):
            return {"valid": False, "answer": None, "status": "NEEDS_HUMAN_REVIEW"}

        # Trường hợp bài toán có phương án A/B/C/D và đã khớp nhãn
        m_lbl = re.fullmatch(r"(?:đáp\s+án\s*[:\-]?\s*)?([A-Fa-f])\.?", cand, re.IGNORECASE)
        if m_lbl and m_lbl.group(1).upper() in allowed:
            return {"valid": True, "answer": m_lbl.group(1).upper(), "status": "OK"}

        # Trường hợp bài toán mở trả chuỗi bit CRC (vd: "100")
        if re.fullmatch(r"[01]{3,32}", cand):
            return {"valid": True, "answer": cand, "status": "OK"}

        # Trường hợp bài toán mở trả giá trị số (+ đơn vị ngắn gọn)
        if len(cand) <= 60 and re.search(r"-?\d+(?:[.,]\d+)?", cand):
            return {"valid": True, "answer": cand, "status": "OK"}
        return {"valid": False, "answer": None, "status": "NEEDS_HUMAN_REVIEW"}

    return {"valid": False, "answer": None, "status": "NEEDS_HUMAN_REVIEW"}


def validate_engine_result(
    result: dict[str, Any],
    valid_labels: list[str] | None = None,
) -> dict[str, Any]:
    """Hậu kiểm kết quả từ TwoSpeedEngine; đồng bộ trạng thái GREEN_LOCK / FINAL_LOCK / YELLOW_VERIFYING / NEEDS_HUMAN_REVIEW."""
    q_type = str(result.get("question_type") or "single_choice")
    raw_status = str(result.get("status") or "NEEDS_HUMAN_REVIEW")

    if raw_status == "NEEDS_HUMAN_REVIEW":
        return {
            **result,
            "answer": None,
            "validated": False,
            "status": "NEEDS_HUMAN_REVIEW",
        }

    candidate_raw = result.get("answer")
    if candidate_raw is None and isinstance(result.get("deep_path"), dict):
        candidate_raw = result["deep_path"].get("raw_output")

    v = validate_answer(q_type, candidate_raw, valid_labels=valid_labels)
    if not v["valid"]:
        return {
            **result,
            "answer": None,
            "validated": False,
            "status": "NEEDS_HUMAN_REVIEW",
        }

    if raw_status == "GREEN_LOCK":
        final_status = "GREEN_LOCK"
    elif raw_status == "YELLOW_VERIFYING":
        final_status = "YELLOW_VERIFYING"
    else:
        final_status = "FINAL_LOCK"

    return {
        **result,
        "answer": v["answer"],
        "validated": True,
        "status": final_status,
    }