"""tests/test_validator.py — Kiểm thử toàn diện StrictValidator (Format Error = 0%, cấm đoán mò, Red-Team edge cases)."""
from __future__ import annotations

from src.validation.validator import validate_answer, validate_engine_result


def test_single_choice_valid_bold_and_blocks() -> None:
    assert validate_answer("single_choice", "B") == {"valid": True, "answer": "B", "status": "OK"}
    assert validate_answer("single_choice", "Đáp án: c.") == {"valid": True, "answer": "C", "status": "OK"}
    assert validate_answer("single_choice", "Phân tích A sai, D đúng.\nKET_LUAN: [D]") == {"valid": True, "answer": "D", "status": "OK"}
    assert validate_answer("single_choice", "Phân tích.\n**KET_LUAN:** **B**") == {"valid": True, "answer": "B", "status": "OK"}

    # Bị cắt cụt chưa có KET_LUAN -> CẤM đoán mò
    trunc = validate_answer("single_choice", "Xét phương án A nói về RS-485, còn phương án B nói về...")
    assert trunc["valid"] is False and trunc["answer"] is None and trunc["status"] == "NEEDS_HUMAN_REVIEW"

    # Nhãn ngoài phạm vi hoặc trả 2 đáp án cho câu 1 đáp án -> CẤM
    assert validate_answer("single_choice", "C", valid_labels=["A", "B"])["valid"] is False
    assert validate_answer("single_choice", "KET_LUAN: A, B")["valid"] is False
    assert validate_answer("single_choice", None)["valid"] is False


def test_multi_choice_sorting_dedup_and_truncated_block() -> None:
    assert validate_answer("multi_choice", "C, A, C") == {"valid": True, "answer": "A, C", "status": "OK"}
    assert validate_answer("multi_choice", "Phân tích.\n**KET_LUAN:** D, B") == {"valid": True, "answer": "B, D", "status": "OK"}
    assert validate_answer("multi_choice", "A và C") == {"valid": True, "answer": "A, C", "status": "OK"}

    # Cắt cụt không có KET_LUAN -> KHÔNG được nhặt bừa A, B trong đoạn giải thích
    trunc = validate_answer("multi_choice", "Phương án A đúng theo trang 152, nhưng phương án B đang xét dở")
    assert trunc["valid"] is False and trunc["status"] == "NEEDS_HUMAN_REVIEW"


def test_true_false_normalization_and_ambiguity() -> None:
    assert validate_answer("true_false", "Y")["answer"] == "Đúng"
    assert validate_answer("true_false", "false")["answer"] == "Sai"
    assert validate_answer("true_false", "Đối chiếu sách 2006.\n**KET_LUAN:** Đúng")["answer"] == "Đúng"
    assert validate_answer("true_false", "Vế đầu đúng nhưng vế sau sai")["valid"] is False
    assert validate_answer("true_false", "Đoạn giải thích dài bị cắt cụt không có nhãn kết luận nên chưa chốt được")["valid"] is False


def test_calculation_stem_only_and_engine_state_machine() -> None:
    assert validate_answer("calculation", "KET_LUAN: B") == {"valid": True, "answer": "B", "status": "OK"}
    assert validate_answer("calculation", "KET_LUAN: 4.01 ms") == {"valid": True, "answer": "4.01 ms", "status": "OK"}
    assert validate_answer("calculation", "100") == {"valid": True, "answer": "100", "status": "OK"}
    assert validate_answer("calculation", 4.01) == {"valid": True, "answer": "4.01", "status": "OK"}
    assert validate_answer("calculation", float("nan"))["valid"] is False
    assert validate_answer("calculation", "Sandbox timeout error")["valid"] is False

    # Stem-Only lookup (Shift+Enter, valid_labels=[])
    so = validate_answer("single_choice", "Theo trang 152.\nKET_LUAN: 1000 m ở 187.5 kbit/s", valid_labels=[])
    assert so == {"valid": True, "answer": "1000 m ở 187.5 kbit/s", "status": "OK"}

    # Máy trạng thái validate_engine_result
    ok_green = validate_engine_result({"question_type": "single_choice", "answer": "b", "status": "GREEN_LOCK"})
    assert ok_green["validated"] is True and ok_green["answer"] == "B" and ok_green["status"] == "GREEN_LOCK"

    ok_deep = validate_engine_result({"question_type": "single_choice", "answer": "c", "status": "DEEP_CONFIRMED"})
    assert ok_deep["validated"] is True and ok_deep["answer"] == "C" and ok_deep["status"] == "FINAL_LOCK"

    yellow = validate_engine_result({"question_type": "single_choice", "answer": "a", "status": "YELLOW_VERIFYING"})
    assert yellow["validated"] is True and yellow["answer"] == "A" and yellow["status"] == "YELLOW_VERIFYING"

    bad_deep = validate_engine_result({"question_type": "single_choice", "answer": None, "status": "NEEDS_HUMAN_REVIEW"})
    assert bad_deep["validated"] is False and bad_deep["answer"] is None and bad_deep["status"] == "NEEDS_HUMAN_REVIEW"