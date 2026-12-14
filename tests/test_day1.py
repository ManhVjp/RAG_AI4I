"""Unit tests cho Ngày 1: tokenize_tech_vi (NFC) và audit_ocr.py."""
from __future__ import annotations

from pathlib import Path
import unicodedata

import pytest

from src.retrieval.text_norm import normalize_nfc, tokenize_tech_vi


def test_tokenize_tech_vi_preserves_codes_and_nfc() -> None:
    sample = "Chuẩn RS-485, 10BASE-T tốc độ 31.25 kbit/s trên PROFIBUS-DP (CAN 2.0A)"
    tokens = tokenize_tech_vi(sample)
    assert tokens == [
        "chuẩn",
        "rs-485",
        "10base-t",
        "tốc",
        "độ",
        "31.25",
        "kbit/s",
        "kbit",
        "s",
        "trên",
        "profibus-dp",
        "can",
        "2.0a",
    ]
    # Vietnamese decimal comma normalization and multi-speed slash sub-tokens
    assert tokenize_tech_vi("Tốc độ 31,25 kbit/s hoặc 3000/6000/12000 trên mạng truyền thông") == [
        "tốc",
        "độ",
        "31.25",
        "kbit/s",
        "kbit",
        "s",
        "hoặc",
        "3000/6000/12000",
        "3000",
        "6000",
        "12000",
        "trên",
        "mạng",
        "truyền",
        "thông",
    ]
    # NFD vs NFC equivalence
    nfd_sample = unicodedata.normalize("NFD", sample)
    assert tokenize_tech_vi(nfd_sample) == tokens
    assert normalize_nfc(nfd_sample) == normalize_nfc(sample)


def test_audit_ocr_preserves_chapter_heading_and_flags_broken_table(tmp_path: Path) -> None:
    _mod = pytest.importorskip("src.ingestion.audit_ocr", reason="Luồng A không đóng gói trong Docker runtime")
    audit_and_clean = _mod.audit_and_clean
    raw_file = tmp_path / "raw_ocr.md"
    clean_file = tmp_path / "clean_ocr.md"
    report_file = tmp_path / "ocr_audit_report.md"

    raw_file.write_text(
        "\n".join(
            [
                "<!-- PAGE: 1 -->",
                "Mạng truyền thông công nghiệp",
                "Chương 3: Các hệ thống bus tiêu biểu",
                "Nội dung chính về RS-485 ở tốc độ 1O0 kbps.",
                "| Bus | Tốc độ |",
                "| :--- | :--- |",
                "| PROFIBUS-DP | 12 Mbps |",
                "| CAN |",
                "1",
                "<!-- PAGE: 2 -->",
                "Chương 4: Tích hợp hệ thống",
            ]
        ),
        encoding="utf-8",
    )

    stats = audit_and_clean(
        raw_file,
        write_clean=True,
        clean_output_path=clean_file,
        report_path=report_file,
    )
    assert stats["total_pages"] == 2
    assert stats["broken_tables"] == 1
    assert stats["flagged_pages"] == 1

    cleaned_text = clean_file.read_text(encoding="utf-8")
    assert "Chương 3: Các hệ thống bus tiêu biểu" in cleaned_text
    assert "Chương 4: Tích hợp hệ thống" in cleaned_text
    assert "Mạng truyền thông công nghiệp" not in cleaned_text
    assert "\n1\n" not in cleaned_text
    assert report_file.exists()
