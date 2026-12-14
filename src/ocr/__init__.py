"""Module OCR ngoại tuyến (<1s Tesseract 5 TSV + PaddleOCR-VL-1.8) & tách bố cục slide."""

from src.ocr.fast_ocr import FastTesseractOCR
from src.ocr.paddle_vl_ocr import PaddleOCRVLEngine
from src.ocr.slide_parser import normalize_ocr_math_text, parse_ocr_slide

__all__ = ["FastTesseractOCR", "PaddleOCRVLEngine", "normalize_ocr_math_text", "parse_ocr_slide"]
