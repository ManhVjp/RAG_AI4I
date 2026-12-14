"""tests/test_ui_zero_cdn.py — Kiểm định tuyệt đối Zero-CDN, phục vụ UI tĩnh và tính hoàn chỉnh Buồng lái F1 (Ngày 6)."""
from __future__ import annotations

import os
from pathlib import Path
import re

os.environ["ENV_MODE"] = "local"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["AI4I_NO_AUTOINIT"] = "1"

from fastapi.testclient import TestClient

from src.app import create_app
from src.config_loader import load_config


def test_ui_files_strictly_zero_cdn_and_lf() -> None:
    ui_dir = Path("src/ui")
    required = ["index.html", "styles.css", "app.js"]
    for fname in required:
        p = ui_dir / fname
        assert p.exists() and p.stat().st_size > 200, f"Thiếu hoặc rỗng: {p}"
        txt = p.read_text(encoding="utf-8")
        assert "\r\n" not in txt, f"Còn CRLF trong {p}"
        assert not re.search(r"https?://", txt, re.IGNORECASE), f"VI PHẠM ZERO-CDN: phát hiện link ngoài trong {p}"
        assert not re.search(r"//cdn\.|fonts\.googleapis|unpkg\.com|jsdelivr\.net", txt, re.IGNORECASE)


def test_ui_cockpit_features_present_and_served() -> None:
    html = Path("src/ui/index.html").read_text(encoding="utf-8")
    js = Path("src/ui/app.js").read_text(encoding="utf-8")

    # Kiểm tra đủ yếu tố Buồng lái F1: 90.0s, F1-F4, Ctrl+Enter, Shift+Enter, Auto-Send on Paste, SSE 3 nhịp
    for needle in ("90.0s", "F1", "F2", "F3", "F4", "Ctrl+Enter", "Shift+Enter", "autoPasteToggle", "negationBadge", "ocrPanel", "ocrHighlights", "autoOcrToggle"):
        assert needle in html, f"Thiếu thành phần UI '{needle}' trong index.html"
    for needle in ("/api/ask_stream", "/api/ocr", "/health", "GREEN_LOCK", "YELLOW_VERIFYING", "NEEDS_HUMAN_REVIEW", "escapeHtml", "extractImageFromClipboard"):
        assert needle in js, f"Thiếu logic '{needle}' trong app.js"

    cfg = load_config(env_mode="local")
    app = create_app(cfg=cfg, auto_init=False)
    with TestClient(app) as client:
        r_idx = client.get("/")
        assert r_idx.status_code == 200 and "AI4INDUSTRY 2026" in r_idx.text
        r_css = client.get("/ui/styles.css")
        assert r_css.status_code == 200 and "#0B0F19" in r_css.text
        r_js = client.get("/ui/app.js")
        assert r_js.status_code == 200 and "/api/ask_stream" in r_js.text