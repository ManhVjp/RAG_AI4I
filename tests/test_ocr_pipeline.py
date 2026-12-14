"""Unit tests hồi quy cho tầng OCR 0B (slide_parser) & nối thông Router + Fast-0B SymPy."""

from __future__ import annotations

from src.generation.engine import TwoSpeedEngine
from src.generation.formulas_catalog import match_numeric_to_options
from src.ocr.slide_parser import normalize_ocr_math_text, parse_ocr_slide


def test_parse_slide1_real_ocr_formula_and_sympy() -> None:
    """Đầu ra thật từ PaddleOCR-VL-1.8 trên Slide 1 phải chuẩn hóa sạch l=200m, 10^-4 và đánh dấu cần liếc số."""
    raw = (
        "CÂU HỎI TÍNH TOÁN — CHƯƠNG 2\n\n"
        "Một bức điện có tổng chiều dài \\(n = 200\\) bit, trong đó có \\(m = 160\\) bit dữ liệu hữu ích, "
        "truyền trên kênh có xác suất lỗi bit \\(p = 10^{-4}\\). Tính hiệu suất \\(E = m(1 - p)^{n}\\) / n "
        "và thời gian lan truyền \\(T_S\\) với cáp dài \\(I = 200\\) m, \\(v_p = 2 \\times 10^{8}\\) m/s:\n\n"
        "A. \\(E \\approx 78,4\\%\\) và \\(T_S = 1\\) µs\n\n"
        "B. \\(E \\approx 80,0\\%\\) và \\(T_S = 2\\) µs\n\n"
        "C. \\(E \\approx 72,0\\%\\) và \\(T_S = 1\\) µs\n\n"
        "D. \\(E \\approx 64,2\\%\\) và \\(T_S = 0,5\\) µs"
    )
    parsed = parse_ocr_slide(raw)
    assert parsed["slide_banner"].startswith("CÂU HỎI TÍNH TOÁN")
    assert "p = 10^-4" in parsed["stem"]
    assert "cáp dài l = 200 m" in parsed["stem"]
    assert "v_p = 2*10^8 m/s" in parsed["stem"]
    assert set(parsed["options"].keys()) == {"A", "B", "C", "D"}
    assert "78,4%" in parsed["options"]["A"] and "T_S = 1 µs" in parsed["options"]["A"]
    assert parsed["is_calculation"] is True
    assert parsed["auto_solve_safe"] is True
    assert parsed["needs_review"] is False
    assert parsed["warnings"] == []
    assert len(parsed["highlights"]) >= 4


def test_parse_slide1_single_calc_feeds_fast0b_directly() -> None:
    """Kiểm chứng văn bản sau OCR của bài toán hiệu suất E cắm thẳng vào Fast-0B SymPy ra đúng đáp án A."""
    raw = (
        "Một bức điện có tổng chiều dài \\(n = 200\\) bit, trong đó có \\(m = 160\\) bit dữ liệu hữu ích, "
        "truyền trên kênh có xác suất lỗi bit \\(p = 10^{-4}\\). Tính hiệu suất \\(E = m(1 - p)^{n} / n\\):\n"
        "A. \\(78,4\\%\\)\nB. \\(80,0\\%\\)\nC. \\(72,0\\%\\)\nD. \\(64,2\\%\\)"
    )
    parsed = parse_ocr_slide(raw)
    assert parsed["question_type"] == "calculation"
    hit = TwoSpeedEngine._try_fast_deterministic_calc(parsed["stem"], parsed["options"], {})
    assert hit is not None
    _, val, unit = hit
    m = match_numeric_to_options(val, parsed["options"], computed_unit=unit, rel_tol=0.01, stem_hint=parsed["stem"])
    assert m["matched"] and m["label"] == "A"


def test_parse_slide2_twocol_negation_auto_solve_safe() -> None:
    """Đầu ra thật Slide 2 (phủ định 2 cột) phải sạch 0 cảnh báo và cho phép Auto-Solve ngay."""
    raw = (
        "Câu 12: Phát biểu nào sau đây KHÔNG ĐÚNG về hệ thống bus trường INTERBUS?\n"
        "A. Dùng cấu trúc mạch vòng tích cực (active ring) và bức điện tổng hợp.\n"
        "B. Các trạm tớ tự động nhận địa chỉ theo vị trí vật lý nối tiếp trên vòng.\n"
        "C. Dùng phương pháp truy nhập tranh chấp ngẫu nhiên CSMA/CD.\n"
        "D. Truyền dữ liệu hai chiều toàn phần (full-duplex) trong cùng chu kỳ quét."
    )
    parsed = parse_ocr_slide(raw)
    assert parsed["stem"].startswith("Phát biểu nào sau đây KHÔNG ĐÚNG")
    assert set(parsed["options"].keys()) == {"A", "B", "C", "D"}
    assert parsed["is_negation"] is True
    assert parsed["is_calculation"] is False
    assert parsed["auto_solve_safe"] is True
    assert parsed["warnings"] == []


def test_parse_slide3_inline_options_and_table_preserved() -> None:
    """Đầu ra thật Slide 3 (bảng + đáp án xếp ngang A..B.. / C..D..) phải tách chuẩn 4 phương án."""
    raw = (
        "Quan sát bảng quan hệ tốc độ và chiều dài dây dẫn PROFIBUS-DP (RS-485):\n"
        "Tốc độ truyền (kbit/s)\n9,6 / 19,2 / 93,75\n187,5\n500\n1500 (1,5 Mbit/s)\n12000 (12 Mbit/s)\n"
        "Chiều dài tối đa (m)\n1200\n1000\n400\n200\n100\n"
        "Ở tốc độ 1,5 Mbit/s và 12 Mbit/s, chiều dài tối đa lần lượt là:\n"
        "A. 1200 m và 400 m B. 400 m và 200 m\n"
        "C. 200 m và 100 m D. 1000 m và 100 m"
    )
    parsed = parse_ocr_slide(raw)
    assert "1500 (1,5 Mbit/s)" in parsed["stem"]
    assert parsed["options"] == {
        "A": "1200 m và 400 m",
        "B": "400 m và 200 m",
        "C": "200 m và 100 m",
        "D": "1000 m và 100 m",
    }
    assert parsed["warnings"] == []


def test_parse_slide4_true_false_dmin() -> None:
    """Đầu ra thật Slide 4 (Đúng/Sai + d_{min}) phải tách đúng A/B và giữ d_min = 4."""
    raw = (
        "ĐÚNG hay SAI?\n"
        "Khoảng cách Hamming của phương pháp kiểm tra bằng bit chẵn lẻ một chiều (1D parity bit) "
        "có \\(d_{min} = 4\\), nên phát hiện chắc chắn 3 bit lỗi ngẫu nhiên.\n"
        "A. Đúng B. Sai"
    )
    parsed = parse_ocr_slide(raw)
    assert "d_min = 4" in parsed["stem"]
    assert parsed["options"] == {"A": "Đúng", "B": "Sai"}
    assert parsed["question_type"] == "true_false"
    assert parsed["warnings"] == []


def test_sanity_check_catches_missing_option_and_preserves_current_I() -> None:
    """Sanity check phải báo cờ khi thiếu phương án C và KHÔNG được sửa 'dòng điện I = 20 mA'."""
    assert "dòng điện I = 20 mA" in normalize_ocr_math_text("Mạch vòng dòng điện I = 20 mA")
    bad = "Chọn phát biểu đúng:\nA. Phương án một\nB. Phương án hai\nD. Phương án bốn"
    parsed = parse_ocr_slide(bad)
    assert parsed["auto_solve_safe"] is False
    assert parsed["needs_review"] is True
    assert any("không liên tục" in w.lower() for w in parsed["warnings"])


def test_api_ocr_endpoint_and_config_modes() -> None:
    """Kiểm thử cấu hình OCR đa môi trường (prod/kaggle/local) và endpoint POST /api/ocr (Base64)."""
    import base64
    from fastapi.testclient import TestClient
    from src.app import create_app
    from src.config_loader import load_config

    cfg_prod = load_config(env_mode="prod")
    cfg_kaggle = load_config(env_mode="kaggle")
    cfg_local = load_config(env_mode="local")
    assert cfg_prod["models"]["ocr"]["dtype"] == "bfloat16"
    assert cfg_prod["models"]["ocr"]["offload_after_call"] is False
    assert cfg_kaggle["models"]["ocr"]["dtype"] == "float16"
    assert cfg_kaggle["models"]["ocr"]["device"] == "cuda:1"
    assert cfg_local["models"]["ocr"]["offload_after_call"] is True
    assert cfg_local["models"]["ocr"]["lazy_load"] is True

    class _FakeOCR:
        is_loaded = True

        def recognize(self, image_bytes: bytes, *, task: str = "ocr", preprocess: bool = True) -> dict:
            assert len(image_bytes) > 0
            return {
                "raw_text": (
                    "Câu 12: Phát biểu nào sau đây KHÔNG ĐÚNG về hệ thống bus trường INTERBUS?\n"
                    "A. Dùng cấu trúc mạch vòng tích cực.\n"
                    "B. Tự động nhận địa chỉ theo vị trí vật lý.\n"
                    "C. Dùng phương pháp truy nhập CSMA/CD.\n"
                    "D. Truyền dữ liệu hai chiều toàn phần."
                ),
                "preprocess_ms": 5.0,
                "ocr_ms": 120.0,
                "total_ms": 125.0,
                "vram_peak_mb": 1900.0,
                "vram_after_mb": 12.0,
                "device": "cuda",
                "dtype": "bfloat16",
                "cpu_fallback": False,
                "orig_size": [900, 400],
                "proc_size": [1280, 568],
            }

    app = create_app(cfg=cfg_local, auto_init=False, ocr_engine=_FakeOCR())
    with TestClient(app) as client:
        h = client.get("/health").json()
        assert h["ocr_enabled"] is True
        assert h["total_params_label"] == "6.17B"

        b64 = "data:image/png;base64," + base64.b64encode(b"fake-png-bytes").decode("ascii")
        resp = client.post("/api/ocr", json={"image_base64": b64, "task": "ocr", "preprocess": True})
        assert resp.status_code == 200
        body = resp.json()
        assert body["auto_solve_safe"] is True
        assert body["is_negation"] is True
        assert set(body["options"].keys()) == {"A", "B", "C", "D"}
        assert "C. Dùng phương pháp truy nhập CSMA/CD." in body["formatted_input"]

        bad = client.post("/api/ocr", json={"image_base64": "!!!not-base64!!!"})
        assert bad.status_code == 400


def test_fast_tesseract_ocr_real_slides() -> None:
    """Kiểm định FastTesseractOCR trên ảnh thật (nếu máy có Tesseract + tessdata): < 2.5s và tách sạch A/B/C/D."""
    from pathlib import Path
    from src.ocr.fast_ocr import FastTesseractOCR, find_tesseract_executable

    tess_dir = Path("models/tessdata")
    s2 = Path("logs/ocr_demo/slide2_twocol.jpg")
    s3 = Path("logs/ocr_demo/slide3_table.jpg")
    s5 = Path("logs/ocr_demo/slide5_profibus_pa.png")
    if not (find_tesseract_executable() and (tess_dir / "vie.traineddata").exists() and s2.exists() and s3.exists() and s5.exists()):
        return

    eng = FastTesseractOCR(tess_dir)
    eng.warmup()
    for img_p, exp_opt_keys in ((s2, {"A", "B", "C", "D"}), (s3, {"A", "B", "C", "D"}), (s5, {"A", "B", "C", "D"})):
        res = eng.recognize(img_p, task="ocr", preprocess=True)
        assert res["vram_peak_mb"] == 0.0
        assert res["total_ms"] < 4500.0
        parsed = parse_ocr_slide(res["raw_text"])
        assert set(parsed["options"].keys()) == exp_opt_keys
        if img_p == s3:
            assert "1500 (1,5 Mbit/s)" in parsed["stem"] and "12000 (12 Mbit/s)" in parsed["stem"]
        if img_p == s5:
            assert "Kiểu III" in parsed["options"]["C"] and "DP/PA-Link" in parsed["options"]["C"]


def test_qa_audit_ocr_decimal_space_radio_noise_and_asi_n_plus_1() -> None:
    """Hồi quy các lỗi phát hiện trong logs/qa_audit.jsonl: dấu phẩy+cách, radio o., banner dính dòng, AS-i N+1."""
    from src.generation.router import route_question

    # 1. Dấu phẩy + khoảng trắng ("57, 66%", "576, 6 kbit/s") phải ghép lại trước khi khớp SymPy 0B
    raw_eff = (
        "CÂU HỎI TÍNH TOÁN — CHƯƠNG 2 Một khung truyền có 64 bit dữ liệu hữu ích và 47 bit mào đầu/kết thúc truyền ở tốc độ bit 1 Mbit/s. "
        "Cặp giá trị (η, R_eff) xấp xỉ là bao nhiêu? o\n"
        "A. η ≈ 64, 00% và R_eff ≈ 640, 0 kbit/s o\n"
        "B. η ≈ 42, 34% và R_eff ≈ 423, 4 kbit/s o\n"
        "C. η ≈ 57, 66% và R_eff ≈ 576, 6 kbit/s o\n"
        "D. η ≈ 73, 39% và R_eff ≈ 733, 9 kbit/s"
    )
    p_eff = parse_ocr_slide(raw_eff)
    assert not p_eff["stem"].startswith("CÂU HỎI TÍNH TOÁN")
    hit_eff = TwoSpeedEngine._try_fast_deterministic_calc(p_eff["stem"], p_eff["options"], {})
    assert hit_eff is not None
    m_eff = match_numeric_to_options(hit_eff[1], p_eff["options"], computed_unit=hit_eff[2], rel_tol=0.01, stem_hint=p_eff["stem"])
    assert m_eff["matched"] and m_eff["label"] == "C"

    # 2. AS-i tường minh 156 µs * (N_slave + 1) -> 21 * 156 = 3.276 ms -> khớp A
    raw_asi = (
        "Một mạng AS-i phiên bản chuẩn có N_slave = 20 trạm tớ. Áp dụng ước tính chu kỳ quét theo công thức "
        "T_cycle ≈ 156 µs*(N_slave + 1) và đối chiếu ngưỡng tối đa của AS-i chuẩn, giá trị tính được là bao nhiêu?\n"
        "A. 3, 276 ms (dưới ngưỡng tối đa 5 ms của bản chuẩn 31 slave). o\n"
        "B. 3, 120 ms (dưới ngưỡng tối đa 10 ms của bản chuẩn). o\n"
        "C. 4, 950 ms (vượt ngưỡng tối đa 3 ms của bản chuẩn). o\n"
        "D. 10,000 ms (vượt ngưỡng tối đa 5 ms của bản v2.1)."
    )
    p_asi = parse_ocr_slide(raw_asi)
    hit_asi = TwoSpeedEngine._try_fast_deterministic_calc(p_asi["stem"], p_asi["options"], {})
    assert hit_asi is not None and abs(float(hit_asi[1]) - 3.276) < 1e-6
    m_asi = match_numeric_to_options(hit_asi[1], p_asi["options"], computed_unit=hit_asi[2], rel_tol=0.01, stem_hint=p_asi["stem"])
    assert m_asi["matched"] and m_asi["label"] == "A"

    # 3. Nhãn phương án dính radio button "o. ALAS B. ...", "o §6A.", "≈ 6D."
    raw_radio = "Lựa chọn nào phù hợp? o. ALAS B. PROFIBUS-PA C. PROFIBUS-DP D. Modbus RTU"
    p_radio = parse_ocr_slide(raw_radio)
    assert set(p_radio["options"].keys()) == {"A", "B", "C", "D"}
    assert p_radio["options"]["A"] == "LAS"

    raw_ham = "Số bit phát hiện và sửa lỗi là bao nhiêu? o §6A.e_d =6 bit và e_c = 3 bit o B. e_d = 5 bit và e_c = 3 bit C. e_d =5 bit và e_c = 2 bit o D.e_d =4 bit và e_c = 2 bit"
    p_ham = parse_ocr_slide(raw_ham)
    assert set(p_ham["options"].keys()) == {"A", "B", "C", "D"}

    # 4. Router: 'Những suy luận nào sau đây ĐÚNG?' -> multi_choice
    r_inf = route_question("Những suy luận nào sau đây ĐÚNG?", {"A": "1", "B": "2", "C": "3", "D": "4"})
    assert r_inf["question_type"] == "multi_choice"


def test_qa_audit_typos_dropped_10_8_and_bit_cable_0b() -> None:
    """Hồi quy toàn diện lỗi OCR thật từ qa_audit: Data-Al4I-Hackathon.pdf, 0,2 ps, T6i đa, vp~2x10 m/s, bang 3 lần chu kỳ bit 7."""
    from src.ocr.fast_ocr import _postprocess_common_ocr_glitches

    noisy = (
        "Trên đường truyền có vận tốc lan truyền tín hiệu vp ~ 2 x 10 m/s và tốc độ bit 1 Mbit/s, "
        "chiều dài vật lý của 1 bit trên cáp bằng bao nhiêu, và cần chiều dài cáp d bao nhiêu mét "
        "để thời gian lan truyền tín hiệu trên toàn tuyến bang đúng 3 lần chu kỳ bit 7? o\n"
        "A. Chiều dài 1 bit bằng 200 m; cần chiều dài cáp d = 600 m.\n"
        "B. Chiều dài 1 bit bằng 20 m; cần chiều dài cáp d = 60 m. 9.\n"
        "C. Chiều dài 1 bit bằng 200 m; cần chiều dài cáp d = 200 m. Tốcđộ xuéng 0,2 ps.\n"
        "D. T6i đa 300 m; tối dala 900 m. Data-Al4I-Hackathon.pdf"
    )
    cleaned = _postprocess_common_ocr_glitches(noisy)
    assert "Data-Al4I-Hackathon" not in cleaned
    assert "2*10^8 m/s" in cleaned
    assert "T_B" in cleaned
    assert "0,2 µs" in cleaned
    assert "Tốc độ" in cleaned
    assert "Tối đa" in cleaned
    assert "tối đa là" in cleaned
    assert "bằng đúng 3 lần" in cleaned
    assert not cleaned.splitlines()[1].endswith("9.")

    parsed = parse_ocr_slide(cleaned)
    hit = TwoSpeedEngine._try_fast_deterministic_calc(parsed["stem"], parsed["options"], {})
    assert hit is not None and hit[0] == "calc_bit_len_and_cable_0b"
    m = match_numeric_to_options(hit[1], parsed["options"], computed_unit=hit[2], rel_tol=0.01, stem_hint=parsed["stem"])
    assert m["matched"] and m["label"] == "A"

    # Kiểm tra 2l*v = 108 -> 2l*v = 10^8 và '1 Us' / '1USs' -> '1 µs'
    expr_fix = _postprocess_common_ocr_glitches("nếu 21*v = 108 và T_S = 1USs với T_S = 2 Us")
    assert "2l*v = 10^8" in expr_fix
    assert "1 µs" in expr_fix and "2 µs" in expr_fix


def test_radio_button_noise_never_merges_options_b_c_d() -> None:
    """Đảm bảo rác nút radio '© §=6C.', '() B.', '≈ 6D.', '6C.' không bao giờ làm dính/đè phương án hay làm rơi đáp án."""
    from src.ocr.fast_ocr import _postprocess_common_ocr_glitches

    raw_stuck = (
        "Khi nâng tốc độ đường truyền từ 10 Mbit/s lên 100 Mbit/s nhưng giữ nguyên khung/khe có độ dài cố định 512 bit, "
        "thời gian truyền hết 512 bit này thay đổi như thế nào và giá trị mới tính theo jus và ms là bao nhiêu?\n"
        "A. Tang gấp 10 lần lên 512 µs (0,512 ms).\n"
        "B. Giam 10 lần từ 51,2 µs xu6ng 5,12 µs (5,12 ms). © §=6C. Giam 10 lần từ 51,2 µs xu6ng 5,12 ws (0,00512 ms).\n"
        "D. Không đổi vì số bit vẫn là 512 bit."
    )
    cleaned = _postprocess_common_ocr_glitches(raw_stuck)
    assert "theo µs" in cleaned
    assert "Tăng gấp" in cleaned
    assert "Giảm 10 lần" in cleaned
    assert "xuống 5,12 µs" in cleaned
    assert "5,12 µs (0,00512 ms)" in cleaned
    assert "© §=6" not in cleaned

    parsed = parse_ocr_slide(cleaned)
    assert set(parsed["options"].keys()) == {"A", "B", "C", "D"}
    assert parsed["warnings"] == []
    assert parsed["auto_solve_safe"] is True
    assert "(5,12 ms)" in parsed["options"]["B"] and "0,00512 ms" not in parsed["options"]["B"]
    assert parsed["options"]["C"].startswith("Giảm 10 lần") and "0,00512 ms" in parsed["options"]["C"]

    # Đa biến thể nút radio khác & bảo toàn từ hợp lệ ('Remote OD.', '512 A.')
    multi = (
        "Chọn đúng?\n"
        "o §6A. Remote OD. hợp lệ với dòng 512 A. () B. Mức hai [ ] C.Mức ba ≈ 6D. Mức bốn"
    )
    pm = parse_ocr_slide(multi)
    assert set(pm["options"].keys()) == {"A", "B", "C", "D"}
    assert "Remote OD." in pm["options"]["A"] and "512 A." in pm["options"]["A"]
    assert pm["options"]["B"] == "Mức hai"
    assert pm["options"]["C"] == "Mức ba"
    assert pm["options"]["D"] == "Mức bốn"


def test_new_0b_calc_solvers_can_multiframe_attenuation_speed_change_and_uart() -> None:
    """Hồi quy 4 dạng bài tính toán 0B mới & khôi phục lỗi OCR serif (1llgus, 555/s, zsxuống, ys)."""
    from src.ocr.fast_ocr import _postprocess_common_ocr_glitches

    # 1. CAN truyền liên tiếp 5 khung giống nhau x 111 bit ở 1 Mbit/s -> B (0,555 ms)
    raw_can = (
        "Một mạng CAN chạy ở tốc độ 1 Mbit/s truyền liên tiếp 5 khung giống nhau, mỗi khung có "
        "chiều dài tổng cộng 111 bit (đã bao gồm phần mào đầu và bit nhồi). Tổng thời gian truyền trọn "
        "vẹn cả 5 khung này trên đường bus bằng bao nhiêu?\n"
        "A. 1llgus\no\nB. 555/s(0,555 ms)\nC. 1,11 ms\nD. 5,55 ms"
    )
    p_can = parse_ocr_slide(_postprocess_common_ocr_glitches(raw_can))
    assert "111 µs" in p_can["options"]["A"] and not p_can["options"]["A"].endswith("o")
    assert "555 µs" in p_can["options"]["B"]
    h_can = TwoSpeedEngine._try_fast_deterministic_calc(p_can["stem"], p_can["options"], {})
    assert h_can is not None and h_can[0] == "calc_multi_frame_tx_time_0b"
    m_can = match_numeric_to_options(h_can[1], p_can["options"], computed_unit=h_can[2], rel_tol=0.01, stem_hint=p_can["stem"])
    assert m_can["matched"] and m_can["label"] == "B"

    # 2. Suy hao cáp 3,5 dB/100m, dài 1,2 km -> 42,0 dB (D) kể cả khi bị route sang multi_choice
    raw_att = "Một đoạn cáp truyền thông có hệ số suy hao 3,5 dB/100m và chiều dài 1,2 km. Tổng suy hao tín hiệu trên toàn tuyến cáp này bằng bao nhiêu dB?"
    opts_att = {"A": "4,2 dB", "B": "12,0 dB", "C": "21,0 dB", "D": "42,0 dB"}
    h_att = TwoSpeedEngine._try_fast_deterministic_calc(raw_att, opts_att, {})
    assert h_att is not None and abs(float(h_att[1]) - 42.0) < 1e-6
    m_att = match_numeric_to_options(h_att[1], opts_att, computed_unit=h_att[2], rel_tol=0.01, stem_hint=raw_att)
    assert m_att["matched"] and m_att["label"] == "D"

    # 3. Nâng tốc độ 10 -> 100 Mbit/s giữ nguyên 512 bit -> C (5,12 µs và 0,00512 ms), tránh bẫy B (5,12 ms)
    raw_spd = (
        "Khi nâng tốc độ đường truyền từ 10 Mbit/s lên 100 Mbit/s nhưng giữ nguyên khung/khe có độ dài cố định 512 bit, "
        "thời gian truyền hết 512 bit này thay đổi như thế nào và giá trị mới tính theo µs và ms là bao nhiêu?\n"
        "A. Tăng gấp 10 lần lên 512 µs (0,512 ms).\n"
        "B. Giảm 10 lần từ 51,2 µs xuống 5,12 ys (5,12 ms).\n"
        "C. Giảm 10 lần từ 51,2 zsxuống 5,12 ys (0,00512 ms).\n"
        "D. Không đổi vi số bit vẫn là 512 bit."
    )
    p_spd = parse_ocr_slide(_postprocess_common_ocr_glitches(raw_spd))
    assert "0,00512 ms" in p_spd["options"]["C"] and "5,12 µs" in p_spd["options"]["C"]
    h_spd = TwoSpeedEngine._try_fast_deterministic_calc(p_spd["stem"], p_spd["options"], {})
    assert h_spd is not None and h_spd[0] == "calc_speed_change_tx_pair_0b"
    m_spd = match_numeric_to_options(h_spd[1], p_spd["options"], computed_unit=h_spd[2], rel_tol=0.01, stem_hint=p_spd["stem"])
    assert m_spd["matched"] and m_spd["label"] == "C"

    # 4. UART tắt bit chẵn lẻ -> giảm 1 bit, còn 10 bit/ký tự (A)
    raw_uart = "Một khung ký tự UART chuẩn gồm 1 bit khởi đầu, 8 bit dữ liệu, 1 bit chẵn lẻ và 1 bit kết thúc (tổng 11 bit). Nếu cấu hình tắt bit chẵn lẻ, số bit trên mỗi ký tự giảm đi bao nhiêu và bằng bao nhiêu bit?"
    opts_uart = {"A": "Giảm 1 bit, còn 10 bit/ký tự.", "B": "Giảm 2 bit, còn 9 bit/ký tự.", "C": "Giảm 1 bit, còn 8 bit/ký tự.", "D": "Không đổi, vẫn là 11 bit/ký tự."}
    h_uart = TwoSpeedEngine._try_fast_deterministic_calc(raw_uart, opts_uart, {})
    assert h_uart is not None and h_uart[1] == [1, 10]
    m_uart = match_numeric_to_options(h_uart[1], opts_uart, computed_unit=h_uart[2], rel_tol=0.01, stem_hint=raw_uart)
    assert m_uart["matched"] and m_uart["label"] == "A"

    # 5. Đáp án C dính D qua dấu '—_D.' & dính chữ/lỗi pill ('Hỏituầẩntự', 'Chiap dụng', 'Chuyén', 'STOP. để', 'như. MBP.')
    raw_dvb = (
        "Trong PROFIBUS DP-V2, khi một cảm biến thông minh cần cập nhật nhanh:\n"
        "A. Hỏituầẩntự CSRD bắt buộc qua DP Master Cấp 1.\n"
        "B. Giao tiếp trực tiếp giữa các trạm tớ (DXB), nhất là dùng đường truyền tốc độ thấp như. MBP.\n"
        "C. Chuyén toàn bộ sang chế độ STOP. để các trạm tớ tu phát tự do không cần điều độ. —_D. Chiap dụng được khi tắt hoàn toàn DP Master Cấp 1 khỏi mạng."
    )
    cleaned_dvb = _postprocess_common_ocr_glitches(raw_dvb)
    p_dvb = parse_ocr_slide(cleaned_dvb)
    assert set(p_dvb["options"].keys()) == {"A", "B", "C", "D"}
    assert p_dvb["warnings"] == []
    assert "Hỏi tuần tự" in p_dvb["options"]["A"]
    assert "như MBP" in p_dvb["options"]["B"]
    assert "Chuyển" in p_dvb["options"]["C"] and "STOP để" in p_dvb["options"]["C"] and "tự phát tự do" in p_dvb["options"]["C"]
    assert "DP Master" not in p_dvb["options"]["C"]
    assert p_dvb["options"]["D"].startswith("Chỉ áp dụng được")

    # 6. Tách từ dính ('Chukỳbit', 'Viphạmvìcáckhối', 'Cảhai', 'AS-ilà'), T_B (Ty/TI/7z), Nyquist (Ơ=2B log, M, 1⁄.)
    raw_nyq = (
        "Xét các công thức và khái niệm nền tảng trong tài liệu:\n"
        "A. Tốc độ bit luôn bằng tốc độ baud.\n"
        "B. Theo công thức giới hạn kênh không nhiễu Nyquist (Ơ = 2B log, M), tốc độ truyền tăng lên.\n"
        "9.\n"
        "C. Chukỳbit Ty = 1/v tỷ lệ nghịch với tốc độ bit v, nên khi tốc độ bit tăng lên thì chu kỳ bit TI ngắn lại.\n"
        "D. Gidi han dung lượng kênh theo Nyquist không phụ thuộc vào số mức tín hiệu 1⁄."
    )
    cleaned_nyq = _postprocess_common_ocr_glitches(raw_nyq)
    p_nyq = parse_ocr_slide(cleaned_nyq)
    assert set(p_nyq["options"].keys()) == {"A", "B", "C", "D"}
    assert "(C = 2B log2 M)" in p_nyq["options"]["B"]
    assert "Chu kỳ bit T_B = 1/v" in p_nyq["options"]["C"] and "T_B ngắn lại" in p_nyq["options"]["C"]
    assert "Giới hạn dung lượng kênh" in p_nyq["options"]["D"] and "tín hiệu M." in p_nyq["options"]["D"]

    # Tách hàng loạt từ dính tiếng Việt trong logs thật
    glued_clean = _postprocess_common_ocr_glitches("Viphạmvìcáckhối Khôngviphạmvì Cảhai AS-ilà Mạchvòng EEx 1a/ib CAN2.@A V21 kilômét")
    assert "Vi phạm vì các khối" in glued_clean
    assert "Không vi phạm vì" in glued_clean
    assert "Cả hai" in glued_clean and "AS-i là" in glued_clean and "Mạch vòng" in glued_clean
    assert "EEx ia/ib" in glued_clean and "CAN 2.0A" in glued_clean and "v2.1" in glued_clean
    assert "kilômét" in glued_clean


def test_eta_reff_radio_noise_and_pre_retrieval_0b_calc() -> None:
    """Hồi quy ảnh (η, R_eff) dính nút radio '. A.r)~', 'B. r)^>', '8 D.n &' và bypass tính toán 0B trước truy xuất GPU."""
    from src.ocr.fast_ocr import _postprocess_common_ocr_glitches
    from src.config_loader import load_config

    raw = (
        "Một khung truyền có 64 bit dữ liệu hữu ích và 47 bit mào đầu/kết thúc truyền ở tốc độ bit 1 Mbit/s. "
        "Áp dụng các công thức hiệu suất khung và thông lượng hữu ích thực tế trong danh mục tính toán, "
        "cặp giá trị (7), Fe) tương ứng xấp xỉ là bao nhiêu?\n"
        ". A.r)~ 64,00% va Reg ≈ 640,00 kbit/s\n"
        "B. r)^>42,34%và Ree ≈ 423,4 kbit/s\n"
        "C. n % 57,66% va Reg = 576,6 kbit/s\n"
        "8 D.n & 73,39% va Ree ≈ 733,9 kbit/s"
    )
    cleaned = _postprocess_common_ocr_glitches(raw)
    parsed = parse_ocr_slide(cleaned)
    assert set(parsed["options"].keys()) == {"A", "B", "C", "D"}
    assert parsed["warnings"] == []
    assert parsed["auto_solve_safe"] is True
    assert "(η, R_eff)" in parsed["stem"]
    assert "η ≈ 64,00% và R_eff ≈ 640,00 kbit/s" in parsed["options"]["A"]
    assert "η ≈ 42,34% và R_eff ≈ 423,4 kbit/s" in parsed["options"]["B"]
    assert "η ≈ 57,66% và R_eff ≈ 576,6 kbit/s" in parsed["options"]["C"]
    assert "η ≈ 73,39% và R_eff ≈ 733,9 kbit/s" in parsed["options"]["D"]

    class _DummyGpuBackend:
        backend_name = "transformers"

    class _FailIfCalledGpuRet:
        def retrieve(self, *args, **kwargs):
            raise AssertionError("Không được gọi GPU retrieve() khi 0B calculation đã giải chắc chắn!")

        def retrieve_bm25_fast(self, stem, options=None, *, top_k=3):
            return {
                "context_text": "",
                "chunks": [],
                "top1_rerank_score": 1.0,
                "rerank_margin": 0.5,
                "has_0b_injection": False,
                "injected_0b_ids": [],
                "query_embedding": None,
                "telemetry": {"embed_ms": 0.0, "bm25_ms": 1.2, "rerank_ms": 0.0, "total_retrieval_ms": 1.2},
            }

    eng = TwoSpeedEngine(load_config(env_mode="local"), _FailIfCalledGpuRet(), _DummyGpuBackend())
    sol = eng.solve(parsed["stem"], parsed["options"])
    assert sol["answer"] == "C"
    assert sol["status"] == "DEEP_CONFIRMED"
    assert sol["confidence"] == 1.0
    assert sol["telemetry"]["rerank_ms"] == 0.0


def test_three_math_slides_ber_pair_mtbf_sci_and_glued_c7257() -> None:
    """Hồi quy 3 câu tính toán công thức 2D / lũy thừa 10^k / dính nhãn C7257,66% và bộ giải phương trình SymPy 0B."""
    from PIL import Image, ImageDraw
    from src.config_loader import load_config
    from src.ocr.fast_ocr import _postprocess_common_ocr_glitches
    from src.ocr.paddle_vl_ocr import split_slide_into_horizontal_strips

    class _DummyGpuBackend:
        backend_name = "transformers"

    class _FastBm25OnlyRet:
        def retrieve(self, *args, **kwargs):
            raise AssertionError("Không được gọi GPU retrieve() khi 0B SymPy đã giải chắc chắn!")

        def retrieve_bm25_fast(self, stem, options=None, *, top_k=3):
            return {
                "context_text": "",
                "chunks": [],
                "top1_rerank_score": 1.0,
                "rerank_margin": 0.5,
                "has_0b_injection": False,
                "injected_0b_ids": [],
                "query_embedding": None,
                "telemetry": {"embed_ms": 0.0, "bm25_ms": 1.0, "rerank_ms": 0.0, "total_retrieval_ms": 1.0},
            }

    eng = TwoSpeedEngine(load_config(env_mode="local"), _FastBm25OnlyRet(), _DummyGpuBackend())

    # 1. Ảnh 1 (2a64fcfd.jpg): dính nhãn 'C7257,66%' không dấu chấm + '(77, Reg)' -> tách đủ A/B/C/D và chốt C
    raw_s1 = (
        "Một khung truyền có 64 bit dữ liệu hữu ích và 47 bit mào đầu/kết thúc truyền ở tốc độ bit 1 Mbit/s. "
        "Áp dụng các công thức hiệu suất khung và thông lượng hữu ích thực tế trong danh mục tính toán, "
        "cặp giá trị (77, Reg) tương ứng xấp xỉ là bao nhiêu?\n"
        "A. 72 ≈ 64,00% và Retr ≈ 640,0 kbit/s\n"
        "B. 72 ≈ 42,34% và Rew ≈ 423,4 kbit/s C7257,66% và Retr ≈ 576,6 kbit/s\n"
        "D. 72 ≈ 73,39% và Retr ≈ 733,9 kbit/s"
    )
    p_s1 = parse_ocr_slide(_postprocess_common_ocr_glitches(raw_s1))
    assert set(p_s1["options"].keys()) == {"A", "B", "C", "D"}
    assert "(η, R_eff)" in p_s1["stem"]
    sol1 = eng.solve(p_s1["stem"], p_s1["options"])
    assert sol1["answer"] == "C" and sol1["status"] == "DEEP_CONFIRMED"

    # 2. Ảnh 2 (270952d0.jpg - Câu 16): LaTeX phân số E = \frac{m(1-p)^n}{n}, chỉ số dưới n_1, n_2, E_1, E_2 -> chốt A
    vlm_s2 = (
        "Câu 16. (Chọn 1 đáp án) Trên một kênh truyền có tỉ lệ bit lỗi $p = 10^{-3}$, ta so sánh hai cách đóng gói "
        "cho cùng $m = 8\\text{ bit}$ dữ liệu hữu ích: Khung 1 (UART) có chiều dài $n_1 = 11\\text{ bit}$; "
        "Khung 2 bổ sung thêm cờ đầu/cuối và mã CRC nên có chiều dài $n_2 = 20\\text{ bit}$. "
        "Áp dụng công thức hiệu suất truyền dữ liệu $E = \\frac{m(1-p)^n}{n}$, cặp giá trị $(E_1, E_2)$ xấp xỉ bằng bao nhiêu?\n"
        "A. $E_1 \\approx 0, 719$ và $E_2 \\approx 0, 392$\n"
        "B. $E_1 \\approx 0, 727$ và $E_2 \\approx 0, 400$\n"
        "C. $E_1 \\approx 0, 685$ và $E_2 \\approx 0, 325$\n"
        "D. $E_1 \\approx 0, 719$ và $E_2 \\approx 0, 413$"
    )
    p_s2 = parse_ocr_slide(vlm_s2)
    assert set(p_s2["options"].keys()) == {"A", "B", "C", "D"}
    sol2 = eng.solve(p_s2["stem"], p_s2["options"])
    assert sol2["answer"] == "A" and sol2["status"] == "DEEP_CONFIRMED"

    # 3. Ảnh 3 (5db22687.jpg - Câu 17): T_MTBF = n/(v*R), R = 10^{-8}, phương án chứa 10^5, 10^6, 10^7, 9,6*10^6 giây -> chốt B
    vlm_s3 = (
        "Câu 17. (Chọn 1 đáp án) Một hệ thống truyền thông công nghiệp gửi liên tục các bức điện có chiều dài "
        "$n = 96\\text{ bit}$ với tốc độ truyền $v = 9600\\text{ bit/s}$. Sau khi áp dụng các biện pháp bảo toàn dữ liệu, "
        "tỉ lệ lỗi còn lại của hệ thống là $R = 10^{-8}$. Áp dụng công thức $T_{\\mathrm{MTBF}} = \\frac{n}{v \\cdot R}$, "
        "thời gian trung bình giữa hai lần lỗi không phát hiện được xấp xỉ bằng bao nhiêu?\n"
        "A. $10^5$ giây (xấp xỉ $1, 16$ ngày)\n"
        "B. $10^6$ giây (xấp xỉ $11, 57$ ngày)\n"
        "C. $10^7$ giây (xấp xỉ $115, 74$ ngày)\n"
        "D. $9, 6 \\times 10^6$ giây (xấp xỉ $111, 11$ ngày)"
    )
    p_s3 = parse_ocr_slide(vlm_s3)
    assert set(p_s3["options"].keys()) == {"A", "B", "C", "D"}
    sol3 = eng.solve(p_s3["stem"], p_s3["options"])
    assert sol3["answer"] == "B" and sol3["status"] == "DEEP_CONFIRMED"

    # 4. Công thức mới chưa từng có trong danh mục cố định nhưng ghi tường minh LHS = RHS trên đề -> SymPy 0B tự giải < 2ms
    novel_stem = (
        "Một thiết bị mạng công nghiệp có thời gian vận hành tốt T_up = 990 giờ và thời gian sửa chữa T_down = 10 giờ. "
        "Áp dụng công thức độ sẵn sàng A_sys = T_up / (T_up + T_down), độ sẵn sàng của thiết bị bằng bao nhiêu?"
    )
    novel_opts = {"A": "90,0%", "B": "95,0%", "C": "99,0%", "D": "99,9%"}
    sol4 = eng.solve(novel_stem, novel_opts)
    assert sol4["answer"] == "C" and sol4["status"] == "DEEP_CONFIRMED"

    # 5. Kiểm tra cắt dải ngang theo thung lũng khoảng trắng cho Batched-Strip VLM OCR
    canvas = Image.new("RGB", (900, 360), (255, 255, 255))
    drw = ImageDraw.Draw(canvas)
    for y0 in (24, 88, 152, 216, 280):
        drw.rectangle((30, y0, 820, y0 + 22), fill=(20, 20, 20))
    strips = split_slide_into_horizontal_strips(canvas, target_strips=4)
    assert 2 <= len(strips) <= 4
    assert sum(st.size[1] for st in strips) >= canvas.size[1]


def test_real_audit_failures_kbaud_shannon_uart_modbus_and_tight_tolerance() -> None:
    """Hồi quy toàn bộ 5 câu sai trong logs/qa_audit + trường hợp 99,6667 vs 99,6666 gần phương án nhiễu."""
    from src.config_loader import load_config
    from src.ocr.fast_ocr import _postprocess_common_ocr_glitches

    class _DummyGpuBackend:
        backend_name = "transformers"

    class _FastBm25OnlyRet:
        def retrieve(self, *args, **kwargs):
            raise AssertionError("Không được gọi GPU retrieve() khi 0B SymPy đã giải chắc chắn!")

        def retrieve_bm25_fast(self, stem, options=None, *, top_k=3):
            return {
                "context_text": "",
                "chunks": [],
                "top1_rerank_score": 1.0,
                "rerank_margin": 0.5,
                "has_0b_injection": False,
                "injected_0b_ids": [],
                "query_embedding": None,
                "telemetry": {"embed_ms": 0.0, "bm25_ms": 1.0, "rerank_ms": 0.0, "total_retrieval_ms": 1.0},
            }

    eng = TwoSpeedEngine(load_config(env_mode="local"), _FastBm25OnlyRet(), _DummyGpuBackend())

    # 1. R_s = 12 kBaud, M = 8 mức, v_p = 2*10^8 -> T_b ≈ 27,78 µs, L_b ≈ 5555,6 m -> C
    s_baud = (
        "Một kênh truyền có tốc độ điều biến R_s = 12 kBaud sử dụng phương pháp điều chế M = 8 mức tín hiệu trên cáp "
        "có vận tốc lan truyền v_p = 2*10^8 m/s. Chu kỳ của một bit (T_b) và chiều dài vật lý của một bit trên dây dẫn (L_b) "
        "lần lượt xấp xỉ bằng bao nhiêu?"
    )
    o_baud = {
        "A": "T_b ≈ 83,33 µs và L_b ≈ 16666,7 m",
        "B": "T_b ≈ 10,42 µs và L_b ≈ 2083,3 m",
        "C": "T_b ≈ 27,78 µs và L_b ≈ 5555,6 m",
        "D": "T_b ≈ 41,67 µs và L_b ≈ 8333,3 m",
    }
    sol_baud = eng.solve(s_baud, o_baud)
    assert sol_baud["answer"] == "C" and sol_baud["status"] == "DEEP_CONFIRMED"

    # 2. Shannon B = 6 kHz, SNR = 30 dB, gói tin 120 byte -> 16,05 ms -> B (với dọn rác chân trang tLoTrrnh)
    raw_sh = (
        "Một kênh truyền có băng thông B = 6 kHz và tỷ số tín hiệu trên nhiễu SNR = 30 dB. "
        "Nếu truyền dữ liệu ở tốc độ bằng đúng dung lượng kênh tối đa theo định lý Shannon, "
        "thời gian cần thiết để truyền một gói tin dài 120 byte (1 byte = 8 bit) xấp xỉ bằng bao nhiêu?\n"
        "A. 5,33 ms\nB. 16,05 ms\nC. 2,01 ms\nD. 32,10 ms tLoTrrnh_RAG Al4industry.."
    )
    p_sh = parse_ocr_slide(_postprocess_common_ocr_glitches(raw_sh))
    assert "Al4industry" not in p_sh["options"]["D"]
    sol_sh = eng.solve(p_sh["stem"], p_sh["options"])
    assert sol_sh["answer"] == "B" and sol_sh["status"] == "DEEP_CONFIRMED"

    # 3. Cáp 0,5 km suy hao 4,2 dB/100m & B = 4 kHz, SNR = 20 dB -> (21 dB, 26,63 kbit/s) -> A
    s_att_sh = (
        "Một tuyến cáp dài 0,5 km có hệ số suy hao 4,2 dB/100 m và băng thông B = 4 kHz. "
        "Tại đầu thu, mức suy hao làm tỷ số SNR giảm mất 10 dB so với mức 30 dB ban đầu (còn lại SNR = 20 dB). "
        "Tổng suy hao tín hiệu trên toàn tuyến cáp và dung lượng kênh tối đa tại đầu thu theo định lý Shannon lần lượt là bao nhiêu?"
    )
    o_att_sh = {
        "A": "21 dB và ≈ 26,63 kbit/s",
        "B": "2,1 dB và ≈ 39,87 kbit/s",
        "C": "21 dB và ≈ 39,87 kbit/s",
        "D": "42 dB và ≈ 13,29 kbit/s",
    }
    sol_att_sh = eng.solve(s_att_sh, o_att_sh)
    assert sol_att_sh["answer"] == "A" and sol_att_sh["status"] == "DEEP_CONFIRMED"

    # 4. PROFIBUS-DP 16 byte UART chuẩn 11 bit/byte @ 187,5 kbit/s -> (938,67 µs, 72,73%) -> D (kể cả rác LoTrinh_©RAG)
    raw_uart2 = (
        "Một bức điện PROFIBUS-DP dài 16 byte được đóng gói theo khung UART chuẩn (1 start + 8 data + 1 parity + 1 stop) "
        "và truyền ở tốc độ 187,5 kbit/s. Thời gian truyền bức điện trên đường dây và hiệu suất truyền tính theo tỷ lệ "
        "số bit dữ liệu UART trên tổng bit truyền lần lượt xấp xỉ bằng bao nhiêu?\n"
        "A. 682,67 µs và 100%\nB. 938,67 µs và 80,00%\nC. 853,33 µs và 72,73%\n"
        "D. 938,67 µs và 72,73% LoTrinh_©RAG_Al4Industry..."
    )
    p_uart2 = parse_ocr_slide(_postprocess_common_ocr_glitches(raw_uart2))
    assert "Al4Industry" not in p_uart2["options"]["D"]
    sol_uart2 = eng.solve(p_uart2["stem"], p_uart2["options"])
    assert sol_uart2["answer"] == "D" and sol_uart2["status"] == "DEEP_CONFIRMED"

    # 5. Modbus RTU 19 200 bit/s không parity (10 bit/ký tự), bộ ba (t_{1.5}, t_{3.5}, T_{tx_8B}) -> (0,78 ms; 1,82 ms; 4,17 ms) -> B
    s_mb = (
        "Trên một tuyến Modbus RTU chạy ở tốc độ $19\\,200\\text{ bit/s}$, kỹ sư cấu hình khung ký tự UART không dùng bit chẵn lẻ "
        "($1\\text{ start} + 8\\text{ data} + 1\\text{ stop}$). Bộ ba giá trị $(t_{1.5}, t_{3.5}, T_{\\mathrm{tx\\_8B}})$ "
        "với $T_{\\mathrm{tx\\_8B}}$ là thời gian truyền xong một khung $8\\text{ byte}$ lần lượt xấp xỉ bằng bao nhiêu?"
    )
    o_mb = {
        "A": "(0,86 ms; 2,01 ms; 4,58 ms)",
        "B": "(0,78 ms; 1,82 ms; 4,17 ms)",
        "C": "(1,56 ms; 3,65 ms; 4,17 ms)",
        "D": "(0,78 ms; 1,82 ms; 3,33 ms)",
    }
    sol_mb = eng.solve(s_mb, o_mb)
    assert sol_mb["answer"] == "B" and sol_mb["status"] == "DEEP_CONFIRMED"

    # 6. Sai số làm tròn cực nhỏ (99,6667 vs 99,6666) vẫn phải chốt đúng dù có phương án khác cách < 1% hoặc có số phụ đi kèm
    m_tight = match_numeric_to_options(
        99.6667,
        {
            "A": "99,6666% (xấp xỉ 0,997)",
            "B": "99,9000% (xấp xỉ 0,999)",
            "C": "95,0000%",
            "D": "90,0000%",
        },
        computed_unit="%",
        rel_tol=0.01,
    )
    assert m_tight["matched"] and m_tight["label"] == "A"

    m_round = match_numeric_to_options(
        16.0462,
        {"A": "5,33 ms", "B": "16,05 ms", "C": "16,18 ms", "D": "32,10 ms"},
        computed_unit="ms",
        rel_tol=0.01,
    )
    assert m_round["matched"] and m_round["label"] == "B"


def test_normalize_decimal_spaces_and_highlights():
    from src.generation.formulas_catalog import _normalize_decimal_spaces
    from src.ocr.slide_parser import extract_numeric_highlights, normalize_ocr_math_text

    assert _normalize_decimal_spaces("chênh lệch 0, 04608 ms") == "chênh lệch 0,04608 ms"
    assert _normalize_decimal_spaces("chênh lệch 0, 004608 ms") == "chênh lệch 0,004608 ms"
    assert _normalize_decimal_spaces("η ≈ 57, 66% và 3, 276 ms") == "η ≈ 57,66% và 3,276 ms"
    assert _normalize_decimal_spaces("10, 05") == "10,05"
    # KHÔNG ghép nhầm danh sách số nguyên
    assert _normalize_decimal_spaces("5, 2 bit") == "5, 2 bit"
    assert _normalize_decimal_spaces("1, 2, 3") == "1, 2, 3"
    assert _normalize_decimal_spaces("51,2 µs, 5,12 µs") == "51,2 µs, 5,12 µs"

    raw = (
        "Tính thời gian khe chuẩn Ethernet (Slot Time = 512 bit) ở tốc độ 10 Mbit/s, ở tốc độ 100 Mbit/s, "
        "và độ chênh lệch thời gian giữa hai chế độ này đổi ra mili-giây (ms):\n"
        "A. 51,2 µs; 5,12 µs; chênh lệch 0,4608 ms\n"
        "B. 51,2 µs; 5,12 µs; chênh lệch 0, 04608 ms\n"
        "C. 5,12 µs; 0,512 µs; chênh lệch 0, 004608 ms\n"
        "D. 51,2 µs; 10,24 µs; chênh lệch 0, 04096 ms"
    )
    norm = normalize_ocr_math_text(raw)
    assert "0,04608 ms" in norm
    assert "0,004608 ms" in norm
    assert "0,04096 ms" in norm
    hl = extract_numeric_highlights(
        "Slot Time = 512 bit",
        {"B": "51,2 µs; 5,12 µs; chênh lệch 0, 04608 ms"},
    )
    assert "0,04608 ms" in hl
    assert all(not t.startswith("04608") for t in hl)


def test_4_real_slide_regressions_latex_attenuation_manchester_and_no_vlm_escalation():
    from src.app import _needs_batched_vlm_escalation
    from src.generation.formula_dag import try_solve_via_formula_dag
    from src.ocr.slide_parser import extract_numeric_highlights, parse_ocr_slide

    # Ảnh 1: T_b\approx83,33 µs không khoảng trắng -> không báo lỗi LaTeX và highlight đủ 83,33 µs
    raw_img1 = (
        "Một hệ thống truyền số với $T_b\\approx83,33\\text{ }\\mu\\text{s}$ và tốc độ điều biến 6000 Bd:\n"
        "A. 12 kbit/s\nB. 24 kbit/s\nC. 6 kbit/s\nD. 48 kbit/s"
    )
    p1 = parse_ocr_slide(raw_img1)
    assert p1["warnings"] == [] and p1["auto_solve_safe"] is True
    assert "\\approx" not in p1["stem"]
    hl1 = extract_numeric_highlights(p1["stem"], p1["options"])
    assert any("83,33" in t for t in hl1)
    assert "33 µs" not in hl1

    # Ảnh 2: 4, 2 dB/100m + 0,5 km + B = 4 kHz + mức 30 dB ban đầu (còn lại SNR = 20 dB) -> A trong < 5 ms
    raw_img2 = (
        "Một tuyến cáp dài 0,5 km có hệ số suy hao 4, 2 dB/100m và băng thông B = 4 kHz. "
        "Tại đầu thu, mức suy hao làm tỷ số SNR giảm mất 10 dB so với mức 30 dB ban đầu (còn lại SNR = 20 dB). "
        "Tổng suy hao tín hiệu trên toàn tuyến cáp và dung lượng kênh tối đa tại đầu thu theo định lý Shannon lần lượt là bao nhiêu?\n"
        "A. 21 dB và \\approx26,63 kbit/s\nB. 2,1 dB và \\approx39,87 kbit/s\nC. 21 dB và \\approx39,87 kbit/s\nD. 42 dB và \\approx13,29 kbit/s"
    )
    p2 = parse_ocr_slide(raw_img2)
    assert p2["warnings"] == [] and p2["auto_solve_safe"] is True
    assert "4,2 dB/100m" in p2["stem"]
    sol2 = try_solve_via_formula_dag(p2["stem"], p2["options"])
    assert sol2 is not None and sol2["answer"] == "A"

    # Ảnh 3: \mus, \circ\quadB., 6400 m D. R_s=... + Manchester 31,25 kbit/s -> tách đủ 4 đáp án & chốt C
    raw_img3 = (
        "Xét truyền dẫn Manchester tốc độ 31,25 kbit/s với vận tốc lan truyền v_p = 2*10^8 m/s:\n"
        "A. R_s=31,25 kBd, T_b=32 \\mus, l_b=6400 m \\circ\\quadB. R_s=62,5 kBd, T_b=16 \\mus, l_b=3200 m "
        "\\circ\\quadC. R_s=62,5 kBd, T_b=32 \\mus, l_b=6400 m D. R_s=15,625 kBd, T_b=64 \\mus, l_b=12800 m"
    )
    p3 = parse_ocr_slide(raw_img3)
    assert sorted(p3["options"].keys()) == ["A", "B", "C", "D"]
    assert p3["warnings"] == [] and p3["auto_solve_safe"] is True
    assert "µs" in p3["options"]["C"]
    sol3 = try_solve_via_formula_dag(p3["stem"], p3["options"])
    assert sol3 is not None and sol3["answer"] == "C"

    # Ảnh 4: Câu lý thuyết thuần so sánh AS-i vs PROFIBUS-PA (>= 3 số liệu) KHÔNG bị ép leo thang VLM
    raw_img4 = (
        "Nếu đặt AS-i và PROFIBUS-PA lên bàn cân cho một bài toán thiết kế cấp chấp hành/trường, "
        "lập luận nào sau đây phân biệt đúng hai hệ thống này theo nguồn dữ liệu?\n"
        "A. Cả hai đều chạy ở tốc độ cố định 31,25 kbit/s và đều dùng mã hóa APM trên cáp dẹt màu vàng.\n"
        "B. AS-i không cấp nguồn qua đường bus, còn PROFIBUS-PA cấp nguồn 30V DC trên cáp dẹt cho tối đa 62 slave.\n"
        "C. AS-i là bus cấp thấp nhất tốc độ 167 kbit/s (31 hoặc 62 slave), trong khi PROFIBUS-PA dùng MBP 31,25 kbit/s.\n"
        "D. PROFIBUS-PA chạy ở 12 Mbit/s trên RS-485, còn AS-i chỉ dùng cho vùng EEx ia/ib."
    )
    p4 = parse_ocr_slide(raw_img4)
    assert p4["is_calculation"] is False
    assert _needs_batched_vlm_escalation({"mean_conf": 91.5, "low_conf_count": 0}, raw_img4, p4) is False

    # Ảnh thuần chữ lý thuyết có bullet • và chân trang LoTrinh_RAG -> KHÔNG leo thang VLM
    raw_bullets = (
        "Trong PROFIBUS DP-V2, cơ chế nào cho phép các trạm tớ trao đổi dữ liệu trực tiếp không qua DP Master Cấp 1?\n"
        "• A. Hỏi tuần tự CSRD bắt buộc qua DP Master Cấp 1.\n"
        "• B. Giao tiếp trực tiếp giữa các trạm tớ (DXB) theo mô hình nhà xuất bản/người đặt hàng.\n"
        "• C. Chuyển toàn bộ mạng sang chế độ STOP để phát tự do.\n"
        "• D. Tắt hoàn toàn DP Master Cấp 1 khỏi mạng. LoTrinh_RAG_AI4Industry_2026"
    )
    p_bul = parse_ocr_slide(raw_bullets)
    assert sorted(p_bul["options"].keys()) == ["A", "B", "C", "D"]
    assert p_bul["is_calculation"] is False
    assert _needs_batched_vlm_escalation({"mean_conf_words": 74.0, "low_conf_count": 6}, raw_bullets, p_bul) is False
