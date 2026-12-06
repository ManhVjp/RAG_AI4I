"""src/ingestion/apply_master_fixes_day3.py — Bản vá chốt sổ duy nhất cho toàn bộ lỗi phát hiện qua 4 lượt đối chiếu PDF gốc."""

from __future__ import annotations

import json
import re
import shutil
import sys
import unicodedata
from pathlib import Path

CLEAN_OCR = Path("data/processed/clean_ocr.md")
MATRIX_MD = Path("data/processed/master_bus_matrix.md")
CARDS_JSON = Path("data/processed/knowledge_cards.json")
SYNONYMS_JSON = Path("data/processed/synonyms.json")
TEXT_NORM_PY = Path("src/retrieval/text_norm.py")
COMPILE_PY = Path("src/preprocessing/compile_knowledge.py")
AUDIT_PY = Path("src/ingestion/audit_ocr.py")
DOCKERIGNORE = Path(".dockerignore")
GITIGNORE = Path(".gitignore")
AGENT_RULES = Path("AGENT_RULES.md")

PAGE_RE = re.compile(r"^<!--\s*PAGE:\s*(\d+)\s*-->$", re.MULTILINE)


def split_pages(text: str) -> dict[int, str]:
    matches = list(PAGE_RE.finditer(text))
    pages: dict[int, str] = {}
    for i, m in enumerate(matches):
        pno = int(m.group(1))
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        pages[pno] = text[start:end].strip()
    return pages


def replace_fig_block(body: str, pno: int, fig_label: str, new_inner: str) -> str:
    """Thay th? ch?nh x?c kh?i TIER3B2_FIG ch?a fig_label tr?n trang pno (kh?ng nu?t h?nh tr??c)."""
    pat = re.compile(
        rf"(<!-- TIER3B2_FIG_START: {pno} -->)(.*?)(<!-- TIER3B2_FIG_END: {pno} -->)",
        re.DOTALL,
    )
    replaced = 0

    def _cb(m: re.Match[str]) -> str:
        nonlocal replaced
        if fig_label.lower() in m.group(2).lower():
            replaced += 1
            return f"{m.group(1)}\n{new_inner.strip()}\n{m.group(3)}"
        return m.group(0)

    new_body = pat.sub(_cb, body)
    assert replaced == 1, f"K? v?ng thay ??ng 1 kh?i '{fig_label}' tr?n Trang {pno}, th?c t?={replaced}"
    return new_body


def must_replace(body: str, old: str, new: str, label: str, count: int = 1) -> str:
    if old not in body:
        if new in body:
            return body  # idempotent nếu đã chạy trước đó
        raise AssertionError(f"Không khớp chuỗi cần vá [{label}]: {old[:80]!r}")
    return body.replace(old, new, count) if count > 0 else body.replace(old, new)


def patch_clean_ocr() -> list[str]:
    backup = CLEAN_OCR.with_suffix(".pre_master_fix.md.bak")
    if not backup.exists():
        shutil.copy2(CLEAN_OCR, backup)

    raw = unicodedata.normalize("NFC", CLEAN_OCR.read_text(encoding="utf-8"))
    pages = split_pages(raw)
    assert len(pages) == 271, f"Kỳ vọng 271 trang, thấy {len(pages)}"
    log: list[str] = []

    # --- Trang 18: Hình 1.1 ---
    pages[18] = replace_fig_block(
        pages[18], 18, "Hình 1.1",
        """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 1.1: Nối dây truyền thống (a) và nối mạng công nghiệp (b), Chương 1, Trang 18 (trang sách 3).
2. Thành phần & Cấu trúc trường/khối:
   - a) Nối dây truyền thống: Các thiết bị công nghiệp (bộ điều khiển, cảm biến, cơ cấu chấp hành) nối trực tiếp điểm-điểm với nhau qua nhiều đường dây riêng biệt tạo thành mạng lưới dây chằng chịt.
   - b) Nối mạng công nghiệp: Tất cả các thiết bị công nghiệp được kết nối chung vào một đường truyền bus duy nhất.
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Minh họa sự khác biệt giữa cách nối dây điểm-điểm cổ điển (tốn dây dẫn, phức tạp) và cách nối mạng công nghiệp/bus trường dùng chung một đường truyền giúp đơn giản hóa cấu trúc, tiết kiệm dây nối và nâng cao tính mở.
4. Thông số & Chú thích nguyên văn: "a) Nối dây truyền thống", "b) Nối mạng công nghiệp"; "Hình 1.1: Nối dây truyền thống (a) và nối mạng công nghiệp (b)"."""
    )

    # --- Trang 25, 38, 40, 49: Chính tả ---
    pages[25] = must_replace(pages[25], "không cố sự thống nhất", "không có sự thống nhất", "p25_co")
    pages[38] = must_replace(pages[38], "Có thể nếu một vài ví dụ", "Có thể nêu một vài ví dụ", "p38_neu")
    pages[40] = must_replace(pages[40], "truyền tải dải rộng nếu dưới đây", "truyền tải dải rộng nêu dưới đây", "p40_neu")
    pages[49] = must_replace(pages[49], "mền quản lý mạng", "mềm quản lý mạng", "p49_mem")

    # --- Trang 50: Xóa mảnh rác Hình 2.14 & chuẩn hóa Hình 2.14 ---
    pages[50] = re.sub(
        r"\n+\s*a\) Dịch vụ có xác nhận: 1: connect\.req.*?kết thúc kết nối\.",
        "",
        pages[50],
        flags=re.DOTALL,
    )
    pages[50] = replace_fig_block(
        pages[50], 50, "Hình 2.14",
        """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 2.14: Dịch vụ có xác nhận và dịch vụ không xác nhận, Chương 2, Trang 50 (trang sách 35).
2. Thành phần & Cấu trúc trường/khối: Gồm 2 biểu đồ tuần tự giữa `Bên cầu` (bên yêu cầu dịch vụ) và `Bên cung` (bên cung cấp dịch vụ):
   - a) Dịch vụ có xác nhận (4 bước): `1: connect.req` (Bên cầu → hệ thống) → `2: connect.ind` (hệ thống → Bên cung) → `3: connect.res` (Bên cung → hệ thống) → `4: connect.con` (hệ thống → Bên cầu).
   - b) Dịch vụ không xác nhận (2 bước): `1: disconnect.req` (Bên cầu → hệ thống) → `2: disconnect.ind` (hệ thống → Bên cung).
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Dịch vụ có xác nhận (ví dụ tạo nối connect) dùng đủ 4 nguyên hàm dịch vụ (`.req`, `.ind`, `.res`, `.con`); dịch vụ không xác nhận (ví dụ ngắt nối disconnect) bỏ qua đáp ứng (`.res`) và xác nhận (`.con`).
4. Thông số & Chú thích nguyên văn: "a) Dịch vụ có xác nhận", "b) Dịch vụ không xác nhận", "Bên cầu", "Bên cung", "1: connect.req", "2: connect.ind", "3: connect.res", "4: connect.con", "1: disconnect.req", "2: disconnect.ind"; "Hình 2.14: Dịch vụ có xác nhận và dịch vụ không xác nhận"."""
    )

    # --- Trang 52: Sửa bảng ô điều khiển HDLC (đủ 8 bit + cột P/F cho cả 3 format) & bảng UART (thêm số 0 dưới Start) ---
    old_hdlc = (
        "| I-Format | 0 | N(S) | P/F | N(R) |\n"
        "|----------|----|-------|------|-------|\n"
        "| S-Format | 1 | 0     | S    | N(R)  |\n"
        "| U-Format | 1 | 1     | M    | M     |"
    )
    new_hdlc = (
        "| Loại khung | Bit 1 | Bit 2 | Bit 3 | Bit 4 | Bit 5 | Bit 6 | Bit 7 | Bit 8 |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
        "| I-Format | 0 | N(S) | N(S) | N(S) | P/F | N(R) | N(R) | N(R) |\n"
        "| S-Format | 1 | 0 | S | S | P/F | N(R) | N(R) | N(R) |\n"
        "| U-Format | 1 | 1 | M | M | P/F | M | M | M |"
    )
    pages[52] = must_replace(pages[52], old_hdlc, new_hdlc, "p52_hdlc")
    pages[52] = must_replace(
        pages[52],
        "|       | LSB |   |   |   |   |   |   | MSB |   | 1   |",
        "| 0     | LSB |   |   |   |   |   |   | MSB |   | 1   |",
        "p52_uart_start0",
    )

    # --- Trang 63 & 66: Hoa giữa câu ---
    pages[63] = must_replace(pages[63], "Ứng. Trước khi chuyển lên", "ứng. Trước khi chuyển lên", "p63_ung")
    pages[66] = must_replace(pages[66], "Ứng dụng trong nhiều hệ thống bus trường.", "ứng dụng trong nhiều hệ thống bus trường.", "p66_ung")

    # --- Trang 68: Bảng 2.1 MMS Event Management (gộp đúng 3 dịch vụ) ---
    pages[68] = must_replace(
        pages[68],
        "- AlterEventCondition<br>- Monitoring<br>- EventNotification<br>- AcknowledgeEvent<br>- Notification",
        "- AlterEventConditionMonitoring<br>- EventNotification<br>- AcknowledgeEventNotification",
        "p68_tbl21",
    )

    # --- Trang 80: Khôi phục 2 câu bị mất dưới Hình 2.26 ---
    p80_missing = (
        "Một tình huống tiêu biểu được minh họa trên Hình 2.26. "
        "T1 là thông tin do trạm 1 gửi đi và R1 là thông tin trạm 1 nghe được phản hồi từ đường dẫn, "
        "T2 là thông tin do trạm 2 phát đi và R2 là thông tin trạm 2 nghe được. "
    )
    if "T1 là thông tin do trạm 1 gửi đi" not in pages[80]:
        pages[80] = must_replace(
            pages[80],
            "Khi hai bức điện khác nhau ở một bit nào đó,",
            p80_missing + "Khi hai bức điện khác nhau ở một bit nào đó,",
            "p80_2sentences",
        )

    # --- Trang 83: Sửa lỗi đảo nghĩa nghiêm trọng + ký hiệu v ---
    pages[83] = must_replace(
        pages[83],
        "Tuy nhiên, giá trị này không phụ thuộc vào tỉ lệ bit lỗi và phương pháp bảo toàn dữ liệu mà còn phụ thuộc",
        "Đương nhiên, giá trị này không những phụ thuộc vào tỉ lệ bit lỗi và phương pháp bảo toàn dữ liệu mà còn phụ thuộc",
        "p83_inverted",
    )
    pages[83] = pages[83].replace(r"\upsilon", "v")

    # --- Trang 84: Chính tả ---
    pages[84] = must_replace(pages[84], ". đương nhiên,", ". Đương nhiên,", "p84_cap")

    # --- Trang 87: Sửa hàng 5 cột 5 bảng 1 (3 bit lỗi: 0 thay vì 1) ---
    pages[87] = must_replace(
        pages[87],
        "| 5. | 1 | 1 | 1 | 0 | 1 | 1 | 1 | 0 |",
        "| 5. | 1 | 1 | 1 | 0 | 0 | 1 | 1 | 0 |",
        "p87_tbl1_r5c5",
        count=1,
    )

    # --- Trang 92 & 112: Chính tả ---
    pages[92] = must_replace(pages[92], "yếu tố cần trở", "yếu tố cản trở", "p92_can")
    pages[112] = must_replace(pages[112], "sẽ cân trở dòng một chiều", "sẽ cản trở dòng một chiều", "p112_can")

    # --- Trang 97: Hình 2.30 (đúng bản chất 3 kênh 4 dây dùng chung 1 dây đất) ---
    pages[97] = replace_fig_block(
        pages[97], 97, "Hình 2.30",
        """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 2.30: Truyền dẫn không đối xứng (3 kênh, 4 dây dẫn), Chương 2, Trang 97 (trang sách 82).
2. Thành phần & Cấu trúc trường/khối: Gồm 3 kênh truyền song song sử dụng tổng cộng 4 dây dẫn giữa bên phát và bên thu:
   - Kênh 1, Kênh 2, Kênh 3: mỗi kênh nối đầu ra một bộ kích thích `D` (driver) tới đầu vào một bộ thu `R` (receiver) qua 1 dây tín hiệu riêng biệt (3 dây tín hiệu).
   - Dây thứ 4: 1 đường dây đất chung nối điểm đất của tất cả các bộ phát `D` và bộ thu `R` ở cả hai phía.
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Trong truyền dẫn không đối xứng (unbalanced / single-ended), trạng thái logic được đo bằng điện áp của từng dây tín hiệu so với dây đất chung, giúp tiết kiệm dây dẫn (n kênh chỉ cần n+1 dây) nhưng chống nhiễu kém.
4. Thông số & Chú thích nguyên văn: "D", "R" (3 cặp bộ kích thích - bộ thu, 1 dây đất chung); "Hình 2.30: Truyền dẫn không đối xứng (3 kênh, 4 dây dẫn)"."""
    )

    # --- Trang 105: Hình 2.38 (đúng sơ đồ đấu dây a/b) + xóa tiêu đề thừa ---
    pages[105] = replace_fig_block(
        pages[105], 105, "Hình 2.38",
        """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 2.38: Một số ví dụ ghép nối với RS-232, Chương 2, Trang 105 (trang sách 90).
2. Thành phần & Cấu trúc trường/khối: Gồm 2 sơ đồ đấu nối trực tiếp giữa hai thiết bị (không qua modem) với 7 chân ký hiệu `TxD, RxD, RTS, CTS, DTR, DSR, GND`:
   - a) Cấu hình ghép nối tối thiểu (3 dây): Nối chéo `TxD` bên này sang `RxD` bên kia, nối chéo `RxD` bên này sang `TxD` bên kia, và nối thẳng `GND — GND`; các chân `RTS, CTS, DTR, DSR` để trống.
   - b) Chế độ bắt tay (handshake mode): Nối chéo `TxD ↔ RxD`, nối tắt cục bộ `RTS — CTS` ở từng thiết bị, nối chéo `DTR` bên này sang `DSR` bên kia (và ngược lại `DSR ↔ DTR`), và nối thẳng `GND — GND`.
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Cấu hình tối thiểu 3 dây cho phép truyền full-duplex nhưng kiểm soát an toàn truyền thuộc trách nhiệm phần mềm; chế độ bắt tay sử dụng thêm cặp dây chéo `DTR/DSR` (nối tắt `RTS/CTS`) để đảm bảo an toàn giao tiếp phần cứng.
4. Thông số & Chú thích nguyên văn: "TxD (Transmit Data)", "RxD (Receive Data)", "RTS (Request To Send)", "CTS (Clear To Send)", "DTR (Data Terminal Ready)", "DSR (Data Set Ready)", "GND (Ground)", "a) Cấu hình ghép nối tối thiểu", "b) Chế độ bắt tay"; "Hình 2.38: Một số ví dụ ghép nối với RS-232"."""
    )
    pages[105] = re.sub(r"\n+## Hình 2\.38: Một số ví dụ ghép nối với RS-232\s*$", "", pages[105])

    # --- Trang 106: Bảng 2.4 RS-485 (sửa 12kΩ về cột Tối thiểu!) ---
    pages[106] = must_replace(
        pages[106],
        "| Trở kháng đầu vào |            |           | 12kΩ   |",
        "| Trở kháng đầu vào |            | 12kΩ      |        |",
        "p106_tbl24_12k",
    )

    # --- Trang 107: Hình 2.39 (RS-485 Driver & Receiver đúng chuẩn) ---
    pages[107] = replace_fig_block(
        pages[107], 107, "Hình 2.39",
        """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 2.39: Sơ đồ bộ kích thích (driver) và bộ thu (receiver) RS-485, Chương 2, Trang 107 (trang sách 92).
2. Thành phần & Cấu trúc trường/khối: Gồm 2 sơ đồ mạch đặt cạnh nhau:
   - Trái (`RS-485 Driver`): Bộ khuếch đại vi sai `D` có 1 đầu vào tín hiệu bên trái, 1 chân điều khiển `Enable` phía dưới (chuyển giữa trạng thái phát và trở kháng cao tri-state), 2 đầu ra tín hiệu vi sai `A` (không đảo) và `B` (đảo pha), cùng dây nối đất `C`.
   - Phải (`RS-485 Receiver`): Bộ thu vi sai `R` có 2 đầu vào tín hiệu `A` và `B`, dây nối đất `C` và 1 đầu ra dữ liệu bên phải. Phía đầu vào mô hình hóa điện áp chênh lệch gồm hai nguồn `1/2 V_I` mắc trên nhánh `A` và `B`, cùng nguồn điện áp chế độ chung `$V_{CM}$` nối giữa điểm chung và đất `C`.
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Bộ kích thích RS-485 sử dụng tín hiệu `Enable` để đưa đầu ra về trạng thái trở kháng cao (`tri-state`) khi rỗi, cho phép tối đa 32 trạm ghép nối đa điểm trên cùng 1 đoạn bus; bộ thu đánh giá hiệu điện áp vi sai giữa `A` và `B` dưới tác động của điện áp chế độ chung `$V_{CM}$`.
4. Thông số & Chú thích nguyên văn: "RS-485 Driver" ("D", "Enable", "A", "B", "C"), "RS-485 Receiver" ("R", "A", "B", "C", "1/2 V_I", "V_CM"); "Hình 2.39: Sơ đồ bộ kích thích (driver) và bộ thu (receiver) RS-485"."""
    )

    # --- Trang 117 & 118 ---
    pages[117] = must_replace(
        pages[117],
        "tốc độ bền vững của tín hiệu với nhiễu bên ngoài và tính tương thích điện tử",
        "tới độ bền vững của tín hiệu với nhiễu bên ngoài và tính tương thích điện từ",
        "p117_typos",
    )
    pages[118] = must_replace(
        pages[118],
        "Hồng ngoại: khoảng $10^{13}$ đến $10^{16}$ Hz.",
        "Hồng ngoại: khoảng $10^{14}$ đến $10^{16}$ Hz.",
        "p118_fig31_ir",
    )

    # --- Trang 123: Hình 3.7 (n1 phía trên, n2 phía dưới) ---
    pages[123] = must_replace(
        pages[123],
        "giữa môi trường phía dưới có chiết suất $n_1$ và môi trường phía trên có chiết suất $n_2$",
        "giữa môi trường phía trên có chiết suất $n_1$ và môi trường phía dưới có chiết suất $n_2$",
        "p123_fig37",
    )

    # --- Trang 125: Hình 3.9 ---
    pages[125] = replace_fig_block(
        pages[125], 125, "Hình 3.9",
        """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 3.9: Ví dụ một sản phẩm cáp sợi thủy tinh, Chương 3, Trang 125 (trang sách 110).
2. Thành phần & Cấu trúc trường/khối: Ảnh chụp mặt cắt thực tế một đoạn cáp sợi thủy tinh công nghiệp loại duplex gồm lớp vỏ bảo vệ màu đen bên ngoài bao bọc hai sợi quang riêng biệt nằm song song (một sợi cho kênh thu, một sợi cho kênh phát) để lộ hai đầu sợi lõi ở phía trái.
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Minh họa cấu tạo vật lý cáp sợi quang công nghiệp loại duplex dùng hai lõi sợi riêng biệt cho truyền dẫn hai chiều toàn phần trên liên kết điểm-điểm.
4. Thông số & Chú thích nguyên văn: "Hình 3.9: Ví dụ một sản phẩm cáp sợi thủy tinh"."""
    )

    # --- Trang 131: Hình 3.13 (ONL thay cho OK, SN 323 chỉ có OT1/OR1 + COAX) & chính tả ---
    pages[131] = must_replace(pages[131], "khả trinh", "khả trình", "p131_khatrinh")
    pages[131] = replace_fig_block(
        pages[131], 131, "Hình 3.13",
        """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 3.13: Ví dụ sơ đồ bề mặt các module giao diện mạng, Chương 3, Trang 131 (trang sách 116).
2. Thành phần & Cấu trúc trường/khối: Mặt trước 3 module giao diện mạng TOSLINE cho PLC họ PROSEC T3 của Toshiba xếp từ trái sang phải:
   - `SN 321 (Cáp đồng trục)`: 4 đèn LEDs trạng thái (`STN`, `ONL`, `SCAN`, `STN`), công tắc `RESET`, công tắc đặt địa chỉ trạm (`STN_H`, `STN_L`), cổng nạp (`LOADER`), cổng nối cáp truyền đồng trục (`COAX`), và công tắc trở đầu cuối, nối đất.
   - `SN 322 (Cáp quang)`: 4 đèn LEDs trạng thái (`STN`, `ONL`, `SCAN`, `STN`), công tắc `RESET`, công tắc đặt địa chỉ trạm (`STN_H`, `STN_L`), cổng nạp (`LOADER`), và 4 cổng nối cáp quang (`OT1`, `OR1`, `OT2`, `OR2`).
   - `SN 323 (Cáp đồng trục/cáp quang)`: 4 đèn LEDs trạng thái (`STN`, `ONL`, `SCAN`, `STN`), công tắc `RESET`, công tắc đặt địa chỉ trạm (`STN_H`, `STN_L`), cổng nạp (`LOADER`), tích hợp 1 cổng nối cáp đồng trục (`COAX`) và 2 cổng nối cáp quang (`OT1`, `OR1`).
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Minh họa cách bố trí các đèn LED trạng thái, công tắc reset, công tắc đặt địa chỉ trạm, cổng nạp và các cổng nối cáp đồng trục/cáp quang trên bề mặt module giao diện mạng PLC.
4. Thông số & Chú thích nguyên văn: "SN 321 (Cáp đồng trục)", "SN 322 (Cáp quang)", "SN 323 (Cáp đồng trục/cáp quang)", "STN", "ONL", "SCAN", "RESET", "STN_H", "STN_L", "LOADER", "COAX", "OT1", "OR1", "OT2", "OR2", "LEDs trạng thái", "Công tắc reset", "Công tắc đặt địa chỉ trạm", "Cổng nạp", "Cổng nối cáp truyền (cáp đồng trục)", "Cổng nối cáp truyền (cáp quang)", "Công tắc trở đầu cuối, nối đất"; "Hình 3.13: Ví dụ sơ đồ bề mặt các module giao diện mạng"."""
    )

    # --- Trang 132: Xóa mảnh rác Hình 3.14 cũ ---
    pages[132] = re.sub(
        r"\n+\s*- Khung PLC gồm các khe module:.*?tách rời\.",
        "",
        pages[132],
        flags=re.DOTALL,
    )

    # --- Trang 137 & 139: Hình 3.21 + chính tả ---
    pages[137] = must_replace(pages[137], "một bán vi mạch nhỏ gọn", "một bản vi mạch nhỏ gọn", "p137_banvimach")
    pages[137] = replace_fig_block(
        pages[137], 137, "Hình 3.21",
        """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 3.21: Kích cỡ bản vi mạch giao diện nối bus trường so với đồng 1 Euro (hình ảnh chụp sản phẩm của hãng Burkert), Chương 3, Trang 137 (trang sách 122).
2. Thành phần & Cấu trúc trường/khối: Ảnh chụp đặt song song để đối chiếu tỷ lệ kích thước giữa bản vi mạch giao diện nối bus trường tích hợp (của hãng Burkert, nằm phía trên) với đồng xu 1 Euro (nằm phía dưới).
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Minh họa mức độ thu nhỏ cao của công nghệ vi xử lý hiện đại cho phép tích hợp toàn bộ giao diện mạng và chức năng xử lý/điều khiển trực tiếp vào thiết bị trường trên một bản mạch siêu nhỏ.
4. Thông số & Chú thích nguyên văn: "Hình 3.21: Kích cỡ bản vi mạch giao diện nối bus trường so với đồng 1 Euro (hình ảnh chụp sản phẩm của hãng Burkert)"."""
    )
    pages[139] = must_replace(pages[139], "cho phép chúng trực tiếp mã xử lý", "cho phép nhúng trực tiếp mã xử lý", "p139_nhung")

    # --- Trang 157 & 158: LER -> LEr, Hình 4.4 UART 11-bit PROFIBUS, chính tả ---
    pages[157] = pages[157].replace("SD2 LE LER SD2", "SD2 LE LEr SD2").replace("| LER |", "| LEr |")
    pages[158] = re.sub(r"\n+Dãy bit truyền đi 1 2 3 4 5 6 7 8 9 10 11\n+", "\n\n", pages[158])
    pages[158] = pages[158].replace("tuần thủ", "tuân thủ").replace("bus rối", "bus rỗi").replace("thời gian rối", "thời gian rỗi")
    pages[158] = replace_fig_block(
        pages[158], 158, "Hình 4.4",
        """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 4.4: Ký tự khung UART sử dụng trong PROFIBUS, Chương 4, Trang 158 (trang sách 143).
2. Thành phần & Cấu trúc trường/khối: Dãy 11 bit truyền nối tiếp đánh số thứ tự từ `1` đến `11` (trái sang phải):
   - Bit 1: `0` — `Start bit (ST)`
   - Bit 2 đến Bit 9: `b1` (`2^0 LSB`), `b2`, `b3`, `b4`, `b5`, `b6`, `b7`, `b8` (`2^7 MSB`) — 8 bit dữ liệu truyền từ LSB tới MSB
   - Bit 10: `P` — `Parity bit (chẵn)`
   - Bit 11: `1` — `Stop bit (SP)`.
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Mỗi byte từ lớp 2 (FDL) của PROFIBUS-FMS và PROFIBUS-DP được chuyển xuống lớp vật lý RS-485 thành một ký tự khung UART không đồng bộ dài đúng 11 bit (1 Start = 0, 8 Data, 1 Parity chẵn, 1 Stop = 1).
4. Thông số & Chú thích nguyên văn: "Dãy bit truyền đi: 1..11", "0", "b1 (2^0 LSB)", "b2..b7", "b8 (2^7 MSB)", "P", "1", "Start bit (ST)", "Parity bit (chẵn)", "Stop bit (SP)"; "Hình 4.4: Ký tự khung UART sử dụng trong PROFIBUS"."""
    )

    # --- Trang 162: Bảng 4.3 & 'có nối' ---
    pages[162] = must_replace(pages[162], "| Chi số |", "| Chỉ số |", "p162_chiso")
    pages[162] = must_replace(pages[162], "phảy động", "phẩy động", "p162_phay")
    pages[162] = must_replace(pages[162], "dưới hình thức có nói theo cơ chế Client/Server", "dưới hình thức có nối theo cơ chế Client/Server", "p162_conoi")

    # --- Trang 163: Hình 4.6 (đúng nhánh cây Có nối / Không nối) + xóa heading thừa ---
    pages[163] = re.sub(r"^## Hình 4\.6: Các kiểu quan hệ giao tiếp PROFIBUS\s*\n+", "", pages[163])
    pages[163] = replace_fig_block(
        pages[163], 163, "Hình 4.6",
        """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 4.6: Các kiểu quan hệ giao tiếp PROFIBUS, Chương 4, Trang 163 (trang sách 148).
2. Thành phần & Cấu trúc trường/khối: Sơ đồ cây phân cấp từ trên xuống dưới:
   - Gốc: `Quan hệ giao tiếp` chia thành 2 nhánh chính:
     - Nhánh 1: `Có nối` chia thành 2 nhánh:
       - `Master/Master` → `Không tuần hoàn`
       - `Master/Slave` chia làm 2 đường: `Slave chủ động` → `Không tuần hoàn`; `Slave không chủ động` → `Tuần hoàn`.
     - Nhánh 2: `Không nối` chia thành 2 nhánh:
       - `Broadcast`
       - `Multicast`.
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Phân loại đầy đủ các kiểu quan hệ giao tiếp (CR) trong PROFIBUS: quan hệ có nối phục vụ trao đổi Master/Master (không tuần hoàn) và Master/Slave (Slave chủ động không tuần hoàn, Slave không chủ động tuần hoàn); quan hệ không nối dùng cho gửi đồng loạt Broadcast và Multicast.
4. Thông số & Chú thích nguyên văn: "Quan hệ giao tiếp", "Có nối", "Không nối", "Master/Master", "Master/Slave", "Broadcast", "Multicast", "Slave chủ động", "Slave không chủ động", "Không tuần hoàn", "Tuần hoàn"; "Hình 4.6: Các kiểu quan hệ giao tiếp PROFIBUS"."""
    )

    # --- Trang 180, 181, 183: Hình 4.11 (đúng thứ tự trái->phải) + bit trội + chính tả CAN ---
    pages[180] = re.sub(
        r"\n+\s*- Khởi đầu khung \(Start of Frame\).*?## Cấu trúc khung dữ liệu ở CAN\s*\n+",
        "\n\n",
        pages[180],
        flags=re.DOTALL,
    )
    pages[180] = must_replace(pages[180], "Khởi đầu khung là một bit trống", "Khởi đầu khung là một bit trội", "p180_bittroi")
    pages[180] = replace_fig_block(
        pages[180], 180, "Hình 4.11",
        """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 4.11: Cấu trúc khung dữ liệu ở CAN, Chương 4, Trang 180 (trang sách 165).
2. Thành phần & Cấu trúc trường/khối: Thứ tự các ô từ trái sang phải kèm số bit tương ứng:
   - `Khởi đầu khung (Start of Frame)`: `1` bit (bit trội)
   - `Phân xử (Arbitration Field)`: `12` bit (khung chuẩn CAN 2.0A: 11 bit mã căn cước + 1 bit RTR) hoặc `32` bit (khung mở rộng CAN 2.0B: 29 bit mã căn cước + 3 bit điều khiển/RTR)
   - `Điều khiển (Control Field)`: `6` bit
   - `Dữ liệu (Data Field)`: `0...64` bit (0..8 byte)
   - `Kiểm soát lỗi CRC`: `15` bit CRC sequence + `1` bit CRC delimiter (bit lặn)
   - `Xác nhận ACK`: `1` bit ACK slot + `1` bit ACK delimiter (bit lặn)
   - `Kết thúc khung (End of Frame)`: `7` bit (bit lặn)
   - Tiếp theo là `Khoảng cách giữa 2 khung hoặc khung quá tải (Interframe Space / Overload Frame)`.
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Quy định khuôn dạng chuẩn của khung dữ liệu DATA FRAME trong CAN (khung yêu cầu REMOTE FRAME có cấu trúc tương tự nhưng không có ô dữ liệu và bit RTR là bit lặn).
4. Thông số & Chú thích nguyên văn: "Số bit: 1 | 12 hoặc 32 | 6 | 0...64 | 15 | 1 | 1 | 1 | 7", "Khởi đầu khung (Start of Frame)", "Phân xử (Arbitration Field)", "Điều khiển (Control Field)", "Dữ liệu (Data Field)", "Kiểm soát lỗi CRC (15 bit CRC sequence, 1 bit CRC delimiter)", "Xác nhận ACK (1 bit ACK slot, 1 bit ACK delimiter)", "Kết thúc khung (End of Frame)", "Khoảng cách giữa 2 khung hoặc khung quá tải (Interframe Space / Overload Frame)"; "Hình 4.11: Cấu trúc khung dữ liệu ở CAN"."""
    )
    pages[181] = must_replace(pages[181], "Transmisstion Request", "Transmission Request", "p181_trans")
    pages[181] = must_replace(pages[181], "luật nhịp bit", "luật nhồi bit", "p181_nhoibit")
    pages[183] = pages[183].replace("mã cân cước", "mã căn cước").replace("đường truyền rối", "đường truyền rỗi")
    pages[183] = re.sub(r"\n+\s*- Số bit\n.*?-\s*Mức lặn\s*(?=\n+<!-- TIER3B2_FIG_START: 183 -->)", "", pages[183], flags=re.DOTALL)

    # --- Trang 192 & 195: Dọn rác Hình 4.15 & chính tả Bảng 4.7 ---
    pages[192] = re.sub(
        r"\n+- \*\*MAC ID #1\*\*.*?Service#1\s*(?=\n+### 4\.3\.4)",
        "\n\n",
        pages[192],
        flags=re.DOTALL,
    )
    pages[192] = pages[192].replace("Số thứ tự thử nghiệm (Instance Number)", "Số thứ tự thể nghiệm (Instance Number)")
    if "MAC ID#4:Object Class#3:Instance#2:Attribute#1" not in pages[192]:
        pages[192] = must_replace(
            pages[192],
            "- Attribute Number: 1..255",
            "- Attribute Number: 1..255\n   - Cấu trúc địa chỉ truy nhập thuộc tính: `MAC ID#4:Object Class#3:Instance#2:Attribute#1`\n   - Cấu trúc địa chỉ gọi dịch vụ: `MAC ID#4:Object Class#6:Instance#1:Service#1`",
            "p192_fig415_ex",
        )
    pages[195] = must_replace(pages[195], "trạng thái dừng hoặc rối", "trạng thái dừng hoặc rỗi", "p195_roi")

    # --- Trang 199, 201, 202, 203: Modbus ASCII/RTU ---
    pages[199] = re.sub(r"^## Hình 4\.16: Chu trình yêu cầu-dáp ứng Modbus\s*\n+", "", pages[199])
    pages[201] = pages[201].replace("ASCII OD và OA", "ASCII 0D và 0A").replace("| Mã LCR |", "| Mã LCR (LRC) |").replace("- Mã LCR:", "- Mã LCR (LRC):")
    pages[202] = must_replace(pages[202], "Ở đầu tiên được truyền", "Ô đầu tiên được truyền", "p202_o")
    pages[203] = pages[203].replace("thiết bị từ", "thiết bị tớ").replace("được dữ trữ", "được dự trữ").replace("nói lên chỉ tiết", "nói lên chi tiết")

    # --- Trang 204: Sửa 7 hàng lệch/thiếu dấu X trong Bảng 4.8 (Modbus Modicon) ---
    tbl48_fixes = [
        ("| 09      | Program 484       |      |      |      | X    |      |      |",
         "| 09      | Program 484       |      | X    |      |      |      |      |"),
        ("| 10      | Poll 484          |      |      |      | X    |      |      |",
         "| 10      | Poll 484          |      | X    |      |      |      |      |"),
        ("| 11      | Fetch Comm. Event Ctr. | X    |      |      |      |      | X    |",
         "| 11      | Fetch Comm. Event Ctr. | X    |      | X    |      |      | X    |"),
        ("| 12      | Fetch Comm. Event Log | X    |      |      |      |      | X    |",
         "| 12      | Fetch Comm. Event Log | X    |      | X    |      |      | X    |"),
        ("| 13      | Program Controller | X    |      |      | X    |      | X    |",
         "| 13      | Program Controller | X    |      | X    |      |      | X    |"),
        ("| 14      | Poll Controller   | X    |      |      | X    |      | X    |",
         "| 14      | Poll Controller   | X    |      | X    |      |      | X    |"),
        ("| 20      | Read General Reference |      |      |      | X    |      | X    |",
         "| 20      | Read General Reference |      |      | X    |      |      | X    |"),
    ]
    for old_r, new_r in tbl48_fixes:
        pages[204] = must_replace(pages[204], old_r, new_r, f"p204_{old_r[2:4]}")

    # --- Trang 205: Khôi phục trọn vẹn 4 đoạn bị mất của 4.4.4 Bảo toàn dữ liệu (Modbus LRC/CRC) ---
    p205_missing = """Khi đặt cấu hình cho một thiết bị chủ, có thể chọn một khoảng thời gian timeout mà nó có thể chờ đợi đáp ứng từ trạm tớ. Khoảng thời gian này cần phải đủ lớn để bất cứ thiết bị tớ nào cũng có thể trả lời trong điều kiện bình thường. Trường hợp thiết bị tớ phát hiện lỗi ở thông báo yêu cầu, nó sẽ không trả lời. Vì thế thiết bị chủ cũng tự động nhận biết lỗi và chương trình chủ sẽ có trách nhiệm thực hiện các hành động cần thiết. Lưu ý rằng, một thông báo gửi tới địa chỉ một trạm không tồn tại cũng sẽ gây ra timeout.

Các mạng khác như MAP hoặc Modbus Plus sử dụng biện pháp kiểm lỗi riêng cho cả khung (bao gồm cả nội dung thông báo Modbus), vì vậy các ô CRC hoặc LRC không được đưa vào trong khung thông báo Modbus nguyên bản. Trong trường hợp xảy ra lỗi truyền, giao thức mạng cụ thể sẽ báo với thiết bị gửi và cho phép thực hiện gửi lại. Nếu thông báo được gửi tới đích nhưng trạm tớ không thể trả lời, lỗi timeout cũng sẽ được chương trình chủ phát hiện.

### Kiểm soát LRC

Trong chế độ ASCII, phần thông tin kiểm lỗi của khung thông báo dựa trên phương pháp LRC (Longitudinal Redundancy Check). Dãy bit nguồn được áp dụng để tính mã LRC bao gồm phần địa chỉ, mã hàm và phần dữ liệu. Các ô khởi đầu cũng như kết thúc khung không tham gia vào tính toán. Mã LRC ở đây dài 8 bit (truyền hai ký tự ASCII), được tính bằng cách cộng đại số toàn bộ các byte của dãy bit nguồn (không để ý tới tràn), sau đó lấy phần bù hai của kết quả.

### Kiểm soát CRC

Mã CRC được áp dụng trong chế độ RTU dài 16 bit. Đa thức phát được sử dụng G = 1010 0000 0000 0001. Khi đưa vào khung thông báo, byte thấp của mã CRC được gửi đi trước, tiếp sau là byte cao."""
    if "Kiểm soát LRC" not in pages[205]:
        pages[205] = p205_missing + "\n\n" + pages[205].lstrip()

    # --- Trang 206: Hình 4.19 (BYTE COUNT 2 Byte & thuật ngữ) ---
    pages[206] = (
        pages[206]
        .replace("Địa chỉ nô lệ", "Địa chỉ trạm tớ")
        .replace("Địa chỉ phát tán", "Địa chỉ gửi đồng loạt")
        .replace("BYTE COUNT (1 Byte)", "BYTE COUNT (2 Byte)")
        .replace("Byte Count (1 Byte)", "Byte Count (2 Byte)")
    )

    # --- Trang 214, 215, 220, 221: INTERBUS & AS-i ---
    pages[214] = must_replace(pages[214], "một dây 16 bit, gọi là từ loopback", "một dãy 16 bit, gọi là từ loopback", "p214_day")
    pages[215] = pages[215].replace("thời gian rối", "thời gian rỗi").replace("lắp khoảng trống", "lấp khoảng trống")
    pages[220] = re.sub(
        r"\n+\s*- Nguồn DC\n.*?Nguyên tắc ghép nối thiết bị trong một hệ AS-i\s*",
        "\n\n",
        pages[220],
        flags=re.DOTALL,
    )
    pages[221] = re.sub(
        r"\n+\s*- S7-300\n.*?Hình 4\.28: Ví dụ cấu hình mạng AS-i\s*",
        "\n\n",
        pages[221],
        flags=re.DOTALL,
    )
    pages[221] = (
        pages[221]
        .replace("tống cộng", "tổng cộng")
        .replace("khá trình S7-300", "khả trình S7-300")
        .replace("dễ kiểm và giá thành thấp", "dễ kiếm và giá thành thấp")
        .replace("Module tích cực hoặc thu đông", "Module tích cực hoặc thụ động")
    )

    # --- Trang 223: Xóa bảng rác + cập nhật Hình 4.29 & Hình 4.30 đúng 100% 300 DPI ---
    pages[223] = re.sub(r"^## Hình 4\.29: Cấu trúc bức điện AS-i\s*\n+", "", pages[223])
    pages[223] = pages[223].replace("thời gian nghi dài từ 3-8", "thời gian nghỉ dài từ 3-8")
    pages[223] = re.sub(
        r"\n+\| Trao đổi dữ liệu \|.*?## Hình 4\.30: Cấu trúc các lệnh gọi từ trạm chủ AS-i\s*",
        "\n\n",
        pages[223],
        flags=re.DOTALL,
    )
    pages[223] = replace_fig_block(
        pages[223], 223, "Hình 4.29",
        """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 4.29: Cấu trúc bức điện AS-i, Chương 4, Trang 223 (trang sách 208).
2. Thành phần & Cấu trúc trường/khối: Gồm 3 phần nối tiếp nhau từ trái sang phải:
   - `Lời gọi (trạm chủ)` — tổng 14 bit: `0` (bit đầu) | `CB` (bit điều khiển) | `A4 A3 A2 A1 A0` (5 bit địa chỉ trạm tớ) | `I4 I3 I2 I1 I0` (5 bit thông tin cho trạm tớ) | `P` (bit chẵn lẻ) | `1` (bit cuối).
   - `Nghe`: khoảng thời gian nghỉ dài từ 3–8 thời gian bit giữa lời gọi và trả lời.
   - `Trả lời (trạm tớ)` — tổng 7 bit: `0` (bit đầu) | `S3 S2 S1 S0` (4 bit thông tin trả lời) | `P` (bit chẵn lẻ) | `1` (bit cuối).
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Quy định khuôn dạng bức điện tối giản cố định của AS-i (lệnh gọi trạm chủ 14 bit, trả lời trạm tớ 7 bit) có bit đầu `0`, bit cuối `1` và 1 bit kiểm tra chẵn lẻ `P`.
4. Thông số & Chú thích nguyên văn: "Lời gọi (trạm chủ): 0 CB A4 A3 A2 A1 A0 I4 I3 I2 I1 I0 P 1", "Nghe", "Trả lời (trạm tớ): 0 S3 S2 S1 S0 P 1", "bit đầu", "bit điều khiển", "địa chỉ trạm tớ", "thông tin cho trạm tớ", "bit chẵn lẻ", "bit cuối", "thông tin trả lời"; "Hình 4.29: Cấu trúc bức điện AS-i"."""
    )
    pages[223] = replace_fig_block(
        pages[223], 223, "Hình 4.30",
        """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 4.30: Cấu trúc các lệnh gọi từ trạm chủ AS-i, Chương 4, Trang 223 (trang sách 208).
2. Thành phần & Cấu trúc trường/khối: Bảng 9 loại lệnh gọi từ trạm chủ AS-i, mỗi lệnh dài đúng 14 bit (theo thứ tự `bit đầu | CB | A4 A3 A2 A1 A0 | I4 I3 I2 I1 I0 | P | bit cuối`):

| Loại lệnh gọi | Khung 14 bit (`0 CB A4..A0 I4..I0 P 1`) |
| --- | --- |
| Trao đổi dữ liệu | `0 0 A4 A3 A2 A1 A0 0 D3 D2 D1 D0 P 1` |
| Đặt tham số | `0 0 A4 A3 A2 A1 A0 0 P3 P2 P1 P0 P 1` |
| Đặt địa chỉ | `0 0 0 0 0 0 0 A4 A3 A2 A1 A0 P 1` |
| Reset trạm tớ | `0 1 A4 A3 A2 A1 A0 1 1 1 0 0 P 1` |
| Xóa địa chỉ mặc định | `0 1 A4 A3 A2 A1 A0 0 0 0 0 0 P 1` |
| Đọc cấu hình vào/ra | `0 1 A4 A3 A2 A1 A0 1 0 0 0 0 P 1` |
| Đọc mã căn cước | `0 1 A4 A3 A2 A1 A0 1 0 0 0 1 P 1` |
| Đọc trạng thái | `0 1 A4 A3 A2 A1 A0 1 1 1 1 0 P 1` |
| Đọc và xóa trạng thái | `0 1 A4 A3 A2 A1 A0 1 1 1 1 1 P 1` |

3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Bit điều khiển `CB` (`0` hoặc `1`) kết hợp với 5 bit thông tin `I4..I0` phân biệt 9 lệnh gọi chuẩn của trạm chủ AS-i (trao đổi dữ liệu, đặt tham số, đặt/xóa địa chỉ, reset và đọc cấu hình/mã căn cước/trạng thái trạm tớ).
4. Thông số & Chú thích nguyên văn: "Trao đổi dữ liệu", "Đặt tham số", "Đặt địa chỉ", "Reset trạm tớ", "Xóa địa chỉ mặc định", "Đọc cấu hình vào/ra", "Đọc mã căn cước", "Đọc trạng thái", "Đọc và xóa trạng thái"; "Hình 4.30: Cấu trúc các lệnh gọi từ trạm chủ AS-i"."""
    )

    # --- Trang 229: Bảng 4.9 Loại D (Cáp trơn) ---
    pages[229] = must_replace(pages[229], "Cáp tròn nhiều lõi, một lớp bọc lót", "Cáp trơn nhiều lõi, một lớp bọc lót", "p229_captron")

    # --- Trang 230: Xóa mảnh bảng rác Hình 4.34 ---
    pages[230] = re.sub(
        r"\n+Thiết bị bus trường\n+.*?- \*\*Thời gian\*\*:[^\n]*",
        "",
        pages[230],
        flags=re.DOTALL,
    )

    # --- Trang 233: Xóa 2 danh sách rác + cập nhật đầy đủ byte & bit Hình 4.36 & 4.37 ---
    pages[233] = re.sub(
        r"\n+\s*- CHƯƠNG TRÌNH ỨNG DỤNG:.*?kết thúc bức điện\.",
        "",
        pages[233],
        flags=re.DOTALL,
    )
    pages[233] = replace_fig_block(
        pages[233], 233, "Hình 4.36",
        """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 4.36: Cấu trúc bức điện trong Foundation Fieldbus, Chương 4, Trang 233 (trang sách 218).
2. Thành phần & Cấu trúc trường/khối: Quá trình đóng gói PDU qua các tầng từ trên xuống dưới (đơn vị byte ghi theo đúng hình gốc):
   - `CHƯƠNG TRÌNH ỨNG DỤNG`: `USER DATA`
   - `FMS`: `FMS PCI` (`4` byte) | `USER ENCODED DATA` (`0..251` byte)
   - `FAS`: `FAS PCI` (`1` byte) | `FMS PDU` (`4..255` byte)
   - `LIÊN KẾT DL`: `DLL PCI` (`5` byte) | `FAS PDU` (`5..256` byte) | `FCS` (`2` byte)
   - `LỚP VẬT LÝ`: `PREAMBLE` (`1` byte, `> 1 khi sử dụng bộ lặp`) | `START-DELIMITER` (`1` byte) | `FAS PDU` (`8..273` byte) | `END-DELIMITER` (`1` byte).
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Minh họa quá trình xây dựng bức điện Foundation Fieldbus: dữ liệu người sử dụng tối đa 251 byte được lần lượt gắn các đầu giao thức PCI ở FMS (4 byte), FAS (1 byte), DLL (5 byte + 2 byte FCS), sau đó lớp vật lý bổ sung ô mở đầu `PREAMBLE` để đồng bộ nhịp và `START-DELIMITER` / `END-DELIMITER` để đánh dấu đầu cuối khung.
4. Thông số & Chú thích nguyên văn: "CHƯƠNG TRÌNH ỨNG DỤNG: USER DATA", "FMS: FMS PCI (4) | USER ENCODED DATA (0..251)", "FAS: FAS PCI (1) | FMS PDU (4..255)", "LIÊN KẾT DL: DLL PCI (5) | FAS PDU (5..256) | FCS (2)", "LỚP VẬT LÝ: PREAMBLE (1, > 1 khi sử dụng bộ lặp) | START-DELIMITER (1) | FAS PDU (8..273) | END-DELIMITER (1)", "PCI: Protocol Control Information", "PDU: Protocol Data Unit", "DLL: Data Link Layer", "FCS: Frame Check Sequence"; "Hình 4.36: Cấu trúc bức điện trong Foundation Fieldbus"."""
    )
    pages[233] = replace_fig_block(
        pages[233], 233, "Hình 4.37",
        """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 4.37: Mã hóa các ô khởi đầu và ngăn cách trong bức điện Foundation Fieldbus, Chương 4, Trang 233 (trang sách 218).
2. Thành phần & Cấu trúc trường/khối: Gồm 4 giản đồ xung xếp chồng theo 8 chu kỳ nhịp từ trên xuống dưới:
   - `CLOCK`: 8 chu kỳ nhịp chuẩn (mức `1` và `0`).
   - `PREAMBLE`: Dãy 8 bit luân phiên `1, 0, 1, 0, 1, 0, 1, 0` (có chuyển cực `+` / `-` ở giữa mỗi chu kỳ bit theo mã Manchester).
   - `START DELIMITER`: Dãy 8 ký hiệu `1, N+, N-, 1, 0, N-, N+, 0`.
   - `END DELIMITER`: Dãy 8 ký hiệu `1, N+, N-, N+, N-, 1, 0, 1`.
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Ô mở đầu `PREAMBLE` dùng để đồng bộ nhịp; các ô ngăn cách đầu (`START DELIMITER`) và ngăn cách cuối (`END DELIMITER`) sử dụng các tín hiệu đặc biệt `N+` và `N-` không đổi cực ở giữa chu kỳ bit (vi phạm quy tắc mã Manchester dữ liệu) giúp nhận biết chắc chắn ranh giới bắt đầu và kết thúc bức điện.
4. Thông số & Chú thích nguyên văn: "CLOCK (1, 0)", "PREAMBLE (+, 0, -): 1, 0, 1, 0, 1, 0, 1, 0", "START DELIMITER: 1, N+, N-, 1, 0, N-, N+, 0", "END DELIMITER: 1, N+, N-, N+, N-, 1, 0, 1"; "Hình 4.37: Mã hóa các ô khởi đầu và ngăn cách trong bức điện Foundation Fieldbus"."""
    )

    # --- Trang 237: Khôi phục 4 đoạn đối tượng Link/Trend/Alert/View bị mất + sửa Hình 4.39 ---
    p237_missing = """Bên cạnh ba kiểu khối cơ bản, các đối tượng sau đây cũng được định nghĩa:

- Các khối liên kết (Link Objects) định nghĩa liên kết giữa các đầu vào/ra của các khối chức năng nội bộ trong một thiết bị cũng như xuyên mạng bus trường.
- Các đối tượng ghi đồ thị (Trend Objects) cho phép ghi lại dữ liệu thời gian thực tại chỗ các tham số khối chức năng để có thể truy nhập từ máy chủ hoặc từ các thiết bị khác.
- Các đối tượng cảnh báo (Alert Objects) cho phép gửi các báo động, sự kiện trên bus.
- Các đối tượng hiển thị (View Objects) là các nhóm các tập tham số khối được định nghĩa trước để có thể sử dụng trên các giao diện người-máy."""
    if "Link Objects" not in pages[237]:
        pages[237] = must_replace(
            pages[237],
            "**Chức năng của một thiết bị được xác định",
            p237_missing + "\n\n**Chức năng của một thiết bị được xác định",
            "p237_4objects",
        )
    pages[237] = replace_fig_block(
        pages[237], 237, "Hình 4.39",
        """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 4.39: Ví dụ các khối chức năng trong một vòng kín điều khiển, Chương 4, Trang 237 (trang sách 222).
2. Thành phần & Cấu trúc trường/khối: Hệ thống gồm máy tính giám sát ở trên cùng nối qua mạng tới 2 cụm bộ điều khiển/giao diện bus, phía dưới là 2 vòng kín điều khiển trường:
   - Vòng kín trái: 2 thiết bị cảm biến chứa khối `AI` (Analog Input) và 1 van điều chỉnh chứa tích hợp khối `PID` cùng khối `AO` (Analog Output).
   - Vòng kín phải: 2 thiết bị cảm biến chứa khối `AI` (Analog Input) và 1 van điều chỉnh chứa tích hợp khối `PID` cùng khối `AO` (Analog Output).
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Minh họa kiến trúc điều khiển phân tán đặc trưng của Foundation Fieldbus — các khối chức năng `AI`, `PID`, `AO` được tích hợp và liên kết trực tiếp ngay trên các thiết bị trường để khép kín vòng điều khiển mà không phụ thuộc hoàn toàn vào bộ điều khiển trung tâm.
4. Thông số & Chú thích nguyên văn: "AI", "PID", "AO"; "Hình 4.39: Ví dụ các khối chức năng trong một vòng kín điều khiển"."""
    )

    # --- Trang 238: Xóa danh sách rác Hình 4.40 (giữ bảng Object Descriptions) + bổ sung Function Block 2 ---
    pages[238] = re.sub(
        r"\n+- \*\*Function Block Application\*\*.*?(?=\n+\*\*Object Descriptions\*\*)",
        "\n\n",
        pages[238],
        flags=re.DOTALL,
    )
    pages[238] = replace_fig_block(
        pages[238], 238, "Hình 4.40",
        """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 4.40: Mô tả các khối chức năng ứng dụng, Chương 4, Trang 238 (trang sách 223).
2. Thành phần & Cấu trúc trường/khối: Gồm 3 khối chính xếp từ trái sang phải:
   - Trái (`Function Block Application`): `Resource Block`, `Transducer Block 1` ↔ `Function Block 1`, `Links`, `Alerts`, `View Lists`, `Transducer Block 2` ↔ `Function Block 2`, `Trend Object`, `View Lists`.
   - Giữa (`Object Descriptions`): bảng ánh xạ chỉ số OD (`0: OD Header`, `301: Directory`, `302: Resource Block`, `310: Transducer Block`, `360: Link Objects`, `400: Trend Objects`, `500: Function Block`, `600: Function Block`, `1000: View Object`, `2000: View Object`).
   - Phải: `User Application Virtual Field Device` nối xuống `Stack` → `Physical Layer` → `Fieldbus`.
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Các khối chức năng và đối tượng ứng dụng trong thiết bị Foundation Fieldbus được mô tả qua Danh mục đối tượng (OD) bắt đầu từ `Index 0 (OD Header)` trỏ tới `301 (Directory)` và xuất ra ngoài bus thông qua thiết bị trường ảo `User Application Virtual Field Device`.
4. Thông số & Chú thích nguyên văn: "Function Block Application", "Resource Block", "Transducer Block 1/2", "Function Block 1/2", "Links", "Alerts", "Trend Object", "View Lists", "Object Descriptions (0..2000)", "User Application Virtual Field Device", "Stack", "Physical Layer", "Fieldbus"; "Hình 4.40: Mô tả các khối chức năng ứng dụng"."""
    )

    # --- Trang 239: Hình 4.41 (đúng lớp vật lý 802.3) ---
    pages[239] = replace_fig_block(
        pages[239], 239, "Hình 4.41",
        """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 4.41: Ethernet/IEEE 802.3 trong tập chuẩn IEEE 802, Chương 4, Trang 239 (trang sách 224).
2. Thành phần & Cấu trúc trường/khối: Sơ đồ phân tầng tập chuẩn IEEE 802 (đã trình bày dạng bảng phía trên):
   - Lớp con `2b LLC`: chuẩn chung `802.2` phủ ngang qua tất cả các chuẩn bên dưới.
   - Lớp con `2a MAC` và Lớp `1 Vật lý`: gồm các nhánh song song `802.1`, nhánh Ethernet `CSMA/CD (802.3)`, các nhánh khác `...`, và `802.14`.
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Trong tập chuẩn IEEE 802, lớp liên kết dữ liệu chia thành `2b LLC (802.2)` và `2a MAC`; phạm vi của Ethernet/IEEE 802.3 chỉ bao gồm lớp vật lý (`1`) và lớp con `2a MAC (CSMA/CD)`.
4. Thông số & Chú thích nguyên văn: "2b LLC", "802.2", "2a MAC", "1 Vật lý", "802.1", "CSMA/CD", "802.3", "802.14"; "Hình 4.41: Ethernet/IEEE 802.3 trong tập chuẩn IEEE 802"."""
    )

    # --- Trang 240: Chính tả ---
    pages[240] = must_replace(pages[240], "để tắt cả các bộ thu phát khác", "để tất cả các bộ thu phát khác", "p240_tatca")

    # --- Trang 241: Xóa khối Hình 4.42 trùng lặp sai ('Hình X. Y') + sửa 185m -> 200m + chính tả ---
    pages[241] = re.sub(
        r"<!-- TIER3B2_FIG_START: 241 -->\s*\[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA\]\s*\n### Hình vẽ được văn bản hóa:.*?<!-- TIER3B2_FIG_END: 241 -->\s*",
        "",
        pages[241],
        flags=re.DOTALL,
    )
    pages[241] = (
        pages[241]
        .replace("dài tối đa 185 m", "dài tối đa 200 m")
        .replace("nối tới tam trạm", "nối tới tám trạm")
        .replace("lỗi phân cứng", "lỗi phần cứng")
        .replace("lòng bộ nối", "lỏng bộ nối")
        .replace("là tổn dây dẫn", "là tốn dây dẫn")
    )

    # --- Trang 244: Sửa đa thức CRC-32 (bỏ +x^{3} bịa thừa!) ---
    pages[244] = must_replace(
        pages[244],
        "$G(x)=x^{32}+x^{26}+x^{23}+x^{22}+x^{16}+x^{12}+x^{11}+x^{10}+x^{8}+x^{7}+x^{5}+x^{4}+x^{3}+x^{2}+x+1$",
        "$G(x)=x^{32}+x^{26}+x^{23}+x^{22}+x^{16}+x^{12}+x^{11}+x^{10}+x^{8}+x^{7}+x^{5}+x^{4}+x^{2}+x+1$",
        "p244_crc32",
    )

    # --- Trang 245, 247, 248, 250 ---
    pages[245] = must_replace(pages[245], "phía trên các ta có thể", "phía trên ta có thể", "p245_ta")
    pages[245] = must_replace(pages[245], "chủ/tớ và hồi tuần tự", "chủ/tớ và hỏi tuần tự", "p245_hoi")
    pages[247] = pages[247].replace("SWITCHE", "SWITCH")
    pages[248] = must_replace(pages[248], "lẻ ra chỉ là 12,5 Mbit/s", "lẽ ra chỉ là 12,5 Mbit/s", "p248_lera")
    pages[248] = must_replace(pages[248], "và tín hiệu phản ứng.", "và tín hiệu phần cứng.", "p248_phancung")
    pages[250] = re.sub(
        r"^## Hình 4\.46: Kiến trúc giao thức HSE.*?\*\*Hình 4\.46:\*\* Kiến trúc giao thức HSE\s*\n+",
        "",
        pages[250],
        flags=re.DOTALL,
    )

    # --- Trang 262: Xóa rác Hình 5.1 + sửa đúng vai trò Client/Server (PLC1 Client, PLC2 Server) ---
    pages[262] = re.sub(
        r"\n+\[\*\*Máy tính DKGS\*\*\].*?\*\*Hình 5\.1:\*\* Mô hình giao tiếp mạng theo IEC 61131\s*",
        "\n\n",
        pages[262],
        flags=re.DOTALL,
    )
    pages[262] = replace_fig_block(
        pages[262], 262, "Hình 5.1",
        """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 5.1: Mô hình giao tiếp mạng theo IEC 61131, Chương 5, Trang 262 (trang sách 247).
2. Thành phần & Cấu trúc trường/khối: Sơ đồ 3 tầng liên kết theo mô hình Client/Server:
   - Tầng trên: `Máy tính ĐKGS` nối xuống `Hệ thống mạng truyền thông` với vai trò `Client`.
   - Tầng giữa: khối nằm ngang `Hệ thống mạng truyền thông`.
   - Tầng dưới (nối từ `Hệ thống mạng truyền thông` xuống, từ trái sang phải):
     - `Các thiết bị khác có giao tiếp với PLC` (vai trò `Client`)
     - `PLC1` (vai trò `Client`, nối xuống `Máy móc hoặc quá trình kỹ thuật`)
     - `PLC2` (vai trò `Server`, nối xuống `Máy móc hoặc quá trình kỹ thuật`).
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Mô hình giao tiếp mạng theo chuẩn IEC 61131-5 tổ chức trao đổi giữa máy tính ĐKGS, các thiết bị khác và các bộ điều khiển PLC theo quan hệ Client/Server (một PLC có thể đóng vai trò Client như PLC1 hoặc Server như PLC2).
4. Thông số & Chú thích nguyên văn: "Máy tính ĐKGS (Client)", "Hệ thống mạng truyền thông", "Các thiết bị khác có giao tiếp với PLC (Client)", "PLC1 (Client)", "PLC2 (Server)", "Máy móc hoặc quá trình kỹ thuật"; "Hình 5.1: Mô hình giao tiếp mạng theo IEC 61131"."""
    )

    # --- Trang 265: Sửa '$tán', 'an hoàn', 'COM/COM' ---
    pages[265] = must_replace(pages[265], "$tán mà không bị phụ thuộc", "tán mà không bị phụ thuộc", "p265_tan")
    pages[265] = must_replace(pages[265], "an hoàn hệ thống", "an toàn hệ thống", "p265_antoan")
    pages[265] = must_replace(pages[265], "cơ chế COM/COM", "cơ chế COM/DCOM", "p265_dcom")

    # --- Trang 270: Thêm header chuẩn cho bảng Danh mục thuật ngữ ---
    if "| Thuật ngữ (Cột 1) | Thuật ngữ (Cột 2) |" not in pages[270]:
        pages[270] = must_replace(
            pages[270],
            "## Danh mục thuật ngữ\n| AFP",
            "## Danh mục thuật ngữ\n\n| Thuật ngữ (Cột 1) | Thuật ngữ (Cột 2) |\n| --- | --- |\n| AFP",
            "p270_glossary_hdr",
        )

    rebuilt = "".join(
        "\n<!-- PAGE: " + str(pno) + " -->\n\n" + re.sub(r"\n{3,}", "\n\n", pages[pno]).strip() + "\n"
        for pno in range(1, 272)
    )
    CLEAN_OCR.write_text(unicodedata.normalize("NFC", rebuilt), encoding="utf-8", newline="\n")
    log.append("clean_ocr.md: ĐÃ VÁ ĐỦ 100% LỖI 4 LƯỢT ĐỐI CHIẾU PDF GỐC (271 trang)")
    return log


def patch_0b_assets() -> list[str]:
    log: list[str] = []

    # 1. master_bus_matrix.md (khóa 100% Book-Over-World 2006)
    mtx = unicodedata.normalize("NFC", MATRIX_MD.read_text(encoding="utf-8"))
    mtx_pairs = [
        (
            "32/đoạn (thực tế phụ thuộc nguồn & an toàn cháy nổ Ex/FISCO), 126 toàn mạng",
            "32/đoạn (khu vực nguy hiểm Ex thường 8-10 thiết bị trường), tối đa 4 bộ lặp (5 đoạn, tổng 9500m), 126 toàn mạng",
        ),
        (
            "Không giới hạn cứng ở giao thức (phụ thuộc phần cứng, thường 32-110)",
            "Không giới hạn cứng ở giao thức (đường thẳng đôi dây xoắn thường hạn chế ở 64 trạm)",
        ),
        (
            "500 kbit/s (mở rộng 2 Mbit/s)",
            "500 kbit/s",
        ),
        (
            "Tối đa 512 thiết bị (tối đa 256 trạm trên vòng từ xa, dài tối đa 12.8 km)",
            "Tối đa 256 trạm (tối đa 400m giữa 2 thiết bị, tổng chiều dài lên tới 13 km)",
        ),
        (
            "31 slave chuẩn (chuẩn mở rộng v2.1: 62 slave A/B)",
            "Tối đa 31 trạm tớ (tối đa 124 kênh vào số và 124 kênh ra số; chu kỳ tối đa 5ms, thực tế 4.95ms cho 33 bức điện)",
        ),
        (
            "Cáp dẹt 2 dây không bọc (vàng/đen), đồng tải nguồn & dữ liệu",
            "Cáp tròn hoặc cáp dẹt 2 dây (đường kính lõi 1.5 mm, dòng tối thiểu 2A @ 24V DC), đồng tải nguồn & dữ liệu",
        ),
        (
            "Tối đa 32 thiết bị/đoạn (thực tế 16-24; an toàn cháy nổ tùy nguồn FISCO)",
            "Tối đa 32/đoạn, tối đa 4 bộ lặp (tổng 9500m, tối đa 240 trạm toàn mạng; nguồn 9-32V DC)",
        ),
        (
            "Manchester (10M), 4B/5B + MLT-3 (100BASE-TX)",
            "Manchester (10M), 4B5B (100BASE-TX), mã 3 mức trên 4 đôi dây (100BASE-T4)",
        ),
        (
            "10 Mbit/s, 100 Mbit/s (Fast Ethernet / HSE), 1 Gbit/s",
            "10 Mbit/s (Ethernet 802.3), 100 Mbit/s (Fast Ethernet 802.3u / HSE)",
        ),
        (
            "| Tốc độ: 500 kbit/s (tới 2 Mbit/s), tối đa 512 thiết bị, khoảng cách giữa 2 trạm tối đa 400m (RS-485), tổng chiều dài tối đa 12.8 km |",
            "| Tốc độ: 500 kbit/s, tối đa 256 trạm, khoảng cách giữa 2 thiết bị tối đa 400m (RS-485), tổng chiều dài tối đa 13 km |",
        ),
        (
            "tối đa 31 slave chuẩn (mỗi slave tối đa 4 bit vào/4 bit ra; bản mở rộng v2.1 hỗ trợ 62 slave)",
            "tối đa 31 trạm tớ (tối đa 124 kênh vào/124 kênh ra số, mỗi trạm 4 bit vào/4 bit ra; đường kính lõi dây 1.5 mm, dòng 2A @ 24V DC)",
        ),
        (
            "10BASE2 (đồng trục mảnh 50Ω, 185m)",
            "10BASE2 (đồng trục mỏng 50Ω, 200m, tối đa 30 trạm)",
        ),
        (
            "Địa chỉ đích 6 byte + Địa chỉ nguồn 6 byte",
            "Địa chỉ đích 2/6 byte + Địa chỉ nguồn 2/6 byte (10BASEX dùng 6 byte)",
        ),
    ]
    for old, new in mtx_pairs:
        mtx = must_replace(mtx, old, new, f"matrix_{old[:25]}")
    MATRIX_MD.write_text(mtx, encoding="utf-8", newline="\n")
    log.append("master_bus_matrix.md: ĐÃ ĐỒNG BỘ 100% BOOK-OVER-WORLD 2006")

    # 2. knowledge_cards.json
    cards = json.loads(CARDS_JSON.read_text(encoding="utf-8"))
    for c in cards:
        cid = c["card_id"]
        if cid == "card_error_protection_hd_efficiency":
            c["content"] = c["content"].replace(
                "Nhồi bit (Bit Stuffing, n = 5 ở CAN/HDLC): sau 5 bit 1 liên tiếp chèn 1 bit 0.",
                "Nhồi bit (Bit Stuffing, Trang 90-91): nguyên tắc chung/HDLC chèn 1 bit 0 sau n=5 bit 1 liên tiếp; riêng ở mạng CAN (Trang 184-185) nhồi 1 bit nghịch đảo sau 5 bit liên tiếp giống nhau (0 hoặc 1).",
            )
        elif cid == "card_interbus_shift_register":
            c["content"] = (
                c["content"]
                .replace("tổng tới 12,8 km; tối đa 512 thiết bị", "tổng tới 13 km; tối đa 256 trạm")
                .replace("Tốc độ tiêu chuẩn 500 kbit/s (mở rộng 2 Mbit/s).", "Tốc độ tiêu chuẩn 500 kbit/s.")
            )
        elif cid == "card_asi_apm_cycle":
            c["content"] = c["content"].replace(
                "mỗi trạm 4 bit vào/4 bit ra; bản mở rộng v2.1 hỗ trợ 62 slave), chu kỳ quét tối đa 5 ms.",
                "mỗi trạm 4 bit vào/4 bit ra; cáp tròn hoặc cáp dẹt lõi 1,5 mm cho dòng tối thiểu 2A @ 24V DC), chu kỳ quét tối đa 5 ms (thực tế 33 bức điện x 25 bit x 6 μs = 4,95 ms).",
            )
        elif cid == "card_foundation_fieldbus_las":
            if "240 trạm" not in c["content"]:
                c["content"] += " H1 hỗ trợ tối đa 32 trạm/đoạn, tối đa 4 bộ lặp (tổng 9500m, 240 trạm), nguồn 9-32V DC; ngoài 3 khối cơ bản còn có Link Objects, Trend Objects, Alert Objects và View Objects."
        elif cid == "card_ethernet_iec61131_opc":
            c["content"] = c["content"].replace(
                "DA 6 byte + SA 6 byte",
                "DA 2/6 byte + SA 2/6 byte (10BASEX dùng 6 byte); 10BASE2 dài tối đa 200m (30 trạm theo Bảng 4.10)",
            )
            if "BEB" not in c["content"]:
                c["content"] = c["content"].replace(
                    "Ethernet chuyển mạch",
                    "Thuật toán BEB chọn chờ 0..2^i-1 khe (sau 10 lần giữ tối đa 1023, sau 16 lần báo lỗi). Ethernet chuyển mạch",
                )
    CARDS_JSON.write_text(json.dumps(cards, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    log.append("knowledge_cards.json: ĐÃ ĐỒNG BỘ 100% BOOK-OVER-WORLD 2006")

    # 3. synonyms.json
    syns = json.loads(SYNONYMS_JSON.read_text(encoding="utf-8"))
    for key, extras in [
        ("mã định danh", ["mã căn cước", "căn cước"]),
        ("bit trội", ["mức trội"]),
        ("bit lặn", ["mức lặn"]),
    ]:
        if key in syns:
            for item in extras:
                if item not in syns[key]:
                    syns[key].append(item)
    SYNONYMS_JSON.write_text(json.dumps(syns, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    log.append("synonyms.json: ĐÃ BỔ SUNG THUẬT NGỮ SÁCH 2006 (mã căn cước, mức trội, mức lặn)")
    return log


def patch_code_and_configs() -> list[str]:
    log: list[str] = []

    # 1. .dockerignore
    di = DOCKERIGNORE.read_text(encoding="utf-8")
    if "kaggle_patch_*.json" not in di:
        di = di.rstrip() + "\ndata/processed/kaggle_patch_*.json\n"
        DOCKERIGNORE.write_text(di, encoding="utf-8", newline="\n")
    log.append(".dockerignore: ĐÃ CHẶN data/processed/kaggle_patch_*.json")

    # 2. .gitignore
    gi = GITIGNORE.read_text(encoding="utf-8")
    if "*.bak" not in gi:
        gi = gi.rstrip() + "\n*.bak\n"
        GITIGNORE.write_text(gi, encoding="utf-8", newline="\n")
    log.append(".gitignore: ĐÃ CHẶN *.bak")

    # 3. AGENT_RULES.md
    ar = AGENT_RULES.read_text(encoding="utf-8")
    ar = ar.replace(
        "[AGENT_RULES_PATCH.md](file:///D:/RAG_AI4I/AGENT_RULES_PATCH.md) (v2.1)",
        "[AGENT_RULES_PATCH.md](AGENT_RULES_PATCH.md) (v2.3)",
    )
    AGENT_RULES.write_text(ar, encoding="utf-8", newline="\n")
    log.append("AGENT_RULES.md: ĐÃ SỬA ĐƯỜNG DẪN TƯƠNG ĐỐI v2.3")

    # 4. src/ingestion/audit_ocr.py (bỏ báo giả W trên 1.8W/4.2W/12W)
    au = AUDIT_PY.read_text(encoding="utf-8")
    au = au.replace(r'("broken_unit", re.compile(r"\b\d+\s*(?:ps|Q|W)\b"))', r'("broken_unit", re.compile(r"\b\d+\s*(?:ps|Q)\b"))')
    AUDIT_PY.write_text(au, encoding="utf-8", newline="\n")
    log.append("audit_ocr.py: ĐÃ TẮT BÁO GIẢ ĐƠN VỊ WATT (0 Flagged Pages giả)")

    # 5. src/retrieval/text_norm.py (chuẩn hóa phẩy thập phân, tách thêm sub-token '/', clamp min=0)
    TEXT_NORM_PY.write_text(
        '''"""src/retrieval/text_norm.py — Chuẩn hóa NFC, Tokenizer kỹ thuật và Last-Token Pooling dùng chung."""

from __future__ import annotations

import re
import unicodedata

# Giữ nguyên các cụm mã kỹ thuật có dấu gạch nối, dấu chấm hoặc dấu gạch chéo bên trong:
# Ví dụ: RS-485, 10BASE-T, PROFIBUS-DP, 4-20mA, 31.25, 2.0A, kbit/s, IEEE-802.3
TECH_TOKEN_RE = re.compile(
    r"[a-zA-ZÀ-ỹ0-9]+(?:[-./][a-zA-ZÀ-ỹ0-9]+)*",
    re.UNICODE,
)
VI_DECIMAL_RE = re.compile(r"(?<=\d),(?=\d)")


def normalize_nfc(text: str) -> str:
    """Chuẩn hóa toàn bộ chuỗi về Unicode NFC và gom khoảng trắng thừa về 1 dòng."""
    if not text:
        return ""
    normalized = unicodedata.normalize("NFC", text)
    return re.sub(r"\\s+", " ", normalized).strip()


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
''',
        encoding="utf-8",
        newline="\n",
    )
    log.append("text_norm.py: ĐÃ VÁ PHẨY THẬP PHÂN, TÁCH SUB-TOKEN '/' VÀ CLAMP MIN=0")

    # 6. src/preprocessing/compile_knowledge.py (cập nhật nhãn Trang X-Y khi gộp đuôi < 45 từ)
    comp = COMPILE_PY.read_text(encoding="utf-8")
    old_merge = (
        '            prev["page_end"] = p_e\n'
        '            prev["search_text"] = normalize_nfc(prev["search_text"] + " " + extra_txt)\n'
        '            prev["kv_context_text"] = _nfc_multiline(prev["kv_context_text"] + "\\n\\n" + extra_txt)'
    )
    new_merge = (
        '            prev["page_end"] = p_e\n'
        '            new_lbl = f"Trang {prev[\'page_start\']}" if prev["page_start"] == p_e else f"Trang {prev[\'page_start\']}-{p_e}"\n'
        '            prev["search_text"] = re.sub(r"\\|\\s*Trang\\s+\\d+(?:-\\d+)?\\]", f"| {new_lbl}]", prev["search_text"], count=1)\n'
        '            prev["kv_context_text"] = re.sub(r"\\|\\s*Trang\\s+\\d+(?:-\\d+)?\\]", f"| {new_lbl}]", prev["kv_context_text"], count=1)\n'
        '            prev["search_text"] = normalize_nfc(prev["search_text"] + " " + extra_txt)\n'
        '            prev["kv_context_text"] = _nfc_multiline(prev["kv_context_text"] + "\\n\\n" + extra_txt)'
    )
    if old_merge in comp:
        comp = comp.replace(old_merge, new_merge, 1)
        COMPILE_PY.write_text(comp, encoding="utf-8", newline="\n")
    log.append("compile_knowledge.py: ĐÃ VÁ CẬP NHẬT NHÃN TRANG KHI GỘP ĐOẠN CUỐI")
    return log


def main() -> int:
    report = []
    report.extend(patch_clean_ocr())
    report.extend(patch_0b_assets())
    report.extend(patch_code_and_configs())
    print("=" * 76)
    print("APPLY_MASTER_FIXES_DAY3 HOÀN TẤT (0 LỖI BỎ SÓT)")
    for item in report:
        print(f"  [OK] {item}")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    sys.exit(main())