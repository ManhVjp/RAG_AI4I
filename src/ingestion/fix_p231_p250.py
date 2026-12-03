"""src/ingestion/fix_p231_p250.py — Xóa khối từ chối giả ở Trang 231, chuẩn hóa Hình 4.46 Trang 250 & .dockerignore."""

from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

CLEAN_OCR = Path("data/processed/clean_ocr.md")
DOCKERIGNORE = Path(".dockerignore")

BLOCK_231_RE = re.compile(
    r"\n*<!-- TIER3B2_FIG_START: 231 -->.*?<!-- TIER3B2_FIG_END: 231 -->\n*",
    re.DOTALL,
)
BLOCK_250_RE = re.compile(
    r"<!-- TIER3B2_FIG_START: 250 -->.*?<!-- TIER3B2_FIG_END: 250 -->",
    re.DOTALL,
)

# Chuẩn 100% theo ảnh scan gốc page_250.jpg (trang sách 235) — giữ nguyên văn Book-Over-World
FIG_4_46_FIXED = """<!-- TIER3B2_FIG_START: 250 -->
[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 4.46: Kiến trúc giao thức HSE, Chương 4, Trang 250 (trang sách 235).
2. Thành phần & Cấu trúc trường/khối: Sơ đồ kiến trúc phân tầng của Foundation Fieldbus HSE (High Speed Ethernet):
   - Cột trái (trên lớp TCP/UDP): khối `NMA VFD` chứa từ trên xuống gồm `OD`, khối nét đứt `SMIB` và khối nét đứt `NMIB`.
   - Hàng trên cùng (từ trái sang phải, bên phải `NMA VFD`): `HSE SMK`, `HSE LRE`, `H1 Interface 1` nối qua `Bridge` tới `H1 Interface N`, `FBAP VFD 1` (chứa `OD`) nối nét đứt tới `FBAP VFD n` (chứa `OD`), và `HSE Management Agent` (góc trên phải).
   - Hàng giữa (dưới `HSE SMK..FBAP VFD n`, trên `TCP`/`UDP`): khối rộng `Field Device Access Agent` (bên trái-giữa) và khối `DHCP, SNTP, SNMP` (bên phải, ngay dưới `HSE Management Agent`).
   - Cột ngoài cùng bên phải (chạy dọc từ dưới `HSE Management Agent` xuống đáy): khối `HSE MIB`.
   - Ngăn giao thức Ethernet/IP bên dưới (từ trên xuống dưới): hàng `TCP` | `UDP` -> hàng `IP` -> hàng đáy `IEEE 802.3 (lớp Vật lý + MAC)`.
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: HSE sử dụng hoàn toàn lớp vật lý và lớp MAC theo chuẩn IEEE 802.3 (Fast Ethernet 100 Mbit/s) cùng bộ giao thức IP, TCP, UDP và các dịch vụ chuẩn DHCP, SNTP, SNMP. Phía trên tích hợp các thành phần quản lý hệ thống/mạng (`HSE Management Agent`, `HSE SMK`, `HSE LRE`, `NMA VFD`, `HSE MIB`), ứng dụng khối chức năng (`FBAP VFD 1..n`), tác tử truy nhập thiết bị trường (`Field Device Access Agent`) và cầu nối (`Bridge` cùng `H1 Interface 1..N`) để ghép nối các nhánh Fieldbus H1.
4. Thông số & Chú thích nguyên văn:
   - NMA: Network Management Agent (Điệp viên quản trị mạng)
   - VFD: Virtual Field Device (Thiết bị trường ảo)
   - OD: Object Directory (Thư mục đối tượng)
   - SMIB: System Management Information Base (Cơ sở thông tin quản lý hệ thống)
   - NMIB: Network Management Information Base (Cơ sở thông tin quản trị mạng)
   - SMK: System Management Kernel (Nhân quản trị hệ thống)
   - LRE: LAN Redundancy Entity
   - DHCP: Dynamic Host Control Protocol (Giao thức điều khiển cấp phát địa chỉ động)
   - SNTP: Simple Network Time Protocol (Giao thức thời gian mạng đơn giản)
   - SNMP: Simple Network Management Protocol (Giao thức quản trị mạng đơn giản)
   - FBFA: Function Block Application (Ứng dụng khối chức năng)
   - "Hình 4.46: Kiến trúc giao thức HSE"
<!-- TIER3B2_FIG_END: 250 -->"""


def main() -> int:
    text = unicodedata.normalize("NFC", CLEAN_OCR.read_text(encoding="utf-8"))

    # 1. Xóa khối từ chối ở Trang 231 (ảnh gốc trang 216 không có hình vẽ; Hình 4.35 nằm ở Trang 232)
    text, n231 = BLOCK_231_RE.subn("\n\n", text, count=1)

    # 2. Thay thế khối Hình 4.46 ở Trang 250 theo đúng 100% ảnh gốc
    text, n250 = BLOCK_250_RE.subn(FIG_4_46_FIXED, text, count=1)

    text = unicodedata.normalize("NFC", re.sub(r"\n{3,}", "\n\n", text))
    CLEAN_OCR.write_text(text, encoding="utf-8", newline="\n")

    # 3. Bổ sung 2 dòng chặn tệp trung gian Luồng A vào .dockerignore nếu chưa có
    added_di: list[str] = []
    if DOCKERIGNORE.exists():
        di_text = DOCKERIGNORE.read_text(encoding="utf-8")
        di_lines = {ln.strip() for ln in di_text.splitlines() if ln.strip()}
        for rule in ("data/processed/*.bak", "data/processed/figures_tier3b*.json"):
            if rule not in di_lines:
                di_text = di_text.rstrip() + "\n" + rule + "\n"
                added_di.append(rule)
        if added_di:
            DOCKERIGNORE.write_text(di_text, encoding="utf-8", newline="\n")

    print(f"FIX_P231_P250 DONE | removed_p231_refusal={n231} | fixed_p250_fig446={n250} | dockerignore_added={added_di}")
    return 0


if __name__ == "__main__":
    sys.exit(main())