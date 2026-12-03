"""src/ingestion/fix_p213_p232.py — Vá dứt điểm Hình 4.23 (Trang 213) và chèn Hình 4.35 (Trang 232)."""

from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

CLEAN_OCR = Path("data/processed/clean_ocr.md")
PAGE_RE = re.compile(r"^<!--\s*PAGE:\s*(\d+)\s*-->$", re.MULTILINE)

BLOCK_213_RE = re.compile(
    r"<!-- TIER3B2_FIG_START: 213 -->.*?<!-- TIER3B2_FIG_END: 213 -->",
    re.DOTALL,
)
BLOCK_232_RE = re.compile(
    r"\n*<!-- TIER3B2_FIG_START: 232 -->.*?<!-- TIER3B2_FIG_END: 232 -->\n*",
    re.DOTALL,
)
BROKEN_TBL_213_RE = re.compile(
    r"\n*\| Dữ liệu tham số m \| Chu kỳ m \| Dữ liệu tham số m \|.*?"
    r"\| Trạm n-1 \| Trạm n \| FCS \|\n*",
    re.DOTALL,
)

FIG_4_23_FIXED = """<!-- TIER3B2_FIG_START: 213 -->
[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 4.23: Giao thức truyền INTERBUS, Chương 4, Trang 213 (trang sách 198).
2. Thành phần & Cấu trúc trường/khối:
   - Khung tổng hợp cơ sở ở hàng dưới cùng (`Chu kỳ 1`), lần lượt từ trái sang phải:
     - `Loop-back` (đầu khung)
     - `Trạm 1`: `Dữ liệu quá trình`
     - `Trạm 2`: `Dữ liệu quá trình`
     - `Trạm 3`: gồm 2 ô nối tiếp là `Dữ liệu quá trình` và khe `Dữ liệu tham số 1`
     - (khoảng giữa nối tiếp các trạm): `Chu kỳ 1`
     - `Trạm n - 1`: khe `Dữ liệu tham số 1`
     - `Trạm n`: `Dữ liệu quá trình`
     - `FCS` (cuối khung — kiểm lỗi khung)
   - Các khối dữ liệu tham số xếp chồng theo từng chu kỳ bus liên tiếp ngay phía trên khe tham số của `Trạm 3` và `Trạm n - 1`:
     - `Chu kỳ 2`: `Dữ liệu tham số 2` (tại `Trạm 3`) và `Dữ liệu tham số 2` (tại `Trạm n - 1`)
     - `Chu kỳ 3`: `Dữ liệu tham số 3` (tại `Trạm 3`) và `Dữ liệu tham số 3` (tại `Trạm n - 1`)
     - `...` (các chu kỳ trung gian)
     - `Chu kỳ m`: `Dữ liệu tham số m` (tại `Trạm 3`) và `Dữ liệu tham số m` (tại `Trạm n - 1`)
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Minh họa nguyên tắc truyền kết hợp dữ liệu quá trình tuần hoàn và dữ liệu tham số trong INTERBUS. Mỗi trạm có nhu cầu trao đổi tham số được cấp khe thời gian 2–16 Byte đi kèm khung tổng hợp; một khối dữ liệu tham số lớn được lớp liên kết dữ liệu tự động chia thành m phần nhỏ gửi lần lượt qua m chu kỳ bus (`Chu kỳ 1` đến `Chu kỳ m`) mà không ảnh hưởng đáng kể tới việc trao đổi dữ liệu quá trình tuần hoàn.
4. Thông số & Chú thích nguyên văn: "Loop-back", "Trạm 1", "Trạm 2", "Trạm 3", "Trạm n - 1", "Trạm n", "Dữ liệu quá trình", "Dữ liệu tham số 1", "Dữ liệu tham số 2", "Dữ liệu tham số 3", "Dữ liệu tham số m", "Chu kỳ 1", "Chu kỳ 2", "Chu kỳ 3", "Chu kỳ m", "FCS"; "Hình 4.23: Giao thức truyền INTERBUS".
<!-- TIER3B2_FIG_END: 213 -->"""

FIG_4_35_FIXED = """<!-- TIER3B2_FIG_START: 232 -->
[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 4.35: Các cơ chế giao tiếp trong Foundation Fieldbus, Chương 4, Trang 232 (trang sách 217).
2. Thành phần & Cấu trúc trường/khối: Gồm 2 sơ đồ xếp chồng từ trên xuống dưới, mỗi sơ đồ có khối `LAS` bên trái nối qua đường bus ngang chung tới 3 trạm thiết bị phía dưới:
   - `(a) Giao tiếp lập lịch`:
     - Trạm điều phối bên trái: `LAS` chứa danh sách lịch `Schedule` (`a`, `b`, `...`, mũi tên con trỏ chỉ vào `a`).
     - 3 trạm phía dưới bus (từ trái sang phải): `publisher` (chứa bộ đệm `Dữ liệu a`), `subscriber` (nhận `Dữ liệu a`), `subscriber` (nhận `Dữ liệu a`).
     - Luồng mũi tên nét đứt: `LAS` gửi thông báo `CD(a)` (Compel Data) xuống `publisher` -> `publisher` phát đồng loạt `Thông báo` mang `Dữ liệu a` lên bus tới đồng thời cả hai trạm `subscriber`.
   - `(b) Giao tiếp không lập lịch`:
     - Trạm điều phối bên trái: `LAS` chứa danh sách sống `Live List` (`x`, `y`, `z`, mũi tên con trỏ chỉ vào `x`).
     - 3 trạm phía dưới bus (từ trái sang phải): `server x` (chứa `Dữ liệu`), trạm `y`, `client z` (nhận `Dữ liệu`).
     - Luồng mũi tên nét đứt: `LAS` gửi lệnh `PT(x)` (Pass Token) xuống `server x` -> `server x` gửi `Thông báo` mang `Dữ liệu` qua bus trực tiếp tới `client z`.
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Lớp liên kết dữ liệu của Foundation Fieldbus quy định 2 cơ chế do `LAS` (Link Active Scheduler) điều phối: (a) giao tiếp lập lịch dùng cho dữ liệu quá trình tuần hoàn theo mô hình Publisher/Subscriber nhờ thông báo `CD` (`Compel Data`); (b) giao tiếp không lập lịch dùng cho truyền tham số và cảnh báo xen giữa các khoảng lịch nhờ danh sách sống `Live List` và lệnh chuyển thẻ bài `PT` (`Pass Token`) theo mô hình Client/Server.
4. Thông số & Chú thích nguyên văn: "(a) Giao tiếp lập lịch", "LAS", "Schedule (a, b)", "CD(a)", "Thông báo", "Dữ liệu a", "publisher", "subscriber"; "(b) Giao tiếp không lập lịch", "Live List (x, y, z)", "PT(x)", "Thông báo", "Dữ liệu", "server x", "y", "client z"; "Hình 4.35: Các cơ chế giao tiếp trong Foundation Fieldbus".
<!-- TIER3B2_FIG_END: 232 -->"""


def split_pages(text: str) -> dict[int, str]:
    matches = list(PAGE_RE.finditer(text))
    pages: dict[int, str] = {}
    for i, m in enumerate(matches):
        pno = int(m.group(1))
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        pages[pno] = text[start:end].strip()
    return pages


def main() -> int:
    raw = unicodedata.normalize("NFC", CLEAN_OCR.read_text(encoding="utf-8"))
    pages = split_pages(raw)
    assert len(pages) == 271, f"Kỳ vọng 271 trang, thấy {len(pages)}"

    # 1. Vá Trang 213: xóa bảng OCR hỏng của Hình 4.23 và thay thế khối lặp bằng bản chuẩn 4 phần
    p213 = BROKEN_TBL_213_RE.sub("\n\n", pages[213])
    if BLOCK_213_RE.search(p213):
        p213 = BLOCK_213_RE.sub(FIG_4_23_FIXED, p213, count=1)
    else:
        p213 = p213.rstrip() + "\n\n" + FIG_4_23_FIXED
    pages[213] = re.sub(r"\n{3,}", "\n\n", p213).strip()

    # 2. Vá Trang 232: chèn Hình 4.35 lên đầu trang (trước ## 4.7.4 Cấu trúc bức điện)
    p232 = BLOCK_232_RE.sub("\n\n", pages[232]).strip()
    pages[232] = (FIG_4_35_FIXED + "\n\n" + p232).strip()

    rebuilt = "".join(
        f"\n<!-- PAGE: {pno} -->\n\n{pages[pno].strip()}\n" for pno in range(1, 272)
    )
    CLEAN_OCR.write_text(unicodedata.normalize("NFC", rebuilt), encoding="utf-8", newline="\n")
    print("FIX_P213_P232 DONE | fixed Hình 4.23 (tr.213) & inserted Hình 4.35 (tr.232)")
    return 0


if __name__ == "__main__":
    sys.exit(main())