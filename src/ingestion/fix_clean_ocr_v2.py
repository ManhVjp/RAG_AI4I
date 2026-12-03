"""src/ingestion/fix_clean_ocr_v2.py — Vá tổng lực cấu trúc, đảo trang 81, tiêu đề chạy, chính tả và Hình 4.3/4.9."""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import unicodedata
from pathlib import Path

CLEAN_OCR_PATH = Path("data/processed/clean_ocr.md")
PAGE_HEADER_RE = re.compile(r"^<!--\s*PAGE:\s*(\d+)\s*-->$", re.MULTILINE)
TIER3B2_BLOCK_RE = re.compile(
    r"<!-- TIER3B2_FIG_START: (\d+) -->.*?<!-- TIER3B2_FIG_END: \1 -->",
    re.DOTALL,
)

# Trang mở đầu chính thức của 5 chương (chỉ giữ `# Chương X:` tại đúng 5 trang này)
CHAPTER_START_PAGES = {16, 26, 117, 149, 253}

# Tiêu đề chạy (running header) không có số mục xuất hiện ở đầu trang
KNOWN_RUNNING_HEADERS = {
    "mạng truyền thông công nghiệp",
    "cơ sở kỹ thuật",
    "các thành phần hệ thống mạng",
    "các hệ thống bus tiêu biểu",
    "một số vấn đề trong tích hợp hệ thống",
    "phương tiện truyền dẫn",
    "phần mềm trong hệ thống mạng",
    "thiết bị liên kết mạng",
    "profibus",
    "can",
    "devicenet",
    "modbus",
    "interbus",
    "as-i",
    "as-interface",
    "foundation fieldbus",
    "ethernet",
}

SEC_NUM_LINE_RE = re.compile(r"^(?:#{1,4}\s*|\*\*)(\d+\.\d+(?:\.\d+)?)\.?[\s:]+(.+?)(?:\*\*)?$")
STANDALONE_PAGE_NUM_RE = re.compile(
    r"^(?:#{1,3}\s*|\*\*)?(?:Trang\s*)?\d{1,3}(?:\*\*)?$",
    re.IGNORECASE,
)

# Khối mô tả chuẩn 4 phần cho Hình 4.3 (Trang 156, sách 141) — vá thiếu SRD & cụt mục 4
FIG_4_3_FIXED = """<!-- TIER3B2_FIG_START: 156 -->
[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 4.3: Các dịch vụ truyền dữ liệu PROFIBUS, Chương 4, Trang 156 (trang sách 141).
2. Thành phần & Cấu trúc trường/khối: Chia làm 2 nhóm lớn gồm 4 biểu đồ tuần tự trao đổi khung giữa trạm chủ và các trạm tớ:
   - Dịch vụ không tuần hoàn (Truyền thông báo):
     - Gửi dữ liệu không xác nhận (SDN — broadcast/multicast): Trạm gửi truyền 1 chiều khung `Dữ liệu` tới tất cả các trạm (địa chỉ 127), không có khung phản hồi.
     - Gửi dữ liệu với xác nhận (SDA): Trạm gửi truyền khung `Dữ liệu` sang trạm nhận; trạm nhận trả lại khung `Xác nhận` (hoặc ký tự ngắn SC = E5H).
     - Gửi và yêu cầu dữ liệu (SRD): Trạm gửi truyền khung `Dữ liệu` yêu cầu sang trạm nhận; trạm nhận gửi trả lại khung `Dữ liệu` đáp ứng.
   - Dịch vụ tuần hoàn:
     - Gửi và yêu cầu dữ liệu tuần hoàn (CSRD): Trạm chủ tự động thực hiện hỏi tuần tự (polling) từng trạm theo chu kỳ (`Trạm n` trao đổi `Dữ liệu` 2 chiều -> `Trạm n+1` trao đổi `Dữ liệu` 2 chiều -> `Trạm n+2` trao đổi `Dữ liệu` 2 chiều).
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: 4 dịch vụ thuộc lớp 2 (FDL) dùng chung cho FMS, DP và PA; SDN/SDA/SRD dùng cho dữ liệu bất thường (mỗi lần cần yêu cầu từ lớp trên), còn CSRD chỉ cần 1 yêu cầu duy nhất rồi lớp 2 tự động polling tuần hoàn giúp dữ liệu quá trình luôn sẵn sàng.
4. Thông số & Chú thích nguyên văn: "Dịch vụ không tuần hoàn (Truyền thông báo)", "Gửi dữ liệu không xác nhận (SDN) (broadcast)", "Gửi dữ liệu với xác nhận (SDA)", "Gửi và yêu cầu dữ liệu (SRD)", "Dịch vụ tuần hoàn", "Gửi và yêu cầu dữ liệu tuần hoàn (CSRD)", "Trạm n", "Trạm n+1", "Trạm n+2", "Dữ liệu", "Xác nhận"; "Hình 4.3: Các dịch vụ truyền dữ liệu PROFIBUS".
<!-- TIER3B2_FIG_END: 156 -->"""

# Khối mô tả chuẩn 4 phần cho Hình 4.9 (Trang 173, sách 158) — đọc trực tiếp từ ảnh scan gốc
FIG_4_9_FIXED = """<!-- TIER3B2_FIG_START: 173 -->
[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 4.9: Cấu hình ghép nối PROFIBUS-DP/PA, Chương 4, Trang 173 (trang sách 158).
2. Thành phần & Cấu trúc trường/khối:
   - Phía trên đường bus ngang `PROFIBUS-DP` (có 2 đầu chặn trở đầu cuối): gồm hai trạm chủ `PLC (DP-Master)` (bên trái) và `PC (DP-Master)` (bên phải).
   - Phía dưới đường bus `PROFIBUS-DP` (từ trái sang phải): một thiết bị chấp hành/đo, một khối `I/O phân tán (DP-Slave)` và bộ chuyển đổi `DP/PA-Link (DP-Slave)`.
   - Nhánh mở rộng sang bên phải từ `DP/PA-Link (DP-Slave)`: nối vào đoạn bus `PROFIBUS-PA` nằm bên trong vùng nguy hiểm cháy nổ có biểu tượng lục giác `Ex`, kết nối trực tiếp các thiết bị trường PA (cảm biến/transmitter và cơ cấu chấp hành).
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Vì PROFIBUS-PA dùng chung lớp FDL với PROFIBUS-DP, bộ chuyển đổi `DP/PA-Link` (hoặc `DP/PA-Coupler`) đóng vai trò một `DP-Slave` trên nhánh RS-485 của PROFIBUS-DP để ghép nối và ánh xạ các thiết bị trường PROFIBUS-PA (dùng MBP an toàn riêng Ex) vào cùng hệ thống điều khiển và cấu hình DP-Master (DPM1/DPM2).
4. Thông số & Chú thích nguyên văn: "PLC (DP-Master)", "PC (DP-Master)", "PROFIBUS-DP", "I/O phân tán (DP-Slave)", "DP/PA-Link (DP-Slave)", "PROFIBUS-PA", "Ex"; "Hình 4.9: Cấu hình ghép nối PROFIBUS-DP/PA".
<!-- TIER3B2_FIG_END: 173 -->"""


def split_pages(text: str) -> dict[int, str]:
    matches = list(PAGE_HEADER_RE.finditer(text))
    pages: dict[int, str] = {}
    for i, m in enumerate(matches):
        pno = int(m.group(1))
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        pages[pno] = text[start:end].strip()
    return pages


def fix_page_81_order(body: str) -> tuple[str, bool]:
    """Đảo lại thứ tự Trang 81 (sách 66): phần CSMA/CA lên trên, mục 2.6 Bảo toàn dữ liệu xuống dưới."""
    m_26 = re.search(r"^##\s*2\.6\s+Bảo toàn dữ liệu", body, flags=re.MULTILINE)
    m_csma = re.search(r"^\$1/v\s*>\s*2T_s\$", body, flags=re.MULTILINE)
    if not (m_26 and m_csma and m_26.start() < m_csma.start()):
        return body, False

    prefix = body[: m_26.start()].strip()
    sec_26_block = body[m_26.start() : m_csma.start()].strip()
    csmaca_block = body[m_csma.start() :].strip()

    parts = [p for p in (prefix, csmaca_block, sec_26_block) if p]
    return "\n\n".join(parts), True


def restore_missing_section_numbers(pages: dict[int, str]) -> list[str]:
    """Khôi phục đúng số hiệu tiểu mục bị VLM đánh rơi theo Mục lục chính thức của giáo trình."""
    log: list[str] = []

    def sub_page(pno: int, pattern: str, repl: str, label: str) -> None:
        if pno not in pages:
            return
        new_txt, n = re.subn(pattern, repl, pages[pno], count=1, flags=re.MULTILINE)
        if n > 0:
            pages[pno] = new_txt
            log.append(f"Trang {pno}: {label}")

    # Chương 1
    sub_page(
        19,
        r"^##\s+Phân loại và đặc trưng các hệ thống MCN\s*$",
        "## 1.3 Phân loại và đặc trưng các hệ thống MCN",
        "khôi phục 1.3",
    )
    # Chương 2
    sub_page(65, r"^##\s+Chuẩn MMS\s*$", "## 2.4.6 Chuẩn MMS", "khôi phục 2.4.6")
    # Chương 3
    sub_page(122, r"^###\s+Cáp quang\s*$", "### 3.1.3 Cáp quang", "khôi phục 3.1.3")
    sub_page(
        138,
        r"^#\s+Phần mềm trong hệ thống mạng\s*$",
        "## 3.3 Phần mềm trong hệ thống mạng",
        "khôi phục 3.3",
    )
    sub_page(138, r"^##\s+Phần mềm giao thức\s*$", "### 3.3.1 Phần mềm giao thức", "khôi phục 3.3.1")
    sub_page(
        141,
        r"^##\s+Thiết bị liên kết mạng\s*$",
        "## 3.4 Thiết bị liên kết mạng",
        "khôi phục 3.4",
    )
    sub_page(141, r"^###\s+Bộ lặp\s*$", "### 3.4.1 Bộ lặp", "khôi phục 3.4.1")
    # Chương 4
    sub_page(
        151,
        r"^##\s+Cấu trúc mạng và kỹ thuật truyền dẫn\s*$",
        "### 4.1.2 Cấu trúc mạng và kỹ thuật truyền dẫn",
        "khôi phục 4.1.2",
    )
    for pno in (177, 178):
        sub_page(
            pno,
            r"^#{2,3}\s+Cấu trúc mạng và kỹ thuật truyền dẫn\s*$",
            "### 4.2.2 Cấu trúc mạng và kỹ thuật truyền dẫn",
            "khôi phục 4.2.2",
        )
    # 4.5 INTERBUS (tr.207-216)
    for pno in (207, 208, 209):
        sub_page(pno, r"^#{1,3}\s+INTERBUS\s*$", "## 4.5 INTERBUS", "khôi phục 4.5")
        sub_page(
            pno,
            r"^#{1,3}\s+Kiến trúc giao thức\s*$",
            "### 4.5.1 Kiến trúc giao thức",
            "khôi phục 4.5.1",
        )
    for pno in (210, 211, 212, 213):
        sub_page(
            pno,
            r"^#{1,3}\s+Cơ chế giao tiếp\s*$",
            "### 4.5.3 Cơ chế giao tiếp",
            "khôi phục 4.5.3",
        )
    # Sửa mục giả 4.5.1 Nhớ DPM ở trang 216
    sub_page(
        216,
        r"^(?:#{1,4}\s*|\*\*)4\.5\.1\s+Nhớ DPM",
        "#### Nhớ DPM",
        "gỡ số mục giả 4.5.1 ở trang 216",
    )
    # Chương 5
    for pno in (254, 255):
        sub_page(
            pno,
            r"^#{2,3}\s+Các bước tiến hành\s*$",
            "### 5.1.2 Các bước tiến hành",
            "khôi phục 5.1.2",
        )
    for pno in (268, 269, 270):
        sub_page(
            pno,
            r"^(?:#{1,3}\s*|\*\*)Danh mục thuật ngữ(?:\*\*)?\s*$",
            "## Danh mục thuật ngữ",
            "chuẩn hóa tiêu đề Danh mục thuật ngữ",
        )

    return log


def strip_running_headers_and_page_nums(pages: dict[int, str]) -> int:
    """Xóa tiêu đề chạy lặp đầu trang và số trang in rời (bảo toàn 100% tiêu đề thật lần đầu xuất hiện)."""
    seen_sec_nums: set[str] = set()
    removed_lines = 0

    for pno in range(16, 272):
        lines = pages[pno].splitlines()
        # Quét tối đa 4 dòng không rỗng đầu trang để gỡ running header & số trang lẻ
        cleaned_head: list[str] = []
        non_empty_checked = 0
        idx = 0
        while idx < len(lines) and non_empty_checked < 4:
            s = lines[idx].strip()
            if not s:
                cleaned_head.append(lines[idx])
                idx += 1
                continue

            non_empty_checked += 1
            is_drop = False

            # 1. Số trang in đứng một mình (VD: **32**, **Trang 116**, **124**, 125, ## 138, ## 154)
            if STANDALONE_PAGE_NUM_RE.match(s):
                is_drop = True
            # 2. Tiêu đề chạy `# Chương X: ...` hoặc `# 2. Cơ sở kỹ thuật` lặp lại sau trang mở đầu chương
            elif re.match(r"^#\s*(?:Chương\s+\d+|\d+\.\s+Cơ sở kỹ thuật)", s, re.IGNORECASE):
                if pno not in CHAPTER_START_PAGES:
                    is_drop = True
            # 3. Tiêu đề chạy dạng `# <tên chương/tên bus>` không số mục
            elif s.startswith("# ") and not s.startswith("## "):
                plain = re.sub(r"^#\s+", "", s).strip().lower()
                m_num = SEC_NUM_LINE_RE.match(s)
                if m_num:
                    if m_num.group(1) in seen_sec_nums:
                        is_drop = True
                elif plain in KNOWN_RUNNING_HEADERS:
                    is_drop = True
            # 4. Tiêu đề lặp dạng `## X.Y ...` ở ngay đầu trang khi X.Y đã xuất hiện ở trang trước
            elif s.startswith("## ") and not s.startswith("### "):
                m_num = SEC_NUM_LINE_RE.match(s)
                if m_num and m_num.group(1) in seen_sec_nums:
                    is_drop = True

            if is_drop:
                removed_lines += 1
            else:
                cleaned_head.append(lines[idx])
            idx += 1

        final_lines = cleaned_head + lines[idx:]
        pages[pno] = "\n".join(final_lines).strip()

        # Cập nhật tất cả số mục thực có trên trang vào seen_sec_nums
        for ln in final_lines:
            st = ln.strip()
            if st.startswith("|"):
                continue
            m = SEC_NUM_LINE_RE.match(st)
            if m:
                seen_sec_nums.add(m.group(1))

    return removed_lines


def fix_midsentence_headings_and_typos(pages: dict[int, str]) -> int:
    """Sửa dấu ## giả cắt giữa câu vắt trang và toàn bộ 25+ lỗi chính tả OCR đã kiểm chứng."""
    fixes = 0

    def apply_sub(pno: int, pat: str, repl: str, flags: int = 0) -> None:
        nonlocal fixes
        if pno not in pages:
            return
        new_t, n = re.subn(pat, repl, pages[pno], flags=flags)
        if n:
            pages[pno] = new_t
            fixes += n

    # 1. Gỡ dấu ## giả nằm giữa câu vắt trang
    apply_sub(31, r"^##\s+(Truyền tín hiệu số với các phương pháp)", r"\1", re.MULTILINE)
    apply_sub(33, r"^##\s+(modulation, tuy nhiên)", r"\1", re.MULTILINE)
    apply_sub(67, r"^##\s+Numetric Control\b", "Numeric Control", re.MULTILINE)
    apply_sub(128, r"^##\s+(Hình 3\.11 mô tả một cấu trúc)", r"\1", re.MULTILINE)

    # 2. Lỗi chính tả đã kiểm chứng theo từng trang cụ thể
    apply_sub(18, r"nhiễu đe làm thay đổi", "nhiễu dễ làm thay đổi")
    apply_sub(94, r"đối với nhiều bên ngoài", "đối với nhiễu bên ngoài")
    apply_sub(117, r"với nhiều bên ngoài", "với nhiễu bên ngoài")
    apply_sub(123, r"tác động của nhiều ngoại cảnh", "tác động của nhiễu ngoại cảnh")
    apply_sub(124, r"Các đốt laze", "Các điôt laze")
    apply_sub(140, r"Phân mềm", "Phần mềm")
    apply_sub(156, r"hỏi tuần tự các trạm từ", "hỏi tuần tự các trạm tớ")
    apply_sub(166, r"giữa các trạm tới theo cơ chế", "giữa các trạm tớ theo cơ chế")
    apply_sub(247, r"Sử dụng bộ lập trong mạng LAN", "Sử dụng bộ lặp trong mạng LAN")

    # 3. Lỗi "trạm tơ" -> "trạm tớ" trên toàn bộ thân sách (14+ chỗ ở Ch 4, KHÔNG ảnh hưởng từ nào khác)
    for pno in range(16, 272):
        apply_sub(pno, r"\bTrạm tơ\b", "Trạm tớ")
        apply_sub(pno, r"\btrạm tơ\b", "trạm tớ")

    return fixes


def fix_verified_figures(pages: dict[int, str]) -> list[str]:
    """Vá dứt điểm Hình 4.3 (tr.156) và Hình 4.9 (tr.173) từ ảnh scan gốc; dọn dòng NO_FIGURE/ERR."""
    notes: list[str] = []

    if 156 in pages and TIER3B2_BLOCK_RE.search(pages[156]):
        pages[156] = TIER3B2_BLOCK_RE.sub(FIG_4_3_FIXED, pages[156], count=1)
        notes.append("Trang 156: vá đủ 4 dịch vụ SDN/SDA/SRD/CSRD cho Hình 4.3")

    if 173 in pages:
        if TIER3B2_BLOCK_RE.search(pages[173]):
            pages[173] = TIER3B2_BLOCK_RE.sub(FIG_4_9_FIXED, pages[173], count=1)
        else:
            pages[173] = pages[173].rstrip() + "\n\n" + FIG_4_9_FIXED
        notes.append("Trang 173: thay NO_FIGURE/ERR bằng mô tả chuẩn 4 phần Hình 4.9 từ ảnh scan gốc")

    # Dọn dòng NO_FIGURE thừa nếu xuất hiện bên trong khối hình (vd trang 250)
    for pno in range(149, 272):
        if "NO_FIGURE" in pages[pno]:
            before = pages[pno]
            cleaned = re.sub(r"^\s*NO_FIGURE\s*$", "", before, flags=re.MULTILINE)
            cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
            if cleaned != before:
                pages[pno] = cleaned
                notes.append(f"Trang {pno}: đã gỡ dòng NO_FIGURE thừa trong khối hình")

    return notes


def main() -> int:
    parser = argparse.ArgumentParser(description="Vá tổng lực clean_ocr.md (cấu trúc + chính tả + hình).")
    parser.add_argument("--clean", type=Path, default=CLEAN_OCR_PATH)
    args = parser.parse_args()

    if not args.clean.exists():
        print(f"LỖI: Không tìm thấy {args.clean}", file=sys.stderr)
        return 1

    backup = args.clean.with_suffix(".pre_fixv2.md.bak")
    if not backup.exists():
        shutil.copy2(args.clean, backup)
        print(f"Đã sao lưu trước khi vá tại: {backup}")

    raw_text = unicodedata.normalize("NFC", args.clean.read_text(encoding="utf-8"))
    pages = split_pages(raw_text)
    assert len(pages) == 271, f"Kỳ vọng 271 trang, thấy {len(pages)}"

    sec_logs = restore_missing_section_numbers(pages)
    removed_headers = strip_running_headers_and_page_nums(pages)
    pages[81], p81_fixed = fix_page_81_order(pages[81])
    typo_fixes = fix_midsentence_headings_and_typos(pages)
    fig_logs = fix_verified_figures(pages)

    rebuilt = "".join(
        f"\n<!-- PAGE: {pno} -->\n\n{pages[pno].strip()}\n" for pno in range(1, 272)
    )
    final_text = unicodedata.normalize("NFC", rebuilt)
    args.clean.write_text(final_text, encoding="utf-8", newline="\n")

    print("=" * 72)
    print("FIX_CLEAN_OCR_V2 HOÀN TẤT")
    print(f"  - Khôi phục số tiểu mục     : {len(sec_logs)} mục ({', '.join(sec_logs)})")
    print(f"  - Gỡ tiêu đề chạy & số trang: {removed_headers} dòng")
    print(f"  - Sửa đảo ngược Trang 81    : {p81_fixed}")
    print(f"  - Vá chính tả & ## giữa câu : {typo_fixes} chỗ")
    print(f"  - Vá khối hình Ch 4-5       : {fig_logs}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())