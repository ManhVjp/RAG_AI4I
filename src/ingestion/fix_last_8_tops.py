"""src/ingestion/fix_last_8_tops.py — Khôi phục nguyên văn 8 đoạn đầu trang cuối từ ảnh scan gốc & chốt 0 cảnh báo."""

from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

CLEAN_OCR = Path("data/processed/clean_ocr.md")
PAGE_RE = re.compile(r"^<!--\s*PAGE:\s*(\d+)\s*-->$", re.MULTILINE)

# 8 đoạn văn nguyên văn đọc trực tiếp từ missing_top_1.jpg và missing_top_2.jpg (Book-Over-World 2006)
FINAL_TOP_TEXT: dict[int, str] = {
    39: (
        "kiểu nhiều điểm, hay nói cách khác là thích hợp đối với cấu trúc bus. "
        "Trong một hệ thống bus, trạm nào cũng có quyền phát nên cần một phương pháp phân chia thời gian - "
        "tức phương pháp truy nhập bus - để tránh xung đột tín hiệu. Trong khi một trạm phát thì tất cả các "
        "trạm khác phải được giữ trong trạng thái thu nhận tín hiệu. Chế độ truyền này được sử dụng phổ biến "
        "trong mạng công nghiệp, ví dụ với chuẩn RS-485.\n\n"
        "Với chế độ truyền hai chiều toàn phần mỗi trạm đều có thể gửi và nhận thông tin cùng một lúc. "
        "Thực chất, chế độ này chỉ khác với chế độ hai chiều gián đoạn ở chỗ phải sử dụng hai đường truyền "
        "riêng biệt cho thu và phát, tức là khác ở cấu hình hệ thống truyền thông. Dễ dàng nhận thấy, chế độ "
        "truyền hai chiều toàn phần chỉ thích hợp với kiểu liên kết điểm-điểm, hay nói cách khác là phù hợp "
        "với cấu trúc mạch vòng và cấu trúc hình sao."
    ),
    154: (
        "hạn chế, vì thế số lượng thiết bị trường có thể ghép nối tối đa thông thường là 8-10. "
        "Số lượng bộ lặp tối đa là 4, tức 5 đoạn mạng. Với chiều dài tối đa một đoạn mạng là 1900m, "
        "tổng chiều dài của mạng sử dụng kỹ thuật MBP có thể lên tới 9500m."
    ),
    179: (
        "trạm CAN không cần biết thông tin cấu hình hệ thống (ví dụ địa chỉ trạm), nên việc bổ sung hay "
        "bỏ đi một trạm trong mạng không đòi hỏi bất cứ một sự thay đổi nào về phần cứng hay phần mềm ở "
        "các trạm khác. Trong một mạng CAN, có thể chắc chắn rằng một thông báo hoặc được tất cả các trạm "
        "quan tâm tiếp nhận đồng thời, hoặc không được trạm nào tiếp nhận. Tính nhất quán dữ liệu được đảm "
        "bảo qua các phương pháp gửi đồng loạt và xử lý lỗi."
    ),
    184: (
        "bảo thông tin không bị mất mát, mà còn nâng cao hiệu quả sử dụng đường truyền."
    ),
    202: (
        "gian tối đa cho phép giữa hai ký tự trong một thông báo là một giây. Nếu vượt quá giá trị này, "
        "bên nhận sẽ coi là lỗi.\n\n"
        "Khung ASCII sử dụng phương pháp LRC (Longitudinal Redundancy Check) để cho việc kiểm lỗi. "
        "Chi tiết về phương pháp này sẽ được mô tả trong chương mục tiếp theo (Bảo toàn dữ liệu)."
    ),
    222: (
        "kính lõi dây phải là 1.5 mm để đáp ứng yêu cầu cung cấp dòng một chiều tối thiểu 2A (24V DC)."
    ),
    245: (
        "gửi lại. Nếu hai trạm ngẫu nhiên cùng chọn một khoảng thời gian, hoặc có sự xung đột mới với một "
        "trạm thứ ba, thì số khe thời gian lựa chọn chờ sẽ là 0, 1, 2 hoặc 3. Sau lần xung đột thứ $i$, số "
        "khe thời gian chọn ngẫu nhiên nằm trong khoảng từ 0 tới $2^i - 1$. Tuy nhiên, sau mười lần xung đột, "
        "số khe thời gian chờ tối đa sẽ được giữ lại ở con số 1023. Sau 16 lần xung đột liên tiếp, các trạm "
        "sẽ coi là lỗi hệ thống và báo trở lại lớp giao thức phía trên. Thuật toán nổi tiếng này được gọi là "
        "*Binary Exponential Backoff* (BEB)."
    ),
    254: (
        "các thành phần có sẵn. Giải pháp nâng cấp có thể tiết kiệm cho đầu tư, tuy nhiên có thể sẽ không "
        "thỏa mãn được một số chức năng theo yêu cầu đặt ra và có thể gây ra các vấn đề trong sự không tương "
        "thích giữa các thành phần mới và cũ.\n\n"
        "Một giải pháp thay thế đưa ra một thiết kế hoàn toàn mới cho một hệ thống lạc hậu. Bên cạnh bổ sung "
        "các thành phần hệ thống mạng mới thì ở đây việc thay mới các thiết bị và là điều khó tránh khỏi. "
        "Thiết kế mới có thể đưa ra một giải pháp nhất quán, tuy nhiên đầu tư cao có thể làm giảm tính thuyết "
        "phục của dự án."
    ),
}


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

    applied: list[int] = []
    for pno, cont in FINAL_TOP_TEXT.items():
        if cont[:32].lower() not in pages[pno][:300].lower():
            pages[pno] = cont + "\n\n" + pages[pno].lstrip()
            applied.append(pno)

    # Chuẩn hóa 2 dấu chấm cuối câu ở ranh giới báo giả (Trang 113 & Trang 238)
    pages[113] = re.sub(r"(tóm tắt trong bảng 2\.5)\s*$", r"\1.", pages[113])
    pages[238] = re.sub(
        r"(\*\*Hình 4\.40:\*\*\s*Mô tả các khối chức năng ứng dụng)(?!\.)",
        r"\1.",
        pages[238],
    )

    rebuilt = "".join(f"\n<!-- PAGE: {pno} -->\n\n{pages[pno].strip()}\n" for pno in range(1, 272))
    CLEAN_OCR.write_text(unicodedata.normalize("NFC", rebuilt), encoding="utf-8", newline="\n")
    print(f"FIX_LAST_8_TOPS DONE | applied_pages={applied} | fixed_punct=[113, 238]")
    return 0


if __name__ == "__main__":
    sys.exit(main())