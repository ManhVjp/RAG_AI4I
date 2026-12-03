"""src/ingestion/apply_kaggle_patch_final.py — Ghép bản vá Kaggle đã kiểm duyệt, chuẩn hóa 125/125 hình & vá lỗi cấu trúc."""

from __future__ import annotations

import json
import re
import shutil
import sys
import unicodedata
from pathlib import Path

CLEAN_OCR = Path("data/processed/clean_ocr.md")
PATCH_JSON = Path("data/processed/kaggle_patch_final.json")
PAGE_RE = re.compile(r"^<!--\s*PAGE:\s*(\d+)\s*-->$", re.MULTILINE)

# 1. Năm đoạn văn nối tiếp đầu trang đã kiểm duyệt cắt bỏ phần lặp từ Job A
VERIFIED_TOP_TEXT: dict[int, str] = {
    45: (
        "ngăn cách mạch vòng ra làm hai phần, và tín hiệu chỉ được truyền theo một chiều, "
        "nên biện pháp tránh xung đột tín hiệu thực hiện đơn giản hơn."
    ),
    57: (
        "chuyên môn ở các nước trong khu vực không nói tiếng Anh². Trong một số tài liệu tiếng Việt, "
        'các tác giả chọn từ "Phiên" bởi nó ngắn gọn và sát với từ nguyên bản tiếng Anh.'
    ),
    65: (
        "dụng ở chính lớp này, như cái tên của nó hàm ý. Giao thức IP được thực hiện không những ở "
        "các thiết bị đầu cuối, mà còn ở các bộ router. Một router chính là một thiết bị xử lý giao thức "
        "dùng để liên kết hai mạng, có chức năng chuyển giao dữ liệu từ một mạng này sang một mạng khác, "
        "trong đó có cả nhiệm vụ tìm đường đi tối ưu."
    ),
    113: (
        "trí xác định, nhờ vậy giảm thiểu tác hại gây nhiễu. Hơn thế nữa, với cấu hình trở đầu cuối tin cậy, "
        "việc nối đất tạo thiên áp sẽ giữ một mức điện áp tối thiểu giữa hai dây A và B trong trường hợp "
        "kể cả khi bus rỗi hoặc có sự cố."
    ),
    143: (
        "chỉ riêng, không tham gia trực tiếp vào các hoạt động giao tiếp nhưng vẫn được coi là một trạm, "
        "hay một thành viên trong mạng."
    ),
}

# 2. Các hình chuẩn 4 phần thay thế những mục VLM bị lỗi/nhầm kiến thức + bổ sung 2 hình bảng (2.37, 4.1)
VERIFIED_FIG_OVERRIDES: dict[str, str] = {
    "p64__Hình 2.18": """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 2.18: So sánh TCP/IP với OSI, Chương 2, Trang 64 (trang sách 49).
2. Thành phần & Cấu trúc trường/khối: Bảng đối chiếu 7 lớp của mô hình ISO/OSI (cột trái) với 5 lớp của mô hình TCP/IP (cột phải):

| Mô hình OSI (7 lớp) | Mô hình TCP/IP (5 lớp) | Giao thức tiêu biểu |
| --- | --- | --- |
| Lớp ứng dụng; Lớp biểu diễn dữ liệu; Lớp kiểm soát nối | Lớp ứng dụng | TELNET, FTP, SNMP, SMTP, DNS |
| Lớp vận chuyển | Lớp vận chuyển | TCP, UDP |
| Lớp mạng | Lớp Internet | ICMP, IP, ARP, RARP |
| Lớp liên kết dữ liệu | Lớp truy nhập mạng | Các chuẩn truy nhập mạng cục bộ |
| Lớp vật lý | Lớp vật lý | Giao diện vật lý |

3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Ba lớp trên cùng của OSI (ứng dụng, biểu diễn dữ liệu, kiểm soát nối) tương ứng với một lớp ứng dụng duy nhất trong TCP/IP; lớp vận chuyển tương ứng TCP và UDP; lớp mạng tương ứng lớp Internet (ICMP, IP, ARP, RARP); lớp liên kết dữ liệu tương ứng lớp truy nhập mạng và lớp vật lý tương đương nhau ở cả hai mô hình.
4. Thông số & Chú thích nguyên văn: "OSI", "TCP/IP", "Lớp ứng dụng", "Lớp biểu diễn dữ liệu", "Lớp kiểm soát nối", "Lớp vận chuyển", "Lớp mạng", "Lớp liên kết dữ liệu", "Lớp vật lý", "TELNET", "FTP", "SNMP", "SMTP", "DNS", "TCP", "UDP", "Lớp Internet", "ICMP", "IP", "ARP", "RARP", "Lớp truy nhập mạng"; "Hình 2.18: So sánh TCP/IP với OSI".""",
    "p104__Hình 2.37": """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 2.37: Sơ đồ giắc cắm RS-232 loại DB-25, Chương 2, Trang 104 (trang sách 89).
2. Thành phần & Cấu trúc trường/khối: Sơ đồ đầu nối hình thang DB-25 gồm 25 chân xếp thành 2 hàng (hàng trên chân 1–13, hàng dưới chân 14–25) kèm bảng gán chức năng 25 chân ngay tại Trang 104: các chân chính gồm 1 (Shield), 2 (TxD), 3 (RxD), 4 (RTS), 5 (CTS), 6 (DSR), 7 (GND), 8 (DCD), 20 (DTR), 22 (RI), cùng các đường thứ cấp (12, 13, 14, 16, 19), định thời (15, 17, 24), loopback/thử (18, 21, 25) và chọn tốc độ (23).
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Quy định thứ tự chân và chức năng tín hiệu của đầu nối 25 chân chuẩn EIA/TIA-232F dùng cho giao tiếp nối tiếp giữa thiết bị đầu cuối dữ liệu (DTE) và Modem/DCE.
4. Thông số & Chú thích nguyên văn: "DB-25", chân 1..25 ("Shield", "TxD", "RxD", "RTS", "CTS", "DSR", "GND", "DCD", "DTR", "RI", "Loopback cục bộ", "Loopback xa", "Chọn tốc độ truyền", "Chế độ thử"); "Hình 2.37: Sơ đồ giắc cắm RS-232 loại DB-25".""",
    "p120__Hình 3.3": """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 3.3: Hai kiểu cáp đôi dây xoắn - STP và UTP, Chương 3, Trang 120 (trang sách 105).
2. Thành phần & Cấu trúc trường/khối: Gồm hai hình cắt minh họa cấu tạo hai loại cáp đôi dây xoắn đặt cạnh nhau:
   - a) STP (Shielded Twisted Pair): Ngoài lớp vỏ bọc bảo vệ chung bên ngoài của cả sợi cáp, từng đôi dây xoắn bên trong có thêm lớp lưới/lá kim loại che chắn riêng.
   - b) UTP (Unshielded Twisted Pair): Chỉ có lớp vỏ bọc chung bên ngoài bao quanh các đôi dây xoắn, không có lớp che chắn riêng cho từng đôi dây.
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Lớp che chắn riêng ở STP giúp kháng nhiễu từ môi trường bên ngoài tốt hơn và bức xạ ít nhiễu hơn so với UTP, nên STP phổ biến với RS-485 ở tốc độ 1..10 Mbit/s, còn UTP trong mạng công nghiệp thường giới hạn ở 167 kbit/s và 200 m.
4. Thông số & Chú thích nguyên văn: "a) STP", "b) UTP"; "Hình 3.3: Hai kiểu cáp đôi dây xoắn - STP và UTP".""",
    "p121__Hình 3.4": """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 3.4: Cáp đôi dây xoắn STP (Siemens), Chương 3, Trang 121 (trang sách 106).
2. Thành phần & Cấu trúc trường/khối: Hình ảnh mặt cắt thực tế sản phẩm cáp đôi dây xoắn có bọc bảo vệ (STP) của hãng Siemens dùng cho mạng MPI và PROFIBUS, gồm lớp vỏ bọc ngoài cùng, lớp lưới kim loại và màng bọc chống nhiễu bao quanh lõi đôi dây đồng xoắn có vỏ cách điện màu xanh và đỏ.
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Minh họa cấu tạo cáp đôi dây xoắn STP công nghiệp chuẩn chống nhiễu cao của Siemens, cho phép truyền thông tốc độ tối đa tới 12 Mbit/s trong mạng MPI và PROFIBUS.
4. Thông số & Chú thích nguyên văn: "Hình 3.4: Cáp đôi dây xoắn STP (Siemens)".""",
    "p121__Hình 3.5": """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 3.5: Cấu tạo cáp đồng trục, Chương 3, Trang 121 (trang sách 106).
2. Thành phần & Cấu trúc trường/khối: Hình cắt đồng tâm từ ngoài vào trong gồm 4 lớp:
   - Vỏ bọc (PVC) ở ngoài cùng
   - Lớp dẫn ngoài (Cu) dạng ống/lưới bao bọc xung quanh
   - Lớp cách ly (PE — polyethylen điện môi)
   - Dây dẫn lõi (Cu) nằm ở tâm.
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Nhờ cấu trúc đồng tâm và lớp dẫn ngoài bằng đồng, điện trường và từ trường được giữ gần như hoàn toàn bên trong cáp, giảm xuyên âm và mở rộng dải tần hơn đôi dây xoắn; loại dải cơ sở có trở kháng đặc tính 50Ω và loại dải rộng 75Ω.
4. Thông số & Chú thích nguyên văn: "Vỏ bọc (PVC)", "Lớp dẫn ngoài (Cu)", "Lớp cách ly (PE)", "Dây dẫn lõi (Cu)"; "Hình 3.5: Cấu tạo cáp đồng trục".""",
    "p123__Hình 3.7": """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 3.7: Nguyên tắc phản xạ toàn phần ($n_1 > n_2$), Chương 3, Trang 123 (trang sách 108).
2. Thành phần & Cấu trúc trường/khối: Mặt phân cách nằm ngang giữa môi trường phía dưới có chiết suất $n_1$ và môi trường phía trên có chiết suất $n_2$ ($n_1 > n_2$), có đường pháp tuyến (đường trực giao) thẳng đứng. Tia sáng tới từ môi trường $n_1$ hợp với đường trực giao góc lệch $\\alpha$: khi $\\alpha \\ge \\arctan(n_1/n_2)$, tia sáng bị phản xạ toàn phần quay trở lại môi trường $n_1$ với cùng góc $\\alpha$.
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Minh họa điều kiện phản xạ toàn phần tại bề mặt tiếp xúc giữa lõi sợi quang ($n_1$) và lớp bọc ($n_2$, với $n_1$ lớn hơn $n_2$ khoảng 1%) làm cơ sở truyền tín hiệu ánh sáng trong cáp quang.
4. Thông số & Chú thích nguyên văn: "$n_1$", "$n_2$", "$\\alpha$", "$n_1 > n_2$"; "Hình 3.7: Nguyên tắc phản xạ toàn phần ($n_1 > n_2$)".""",
    "p131__Hình 3.13": """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 3.13: Ví dụ sơ đồ bề mặt các module giao diện mạng, Chương 3, Trang 131 (trang sách 116).
2. Thành phần & Cấu trúc trường/khối: Gồm mặt trước của 3 module giao diện mạng TOSLINE cho PLC họ PROSEC T3 của Toshiba đặt cạnh nhau từ trái sang phải:
   - `SN 321 (Cáp đồng trục)`: LEDs trạng thái (`STN`, `OK`, `SCAN`), công tắc `RESET`, công tắc đặt địa chỉ trạm (`STN_H`, `STN_L`), cổng nạp (`LOADER`), cổng nối cáp truyền đồng trục (`COAX`), và công tắc trở đầu cuối/nối đất.
   - `SN 322 (Cáp quang)`: LEDs trạng thái (`STN`, `OK`, `SCAN`), công tắc `RESET`, công tắc đặt địa chỉ trạm (`STN_H`, `STN_L`), cổng nạp (`LOADER`), và các cổng nối cáp quang (`OR1`, `OR2`, `OT1`, `OT2`).
   - `SN 323 (Cáp đồng trục/cáp quang)`: LEDs trạng thái (`STN`, `OK`, `SCAN`), công tắc `RESET`, công tắc đặt địa chỉ trạm (`STN_H`, `STN_L`), cổng nạp (`LOADER`), tích hợp cả cổng nối cáp đồng trục và các cổng nối cáp quang (`OR1`, `OR2`, `OT1`, `OT2`).
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Minh họa bố trí thực tế các đèn LED trạng thái, công tắc đặt địa chỉ trạm, nút reset, cổng nạp và cổng kết nối cáp truyền (đồng trục/quang) trên mặt trước module giao diện mạng PLC.
4. Thông số & Chú thích nguyên văn: "SN 321 (Cáp đồng trục)", "SN 322 (Cáp quang)", "SN 323 (Cáp đồng trục/cáp quang)", "STN", "OK", "SCAN", "RESET", "STN_H", "STN_L", "LOADER", "OR1", "OR2", "OT1", "OT2", "LEDs trạng thái", "Công tắc reset", "Công tắc đặt địa chỉ trạm", "Cổng nạp", "Cổng nối cáp truyền (cáp đồng trục)", "Cổng nối cáp truyền (cáp quang)", "Công tắc trở đầu cuối, nối đất"; "Hình 3.13: Ví dụ sơ đồ bề mặt các module giao diện mạng".""",
    "p132__Hình 3.14": """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 3.14: Sử dụng CPU tích hợp giao diện PROFIBUS-DP, Chương 3, Trang 132 (trang sách 117).
2. Thành phần & Cấu trúc trường/khối: Khung giá đỡ `PLC` gồm các khe module từ trái sang phải: `PS | CPU | (khe trống) | DI | DO | AI | AO`. Từ mặt dưới của module `CPU` có `Cổng DP` nối thẳng xuống đường bus `Profibus-DP` bên dưới.
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Giải pháp kinh tế sử dụng chính CPU của PLC đã tích hợp sẵn vi mạch giao diện mạng và phần mềm xử lý giao thức PROFIBUS-DP, giúp kết nối trực tiếp bus trường mà không cần module giao diện mạng rời.
4. Thông số & Chú thích nguyên văn: "PLC", "PS", "CPU", "DI", "DO", "AI", "AO", "Cổng DP", "Profibus-DP"; "Hình 3.14: Sử dụng CPU tích hợp giao diện PROFIBUS-DP".""",
    "p136__Hình 3.18": """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 3.18: Ghép nối vào/ra phân tán qua module giao diện DP, Chương 3, Trang 136 (trang sách 121).
2. Thành phần & Cấu trúc trường/khối: Khung giá đỡ `Distributed I/O` (vào/ra phân tán, không có CPU) gồm các khe module từ trái sang phải: `PS | Interface Module | DI | DO | AI | AO`. Từ đáy của `Interface Module` có `Cổng DP` nối xuống đường bus ngang `Profibus-DP`.
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Thiết bị vào/ra phân tán dạng module không có CPU mà thay bằng `Interface Module` tích hợp vi mạch giao diện mạng và phần mềm giao thức để nối trực tiếp các khối vào/ra (DI, DO, AI, AO) vào bus trường PROFIBUS-DP gần quá trình kỹ thuật, tiết kiệm dây dẫn.
4. Thông số & Chú thích nguyên văn: "Distributed I/O", "PS", "Interface Module", "DI", "DO", "AI", "AO", "Cổng DP", "Profibus-DP"; "Hình 3.18: Ghép nối vào/ra phân tán qua module giao diện DP".""",
    "p136__Hình 3.19": """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 3.19: Ghép nối thiết bị trường sử dụng DeviceNet module, Chương 3, Trang 136 (trang sách 121).
2. Thành phần & Cấu trúc trường/khối: Phía trên là đường trục bus ngang `DeviceNet` có hai đầu nối chia nhánh chữ T đi xuống hai khối `DeviceNet module` riêng biệt:
   - Nhánh trái: `Bộ điều khiển số` nối cáp sang `DeviceNet module` rồi nối lên đầu chữ T của đường trục `DeviceNet`.
   - Nhánh phải: `Bộ khởi động động cơ` nối cáp sang `DeviceNet module` rồi nối lên đầu chữ T của đường trục `DeviceNet`.
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Minh họa phương pháp ghép nối các thiết bị trường không có sẵn giao diện mạng (bộ điều khiển số, bộ khởi động động cơ) vào mạng DeviceNet thông qua các module truyền thông `DeviceNet module` tách rời.
4. Thông số & Chú thích nguyên văn: "DeviceNet", "Bộ điều khiển số", "DeviceNet module", "Bộ khởi động động cơ"; "Hình 3.19: Ghép nối thiết bị trường sử dụng DeviceNet module".""",
    "p142__Hình 3.23": """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 3.23: Repeater trong mô hình OSI, Chương 3, Trang 142 (trang sách 127).
2. Thành phần & Cấu trúc trường/khối: Gồm hai trạm đầu cuối hai bên (mỗi trạm có `CT ứng dụng` và đủ 7 lớp OSI từ `7` xuống `1`) nối qua thiết bị trung gian `Repeater` ở giữa:
   - Bên trái: trạm nối vào đoạn mạng `VD: Profibus segment 1`.
   - Ở giữa: `Repeater` chỉ có khối lớp `1` (Lớp vật lý) kết nối trực tiếp giữa hai đoạn đường truyền vật lý.
   - Bên phải: trạm nối vào đoạn mạng `VD: Profibus segment 2`.
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Bộ lặp (`Repeater`) làm việc ở phần dưới của lớp 1 (lớp vật lý) trong mô hình OSI, làm nhiệm vụ sao chép, khuếch đại, chỉnh dạng và tái tạo tín hiệu giữa hai đoạn mạng (segment) cùng hoàn toàn giao thức và môi trường truyền dẫn.
4. Thông số & Chú thích nguyên văn: "CT ứng dụng", lớp "7, 6, 5, 4, 3, 2, 1", "Repeater", "VD: Profibus segment 1", "VD: Profibus segment 2"; "Hình 3.23: Repeater trong mô hình OSI".""",
    "p143__Hình 3.24": """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 3.24: Bridge trong mô hình OSI, Chương 3, Trang 143 (trang sách 128).
2. Thành phần & Cấu trúc trường/khối: Gồm hai trạm đầu cuối hai bên (mỗi trạm có `CT ứng dụng` và 7 lớp OSI `7..1`) nối qua thiết bị trung gian `Bridge` ở giữa:
   - Nhánh trái: đoạn mạng `VD: Token Bus`.
   - Ở giữa (`Bridge`): phía trên dùng chung lớp con `LLC` (phần trên của lớp 2), phía dưới tách làm hai nhánh riêng cho hai mạng con gồm `MAC` (phần dưới lớp 2) và lớp `1` (lớp vật lý) ở mỗi bên.
   - Nhánh phải: đoạn mạng `VD: Ethernet`.
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Cầu nối (`Bridge`) hoạt động trên cơ sở lớp `LLC` (phần trên lớp 2 OSI), chuyển đổi khung ở lớp `MAC` và lớp vật lý (`1`) để liên kết các mạng con có cùng giao thức LLC nhưng khác phương pháp truy nhập đường truyền hoặc môi trường truyền dẫn (ví dụ Token Bus và Ethernet); cầu nối không có địa chỉ mạng riêng.
4. Thông số & Chú thích nguyên văn: "CT ứng dụng", lớp "7..1", "Bridge", "LLC", "MAC", "1", "VD: Token Bus", "VD: Ethernet"; "Hình 3.24: Bridge trong mô hình OSI".""",
    "p144__Hình 3.25": """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 3.25: Router trong mô hình OSI, Chương 3, Trang 144 (trang sách 129).
2. Thành phần & Cấu trúc trường/khối: Gồm hai trạm đầu cuối hai bên (mỗi trạm có `CT ứng dụng` và 7 lớp OSI `7..1`) nối qua thiết bị trung gian `Router` ở giữa:
   - Nhánh trái: mạng `VD: Token Ring`.
   - Ở giữa (`Router`): có khối lớp `3` (Lớp mạng) chung ở trên để định tuyến, nối xuống hai nhánh độc lập gồm lớp `2` và lớp `1` cho hai mạng bên trái và bên phải.
   - Nhánh phải: mạng `VD: X.25`.
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Router liên kết hai mạng trên cơ sở lớp 3 (Lớp mạng) trong mô hình OSI và tìm đường đi tối ưu (routing) giữa các mạng có thể khác nhau ở lớp 1 và lớp 2 nhưng bắt buộc giống nhau ở lớp 3; mỗi router có n địa chỉ riêng tương ứng với n mạng nó ghép nối.
4. Thông số & Chú thích nguyên văn: "CT ứng dụng", lớp "7..1", "Router", lớp "3, 2, 1", "VD: Token Ring", "VD: X.25"; "Hình 3.25: Router trong mô hình OSI".""",
    "p145__Hình 3.26": """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 3.26: Gateway trong mô hình OSI, Chương 3, Trang 145 (trang sách 130).
2. Thành phần & Cấu trúc trường/khối: Gồm hai trạm thuộc hai hệ thống bus khác nhau ở hai bên (mỗi trạm có `CT ứng dụng` và các lớp `7..1`) nối qua khối `Gateway` ở giữa:
   - Nhánh trái: `VD: Profibus`.
   - Ở giữa (`Gateway`): thực hiện chuyển đổi giao thức ngay ở mức trên cùng (lớp ứng dụng / lớp `7`), phía dưới nối xuống hai ngăn giao thức đầy đủ độc lập (`7..1`) cho từng hệ thống mạng hai bên.
   - Nhánh phải: `VD: Interbus-S`.
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Gateway hoạt động ở lớp ứng dụng (lớp 7) để chuyển đổi giao thức cấp cao (thường bằng phần mềm), cho phép liên kết các hệ thống mạng/bus hoàn toàn khác nhau theo mô hình OSI hoặc không theo OSI (ví dụ PROFIBUS và INTERBUS-S).
4. Thông số & Chú thích nguyên văn: "CT ứng dụng", lớp "7..1", "Gateway", "VD: Profibus", "VD: Interbus-S"; "Hình 3.26: Gateway trong mô hình OSI".""",
    "p150__Hình 4.1": """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 4.1: Kiến trúc giao thức của PROFIBUS, Chương 4, Trang 150 (trang sách 135).
2. Thành phần & Cấu trúc trường/khối: Sơ đồ đối chiếu 3 biến thể `PROFIBUS-FMS`, `PROFIBUS-DP` và `PROFIBUS-PA` theo các tầng OSI (đã biểu diễn đầy đủ ở bảng phía trên):
   - Giao diện sử dụng: `FMS-Profiles` (cho FMS); `DP-Profiles` + các chức năng DP cơ sở và mở rộng (cho DP); `PA-Profiles` + các chức năng DP cơ sở và mở rộng (cho PA).
   - Lớp 7: chỉ `PROFIBUS-FMS` sử dụng `Fieldbus Message Specification (FMS)`; `PROFIBUS-DP` và `PROFIBUS-PA` không sử dụng lớp 7.
   - Lớp 3–6: không thể hiện ở cả ba biến thể.
   - Lớp 2: dùng chung `Fieldbus Data Link (FDL)` cho cả FMS, DP và PA.
   - Lớp 1: `RS-485 / RS-485IS / Cáp quang` (cho FMS và DP); `MBP (IEC 1158-2)` (cho PA).
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Cả ba giao thức FMS, DP và PA dùng chung lớp liên kết dữ liệu FDL nên FMS và DP có thể chạy chung trên một đường truyền RS-485, còn DP và PA bỏ qua lớp 3–7 và nối trực tiếp lớp 2 với giao diện sử dụng để tối ưu tốc độ trao đổi dữ liệu quá trình.
4. Thông số & Chú thích nguyên văn: "PROFIBUS-FMS", "PROFIBUS-DP", "PROFIBUS-PA", "FMS-Profiles", "DP-Profiles", "PA-Profiles", "Fieldbus Message Specification (FMS)", "Fieldbus Data Link (FDL)", "RS-485/RS-485IS/Cáp quang", "MBP (IEC 1158-2)"; "Hình 4.1: Kiến trúc giao thức của PROFIBUS".""",
    "p183__Hình 4.13": """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 4.13: Cấu trúc khung quá tải ở CAN, Chương 4, Trang 183 (trang sách 168).
2. Thành phần & Cấu trúc trường/khối: Khung quá tải (Overload Frame) xếp lần lượt từ trái sang phải (tương tự khung lỗi):
   - `Cờ quá tải (Overload Flag)`: 6 bit trội (`0`).
   - `Xếp chồng cờ quá tải`: 0..6 bit (khi có các trạm khác cùng phát cờ quá tải).
   - `Phân cách quá tải (Overload Delimiter)`: 8 bit lặn (`1`).
   - Tiếp theo là `Khoảng trống giữa 2 khung hoặc khung quá tải (Interframe Space / Overload Frame)`.
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Khung quá tải dùng để yêu cầu tạo thêm khoảng thời gian trễ trước khung dữ liệu hoặc khung yêu cầu kế tiếp khi trạm nhận chưa sẵn sàng; tối đa chỉ cho phép phát 2 khung quá tải liên tiếp giữa các khung dữ liệu.
4. Thông số & Chú thích nguyên văn: "Cờ quá tải (Overload Flag)", "6 bit", "Xếp chồng cờ quá tải", "0...6 bit", "Phân cách quá tải (Overload delimiter)", "8 bit", "Khoảng trống giữa 2 khung hoặc khung quá tải (Interframe Space/Overload Frame)", "Mức lặn", "Mức trội"; "Hình 4.13: Cấu trúc khung quá tải ở CAN".""",
    "p233__Hình 4.36": """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 4.36: Cấu trúc bức điện trong Foundation Fieldbus, Chương 4, Trang 233 (trang sách 218).
2. Thành phần & Cấu trúc trường/khối: Quá trình đóng gói PDU qua 4 lớp từ trên xuống dưới (đơn vị tính bằng byte):
   - Lớp ứng dụng `FMS`: `FMS PCI` (`4` byte) + `USER ENCODED DATA` (`0..251` byte).
   - Lớp truy nhập `FAS`: `FAS PCI` (`1` byte) + `FMS PDU` (`4..255` byte).
   - Lớp liên kết dữ liệu `DLL`: `DLL PCI` + `FAS PDU` + `FCS` (kiểm lỗi khung).
   - Lớp vật lý: `PREAMBLE` (ô mở đầu đồng bộ nhịp) + `START DELIMITER` (ngăn cách đầu) + khung từ lớp DLL + `END DELIMITER` (ngăn cách cuối).
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Minh họa quá trình xây dựng bức điện Foundation Fieldbus qua từng lớp giao thức: dữ liệu người sử dụng tối đa 251 byte được đóng gói lần lượt qua FMS, FAS, DLL rồi bổ sung ô khởi đầu (Preamble) và các ô ngăn cách (Start/End Delimiter) ở lớp vật lý để đồng bộ nhịp và nhận biết đầu cuối khung.
4. Thông số & Chú thích nguyên văn: "Lớp vật lý", "PREAMBLE", "START DELIMITER", "END DELIMITER", "Liên kết DL", "DLL PCI", "FAS PDU", "FCS", "FAS", "FAS PCI", "FMS PDU", "1", "4..255", "FMS", "FMS PCI", "4", "USER ENCODED DATA", "0..251", "PCI: Protocol Control Information", "PDU: Protocol Data Unit", "DLL: Data Link Layer", "FCS: Frame Check Sequence"; "Hình 4.36: Cấu trúc bức điện trong Foundation Fieldbus".""",
    "p241__Hình 4.42": """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 4.42: Ba kiểu mạng Ethernet với cáp đồng trục và đôi dây xoắn, Chương 4, Trang 241 (trang sách 226).
2. Thành phần & Cấu trúc trường/khối: Gồm 3 sơ đồ nối dây tương ứng 3 biến thể Ethernet 10 Mbit/s:
   - `(a) 10BASE5` (cáp đồng trục dày 50Ω): Trạm nối qua `Cáp thu phát` (AUI/drop cable) tới `Bộ thu phát` (transceiver) gắn vào đường trục cáp đồng trục dày bằng đầu kẹp `Tap` (vampire tap), hai đầu cáp có trở đầu cuối.
   - `(b) 10BASE2` (cáp đồng trục mảnh 50Ω): Các trạm nối trực tiếp vào đường trục cáp đồng trục mảnh thông qua các `Bộ nối` chữ T (BNC T-connector), hai đầu cáp có trở đầu cuối.
   - `(c) 10BASE-T` (đôi dây xoắn): Các trạm nối điểm-điểm theo cấu trúc hình sao qua cáp `Đôi dây xoắn` (UTP/STP) về bộ chia trung tâm `Hub`.
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Minh họa sự tiến hóa kết nối vật lý của Ethernet 10 Mbit/s: từ cấu trúc bus cáp đồng trục dày (`10BASE5`, dài tối đa 500 m) sang cáp đồng trục mảnh gọn nhẹ hơn (`10BASE2`, dài tối đa 185 m) và cuối cùng là cấu trúc hình sao dùng đôi dây xoắn với `Hub` (`10BASE-T`, tối đa 100 m mỗi nhánh).
4. Thông số & Chú thích nguyên văn: "(a) 10BASE5", "Tap", "Cáp thu phát", "Bộ thu phát", "(b) 10BASE2", "Bộ nối", "(c) 10BASE-T", "Đôi dây xoắn", "Hub"; "Hình 4.42: Ba kiểu mạng Ethernet với cáp đồng trục và đôi dây xoắn".""",
    "p243__Hình 4.43": """[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]
1. Định danh & Vị trí: Hình 4.43: Cấu trúc khung MAC theo IEEE 802.3/Ethernet, Chương 4, Trang 243 (trang sách 228).
2. Thành phần & Cấu trúc trường/khối: Gồm các ô kế tiếp từ trái sang phải kèm độ dài tính bằng byte:
   - `Mở đầu (Preamble, 55...55H)`: 7 byte (56 bit 0 và 1 luân phiên)
   - `SFD (D5H)`: 1 byte (dãy bit `10101011` đánh dấu bắt đầu khung MAC)
   - `Địa chỉ đích`: 2 hoặc 6 byte (thông dụng 6 byte)
   - `Địa chỉ nguồn`: 2 hoặc 6 byte (thông dụng 6 byte)
   - `Độ dài/Kiểu gói`: 2 byte
   - `Dữ liệu` + `PAD` (byte đệm khi dữ liệu < 46 byte): tổng từ 46 đến 1500 byte
   - `FCS` (mã kiểm lỗi CRC-32): 4 byte.
3. Nguyên lý hoạt động / Ý nghĩa kỹ thuật: Quy định khuôn dạng chuẩn của khung lớp con MAC trong IEEE 802.3/Ethernet; tổng chiều dài khung (không tính 8 byte Preamble + SFD) tối thiểu 64 byte (nhờ trường đệm PAD để thỏa điều kiện phát hiện xung đột CSMA/CD) và tối đa 1518 byte.
4. Thông số & Chú thích nguyên văn: "Mở đầu (555..5H): 7 byte", "SFD (D5H): 1 byte", "Địa chỉ đích: 2/6 byte", "Địa chỉ nguồn: 2/6 byte", "Độ dài/Kiểu gói: 2 byte", "Dữ liệu + PAD: 46-1500 byte", "FCS: 4 byte"; "Hình 4.43: Cấu trúc khung MAC theo IEEE 802.3/Ethernet".""",
}

# 3. Các hình KHÔNG ghi đè từ Kaggle (vì bản hiện có trong clean_ocr.md đã chuẩn hơn)
SKIP_KAGGLE_FIGS = {"p118__Hình 3.1"}

# 4. Các lỗi chính tả đã kiểm chứng trong toàn văn clean_ocr.md (Chương 1-5)
VERIFIED_TYPOS: list[tuple[str, str]] = [
    ("cả quá trìn'1 sản xuất", "cả quá trình sản xuất"),
    ("nối điểm-điểm cố điển", "nối điểm-điểm cổ điển"),
    ("milligây", "miligiây"),
    ("tự động hóa xi nghiệp", "tự động hóa xí nghiệp"),
    ("Prozessautomattstierung 1", "Prozessautomatisierung 1"),
    ("tín hiệu do khẩu mã hóa từng bit", "tín hiệu do khâu mã hóa từng bit"),
    ("các thông tin tin phụ trợ", "các thông tin phụ trợ"),
    ("hoặc cùng lăm là tương đương", "hoặc cùng lắm là tương đương"),
    ("người ta sử một tín hiệu khác", "người ta sử dụng một tín hiệu khác"),
    ("truyền tải bằng rộng", "truyền tải băng rộng"),
    ("cấu trúc hình sao là tổn dây dẫn", "cấu trúc hình sao là tốn dây dẫn"),
    ("chia từ đường trực ra các đường nhánh", "chia từ đường trục ra các đường nhánh"),
    ("chương trình ứng phần mềm dụng", "chương trình ứng dụng"),
    ("phần\nmền quản lý mạng", "phần\nmềm quản lý mạng"),
    ("phần mền quản lý mạng", "phần mềm quản lý mạng"),
    ("đến dây bit kiểm lỗi", "đến dãy bit kiểm lỗi"),
    ("chương trình thu thập dữ liệu bên thiết bị do nhận được", "chương trình thu thập dữ liệu bên thiết bị đo nhận được"),
    ("gây ra sai lệnh về thông tin", "gây ra sai lệch về thông tin"),
    ("kiểm soát việc tuần thủ", "kiểm soát việc tuân thủ"),
    ("(dánh số từ 1 tới N)", "(đánh số từ 1 tới N)"),
    ("được coi là có tính tiên định", "được coi là có tính tiền định"),
    ("Đường dẫn rồi nên A có thể gửi trước", "Đường dẫn rỗi nên A có thể gửi trước"),
    ("khi nào đường dẫn rối trở lại", "khi nào đường dẫn rỗi trở lại"),
    ("vào phần đăng sau cờ hiệu", "vào phần đằng sau cờ hiệu"),
    ("chấn phát hiện được trong một bức điện", "chắn phát hiện được trong một bức điện"),
    ("dẫn đến nhầm lẫn tại hai khi tìm cách", "dẫn đến nhầm lẫn tai hại khi tìm cách"),
    ("Tội tệ hơn nữa là khi", "Tồi tệ hơn nữa là khi"),
    ("hoặc dài tần rộng", "hoặc dải tần rộng"),
    ("chế độ trở kháng cao mỗi khi rồi", "chế độ trở kháng cao mỗi khi rỗi"),
    ("dây đất không được về ở đây", "dây đất không được vẽ ở đây"),
    ("trở đầu cuối sẽ lẫn át", "trở đầu cuối sẽ lấn át"),
    ("ở nhịp tiếp thep", "ở nhịp tiếp theo"),
    ("chặn tín cận", "chặn tin cậy"),
    ("thiên áp tín cận", "thiên áp tin cậy"),
    ("đường thoát cho nhiều chế độ chung", "đường thoát cho nhiễu chế độ chung"),
    ("EEx ia/lb", "EEx ia/ib"),
    ("máy tính cá nhân hoặc điều khiển nhưng", "máy tính cá nhân hoặc điều khiển nhúng"),
    ("Val trò của bộ lặp", "Vai trò của bộ lặp"),
    ("Mỗi trường truyền dẫn và phương pháp", "Môi trường truyền dẫn và phương pháp"),
    ("mạng điện rộng (WAN)", "mạng diện rộng (WAN)"),
    ("vào/ra phần tán", "vào/ra phân tán"),
    ("một vòng kim điều khiển", "một vòng kín điều khiển"),
    ("Các trạm thu động", "Các trạm thụ động"),
    ("trạm thu động", "trạm thụ động"),
    ("Module thu đông", "Module thụ động"),
    ("Đọc mã cân cước", "Đọc mã căn cước"),
    ("nổi mạng công nghiệp", "nối mạng công nghiệp"),
]


def split_pages(text: str) -> dict[int, str]:
    matches = list(PAGE_RE.finditer(text))
    pages: dict[int, str] = {}
    for i, m in enumerate(matches):
        pno = int(m.group(1))
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        pages[pno] = text[start:end].strip()
    return pages


def normalize_fig_block(raw_txt: str, pno: int) -> str:
    """Chuẩn hóa khối hình về đúng định dạng 4 phần sạch, bỏ ** bọc tiêu đề & ký tự ngoại lai."""
    txt = unicodedata.normalize("NFC", raw_txt).strip()
    # Bỏ ký tự Trung/Nga nếu lỡ sót
    txt = re.sub(r"[\u0400-\u04FF\u4E00-\u9FFF]+", "", txt)
    # Chuẩn hóa dòng đầu
    txt = re.sub(r"^\*\*\[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA\]\*\*", "[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]", txt)
    if not txt.startswith("[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]"):
        txt = "[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA]\n" + txt
    # Chuẩn hóa 1., 2., 3., 4. (gỡ bold ** bọc nhãn mục)
    txt = re.sub(r"(?m)^([1-4])\.\s*\*\*([^*]+?)\*\*\s*:", r"\1. \2:", txt)
    for old, new in VERIFIED_TYPOS:
        txt = txt.replace(old, new)
    txt = re.sub(r"\n{3,}", "\n\n", txt).strip()
    return f"<!-- TIER3B2_FIG_START: {pno} -->\n{txt}\n<!-- TIER3B2_FIG_END: {pno} -->"


def strip_old_placeholder_lines(body: str) -> str:
    """Xóa sạch các placeholder [HÌNH VẼ: ...] / [**Hình X.Y:** ...] cũ nằm NGOÀI khối TIER3B2_FIG."""
    # Bảo vệ các khối TIER3B2_FIG và [HÌNH VẼ ĐƯỢC VĂN BẢN HÓA] chuẩn 4 phần
    protected: list[str] = []

    def _stash(m: re.Match) -> str:
        idx = len(protected)
        protected.append(m.group(0))
        return f"@@PROTECTED_FIG_{idx}@@"

    tmp = re.sub(
        r"<!-- TIER3B2_FIG_START: \d+ -->.*?<!-- TIER3B2_FIG_END: \d+ -->",
        _stash,
        body,
        flags=re.DOTALL,
    )
    tmp = re.sub(
        r"\[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA\].*?(?=\n\n[^\s\-*]|\Z)",
        _stash,
        tmp,
        flags=re.DOTALL,
    )

    lines = tmp.splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        # Bắt đầu placeholder cũ dạng [HÌNH VẼ: ...], [**HÌNH VẼ:** ...], [Hình X.Y: ...], [**Hình X.Y:** ...]
        if re.match(r"^\[(?:\*\*)?(?:HÌNH VẼ|Hình\s+\d+\.\d+)", s, re.IGNORECASE):
            i += 1
            # Bỏ luôn các dòng mô tả ngắn đi kèm ngay sau placeholder cũ
            while i < len(lines):
                ns = lines[i].strip()
                if not ns:
                    i += 1
                    continue
                if re.match(
                    r"^(?:[-*]\s*(?:Thành phần/nhãn|Kết nối/ý nghĩa|a\)|b\)|c\)|\*\*|1:|2:|3:|4:|5:)|"
                    r"\([12]\)\s*(?:Token|Master)|[1-5]:\s*(?:receive|send)|"
                    r"Hình\s+\d+\.\d+:|\*\*Hình\s+\d+\.\d+)",
                    ns,
                    re.IGNORECASE,
                ):
                    i += 1
                    continue
                break
            continue
        out.append(lines[i])
        i += 1

    res = "\n".join(out)
    for idx, blk in enumerate(protected):
        res = res.replace(f"@@PROTECTED_FIG_{idx}@@", blk)
    return re.sub(r"\n{3,}", "\n\n", res).strip()


def cleanup_broken_figure_tables(pages: dict[int, str]) -> None:
    """Xóa các bảng OCR hỏng của Hình 2.18 (p64), Hình 3.13 (p131), Hình 3.18/3.19 (p136) và Hình 3.23-3.26 (p142-145)."""
    # p64: Xóa bảng OSI|TCP/IP lệch tầng (đã có bảng đúng trong VERIFIED_FIG_OVERRIDES p64__Hình 2.18)
    pages[64] = re.sub(
        r"\| OSI \| TCP/IP \|.*?\| Lớp vật lý \| Lớp vật lý \|\n*(?:\*\*Hình 2\.18:\*\*[^\n]*)?",
        "",
        pages[64],
        flags=re.DOTALL,
    )
    # p131: Xóa bảng SN321|SN322|SN323 hỏng
    pages[131] = re.sub(
        r"\| SN321 \(Cáp đồng trục\).*?## Hình 3\.13:[^\n]*",
        "",
        pages[131],
        flags=re.DOTALL,
    )
    # p136: Xóa bảng Distributed I/O & cụm liệt kê Hình 3.18/3.19 hỏng
    pages[136] = re.sub(
        r"\[\*\*Hình 3\.18:\*\*.*",
        "",
        pages[136],
        flags=re.DOTALL,
    ).strip()
    # p142: Xóa bảng 7..1 giả của Hình 3.23
    pages[142] = re.sub(
        r"\| CT ứng dụng \| CT ứng dụng \|.*?\*\*Hình 3\.23:[^\n]*\*\*",
        "",
        pages[142],
        flags=re.DOTALL,
    )
    # p143: Xóa bảng 7..1 giả của Hình 3.24
    pages[143] = re.sub(
        r"CT ứng dụng\s*\n+\| CT ứng dụng \|.*?Hình 3\.24:[^\n]*",
        "",
        pages[143],
        flags=re.DOTALL,
    )
    # p144: Xóa bảng 7..1 giả của Hình 3.25
    pages[144] = re.sub(
        r"CT ứng dụng\s*\n+\| 7 \|.*?\[HÌNH VẼ: Router trong mô hình OSI\]",
        "",
        pages[144],
        flags=re.DOTALL,
    )
    # p145: Xóa bảng 7..1 giả của Hình 3.26
    pages[145] = re.sub(
        r"\| CT ứng dụng \| Gateway \| CT ứng dụng \|.*?Kết nối/ý nghĩa:[^\n]*",
        "",
        pages[145],
        flags=re.DOTALL,
    )
    # p132: Xóa dòng tiêu đề lẻ '## Hình 3.14: ...' trước khi chèn khối chuẩn
    pages[132] = re.sub(r"^##\s*Hình 3\.14:[^\n]*\n*", "", pages[132], flags=re.MULTILINE)
    # p137: Xóa dòng tiêu đề lẻ '## Hình 3.21: ...' trước khi chèn khối chuẩn
    pages[137] = re.sub(r"^##\s*Hình 3\.21:[^\n]*\n*", "", pages[137], flags=re.MULTILINE)
    # p216: Gỡ tiêu đề giả '#### Nhớ DPM (Dual-Port Memory)' cắt ngang câu nối từ trang 215
    pages[216] = re.sub(r"^####\s*Nhớ DPM\s*\(Dual-Port Memory\)\s*\n+", "", pages[216], flags=re.MULTILINE)


def fix_section_and_figure_positions(pages: dict[int, str]) -> None:
    """Đưa các tiêu đề/hình đặt lệch về đúng vị trí theo sách gốc."""
    # 1. Trang 121: Dời '## 3.1.2 Cáp đồng trục' xuống ngay trước 'Một loại cáp truyền thông dụng khác'
    if pages[121].startswith("## 3.1.2 Cáp đồng trục"):
        p121 = re.sub(r"^##\s*3\.1\.2 Cáp đồng trục\s*\n+", "", pages[121], count=1)
        p121 = p121.replace(
            "Một loại cáp truyền thông dụng khác là cáp đồng trục",
            "## 3.1.2 Cáp đồng trục\n\nMột loại cáp truyền thông dụng khác là cáp đồng trục",
            1,
        )
        pages[121] = p121

    # 2. Trang 46: Đưa Hình 2.10 và Hình 2.11 lên trên '## 2.3.3 Cấu trúc hình sao' (thuộc 2.3.2)
    m_figs_46 = re.search(
        r"(\[HÌNH VẼ ĐƯỢC VĂN BẢN HÓA\]\s*\n1\. Định danh & Vị trí: Hình 2\.10.*)",
        pages[46],
        flags=re.DOTALL,
    )
    if m_figs_46 and pages[46].startswith("## 2.3.3 Cấu trúc hình sao"):
        before = pages[46][: m_figs_46.start()].strip()
        figs_blk = m_figs_46.group(1).strip()
        pages[46] = figs_blk + "\n\n" + before


def main() -> int:
    if not PATCH_JSON.exists():
        print(f"LỖI: Chưa thấy tệp {PATCH_JSON}. Hãy chép file từ Kaggle vào đúng đường dẫn này!", file=sys.stderr)
        return 1

    backup = CLEAN_OCR.with_suffix(".pre_kaggle_patch.md.bak")
    if not backup.exists():
        shutil.copy2(CLEAN_OCR, backup)
        print(f"Đã sao lưu bản gốc tại: {backup}")

    raw_text = unicodedata.normalize("NFC", CLEAN_OCR.read_text(encoding="utf-8"))
    pages = split_pages(raw_text)
    assert len(pages) == 271, f"Kỳ vọng 271 trang, thấy {len(pages)}"

    patch_data = json.loads(PATCH_JSON.read_text(encoding="utf-8"))
    kaggle_figs: dict[str, str] = patch_data.get("figures", {})

    # Bước A: Xóa bảng hình hỏng & sửa vị trí tiêu đề/hình sẵn có
    cleanup_broken_figure_tables(pages)
    fix_section_and_figure_positions(pages)

    # Bước B: Xóa toàn bộ placeholder hình cũ (diệt sạch 20 hình TRUNG_LAP)
    for pno in range(16, 272):
        pages[pno] = strip_old_placeholder_lines(pages[pno])

    # Bước C: Ghép 5 đoạn văn nối tiếp đầu trang đã kiểm duyệt (45, 57, 65, 113, 143)
    top_applied: list[int] = []
    for pno, cont_txt in VERIFIED_TOP_TEXT.items():
        if cont_txt[:35].lower() not in pages[pno][:250].lower():
            pages[pno] = cont_txt + "\n\n" + pages[pno].lstrip()
            top_applied.append(pno)

    # Bước D: Chuẩn bị trọn bộ hình cần chèn (Kaggle + Overrides + 2.37 + 4.1)
    figs_to_insert: dict[str, str] = {}
    for k, v in kaggle_figs.items():
        if k in SKIP_KAGGLE_FIGS:
            continue
        figs_to_insert[k] = VERIFIED_FIG_OVERRIDES.get(k, v)
    for k, v in VERIFIED_FIG_OVERRIDES.items():
        figs_to_insert[k] = v

    # Chèn từng hình vào đúng trang & đúng vị trí tiểu mục
    # Các hình phải đặt ĐẦU TRANG (trước tiêu đề mục kế tiếp) để gắn đúng parent_section_id:
    PREPEND_FIGS = {"p50__Hình 2.14", "p77__Hình 2.24", "p105__Hình 2.38", "p136__Hình 3.18", "p132__Hình 3.14"}

    inserted_cnt = 0
    for fig_key in sorted(figs_to_insert.keys(), key=lambda s: int(s.split("__")[0][1:])):
        pno = int(fig_key.split("__")[0][1:])
        fig_num = fig_key.split("__")[1].strip()  # VD: "Hình 3.18"
        block = normalize_fig_block(figs_to_insert[fig_key], pno)

        # Tránh chèn trùng nếu 1. Định danh & Vị trí: Hình X.Y đã có sẵn
        if re.search(rf"1\.\s*Định danh & Vị trí:\s*{re.escape(fig_num)}\b", pages[pno], re.IGNORECASE):
            continue

        if fig_key in PREPEND_FIGS:
            pages[pno] = block + "\n\n" + pages[pno].lstrip()
        elif fig_key == "p121__Hình 3.4" and "## 3.1.2 Cáp đồng trục" in pages[pno]:
            pages[pno] = pages[pno].replace(
                "## 3.1.2 Cáp đồng trục",
                block + "\n\n## 3.1.2 Cáp đồng trục",
                1,
            )
        else:
            pages[pno] = pages[pno].rstrip() + "\n\n" + block
        inserted_cnt += 1

    # Bước E: Vá hơn 35 lỗi chính tả OCR đã kiểm chứng trên toàn thân sách (Trang 16-271)
    typo_cnt = 0
    for pno in range(16, 272):
        txt = pages[pno]
        for old, new in VERIFIED_TYPOS:
            if old in txt:
                typo_cnt += txt.count(old)
                txt = txt.replace(old, new)
        pages[pno] = re.sub(r"\n{3,}", "\n\n", txt).strip()

    rebuilt = "".join(f"\n<!-- PAGE: {pno} -->\n\n{pages[pno].strip()}\n" for pno in range(1, 272))
    final_text = unicodedata.normalize("NFC", rebuilt)
    CLEAN_OCR.write_text(final_text, encoding="utf-8", newline="\n")

    print("=" * 74)
    print("APPLY_KAGGLE_PATCH_FINAL HOÀN TẤT")
    print(f"  - Khôi phục văn bản đầu trang : {len(top_applied)} trang {top_applied}")
    print(f"  - Chèn hình chuẩn 4 phần mới  : {inserted_cnt} hình (đã gồm 2.37 & 4.1)")
    print(f"  - Sửa lỗi chính tả OCR        : {typo_cnt} chỗ")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    sys.exit(main())