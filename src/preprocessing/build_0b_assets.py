"""src/preprocessing/build_0b_assets.py — Sinh bộ 3 Tài sản độc quyền 0B (chuẩn sách Hoàng Minh Sơn 2006).

Đầu ra trong data/processed/ (100% UTF-8 NFC, dùng trực tiếp cho Luồng B):
1. master_bus_matrix.md  : Ma trận đối chiếu + Key-Value cho toàn bộ các hệ thống Bus Chương 4.
2. knowledge_cards.json  : 20 thẻ tri thức trọng tâm (bẫy Book-Over-World, sơ đồ khung, thông số lõi).
3. synonyms.json         : 67 cặp từ đồng nghĩa Việt–Anh chuẩn hóa mở rộng truy vấn BM25.
"""

from __future__ import annotations

import json
import sys
import unicodedata
from pathlib import Path

OUT_DIR = Path("data/processed")

MASTER_BUS_MATRIX_MD = """# MA TRẬN ĐỐI CHIẾU CÁC HỆ THỐNG BUS CÔNG NGHIỆP (HOÀNG MINH SƠN, 2006)

*(Lưu ý số trang: ghi theo số trang PDF của Data-AI4I-Hackathon.pdf; trang in sách = trang PDF - 15.)*

## Phiên bản Bảng tổng hợp

| Hệ thống Bus | Chuẩn vật lý / Tín hiệu | Mã hóa bit | Tô-pô mạng | Truy nhập đường truyền (MAC) | Tốc độ truyền tiêu biểu | Số trạm tối đa | Cấp nguồn qua bus | Trang PDF |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| PROFIBUS-DP | RS-485, RS-485-IS, cáp quang (STP loại A, 390Ω-220Ω-390Ω) | NRZ (UART 11 bit, không đồng bộ) | Đường thẳng (daisy-chain bắt buộc >= 1.5 Mbit/s), sao/vòng (quang) | Token Passing (giữa các Master) + Master/Slave (xuống Slave) | 9.6 kbit/s – 12 Mbit/s (1200m @ 9.6-93.75k; 100m @ 3-12M) | 32/đoạn, tối đa 126 toàn mạng (tối đa 9 bộ lặp / 10 đoạn; địa chỉ 0-126, 127 broadcast) | Không | 149-158, 165-171 |
| PROFIBUS-PA | MBP (IEC 1158-2 / IEC 61158-2), trở đầu cuối RC (100Ω + 2μF) | Manchester (đồng bộ) | Đường thẳng (trunk/drop), cây, hình sao | Token Passing + Master/Slave (FDL chung PROFIBUS) | 31.25 kbit/s cố định | 32/đoạn (khu vực nguy hiểm Ex thường 8-10 thiết bị trường), tối đa 4 bộ lặp (5 đoạn, tổng 9500m), 126 toàn mạng | Có (đồng tải nguồn trên bus) | 150-154, 172-174 |
| PROFIBUS-FMS | RS-485, cáp quang | NRZ | Đường thẳng | Token Passing (Multi-Master), Client/Server hướng đối tượng (VFD/OD) | 9.6 kbit/s – 12 Mbit/s | 32/đoạn, tối đa 126 toàn mạng | Không | 150-165 |
| CAN (2.0A / 2.0B) | Vi sai 2 dây (ISO 11898), trở đầu cuối 120Ω | NRZ + Nhồi bit (sau 5 bit giống nhau) | Đường thẳng (Bus) | CSMA/CA (phân xử bit không phá hủy theo ID; bit 0 trội, bit 1 lặn) | Tối đa 1 Mbit/s (<=40m); 500 kbit/s (~100m); 125 kbit/s (~500m); 50 kbit/s (~1000m) | Không giới hạn cứng ở giao thức (đường thẳng đôi dây xoắn thường hạn chế ở 64 trạm) | Không | 176-188 |
| DeviceNet | Dựa trên lớp 1 & 2 của CAN (bổ sung chi tiết lớp vật lý) | NRZ + Nhồi bit | Đường thẳng (đường trục/đường nhánh, nhánh < 6 m) | CSMA/CA (phân xử theo 11-bit CAN ID), mô hình Producer/Consumer (Master/Slave & Peer-to-Peer) | 125 kbit/s (500m), 250 kbit/s (250m), 500 kbit/s (100m) | Tối đa 64 trạm (MAC-ID từ 0 đến 63) | Không nêu đồng tải nguồn trong giáo trình | 189-196 |
| Modbus (RTU / ASCII) | RS-485 / RS-232 / RS-422 | NRZ (UART: ASCII 7-bit dữ liệu, RTU 8-bit dữ liệu) | Đường thẳng (RS-485), điểm-điểm (RS-232) | Master/Slave (1 Master duy nhất hỏi tuần tự) | Phụ thuộc chuẩn vật lý (Modbus Plus lên tới 1 Mbit/s) | 247 địa chỉ slave (1-247; 0 là broadcast; RS-485 giới hạn 32 tải/đoạn) | Không | 197-207 |
| INTERBUS | RS-485 (từng đoạn điểm-điểm) hoặc cáp quang | NRZ | Mạch vòng tích cực phân cấp (mạch vòng chính + mạch vòng con) | Master/Slave kiểu thanh ghi dịch (shift register) khung tổng hợp | 500 kbit/s | Tối đa 256 trạm (tối đa 400m giữa 2 thiết bị, tổng chiều dài lên tới 13 km) | Không | 208-216 |
| AS-i (AS-Interface) | Cáp tròn hoặc cáp dẹt 2 dây (đường kính lõi 1.5 mm, dòng tối thiểu 2A @ 24V DC), đồng tải nguồn & dữ liệu | APM (Alternate Pulse Modulation — điều chế xung xoay chiều) | Đường thẳng, cây, sao (tự do, không cần trở đầu cuối) | Master/Slave (1 Master hỏi tuần tự chu kỳ <= 5ms) | 167 kbit/s | Tối đa 31 trạm tớ (tối đa 124 kênh vào số và 124 kênh ra số; chu kỳ tối đa 5ms, thực tế 4.95ms cho 33 bức điện) | Có (nguồn 24V DC, dòng tối thiểu 2A — loại mới 6–8A, đồng tải trên cáp 2 dây) | 218-226 |
| Foundation Fieldbus H1 | IEC 1158-2 / IEC 61158-2 (MBP, cáp STP, trở RC) | Manchester (đồng bộ) | Đường thẳng (trunk/drop), cây, hình sao | LAS (Link Active Scheduler): lập lịch tiền định (CD) + chuyển thẻ bài (PT) | 31.25 kbit/s cố định | Tối đa 32/đoạn, tối đa 4 bộ lặp (tổng 9500m, tối đa 240 trạm toàn mạng; nguồn 9-32V DC) | Có (đồng tải nguồn trên bus) | 227-238 |
| Ethernet / Fast Ethernet / HSE | IEEE 802.3 (10BASE5, 10BASE2, 10BASE-T, 100BASE-TX/FX) | Manchester (10M), 4B5B (100BASE-TX), mã 3 mức trên 4 đôi dây (100BASE-T4) | Bus (đồng trục), Hình sao (Hub / Switch chuyển mạch) | CSMA/CD (nửa song công) hoặc không xung đột (Switch song công toàn phần) | 10 Mbit/s (Ethernet 802.3), 100 Mbit/s (Fast Ethernet 802.3u / HSE) | Không giới hạn cứng địa chỉ vật lý (10BASE-T/100BASE-TX tối đa 100m/đoạn cáp xoắn) | Không | 239-252 |

## Phiên bản Key-Value chống trượt cột

- [PROFIBUS-DP]: Lớp OSI thực hiện: Lớp 1, Lớp 2 (FDL) và Giao diện sử dụng (DDLM + DP-Profiles; bỏ lớp 3-7) | Chuẩn vật lý: RS-485, RS-485-IS, cáp quang | Mã hóa: NRZ, ký tự UART 11 bit | MAC: Token Passing giữa các Master + Master/Slave xuống Slave | Tốc độ & Chiều dài cáp STP loại A (Bảng 4.1, Trang 152): 9.6/19.2/45.45/93.75 kbit/s -> 1200m; 187.5 kbit/s -> 1000m; 500 kbit/s -> 400m; 1500 kbit/s -> 200m; 3000/6000/12000 kbit/s -> 100m | Số trạm: 32/đoạn, tối đa 9 bộ lặp (10 đoạn), tổng tối đa 126 trạm (địa chỉ 0-126, 127 broadcast) | Dữ liệu tối đa: 246 byte vào và 246 byte ra mỗi slave | Khoảng cách Hamming: HD = 4 | Phiên bản: DP-V0, DP-V1, DP-V2 | Nguồn qua bus: Không | Trang PDF: 149-171.
- [PROFIBUS-PA]: Lớp OSI: giống PROFIBUS-DP (Lớp 1, Lớp 2 FDL, Giao diện sử dụng PA-Profiles) | Chuẩn vật lý: MBP theo IEC 1158-2/61158-2, mã hóa Manchester, đồng bộ | Tốc độ: cố định 31.25 kbit/s | Trở đầu cuối: mạch RC (100Ω và 2μF) | An toàn cháy nổ & Cấp nguồn: Có (mô hình FISCO, dòng cơ sở >= 10mA/trạm, dự trữ FDE 9mA) | Ghép nối với DP: qua DP/PA Segment Coupler (giới hạn tốc độ DP) hoặc DP/PA Link (ánh xạ cả đoạn PA thành 1 slave DP, không giới hạn tốc độ DP) | Trang PDF: 150-154, 172-174.
- [PROFIBUS-FMS]: Lớp OSI: Lớp 1, Lớp 2 (FDL), Lớp 7 (FMS + LLI; tập con MMS) | Giao tiếp: hướng đối tượng Client/Server qua Thiết bị trường ảo (VFD) và Danh mục đối tượng (OD) | Truy nhập: Token Passing (Multi-Master) | Trang PDF: 150-151, 159-165.
- [CAN]: Lớp OSI định nghĩa: chỉ Lớp 1 và Lớp 2 (MAC + LLC) | Chuẩn vật lý: ISO 11898 vi sai 2 dây, mã hóa NRZ + nhồi bit sau 5 bit giống nhau | MAC: CSMA/CA phân xử bit không phá hủy (bit 0 là trội/dominant, bit 1 là lặn/recessive; ID càng nhỏ ưu tiên càng cao) | Phiên bản: CAN 2.0A (ID 11 bit) và CAN 2.0B (ID 29 bit) | Dữ liệu mỗi khung: 0-8 byte | Kiểm lỗi: CRC-15 (HD = 6) | Tốc độ tối đa: 1 Mbit/s ở khoảng cách <= 40m | Hệ thống xây dựng trên CAN: CANopen, DeviceNet, SDS | Trang PDF: 176-188.
- [DeviceNet]: Nền tảng: lớp 1 & 2 của CAN (chỉ dùng khung chuẩn 11-bit ID) + lớp ứng dụng hướng đối tượng (ODVA, dự thảo IEC 62026-3) | Cấu trúc: đường trục/đường nhánh (nhánh < 6m) | Số trạm tối đa: 64 trạm (MAC-ID 0..63) | Tốc độ & Chiều dài đường trục: 125 kbit/s -> 500m; 250 kbit/s -> 250m; 500 kbit/s -> 100m | Cơ chế giao tiếp: mô hình Producer/Consumer, hỗ trợ Master/Slave (polling, strobing, cyclic, change-of-state) và Peer-to-Peer | Trang PDF: 189-196.
- [Modbus]: Lớp OSI: giao thức lớp ứng dụng (chạy trên RS-485/RS-232 cho Modbus chuẩn, hoặc Token Passing trên Modbus Plus) | MAC: Master/Slave (1 Master duy nhất) | Địa chỉ: 1-247 cho Slave, 0 cho gửi đồng loạt (broadcast) | Hai chế độ truyền nối tiếp: Modbus ASCII (khởi đầu ':', kết thúc CR LF, mỗi byte gửi thành 2 ký tự hex ASCII 7-bit, kiểm lỗi LRC) và Modbus RTU (nhị phân 8-bit, mật độ dữ liệu cao hơn, tách khung bằng khoảng lặng >= 3.5 ký tự t3.5, khoảng cách giữa 2 ký tự <= 1.5 ký tự t1.5, kiểm lỗi CRC-16) | Modbus Plus: đôi dây xoắn + RS-485, chiều dài cáp tối đa 500m không bộ lặp, tốc độ lên tới 1 Mbit/s, truy nhập Token-Passing | Trang PDF: 197-207.
- [INTERBUS]: Lớp OSI: Lớp 1, Lớp 2 (PDL/BLL), Lớp 7 (PMS — tập con MMS; bỏ lớp 3-6) | Topology: mạch vòng tích cực phân cấp (mạch vòng chính remote bus + mạch vòng con local bus / installation remote bus), địa chỉ gán tự động theo vị trí vật lý | Nguyên tắc hoạt động: thanh ghi dịch khép kín (shift register), dữ liệu đầu ra đi xuống và dữ liệu đầu vào về Master trong cùng một khung tổng hợp | Tốc độ: 500 kbit/s, tối đa 256 trạm, khoảng cách giữa 2 thiết bị tối đa 400m (RS-485), tổng chiều dài tối đa 13 km | Kiểm lỗi: CRC-16 | Trang PDF: 208-216.
- [AS-i]: Cấp ứng dụng: bus cảm biến/chấp hành (cấp thấp nhất) | Topology: tự do (đường thẳng, cây, sao), không cần trở đầu cuối | Cáp & Nguồn: cáp tròn thông thường hoặc cáp dẹt đặc biệt 2 dây (đường kính lõi 1.5 mm, đồng tải dữ liệu và nguồn 24V DC, dòng tối thiểu 2A; loại mới 6–8A) | Mã hóa bit: APM (Alternate Pulse Modulation) | MAC: Master/Slave (1 Master hỏi tuần tự) | Tốc độ: 167 kbit/s (thời gian bit 6 μs) | Chu kỳ quét: tối đa 5 ms cho 31 trạm tớ (4.95 ms cho 33 bức điện) | Số trạm: tối đa 31 trạm tớ (tối đa 124 kênh vào số và 124 kênh ra số, mỗi trạm tối đa 4 thiết bị) | Chiều dài tối đa: 100m (xa hơn cần bộ lặp repeater hoặc bộ mở rộng extender) | Độ dài bức điện: lệnh gọi Master 14 bit, trả lời Slave 7 bit | Trang PDF: 218-226.
- [Foundation Fieldbus]: Hai cấp: H1 (cấp trường, 31.25 kbit/s, chuẩn IEC 1158-2/61158-2 MBP, mã Manchester, đồng tải nguồn & an toàn cháy nổ FISCO) và HSE (High Speed Ethernet, cấp điều khiển/hệ thống, 100 Mbit/s trên Fast Ethernet + TCP/UDP/IP) | Kiến trúc H1: Lớp vật lý + Ngăn truyền thông (DLL + FMS/FAS) + Lớp sử dụng (User Layer với Khối chức năng Function Blocks: AI, AO, DI, DO, PID... cho điều khiển phân tán trực tiếp tại thiết bị trường) | MAC của H1: LAS (Link Active Scheduler) điều phối cả giao tiếp tuần hoàn lập lịch (Publisher/Subscriber qua lệnh CD — Compel Data) lẫn không tuần hoàn (Client/Server & Báo cáo sự kiện qua lệnh PT — Pass Token) | Trang PDF: 227-238, 249-251.
- [Ethernet / Industrial Ethernet]: Chuẩn: IEEE 802.3 (chỉ định nghĩa Lớp 1 Vật lý và Lớp con MAC của Lớp 2; phía trên là LLC 802.2 và TCP/UDP/IP) | Biến thể cáp: 10BASE5 (đồng trục dày 50Ω, 500m), 10BASE2 (đồng trục mỏng 50Ω, 200m, tối đa 30 trạm), 10BASE-T (UTP/STP, 100m, hình sao), 100BASE-TX (Fast Ethernet 100 Mbit/s, UTP Cat 5, 100m), 100BASE-FX (cáp quang) | MAC: CSMA/CD (nửa song công, bất định thời gian thực; điều kiện lv < 100.000.000*n) -> khắc phục bằng Ethernet chuyển mạch (Switch full-duplex loại bỏ xung đột) | Khung MAC: Preamble 7 byte (55H) + SFD 1 byte (D5H) + Địa chỉ đích 2/6 byte + Địa chỉ nguồn 2/6 byte (10BASEX dùng 6 byte) + Chiều dài/Kiểu 2 byte + Dữ liệu+PAD 46-1500 byte + FCS (CRC-32) 4 byte (tổng khung dữ liệu tối thiểu 64 byte, tối đa 1518 byte không tính Preamble/SFD) | Trang PDF: 239-252.
"""

KNOWLEDGE_CARDS = [
    {
        "card_id": "card_automation_pyramid",
        "topic": "Mô hình phân cấp 5 cấp chức năng và 4 cấp mạng truyền thông (Hình 1.2)",
        "chapter": 1,
        "page": 20,
        "triggers": [
            "phân cấp",
            "5 cấp",
            "4 cấp",
            "hình 1.2",
            "bus trường",
            "bus hệ thống",
            "mạng xí nghiệp",
            "mạng công ty"
        ],
        "content": "Mô hình phân cấp công ty sản xuất công nghiệp (Hình 1.2, Trang 20) gồm 5 cấp chức năng từ trên xuống dưới: (1) Quản lý công ty, (2) Điều hành sản xuất, (3) Điều khiển giám sát, (4) Điều khiển, (5) Chấp hành; tương ứng 4 cấp mạng truyền thông: Mạng công ty, Mạng xí nghiệp, Bus hệ thống/Bus quá trình/Bus điều khiển, và Bus trường/Bus thiết bị/Bus cảm biến-chấp hành. Càng xuống cấp dưới yêu cầu thời gian phản ứng (thời gian thực) càng cao; càng lên cấp trên lượng thông tin trao đổi càng lớn. Thời gian phản ứng tiêu biểu của bus trường là 0,1 tới vài ms; bus hệ thống là vài trăm ms."
    },
    {
        "card_id": "card_units_and_propagation",
        "topic": "Đơn vị lượng thông tin, thời gian bit và thời gian lan truyền tín hiệu",
        "chapter": 2,
        "page": 34,
        "triggers": [
            "thời gian lan truyền",
            "thời gian bit",
            "tốc độ baud",
            "1 kbit",
            "hệ số k",
            "polyethylen",
            "200.000.000"
        ],
        "content": "Theo giáo trình (Trang 28, 33-34): 1 kbit = 1024 bit, 1 Mbit = 1024 kbit, 1 Gbit = 1024 Mbit. Tốc độ bit v = f * n (n là số bit/nhịp); 1 Baud chỉ tương đương 1 bit/s khi dùng 2 trạng thái tín hiệu và đổi trạng thái mỗi nhịp. Thời gian bit T_B = 1/v. Thời gian lan truyền tín hiệu T_S = l / (k * c), với c = 300.000.000 m/s và k = 1/sqrt(epsilon). Với cáp bọc Polyethylen (epsilon = 2.3) và cáp quang, k xấp xỉ 0,67 nên T_S (giây) = l (mét) / 200.000.000."
    },
    {
        "card_id": "card_osi_vs_epa",
        "topic": "Mô hình quy chiếu ISO/OSI 7 lớp và kiến trúc rút gọn cho bus trường",
        "chapter": 2,
        "page": 56,
        "triggers": [
            "iso/osi",
            "iso 7498",
            "7 lớp",
            "bảy lớp",
            "lớp 3-6",
            "lớp 1, 2 và 7",
            "kiểm soát nối",
            "epa",
            "rút gọn"
        ],
        "content": "Mô hình ISO/OSI (chuẩn ISO 7498, năm 1983, Hình 2.16 Trang 56) chia thành 7 lớp từ thấp đến cao: 1. Vật lý (Physical), 2. Liên kết dữ liệu (Data Link: MAC + LLC), 3. Mạng (Network), 4. Vận chuyển (Transport), 5. Kiểm soát nối (Session), 6. Biểu diễn dữ liệu (Presentation), 7. Ứng dụng (Application). Bản thân môi trường truyền thông và chương trình ứng dụng KHÔNG thuộc 7 lớp OSI. Để đảm bảo hiệu suất và tính thời gian thực, các hệ thống bus trường thường bỏ qua các lớp 3, 4, 5, 6 (chỉ thực hiện lớp 1, 2 và 7, hoặc như PROFIBUS-DP/PA chỉ lớp 1, 2 và giao diện sử dụng)."
    },
    {
        "card_id": "card_token_passing_book_2006",
        "topic": "Token Passing (Token Ring vs Token Bus) — Lưu ý chuẩn ghi nguyên văn sách 2006",
        "chapter": 2,
        "page": 75,
        "triggers": [
            "token passing",
            "token ring",
            "token bus",
            "802.4",
            "802.5",
            "chuyển thẻ bài",
            "mạch vòng logic"
        ],
        "content": "Token Passing là phương pháp truy nhập tiền định, kiểm soát phân tán; một trạm chỉ được phát khi giữ token. LƯU Ý BOOK-OVER-WORLD (Trang 75, Mục 2.5.4 sách Hoàng Minh Sơn 2006 ghi nguyên văn): trình tự chuyển token đúng theo sắp xếp vật lý trong mạch vòng gọi là Token Ring (sách ghi chuẩn IEEE 802.4); trình tự quy định logic trên cấu trúc bus gọi là Token Bus (sách ghi chuẩn IEEE 802.5). Khi trả lời theo giáo trình 2006, phải tuân thủ đúng cách ghi của sách."
    },
    {
        "card_id": "card_csmacd_vs_csmaca_constraints",
        "topic": "Điều kiện ràng buộc chiều dài dây - tốc độ của CSMA/CD và CSMA/CA",
        "chapter": 2,
        "page": 79,
        "triggers": [
            "csma/cd",
            "csma/ca",
            "điều kiện ràng buộc",
            "2ts",
            "100.000.000",
            "xung đột",
            "chiều dài bức điện tối thiểu"
        ],
        "content": "Điều kiện thực hiện CSMA/CD (Trang 79): thời gian gửi bức điện phải lớn hơn 2 lần thời gian lan truyền tín hiệu: n/v > 2*T_S <=> l * v < 100.000.000 * n (với k = 0,67; l tính bằng m, v bằng bit/s, n là số bit của khung). Ví dụ Fast Ethernet 100 Mbit/s dài 100m thì khung không thể ngắn hơn 100 bit. Điều kiện thực hiện CSMA/CA (Trang 80-81): thời gian 1 bit phải lớn hơn 2*T_S: T_B = 1/v > 2*T_S <=> l * v < 100.000.000 (không phụ thuộc chiều dài khung; ví dụ 1 Mbit/s thì l < 100m)."
    },
    {
        "card_id": "card_error_protection_hd_efficiency",
        "topic": "Bảo toàn dữ liệu: Tỉ lệ bit lỗi, MTBF, Khoảng cách Hamming (HD), Hiệu suất E và Bit Stuffing",
        "chapter": 2,
        "page": 84,
        "triggers": [
            "hamming",
            "tỉ lệ bit lỗi",
            "mtbf",
            "hiệu suất truyền dữ liệu",
            "nhồi bit",
            "bit stuffing",
            "parity",
            "din 19 244",
            "ft2"
        ],
        "content": "Tỉ lệ bit lỗi xấu nhất là p = 0,5 (KHÔNG phải p = 1, vì nếu p = 1 chỉ cần đảo toàn bộ bit). Thời gian trung bình giữa 2 lần lỗi: T_MTBF = n / (v * R). Khoảng cách Hamming HD = k + 1 (số bit lỗi tối thiểu không chắc chắn phát hiện được; phát hiện chắc chắn k bit lỗi). Parity 1 chiều có HD = 2; Parity 2 chiều có HD = 4; bus trường thông dụng HD = 4, độ tin cậy rất cao HD = 6. Hiệu suất truyền dữ liệu E = m * (1 - p)^n / n. Chuẩn DIN 19 244 lớp FT2 dùng mã (8i+8, 8i), G = 11100101, HD = 4. Nhồi bit (Bit Stuffing, Trang 90-91): nguyên tắc chung/HDLC chèn 1 bit 0 sau n=5 bit 1 liên tiếp; riêng ở mạng CAN (Trang 184-185) nhồi 1 bit nghịch đảo sau 5 bit liên tiếp giống nhau (0 hoặc 1)."
    },
    {
        "card_id": "card_bit_coding_comparison",
        "topic": "So sánh 5 phương pháp mã hóa bit: NRZ, RZ, Manchester, AFP, FSK",
        "chapter": 2,
        "page": 94,
        "triggers": [
            "nrz",
            "manchester",
            "afp",
            "fsk",
            "mã hóa bit",
            "dòng một chiều",
            "đồng tải nguồn",
            "đồng bộ hóa"
        ],
        "content": "So sánh mã hóa bit (Trang 93-95): (1) NRZ: tần số thấp hơn nhịp bus, KHÔNG tự đồng bộ, KHÔNG triệt tiêu dòng 1 chiều (không đồng tải nguồn). (2) RZ: tần số tối đa bằng nhịp bus, KHÔNG đồng bộ, KHÔNG đồng tải nguồn. (3) Manchester / Manchester-II: mã hóa bằng sườn xung ở giữa chu kỳ bit (Manchester-II: bit 1 sườn xuống, bit 0 sườn lên), tần số bằng nhịp bus, CÓ tự đồng bộ, CÓ triệt tiêu dòng 1 chiều (đồng tải nguồn), kháng nhiễu tốt nhưng nhiễu xạ lớn. (4) AFP (xung sườn xoay chiều): tần số thấp, KHÔNG tự đồng bộ, CÓ triệt tiêu dòng 1 chiều, giảm nhiễu xạ (dùng dạng xung sin). (5) FSK: 2 tần số hình sin (dải mang), CÓ đồng bộ, CÓ triệt tiêu dòng 1 chiều (đồng tải nguồn), kháng nhiễu tốt nhưng tốc độ truyền thấp."
    },
    {
        "card_id": "card_rs232_rs422_rs485",
        "topic": "So sánh điện học RS-232, RS-422 và RS-485 (Bảng 2.2, 2.3, 2.4 & Hình 2.35-2.45)",
        "chapter": 2,
        "page": 107,
        "triggers": [
            "rs-232",
            "rs-422",
            "rs-485",
            "đối xứng",
            "không đối xứng",
            "tải đơn vị",
            "unit load",
            "v_cm",
            "trở đầu cuối",
            "chặn đầu cuối",
            "db-9"
        ],
        "content": "RS-232 (Trang 100-104): không đối xứng so với đất; logic 0: +3V..+15V, logic 1: -15V..-3V, vùng quá độ -3V..+3V; full-duplex tối thiểu 3 dây; điểm-điểm, khoảng cách ~30-50m @ 19.2kBd; DB-9 (1:DCD, 2:RxD, 3:TxD, 4:DTR, 5:GND, 6:DSR, 7:RTS, 8:CTS, 9:RI). RS-422 (Trang 105-106): chênh lệch đối xứng, điểm-điểm hoặc 1 phát - 10 thu, tối đa 1200m, V_CM trong [-7V, +7V], trở kháng vào >= 4kΩ, độ nhạy ±200mV. RS-485 (Trang 106-112): chênh lệch đối xứng đa điểm (multipoint) duy nhất của EIA; 32 tải đơn vị (32 UL, dòng tổng driver 60mA = 25mA cho 2 trở đầu cuối 120Ω + 32mA cho 32 UL); 1/2 UL -> 64 trạm, 1/4 UL -> 128 trạm; tối đa 1200m, tốc độ tối đa 10-12 Mbit/s; V_CM trong [-7V, +12V]; đầu ra có tải ±1.5V..±5V, độ nhạy đầu vào ±200mV; 2 dây half-duplex, 4 dây full-duplex (Master/Slave); trở đầu cuối 100-120Ω chỉ mắc ở 2 đầu dây (chặn song song, chặn RC hạn chế tốc độ cao, chặn tin cậy fail-safe biasing)."
    },
    {
        "card_id": "card_mbp_fisco_iec1158",
        "topic": "Kỹ thuật truyền dẫn MBP (IEC 1158-2) và mô hình an toàn cháy nổ FISCO",
        "chapter": 2,
        "page": 114,
        "triggers": [
            "mbp",
            "iec 1158-2",
            "iec 61158-2",
            "fisco",
            "fde",
            "31,25",
            "31.25",
            "bảng 2.5",
            "bảng 2.6",
            "bảng 2.7"
        ],
        "content": "MBP (Manchester Coded, Bus-Powered, Trang 113-115): truyền đồng bộ, mã Manchester, tốc độ 31,25 kbit/s, truyền chênh lệch đối xứng trên STP, trở đầu cuối 100Ω, mức áp 0,75-1V, tối đa 32 trạm/đoạn (tổng 126, tối đa 4 bộ lặp). Mô hình FISCO: mỗi đoạn chỉ 1 nguồn cấp, mỗi thiết bị tiêu thụ dòng cơ sở cố định >= 10mA (tải thụ động), hai đầu có trở đầu cuối thụ động; cộng thêm 9mA dự trữ cho thiết bị ngắt lỗi FDE. Bảng 2.6 (10mA/trạm): Kiểu I (EEx ia/ib IIC, 13.5V, 110mA, 1.8W -> 9 trạm), Kiểu II (EEx ib IIC, 13.5V, 110mA, 1.8W -> 9 trạm), Kiểu III (EEx ib IIB, 13.5V, 250mA, 4.2W -> 22 trạm), Kiểu IV (Không Ex, 24V, 500mA, 12W -> 32 trạm). Chiều dài tối đa đạt 1900m (Kiểu IV)."
    },
    {
        "card_id": "card_nyquist_shannon_media",
        "topic": "Công thức Nyquist, Shannon và đặc tính cáp STP/UTP/Coax/Quang (Bảng 3.2 Book-Over-World)",
        "chapter": 3,
        "page": 125,
        "triggers": [
            "nyquist",
            "shannon",
            "bảng 3.2",
            "sợi thủy tinh",
            "sợi đơn chế độ",
            "sợi đa chế độ",
            "cáp đồng trục",
            "stp",
            "utp"
        ],
        "content": "Kênh không nhiễu (Nyquist, Trang 117): C_max = 2 * H * log2(X) (với nhị phân X=2 -> 2H). Kênh có nhiễu (Shannon, Trang 118): C_max = H * log2(1 + S/N). Cáp đôi dây xoắn: trở đặc tính 120Ω; STP tốc độ 1..10 Mbit/s (Siemens PROFIBUS tới 12 Mbit/s); UTP trong MCN hạn chế ở 167 kbit/s và 200m. Cáp đồng trục: dải cơ sở 50Ω (dữ liệu), dải rộng 75Ω (tương tự). Cáp quang chỉ hỗ trợ điểm-điểm (hình sao/vòng tích cực); phản xạ toàn phần alpha >= arctan(n1/n2), sin(phi) = sqrt(n1^2 - n2^2). LƯU Ý BOOK-OVER-WORLD Bảng 3.2 (Trang 125): Sợi đa chế độ (Hệ số bước: lõi 50μm/vỏ 250μm, 100MHz; Hệ số dốc: lõi 50μm/vỏ 125μm, 1GHz; LED/PIN hoặc APD; ~1 Gbit/s*km) sách ghi Giá thành = Cao; Sợi đơn chế độ (lõi 9μm/vỏ 125μm, 100GHz, Điôt laze/APD, ~100 Gbit/s*km) sách ghi Giá thành = Thấp."
    },
    {
        "card_id": "card_network_interconnect_devices",
        "topic": "Thiết bị liên kết mạng theo mô hình OSI: Repeater, Bridge, Router, Gateway, Hub, Switch",
        "chapter": 3,
        "page": 144,
        "triggers": [
            "repeater",
            "bộ lặp",
            "bridge",
            "cầu nối",
            "router",
            "gateway",
            "hub",
            "bộ chia",
            "switch",
            "bộ chuyển mạch",
            "hình 3.23",
            "hình 3.24",
            "hình 3.25",
            "hình 3.26",
            "hình 3.28"
        ],
        "content": "Đối chiếu theo mô hình OSI (Trang 141-147): (1) Bộ lặp (Repeater): lớp 1 (phần dưới lớp vật lý), khuếch đại + chỉnh dạng/tái tạo tín hiệu, nối 2 đoạn cùng giao thức & cùng môi trường truyền dẫn, KHÔNG có địa chỉ mạng. (2) Cầu nối (Bridge): lớp 2 phần trên (LLC), nối các mạng con có cùng giao thức LLC nhưng khác MAC hoặc khác môi trường truyền dẫn (VD Token Bus <-> Ethernet), KHÔNG có địa chỉ mạng riêng. (3) Router: lớp 3 (Network), tìm đường đi tối ưu (routing) giữa các mạng cùng lớp 3 nhưng khác lớp 1-2, có n địa chỉ khi nối n mạng (hầu như không có vai trò ở bus trường). (4) Gateway: lớp 7 (ứng dụng), chuyển đổi giao thức cấp cao giữa các hệ thống bus khác hẳn nhau (VD PROFIBUS <-> INTERBUS-S). (5) Bộ chia (Hub): trung chuyển thụ động ra mọi cổng (vật lý sao, logic bus). (6) Bộ chuyển mạch (Switch): chủ động chỉ chuyển bức điện tới đúng cổng đích, giảm xung đột."
    },
    {
        "card_id": "card_profibus_frames_uart",
        "topic": "Cấu trúc 4 loại khung FDL (SD1..SD4) và ký tự UART 11 bit của PROFIBUS",
        "chapter": 4,
        "page": 157,
        "triggers": [
            "sd1",
            "sd2",
            "sd3",
            "sd4",
            "fcs",
            "ed",
            "16h",
            "68h",
            "e5h",
            "33 bit",
            "uart",
            "bảng 4.2",
            "khung profibus"
        ],
        "content": "PROFIBUS lớp 2 (FDL, Trang 157-158) có 4 loại khung (3 khung dữ liệu có HD=4 và 1 khung Token): (1) SD1 (=10H): SD1 DA SA FC FCS ED (cố định, không dữ liệu, 6 byte). (2) SD3 (=A2H): SD3 DA SA FC DU FCS ED (cố định, mang 8 byte dữ liệu). (3) SD2 (=68H): SD2 LE LER SD2 DA SA FC DU FCS ED (chiều dài thay đổi, LE = LER = 4..249 byte, DU từ 1..246 byte; 9 byte mào đầu cố định ngoài DU). (4) Token SD4 (=DCH): SD4 DA SA (3 byte). Byte kết thúc ED = 16H; ký tự xác nhận ngắn SC = E5H. Địa chỉ DA: 0-127 (127 là broadcast SDN), SA: 0-126. Mỗi byte truyền xuống lớp vật lý RS-485 thành 1 ký tự UART 11 bit (1 Start + 8 Data + 1 Parity chẵn + 1 Stop); trước khung yêu cầu cần thời gian rỗi tối thiểu 33 bit (mức bit 1), không cho phép rỗi giữa các ký tự trong khung."
    },
    {
        "card_id": "card_profibus_services_and_dp",
        "topic": "Dịch vụ lớp 2 FDL (SDN/SDA/SRD/CSRD) và 3 phiên bản PROFIBUS-DP (V0/V1/V2), DPM1/DPM2",
        "chapter": 4,
        "page": 166,
        "triggers": [
            "sdn",
            "sda",
            "srd",
            "csrd",
            "dp-v0",
            "dp-v1",
            "dp-v2",
            "dpm1",
            "dpm2",
            "gsd",
            "auto-clear",
            "clear",
            "operate",
            "profibus-dp"
        ],
        "content": "4 dịch vụ FDL PROFIBUS (Trang 155-156): 3 không tuần hoàn là SDN (gửi không xác nhận, dùng broadcast địa chỉ 127), SDA (gửi có xác nhận), SRD (gửi và yêu cầu dữ liệu) và 1 tuần hoàn là CSRD (gửi & yêu cầu tuần hoàn bằng polling cho DP). PROFIBUS-DP (Trang 165-169) có 3 phiên bản: DP-V0 (trao đổi tuần hoàn, chẩn đoán, tệp GSD), DP-V1 (thêm trao đổi không tuần hoàn, EDD/FDT, khối IEC 61131-3, PROFIsafe, cảnh báo), DP-V2 (thêm giao tiếp trực tiếp giữa các slave publisher/subscriber, đẳng thời, đồng bộ đồng hồ, HART, dự phòng). Thiết bị DP: DPM1 (bộ điều khiển trung tâm PLC/PC trao đổi tuần hoàn), DPM2 (máy lập trình/cấu hình/chẩn đoán), DP-Slave (tối đa 246 byte vào + 246 byte ra; 512 bit vào + 512 bit ra cho 32 trạm ở 12 Mbit/s mất < 2ms). Trạng thái Master: STOP, CLEAR, OPERATE (nếu bật auto-clear, lỗi 1 slave sẽ đưa đầu ra về an toàn và chuyển Master về CLEAR)."
    },
    {
        "card_id": "card_can_bit_arbitration_and_frames",
        "topic": "Cơ chế phân xử bit (CSMA/CA), khung truyền và bảo toàn dữ liệu mạng CAN",
        "chapter": 4,
        "page": 183,
        "triggers": [
            "phân xử",
            "phân xử bit",
            "arbitration",
            "csma/ca",
            "mức trội",
            "mức lặn",
            "bit trội",
            "bit lặn",
            "mã căn cước",
            "identifier",
            "can2.0a",
            "can2.0b",
            "can 2.0a",
            "can 2.0b",
            "khung dữ liệu ở can",
            "rtr"
        ],
        "content": "Trong mạng CAN (Trang 179-184, sách 164-169): truy nhập bus theo CSMA/CA phân xử theo từng bit mã căn cước (IDENTIFIER); bit '0' ứng với mức trội (lấn át), bit '1' ứng với mức lặn. Nếu hai trạm cùng phát, trạm gửi bit lặn nhưng đọc lại thấy mức trội phải dừng ngay lập tức; thông báo có mã căn cước càng bé thì mức ưu tiên càng cao, và nếu cùng mã căn cước thì DATA FRAME (RTR = bit trội) ưu tiên hơn REMOTE FRAME (RTR = bit lặn). Ô phân xử dài 12 bit với khung chuẩn CAN2.0A (11 bit mã căn cước + 1 bit RTR) và 32 bit với khung mở rộng CAN2.0B (29 bit mã căn cước). Bốn loại khung: DATA FRAME (0..8 byte, truyền MSB trước), REMOTE FRAME, ERROR FRAME (cờ lỗi chủ động 6 bit trội / bị động 6 bit lặn, phân cách lỗi 8 bit lặn), OVERLOAD FRAME (tối đa 2 khung). Kiểm lỗi: CRC-15 (đa thức G = X^15 + X^14 + X^10 + X^8 + X^7 + X^4 + X^3 + 1, kèm 1 bit lặn phân cách) + nhồi 1 bit nghịch đảo sau 5 bit giống nhau; phát hiện tới 5 bit lỗi ngẫu nhiên (HD=6), lỗi đột ngột < 15 bit, tỉ lệ lỗi còn lại < 4.7*10^-11, thời gian hồi phục tối đa 31 thời gian bit."
    },
    {
        "card_id": "card_devicenet_core",
        "topic": "Đặc tính cốt lõi, địa chỉ MAC-ID và mô hình đối tượng của DeviceNet",
        "chapter": 4,
        "page": 191,
        "triggers": [
            "devicenet",
            "mac-id",
            "64 nút",
            "explicit messaging",
            "nhóm 1",
            "nhóm 2",
            "odva"
        ],
        "content": "DeviceNet (Trang 189-196) do Allen-Bradley phát triển dựa trên lớp 1 & 2 của CAN (chỉ dùng khung chuẩn ID 11 bit), quản lý bởi ODVA (dự thảo IEC 62026-3). Cấu trúc đường trục/đường nhánh (nhánh < 6m), hỗ trợ tối đa 64 trạm (MAC-ID 0..63), 3 tốc độ: 125 kbit/s (500m), 250 kbit/s (250m), 500 kbit/s (100m). Hoạt động theo mô hình nhà sản xuất/người tiêu dùng (Producer/Consumer), hỗ trợ cả chủ/tớ (Master/Slave) và tay đôi (Peer-to-Peer). Lớp ứng dụng theo mô hình hướng đối tượng (Object Class Identifier 1..65535, Instance Number 0..65535, Attribute Number 1..255). Mã căn cước 11 bit chia thành 4 nhóm thông báo (Bảng 4.5: Nhóm 1: 000-3FF, Nhóm 2: 400-5FF, Nhóm 3: 600-7BF, Nhóm 4: 70C-7EF theo bản in gốc, 7F0-7FF không hợp lệ)."
    },
    {
        "card_id": "card_modbus_rtu_ascii_plus",
        "topic": "Modbus RTU vs Modbus ASCII (t3.5/t1.5, CRC-16 vs LRC) và Modbus Plus",
        "chapter": 4,
        "page": 202,
        "triggers": [
            "modbus",
            "modbus rtu",
            "modbus ascii",
            "modbus plus",
            "3.5 ký tự",
            "3,5 ký tự",
            "t3.5",
            "1.5 ký tự",
            "t1.5",
            "lrc",
            "crc-16",
            "247"
        ],
        "content": "Modbus (Trang 197-206) hoạt động theo cơ chế Master/Slave (1 Master duy nhất; địa chỉ Slave 1-247, địa chỉ 0 là gửi đồng loạt không cần đáp ứng). Chế độ ASCII (Trang 200-201): bắt đầu bằng dấu ':' (3AH), kết thúc bằng CR LF (0DH 0AH), mỗi byte gửi thành 2 ký tự ASCII (ký tự khung 10 bit: 1 start + 7 data + 1 parity + 1 stop, hoặc 2 stop nếu không parity), khoảng cách giữa 2 ký tự cho phép tới 1 giây, kiểm lỗi LRC (8 bit). Chế độ RTU (Trang 200, 202): mã nhị phân (ký tự khung 11 bit: 1 start + 8 data + 1 parity + 1 stop), mật độ thông tin cao hơn ASCII, bắt đầu và kết thúc khung bằng khoảng lặng tối thiểu 3,5 lần thời gian truyền 1 ký tự (t3.5), khoảng cách giữa 2 ký tự liên tiếp không quá 1,5 lần thời gian truyền 1 ký tự (t1.5), kiểm lỗi CRC-16 (16 bit). Modbus Plus (Trang 205-206): dùng đôi dây xoắn và chuẩn RS-485, chiều dài cáp tối đa 500m không bộ lặp, tốc độ lên tới 1 Mbit/s, truy nhập Token-Passing."
    },
    {
        "card_id": "card_interbus_shift_register",
        "topic": "Cấu trúc mạch vòng phân cấp và nguyên tắc thanh ghi dịch của INTERBUS",
        "chapter": 4,
        "page": 212,
        "triggers": [
            "interbus",
            "thanh ghi dịch",
            "shift register",
            "mạch vòng phân cấp",
            "pms",
            "500 kbit/s",
            "512"
        ],
        "content": "INTERBUS (Trang 208-216) chỉ dùng các lớp 1, 2 và 7 (PMS — tập con MMS). Sử dụng cấu trúc mạch vòng tích cực phân cấp (remote bus nối bằng RS-485 điểm-điểm, chiều dài tối đa giữa 2 trạm 400m, tổng tới 13 km; tối đa 256 trạm), tự động định địa chỉ theo thứ tự vật lý. Nguyên tắc hoạt động giống một thanh ghi dịch lớn khép kín: trạm chủ phát một khung tổng hợp (summation frame) mang toàn bộ dữ liệu ra đi qua từng trạm và đồng thời đẩy dữ liệu vào của các trạm quay về trạm chủ trong cùng một vòng, đảm bảo hiệu suất và tính thời gian thực rất cao. Tốc độ tiêu chuẩn 500 kbit/s."
    },
    {
        "card_id": "card_asi_apm_cycle",
        "topic": "AS-i: Cáp 2 dây đồng tải nguồn, mã hóa APM và chu kỳ 5ms",
        "chapter": 4,
        "page": 222,
        "triggers": [
            "as-i",
            "as-interface",
            "asi",
            "apm",
            "167 kbit/s",
            "31 slave",
            "31 trạm",
            "5 ms",
            "5ms",
            "14 bit",
            "7 bit",
            "bức điện as-i",
            "trạm chủ",
            "trạm tớ"
        ],
        "content": "AS-i (Actuator-Sensor Interface, Trang 218-226) là bus cấp thấp nhất ghép nối cảm biến và cơ cấu chấp hành số. Qui định 2 loại cáp 2 dây: cáp tròn thông thường và cáp dẹt đặc biệt (đường kính lõi dây 1,5 mm, đồng tải dữ liệu và nguồn 24V DC, dòng tối thiểu 2A; các sản phẩm mới cho phép 6-8A). Cấu trúc tự do (đường thẳng, cây, sao) không cần trở đầu cuối, tổng chiều dài cáp tối đa 100m (khoảng cách lớn hơn cần bộ lặp repeater hoặc bộ mở rộng extender). Tốc độ cố định 167 kbit/s (thời gian bit 6 μs), mã hóa APM (Alternate Pulse Modulation — kết hợp AFP và Manchester) chống nhiễu và triệt tiêu dòng một chiều. Master/Slave hỏi tuần tự tối đa 31 trạm tớ (tối đa 124 kênh vào số và 124 kênh ra số, mỗi trạm tối đa 4 thiết bị), chu kỳ quét tối đa 5 ms (thực tế 33 bức điện x 25 bit x 6 μs = 4,95 ms). Lệnh gọi của trạm chủ dài 14 bit (9 loại lệnh), trả lời của trạm tớ dài 7 bit."
    },
    {
        "card_id": "card_foundation_fieldbus_las",
        "topic": "Foundation Fieldbus H1/HSE, bộ lập lịch LAS (CD/PT) và Khối chức năng ứng dụng",
        "chapter": 4,
        "page": 231,
        "triggers": [
            "foundation fieldbus",
            "las",
            "link active scheduler",
            "compel data",
            "pass token",
            "h1",
            "hse",
            "function block",
            "khối chức năng",
            "vfd"
        ],
        "content": "Foundation Fieldbus (Trang 227-238, 249-251) gồm H1 (31,25 kbit/s trên IEC 1158-2 MBP, đồng tải nguồn & an toàn cháy nổ) và HSE (High Speed Ethernet 100 Mbit/s trên Fast Ethernet + TCP/UDP/IP, hỗ trợ dự phòng). Kiến trúc H1 gồm Lớp vật lý + Ngăn truyền thông (DLL, FAS, FMS) + Lớp sử dụng (User Layer chuẩn hóa các Khối chức năng như AI, AO, DI, DO, PID cho điều khiển phân tán ngay tại thiết bị trường). Trên H1, trạm LAS (Link Active Scheduler) điều phối 2 cơ chế giao tiếp: (1) Tuần hoàn theo lịch (Publisher/Subscriber) bằng lệnh CD (Compel Data) gửi cho trạm xuất bản để phát đồng loạt tới các trạm đăng ký; (2) Không tuần hoàn (Client/Server, cảnh báo) bằng lệnh PT (Pass Token) cấp quyền tạm thời giữa các khoảng lịch. H1 hỗ trợ tối đa 32 trạm/đoạn, tối đa 4 bộ lặp (tổng 9500m, 240 trạm), nguồn 9-32V DC; ngoài 3 khối cơ bản còn có Link Objects, Trend Objects, Alert Objects và View Objects."
    },
    {
        "card_id": "card_ethernet_iec61131_opc",
        "topic": "Ethernet IEEE 802.3 (khung MAC, chuyển mạch), IEC 61131-5 và chuẩn OPC (DCOM)",
        "chapter": 5,
        "page": 266,
        "triggers": [
            "802.3",
            "khung mac",
            "10base-t",
            "100base-tx",
            "iec 61131-5",
            "opc",
            "dcom",
            "opc server",
            "opc group",
            "opc item",
            "custom interface"
        ],
        "content": "Ethernet/IEEE 802.3 (Trang 239-248) định nghĩa lớp vật lý và lớp MAC; khung MAC gồm Preamble 7 byte (55H) + SFD 1 byte (D5H) + DA 2/6 byte + SA 2/6 byte (10BASEX dùng 6 byte) + Length/Type 2 byte + (Data+PAD) 46-1500 byte + FCS 4 byte (CRC-32). Lưu ý 10BASE2 dài tối đa 200m (30 trạm theo Bảng 4.10). Thuật toán BEB chọn chờ 0..2^i-1 khe (sau 10 lần giữ tối đa 1023, sau 16 lần báo lỗi). Ethernet chuyển mạch (Switch full-duplex) loại bỏ xung đột CSMA/CD, cải thiện mạnh tính thời gian thực. Chương 5 (Trang 261-267): Chuẩn IEC 61131-5 quy định các khối chức năng giao tiếp chuẩn cho PLC (như READ, WRITE, USEND, URCV, STATUS...). OPC (OLE for Process Control) dựa trên công nghệ Microsoft COM/DCOM gồm 3 đối tượng phân cấp: OPC Server -> OPC Group -> OPC Item, cung cấp hai loại giao diện là Custom Interface (cho C/C++, hiệu suất cao) và Automation Interface (cho Visual Basic/Script)."
    }
]

SYNONYMS: dict[str, list[str]] = {
    "truy nhập đường truyền": [
        "mac",
        "media access control",
        "truy nhập bus",
        "truy nhập môi trường"
    ],
    "truy nhập bus": [
        "mac",
        "media access control",
        "truy nhập đường truyền"
    ],
    "chuyển thẻ bài": [
        "token passing",
        "chuyển token"
    ],
    "chủ tớ": [
        "master/slave",
        "chủ/tớ",
        "polling"
    ],
    "chủ/tớ": [
        "master/slave",
        "chủ tớ",
        "polling"
    ],
    "hỏi tuần tự": [
        "polling",
        "master/slave"
    ],
    "bộ lặp": [
        "repeater",
        "bộ khuếch đại lặp"
    ],
    "cầu nối": [
        "bridge",
        "llc"
    ],
    "bộ định tuyến": [
        "router",
        "routing",
        "lớp 3"
    ],
    "cổng nối mạng": [
        "gateway",
        "chuyển đổi giao thức"
    ],
    "bộ chuyển mạch": [
        "switch",
        "chuyển mạch"
    ],
    "bộ chia": [
        "hub",
        "tap"
    ],
    "điện trở đầu cuối": [
        "terminator",
        "trở đầu cuối",
        "trở kết thúc",
        "terminating resistance"
    ],
    "trở đầu cuối": [
        "terminator",
        "điện trở đầu cuối",
        "trở kết thúc"
    ],
    "chặn tin cậy": [
        "fail-safe biasing",
        "thiên áp"
    ],
    "cáp đôi dây xoắn": [
        "twisted pair",
        "đôi dây xoắn",
        "stp",
        "utp"
    ],
    "đôi dây xoắn": [
        "twisted pair",
        "stp",
        "utp"
    ],
    "cáp đồng trục": [
        "coaxial",
        "coax",
        "50ω",
        "75ω"
    ],
    "cáp quang": [
        "fiber",
        "sợi thủy tinh",
        "mmf",
        "smf"
    ],
    "sợi đơn chế độ": [
        "single-mode",
        "smf",
        "9 μm"
    ],
    "sợi đa chế độ": [
        "multimode",
        "mmf",
        "50 μm"
    ],
    "nhồi bit": [
        "bit stuffing",
        "chèn bit"
    ],
    "kiểm tra dư vòng": [
        "crc",
        "cyclic redundancy check",
        "mã đa thức",
        "mã vòng"
    ],
    "mã đa thức": [
        "crc",
        "cyclic redundancy check"
    ],
    "kiểm tra chẵn lẻ": [
        "parity",
        "bit chẵn lẻ",
        "lrc",
        "vrc"
    ],
    "bit chẵn lẻ": [
        "parity",
        "parity bit"
    ],
    "khoảng cách hamming": [
        "hamming distance",
        "hd"
    ],
    "mã hóa manchester": [
        "manchester",
        "manchester-ii",
        "mbp"
    ],
    "xung sườn xoay chiều": [
        "afp",
        "apm",
        "alternate flanked pulse"
    ],
    "điều chế dịch tần số": [
        "fsk",
        "frequency shift keying"
    ],
    "tốc độ baud": [
        "baud",
        "baud rate",
        "tần số nhịp"
    ],
    "tốc độ bit": [
        "bit/s",
        "bps",
        "bit rate",
        "tốc độ truyền"
    ],
    "dải cơ sở": [
        "baseband",
        "băng cơ sở"
    ],
    "băng cơ sở": [
        "dải cơ sở",
        "baseband"
    ],
    "dải mang": [
        "carrierband",
        "tín hiệu mang",
        "fsk"
    ],
    "dải rộng": [
        "broadband",
        "băng rộng"
    ],
    "băng rộng": [
        "dải rộng",
        "broadband"
    ],
    "truyền không đồng bộ": [
        "asynchronous",
        "uart"
    ],
    "truyền đồng bộ": [
        "synchronous"
    ],
    "một chiều": [
        "simplex",
        "đơn công"
    ],
    "hai chiều gián đoạn": [
        "half-duplex",
        "bán song công"
    ],
    "hai chiều toàn phần": [
        "full-duplex",
        "duplex",
        "song công"
    ],
    "chênh lệch đối xứng": [
        "balanced differential",
        "vi sai",
        "rs-485",
        "rs-422"
    ],
    "không đối xứng": [
        "unbalanced",
        "single-ended",
        "rs-232"
    ],
    "tải đơn vị": [
        "unit load",
        "ul",
        "32 ul"
    ],
    "bit trội": [
        "dominant",
        "bit 0",
        "lấn át",
        "mức trội"
    ],
    "bit lặn": [
        "recessive",
        "bit 1",
        "mức lặn"
    ],
    "phân xử bit": [
        "bit arbitration",
        "arbitration",
        "csma/ca"
    ],
    "xung đột": [
        "collision",
        "csma/cd"
    ],
    "cấu trúc hình sao": [
        "star topology",
        "hình sao"
    ],
    "cấu trúc đường thẳng": [
        "bus topology",
        "daisy-chain",
        "trunk-line"
    ],
    "cấu trúc mạch vòng": [
        "ring topology",
        "mạch vòng",
        "by-pass"
    ],
    "cấu trúc hình cây": [
        "tree topology",
        "cấu trúc cây"
    ],
    "thời gian chu kỳ bus": [
        "chu kỳ bus",
        "bus cycle",
        "polling"
    ],
    "độ rung": [
        "jitter"
    ],
    "thời gian lan truyền": [
        "propagation delay",
        "t_s",
        "200.000.000"
    ],
    "hiệu suất truyền": [
        "transmission efficiency",
        "hiệu suất truyền dữ liệu"
    ],
    "an toàn cháy nổ": [
        "intrinsic safety",
        "an toàn riêng",
        "fisco",
        "eex",
        "profibus-pa"
    ],
    "cấp nguồn qua bus": [
        "bus-powered",
        "đồng tải nguồn",
        "mbp",
        "as-i"
    ],
    "mã định danh": [
        "identifier",
        "id",
        "mac-id",
        "mã căn cước",
        "căn cước"
    ],
    "trạm tích cực": [
        "active station",
        "master",
        "trạm chủ"
    ],
    "trạm thụ động": [
        "passive station",
        "slave",
        "trạm tớ"
    ],
    "thời gian thực": [
        "real-time",
        "tính tiền định",
        "tiền định",
        "deterministic"
    ],
    "vào ra phân tán": [
        "distributed i/o",
        "vào/ra phân tán",
        "profibus-dp"
    ],
    "thiết bị trường ảo": [
        "vfd",
        "virtual field device",
        "vmd"
    ],
    "bộ lập lịch liên kết": [
        "las",
        "link active scheduler",
        "compel data",
        "pass token"
    ],
    "khối chức năng": [
        "function block",
        "iec 61131",
        "foundation fieldbus"
    ]
}


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def build_all(out_dir: Path = OUT_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    matrix_path = out_dir / "master_bus_matrix.md"
    matrix_path.write_text(_nfc(MASTER_BUS_MATRIX_MD).strip() + "\n", encoding="utf-8", newline="\n")

    cards_norm = [
        {
            "card_id": _nfc(c["card_id"]),
            "topic": _nfc(c["topic"]),
            "chapter": int(c["chapter"]),
            "page": int(c["page"]),
            "triggers": [_nfc(t).lower() for t in c["triggers"]],
            "content": _nfc(c["content"]),
        }
        for c in KNOWLEDGE_CARDS
    ]
    cards_path = out_dir / "knowledge_cards.json"
    cards_path.write_text(
        json.dumps(cards_norm, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    syns_norm = {
        _nfc(k).lower(): [_nfc(v).lower() for v in vals]
        for k, vals in SYNONYMS.items()
    }
    syns_path = out_dir / "synonyms.json"
    syns_path.write_text(
        json.dumps(syns_norm, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    print(
        f"BUILD_0B_ASSETS DONE | matrix_bytes={matrix_path.stat().st_size} | "
        f"cards={len(cards_norm)} | synonyms={len(syns_norm)}"
    )


def main() -> int:
    build_all()
    return 0


if __name__ == "__main__":
    sys.exit(main())
