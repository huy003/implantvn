# Feature Parity ImplantVN · 15/12/2026

**35/35 tính năng đã vượt L0.** So với 14/12, 7 ID tăng mức và 28 ID giữ nguyên. Trong 35 ID, 20 đã có thao tác qua widget Slicer (L5+), 12 có thêm số đo trên cả hai mẫu BlueSky (L6). **L7 vẫn là 0/35.** Phạm vi kiểm chứng là prototype nghiên cứu nội bộ trên macOS, chưa nghiệm thu Windows hoặc lâm sàng.

[Ma trận 15/12](IMPLANTVN_PARITY_MATRIX_2026-12-15.csv) · [Ma trận 14/12](IMPLANTVN_PARITY_MATRIX_2026-12-14.csv) · [Báo cáo 14/12](FEATURE_PARITY_UPDATE_2026-12-14.md) · [Quy tắc chấm](../PARITY_BACKLOG.md) · [Tracker BSR và OSS](../research/BSR_OSS_EXHAUSTION_TRACKER.json)

## Mốc chấm và cách đọc

V2-25 chấm theo `main` tại commit `33f47b3fc2487a091d4855db65dcd97ab7a2c3f3`, cây Git `7e7cde6b9ff44275f6a764a2899d404bf23a0dc3`. [V2-17](AUDIT_V217.md) chấm tại `031033d`, trước khi gộp V2-14, V2-15 và V2-16. Lần này đã tính cả ba WP và V2-18 đến V2-24. Các thay đổi UI của V2-25 được kiểm hồi quy riêng, không dùng để nâng mức cho cây đã chấm.

| Mức tích lũy | 12/12 · `8abe0af` | 14/12 · `031033d` | 15/12 · `33f47b3` |
|---|---:|---:|---:|
| L0+ | 35/35 (100,0%) | 35/35 (100,0%) | 35/35 (100,0%) |
| L1+ | 33/35 (94,3%) | 33/35 (94,3%) | 35/35 (100,0%) |
| L2+ | 33/35 (94,3%) | 33/35 (94,3%) | 35/35 (100,0%) |
| L3+ | 33/35 (94,3%) | 33/35 (94,3%) | 35/35 (100,0%) |
| L4+ | 30/35 (85,7%) | 30/35 (85,7%) | 34/35 (97,1%) |
| L5+ | 9/35 (25,7%) | 15/35 (42,9%) | 20/35 (57,1%) |
| L6+ | 4/35 (11,4%) | 8/35 (22,9%) | 12/35 (34,3%) |
| L7 | 0/35 (0,0%) | 0/35 (0,0%) | 0/35 (0,0%) |

Số ID **đúng từng mức** L0 đến L7 lần lượt là **0, 0, 0, 1, 14, 8, 12, 0**. CSV giữ mức 10/12, 12/12 và 14/12 theo từng ID. Cột `new_level_15_12` trùng `maturity_level`. Cột `tested_on_real_data` có 16 “Có”, 15 “Một phần”, 4 “Không”. Bốn ID M2-03, M3-02, M4-03 và M6-01 có số đo cả hai mẫu nhưng thiếu thao tác widget tương ứng. Chúng dừng ở L4.

## Bảy tính năng tăng mức

Các cặp số bên dưới theo thứ tự **real_lower / real_upper**. Hai dòng từ L0 đạt L4 nhờ có đường chạy đầu cuối với PythonSlicer. Tách răng và tinh chỉnh đăng ký vẫn cần tích hợp vào thao tác thường ngày trong shell.

| ID | 14/12 → 15/12 | Bằng chứng quyết định | Giới hạn |
|---|---|---|---|
| BSP-M3-02 | L0 → L4 | [V2-22](AUDIT_V222.md) · [Tách răng](../../scripts/bench_v2_22_tooth_isolate.py) qua ToothSegStep, từ seed đến mask và lưới. FDI 46 / 24, 465,880 / 482,215 mm³, 27.532 / 9.380 mặt. VTK khớp vỏ ngoài từng voxel. | Mask DentalSegmentator lưu sẵn, điểm chọn mô phỏng. Nhãn dính có thể giữ cả cụm khi thiếu seed cạnh tranh. Chưa chạy ToothSeg GPU hay kiểm bấm chọn qua Qt. |
| BSP-M4-03 | L0 → L4 | [V2-23](AUDIT_V223.md) · [Tinh chỉnh 6 bậc tự do](../../scripts/bench_v2_23_reg_p2v.py) trên CBCT, 4.000 điểm khớp và 1.000 điểm giữ riêng mỗi ca. RMS 0,331642 / 0,311341 mm. TRE phục hồi 5,920342 → 0,053127 / 5,979912 → 0,074710 mm. | Pose tham chiếu từ ghép bề mặt ESTIMATED, thêm nhiễu 8° và (3, −3, 3) mm. Thiếu mốc độc lập. Bench gọi trực tiếp API, chưa thay ghép mặc định hay cấp passed. |
| BSP-M5-01 | L4 → L5 | [V2-16](AUDIT_V216.md) · Hộp thoại Kit và ngưỡng chặn mẫu trống trên hai hàm. Slicer lưu rồi đọc lại một catalog và 29/29 giá trị tổng hợp. | Chưa có kit hãng và ngưỡng được chuyên gia xác nhận. Lưu cấu hình chưa cấp quyền duyệt ca. |
| BSP-M6-02 | L4 → L6 | [V2-14](AUDIT_V214.md) và [V2-19](AUDIT_V219.md) · [Widget đường nướu](../../slicer/ImplantVN/tests/test_v2_14_guide_ui_options.py) nhận 5 cặp mốc mô phỏng trên mỗi IOS, tạo và xuất viền gợi ý. Kéo điểm 0,05 mm rồi bấm lại vẫn giữ tọa độ sửa tay. | Gói đo trước khi kéo. Chưa đối chứng đường nướu do bác sĩ vẽ hay đo độ khít sau chỉnh. |
| BSP-M6-03 | L4 → L6 | [V2-20](AUDIT_V220.md) · Bấm thêm, xóa, tự sinh theo FDI, áp kích thước, xem trước và xuất tổ hợp thân, sleeve và một cửa sổ. Hai STL được đọc lại bằng VTK. | Mốc đối chứng, pose và FDI mô phỏng trên đoạn cung. Chưa in hay thử độ vừa. |
| BSP-M6-04 | L3 → L6 | [V2-14](../../outputs/agent_mailbox/to_claude/V2-14_DONE.md) và [V2-19](../../outputs/agent_mailbox/to_claude/V2-19_DONE.md) · Bật Làm khít cùng giảm mặt, xuất gói 41.176 / 54.256 mặt. RMS khe trước → sau là 0,199059 → 0,199084 / 0,199648 → 0,199650 mm. | Tùy chọn mặc định tắt. Hai lượt dừng good_enough, khe đích 0,2 mm, tầm 0,205 mm. RMS tăng nhẹ ở cả hai ca. Chưa chứng minh cải thiện độ vừa. |
| BSP-M7-05 | L3 → L6 | [V2-21](AUDIT_V221.md) và [V2-24](AUDIT_V224.md) · [Widget cầu](../../scripts/slicer_multi_implant_check.py) dựng cầu nháp R45–47 / R14–16, 12.520 / 9.532 mặt, mỗi cầu kín một mảnh, Euler 2, 0 tự giao. Kéo trụ hủy cầu cũ. | Chỉ kiểm tĩnh vỏ ngoài với nướu đại diện và kit mô phỏng. Cả hai kế hoạch BLOCKED. Hàm trên thiếu mask xoang, sinus_unknown. ReviewGraph giữ nguyên. |

## Các mức giữ nguyên cần chú ý

- **BSP-M6-05 · L3.** V2-21 và V2-24 kiểm mã kit, mũi từng trụ và khoảng hở sleeve 8,42691 mm trên cả hai mẫu, phân kỳ 6°. [Hàm dựng cửa sổ](../../ivn/guide_window.py) vẫn từ chối `drill_stop`. Thiếu bước tạo cữ, trình tự và bảng khoan. M5-04 vẫn L5 vì thiếu đối chứng toàn bộ khoảng hở giải phẫu.
- **BSP-M1-01 và BSP-M2-01 · L6.** [V2-15](AUDIT_V215.md) bổ sung nhập một series DICOM và IOS. [V2-18](AUDIT_V218.md) khôi phục ba script, V2-19 giữ 99 phép kiểm khi cập nhật nhãn và xử lý lỗi tiến trình con. Hai mẫu dùng cache 5 mask mỗi ca. Luồng bốn trang cần 6 lần bấm, chín bước cần 7 lần. Chế độ kiểm định chặn S2 khi S1 chưa duyệt.
- **M1-02 · L5 và M3-03 · L4.** Lưu, Undo, Redo và mở lại trọn phiên mới kiểm trên phantom R46. [Lượt nnU-Net của V2-15](../../outputs/agent_mailbox/to_claude/V2-15_DONE.md) trên DICOM tổng hợp chỉ sinh maxilla_skull và bị chặn ở hàm dưới. Chưa có lượt chạy mới đủ nhãn với trọng số thật trên hai mẫu. V2-25 dùng bundle đã phân đoạn.
- **M8-01 · L6 và M8-02 · L4.** Đã kiểm STL có cửa sổ. Tùy chọn giảm mặt 97,5% trong luồng máng chưa bao phủ thao tác xử lý mesh tổng quát và làm rỗng mẫu in.

## Đo lại trên V2-25

Slicer 5.8.1 Qt/MRML trên macOS dùng `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1` và `IMPLANTVN_DEMO_BUNDLE_DIR`. [Luồng cửa sổ](../../scripts/slicer_window_check.py) và PythonSlicer `--read-back` đo cùng hai STL nháp, bước lưới 0,23 mm. VTK cắt hai mặt phẳng qua tâm. Đơn vị mm trong CBCT_LPS.

| Ca | Rộng × cao đặt | Rộng × cao đo bằng VTK | Thành nhỏ nhất | Cận dưới hở sleeve | Tam giác |
|---|---:|---:|---:|---:|---:|
| real_lower | 2 × 2 | 2,010636 × 2,042426 | 2,604453 | 4,740080 | 47.876 |
| real_upper | 1,5 × 1,5 | 1,500458 × 1,526196 | 2,602917 | 1,443040 | 62.012 |

Cả hai STL có một thành phần, Euler −2, 0 cạnh biên, 0 tự giao. Cận thành của phép thử là 2,601168 mm, hở sleeve yêu cầu 1 mm. Cả hai ca chặn đè sleeve, yêu cầu thành quá dày và ngưỡng thử 3 mm khi đo lại STL. Không công bố tệp bị chặn. Đây là phép thử CAD, chưa phải ngưỡng lâm sàng.

[Hồi quy widget L5](../../scripts/slicer_l5_widgets_check.py) qua cả hai mẫu, mã thoát 0. Mỗi ca có 11 độ sâu GV chưa hiệu chuẩn, ba lát cắt theo trục ở +30° và 4 mm, thể tích lấy đi ở kênh vít 11,095 / 14,582 mm³. Thiếu mốc trên IOS chặn tạo viền và đáy, trụ tổng hợp có chu vi 5,024953 mm. Máng chỉ có thân và sleeve qua xem trước 0,38 mm và xuất 0,23 mm. Phép đo cửa sổ ở bảng trên thuộc luồng riêng.

V2-25 dựng lại bản xem trước giữa các lần đổi khoảng hở, thành, vùng đỡ, FDI implant và đường tham chiếu. Cả 10/10 lần trên hai mẫu đều gỡ node MRML, xóa nháp và khóa xuất ngay khi tín hiệu trả về. Đổi lại giá trị trước đó vẫn phải xem trước lại. Kích thước đang nhập được giữ nguyên.

[Luồng tùy chọn V2-14](../../slicer/ImplantVN/tests/test_v2_14_guide_ui_options.py) chạy lại trong Slicer trên V2-25 cũng qua cả hai mẫu. Số mặt và RMS khớp bảng trên. Mỗi STL có một thành phần, 0 tự giao. Bật tắt giảm mặt xóa ngay bản xem trước và kết quả xuất của phiên. Tạo lại gợi ý sau khi kéo vẫn giữ viền sửa tay.

## Đối chiếu tự động trên cây main

[Kiểm tra V2-25](../../tests/test_v2_25_parity_and_p2_polish.py) dùng cùng mẫu trích tham chiếu của [audit V2-17](../../tests/test_audit_v217.py). Đếm đường dẫn nội bộ riêng biệt, cặp tệp và ký hiệu Python riêng biệt qua AST, cùng commit thuộc lịch sử mốc chấm. Với tracker, kiểm AST trường implementation của nhóm A và đếm commit mốc cùng các commit kiểm chéo. Với CSV, xét cả 35 dòng và các SHA trong ivn_commits_and_tests.

| Nguồn | Đường dẫn | Cặp tệp và ký hiệu AST | Commit |
|---|---:|---:|---:|
| Tracker | 145 | 131 | 14 |
| CSV | 288 | 92 | 82 |

**60/60 mục nhóm A** thuộc 13 WP V2-01 đến V2-13 có kiểm chéo PASS. Tracker giữ nguyên mốc triển khai `031033d`, 41 mục nhóm B và trạng thái nguồn của 101 mục, gồm R31-01, R31-02 và R31-03 OPEN, 5 REVIEW và 93 mục không có trạng thái. Con số 60/60 chỉ áp dụng cho nhóm A. Kiểm đường dẫn và AST xác nhận sự hiện diện của mã. Bằng chứng hành vi lấy từ từng phép thử nêu trên.

Máy trạm Windows, trọng số nnU-Net cho lượt suy luận đầy đủ, hiệu chuẩn GV/HU và thiết bị dẫn đường, kiểm tay của bác sĩ và nghiệm thu lâm sàng vẫn còn mở. Tất cả kết quả là nháp nghiên cứu, không dùng điều trị.
