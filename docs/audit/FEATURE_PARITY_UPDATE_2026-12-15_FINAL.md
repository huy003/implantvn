# ImplantVN · Parity cuối ngày 15/12/2026

**35/35 tính năng đã nối vào quy trình, 33/35 có thao tác được kiểm trong Slicer, 23/35 có thêm kết quả trên hai mẫu BlueSky.** So với bản chấm đầu ngày, 14 ID tăng mức, 21 ID giữ nguyên. **L7 vẫn là 0/35.** Đây là kiểm chứng kỹ thuật của prototype trên macOS. Chưa nghiệm thu lâm sàng, không dùng để điều trị.

[Ma trận FINAL](IMPLANTVN_PARITY_MATRIX_2026-12-15_FINAL.csv) · [15/12 trước cập nhật](FEATURE_PARITY_UPDATE_2026-12-15.md) · [14/12](FEATURE_PARITY_UPDATE_2026-12-14.md) · [12/12](FEATURE_PARITY_UPDATE_2026-12-12.md) · [Quy tắc chấm](../PARITY_BACKLOG.md) · [Tracker BSR và OSS](../research/BSR_OSS_EXHAUSTION_TRACKER.json)

Mốc chấm là `main` tại `f5d94ef062ea8a622f783f27cc15c6ca98782fb6`, cây Git `204c412ada47cee64a3a280f6481b6eb499a2443`. Bản này tính cả V2-26 đến V2-37. Số liệu từng WP lấy từ script, biên bản thực hiện và kiểm chéo tại các commit trong CSV. Ba sửa đổi P2 của V2-38 nằm sau mốc chấm và không làm tăng mức.

| Mức tích lũy | 12/12 · `8abe0af` | 14/12 · `031033d` | 15/12 · `33f47b3` | FINAL · `f5d94ef` |
|---|---:|---:|---:|---:|
| L0+ | 35/35 (100,0%) | 35/35 (100,0%) | 35/35 (100,0%) | 35/35 (100,0%) |
| L1+ | 33/35 (94,3%) | 33/35 (94,3%) | 35/35 (100,0%) | 35/35 (100,0%) |
| L2+ | 33/35 (94,3%) | 33/35 (94,3%) | 35/35 (100,0%) | 35/35 (100,0%) |
| L3+ | 33/35 (94,3%) | 33/35 (94,3%) | 35/35 (100,0%) | 35/35 (100,0%) |
| L4+ | 30/35 (85,7%) | 30/35 (85,7%) | 34/35 (97,1%) | 35/35 (100,0%) |
| L5+ | 9/35 (25,7%) | 15/35 (42,9%) | 20/35 (57,1%) | 33/35 (94,3%) |
| L6+ | 4/35 (11,4%) | 8/35 (22,9%) | 12/35 (34,3%) | 23/35 (65,7%) |
| L7 | 0/35 (0,0%) | 0/35 (0,0%) | 0/35 (0,0%) | 0/35 (0,0%) |

Phân bố đúng từng mức L0 đến L7 là **0, 0, 0, 0, 2, 10, 23, 0**. CSV giữ các cột lịch sử từ 10/12 đến `old_level_15_12`. Cột `new_level_15_12_final` trùng `maturity_level`. Cột thử trên mẫu có 23 “Có”, 11 “Một phần” và 1 “Không”. Các cặp số bên dưới theo thứ tự **real_lower / real_upper**. Giá trị ESTIMATED và nhãn nháp vẫn cần bác sĩ xác nhận.

## Mười một tính năng có thêm bằng chứng L6

| ID | Mức | WP và commit | Thao tác và kết quả trên mẫu | Giới hạn |
|---|---|---|---|---|
| BSP-M1-02 | L5 → L6 | [V2-31](AUDIT_V231.md) `a24cb1d` | [Lưu, đóng và mở](../../scripts/slicer_session_roundtrip_check.py) sau 6 / 5 lượt Undo và Redo. Chóp lệch 0,000 mm, mỗi phiên khớp 4 nhóm mốc, 1 cửa sổ, phiên bản và nhật ký ReviewGraph. | Lịch sử lệnh bắt đầu lại khi mở. Tham chiếu kho phòng khám chỉ thử trên dữ liệu tổng hợp. |
| BSP-M2-03 | L4 → L6 | [V2-32](AUDIT_V232.md) `74d0aef` | [Sửa cung, trượt CPR](../../scripts/slicer_pano_cpr_check.py) thay ảnh đúng thao tác. Bề dày 16 / 6 mm. Hàm trên chặn 16 mm vượt FOV. | Mốc mô phỏng theo mask, chưa đối chiếu cung do bác sĩ đặt. |
| BSP-M3-02 | L4 → L6 | [V2-30](AUDIT_V230.md) `5fbd5eb` | [Chọn và hủy tách răng](../../scripts/slicer_tooth_seg_check.py) R46 / R24, 465,880 / 482,215 mm³, 27.532 / 9.380 mặt. Lưới MRML kín, Euler 2 và 0 tự giao. | Dùng mask lưu sẵn, thiếu nhãn chuẩn. Một mốc có thể giữ cả cụm dính. |
| BSP-M3-04 | L4 → L6 | [V2-35](AUDIT_V235.md) `0615e29` | [Sửa điểm và bán kính](../../scripts/slicer_canal_edit_check.py) ở hàm dưới, cận K10 từ 2,5000000 xuống 1,4921875 rồi 0,7921875 mm. Hàm trên ẩn và từ chối ống. Phiên mở lại có 3 / 0 điểm. | L6 xét đúng hành vi theo hàm. Chỉ hàm dưới có phép đo với mốc giải tích, chưa đối chiếu đường thần kinh thật. |
| BSP-M4-02 | L4 → L6 | [V2-36](AUDIT_V236.md) `f4b164b` | [Ghép 4 cặp FIT, giữ riêng 2 cặp](../../scripts/slicer_reg_fit_bite_check.py). TRE 0,451601 / 0,397134 mm, RMS FIT 0,246102 / 0,497619 mm. | Mốc kỹ thuật theo ghép ban đầu. Cả hai bị chặn duyệt vì độ phủ, số răng và độ ổn định. |
| BSP-M4-03 | L4 → L6 | [V2-27](AUDIT_V227R.md) `e3329b9`, `e6d805a` | [Tinh chỉnh P2V](../../scripts/slicer_reg_drag_check.py) giảm TRE tương đối từ 0,696112 xuống 0,049571 mm và từ 0,853818 xuống 0,093154 mm. RMS 0,345374 / 0,316796 mm. | Mốc so là pose tự động, chưa có TRE độc lập do bác sĩ đo. |
| BSP-M4-04 | L4 → L6 | [V2-27 kiểm lại](AUDIT_V227R.md) `e6d805a` | Kéo, xoay, trả pose và đồng bộ tâm. Sai số tâm tối đa 1,005×10⁻¹⁴ / 2,701×10⁻¹⁵ mm. | [Lần đầu thất bại](AUDIT_V227.md) do SIGSEGV. Đã hoãn tách transform cha tới lượt Qt sau. V2-36 kiểm lại cả hai ca. |
| BSP-M6-01 | L4 → L6 | [V2-33](AUDIT_V233.md) `7287d87` | [Đổi hướng lắp](../../scripts/slicer_insertion_and_drill_check.py) từ tự động sang nghiêng 5°. Lẹm 0,097758% → 0,024306% và 0% → 0,277407%. | Hàm trên tăng lẹm. Nhánh cửa sổ còn yêu cầu hướng tự động. |
| BSP-M6-05 | L3 → L6 | [V2-29](AUDIT_V229.md) `3da2939`, [V2-33](AUDIT_V233.md) `7287d87` | [Trình tự và cữ chữ C](../../scripts/bench_v2_29_drill_protocol.py) gắn Bước 7, đổi hàng thay cữ. Mỗi ca 3 bước, danh định 17 mm, chóp 17,5 mm, Euler 2 và 0 tự giao. | Kit mô phỏng, cữ rời chỉ xem trước. Hốc `drill_stop` trong máng cửa sổ còn bị chặn. |
| BSP-M7-01 | L4 → L6 | [V2-37](AUDIT_V237.md) `6297fc9` | [Ba hình thái mão](../../scripts/slicer_prosthetic_print_check.py) ở Bước 6 trên mỗi ca. Chiều ngoài–trong 9 mm, dịch bờ tối đa 0 mm. | Mẫu vuông, bầu dục và tam giác chỉ minh họa. Chưa thử thư viện hãng. |
| BSP-M8-02 | L4 → L6 | [V2-37](AUDIT_V237.md) `6297fc9` | Mẫu rỗng có lỗ thoát, 125.126 / 133.640 mặt, Euler 2 và 0 tự giao. Cả hai cảnh báo thành lấy mẫu **1,358 mm dưới mục tiêu 1,5 mm**. | Đo từ đỉnh trong tới tam giác ngoài, loại vành thoát. Chưa có cận toàn cục hoặc thử in. |

## Ba tính năng chỉ đạt L5

| ID | Mức | Bằng chứng thao tác | Phần còn thiếu để chấm L6 |
|---|---|---|---|
| BSP-M3-05 | L4 → L5 | [V2-34](AUDIT_V234.md) `aac7f11` mở Bước 3, chọn 2 hạt khí và mào hàm trên. PythonSlicer kiểm hai mẫu. | Không mẫu nào có cận RBH đủ điều kiện. K11h giữ UNKNOWN và chặn nâng. Chưa kiểm phồng mô nướu. |
| BSP-M5-05 | L4 → L5 | [Ghép sống hàm V2-34](../../scripts/slicer_sinus_graft_check.py) cao 2 → 3 mm ở hàm dưới, thể tích 9,382 → 10,453 mm³, possible_void. | Hàm trên nâng BLOCKED. Hai vòm chỉ dựng với cận thử tổng hợp 5 mm. Thể tích 19,372 / 19,572 mm³ của PythonSlicer thuộc pose khác. |
| BSP-M4-05 | L4 → L5 | [V2-36](AUDIT_V236.md) `f4b164b` mở nhóm Khớp cắn / Scanbody, Qt chặn đúng khi thiếu lưới cắn hoặc SHOT. | Mỗi ca có 9 tổ hợp bite và 3 lựa chọn scanbody đều BLOCKED trong PythonSlicer. Nhánh đủ dữ liệu chỉ thử tổng hợp. |

## Các mức giữ nguyên cần lưu ý

- **BSP-M1-01 · L6.** [Launcher V2-26](AUDIT_V226.md) `9bdf484` mở riêng mỗi mẫu trên macOS, 4 bước, 3 lát cắt và 3D. Kiểm tra trước khi mở nhận đủ hai bundle. [V2-31](AUDIT_V231.md) thử khóa cục bộ và băm manifest sau khi chuyển kho mô phỏng. Chưa chạy tệp batch với cmd.exe trên Windows thật.
- **BSP-M5-02 · L6 và BSP-M5-03 · L5.** [V2-28](AUDIT_V228.md) `db13ad6` bảo vệ callback khi ngăn đa trụ chưa dựng. Kéo, hủy và đổi kit hoặc ca không đổi ReviewGraph. Chưa có seed VNS đo được ở cả hai khe tự nhiên.
- **BSP-M7-05 · L6.** [V2-28](AUDIT_V228.md) kiểm lại cầu 12.520 / 9.532 mặt, cả hai kế hoạch BLOCKED. [V2-37](AUDIT_V237.md) kiểm thêm giải va chạm với khe đối khớp −0,02 mm hoặc gần–xa −0,04 mm. Răng bên và đối khớp mô phỏng, chưa kiểm chế tác.
- **BSP-M9-01 · L5.** [V2-29](AUDIT_V229.md) thêm bảng trình tự tùy chọn trong K14. Chưa xuất PDF phẫu thuật có đủ duyệt và kit thật.
- **BSP-M3-01 và BSP-M3-03 · L4.** Thiếu kiểm đủ 32 nhãn FDI và một lượt suy luận nnU-Net mới với trọng số lâm sàng cho đủ nhãn trên hai mẫu. Chưa xác nhận GPU Windows, hiệu chuẩn GV/HU, độ vừa sau chế tạo hay nghiệm thu của bác sĩ.

## Kiểm toán trên cây Git đã chốt

[Kiểm tra V2-38](../../tests/test_v2_38_final_parity_and_p2.py) đọc tệp của cây Git bằng SHA trên, đối chiếu mọi đường dẫn nội bộ với danh sách tệp, tra tên hàm, lớp và phương thức qua AST, rồi kiểm từng SHA trỏ duy nhất đến một commit trong lịch sử mốc chấm. Đếm tham chiếu duy nhất trong mỗi nguồn.

| Nguồn | Đường dẫn | Cặp tệp và ký hiệu AST | Commit |
|---|---:|---:|---:|
| Tracker | 145 | 131 | 16 |
| CSV | 345 | 118 | 95 |

Tracker gồm 13 commit kiểm chéo, mốc triển khai `031033d`, mốc R-34 `6617bd7` và nền R-25 `33e0ea9`. Các địa chỉ hàm BSR, mã băm tệp, số dòng và commit của kho OSS ngoài repo được phân biệt với SHA và ký hiệu Python của ImplantVN. Kiểm tham chiếu xác nhận sự hiện diện của mã. Kết quả thực thi nằm trong các biên bản liên kết ở trên.

Đối chiếu riêng tại máy phát triển tìm thấy 49/49 tệp OSS, kể cả tham chiếu tương đối trong R-25. Commit `ceebe4e` thuộc SlicerAutomatedDentalTools. Ba mã SHA-256 của hồ sơ, danh sách khoảng trống và tệp JSONL nguồn R-25 khớp tracker.

**60/60 mục nhóm A** của 13 WP V2-01 đến V2-13 có kiểm chéo PASS. Giữ nguyên 41 mục nhóm B và trạng thái nguồn của 101 mục, gồm R31-01, R31-02 và R31-03 OPEN, 5 REVIEW và 93 mục không ghi trạng thái nguồn. Chưa có cơ sở xác nhận toàn bộ nguồn đã đóng hoặc sản phẩm đủ điều kiện điều trị.

## Hồi quy sau mốc chấm

V2-38 kiểm riêng ba lỗi P2. [AUDIT-V219 P2-2](AUDIT_V219.md) liên quan đến thông số làm khít không có kết quả đi kèm. Bộ xác thực từ chối gói này ngay cả khi không truyền tùy chọn. [AUDIT-V226 P2-1](AUDIT_V226.md) được kiểm tĩnh với cả hai biến đường dẫn Slicer, bỏ ngoặc kép trước khi kiểm tệp và giữ thứ tự ưu tiên. Với [AUDIT-V231 P2-1](AUDIT_V231.md), bộ nối phiên gắn bảo vệ timer khi nhận editor Bước 7. Kiểm thử gọi trực tiếp thao tác chỉnh, Undo và chỉnh lại trước tín hiệu widget đầu tiên, rồi phát lại callback cũ để kiểm phiên bản và lịch sử.
