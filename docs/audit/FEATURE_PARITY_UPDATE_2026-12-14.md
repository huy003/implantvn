# Feature Parity ImplantVN · 14/12/2026

**7 trong 35 tính năng tăng mức so với 12/12.** Có 15 tính năng đã thao tác qua widget Slicer (L5+), trong đó 8 có thêm số đo trên cả hai mẫu BlueSky (L6). Chưa có tính năng nào đạt L7. Các phép thử trên macOS phục vụ nghiên cứu nội bộ, chưa đủ căn cứ dùng điều trị.

[Ma trận 35 ID](IMPLANTVN_PARITY_MATRIX_2026-12-14.csv) · [Quy tắc chấm](../PARITY_BACKLOG.md) · [Ma trận 12/12](IMPLANTVN_PARITY_MATRIX_2026-12-12.csv) · [Báo cáo 12/12](FEATURE_PARITY_UPDATE_2026-12-12.md) · [Tracker BSR và OSS](../research/BSR_OSS_EXHAUSTION_TRACKER.json)

## So sánh cùng 35 tính năng

Mốc chấm là commit `031033d4bd46d351472e4e4dfbad646cb551f97d` trên `main`, cây Git `c83a75361a0e72b8e3b81a833fd476a21cd361ef`, gồm V2-01 đến V2-13 và V2-UX. Hai cột lịch sử lấy nguyên mức theo ID từ ma trận 12/12. Mốc 10/12 có các dòng tái dựng đã nêu trong báo cáo cũ. Mỗi ô dưới đây đếm số ID đạt **ít nhất** mức ở đầu dòng.

**Ngoài mốc chấm.** Khi đối chiếu đường dẫn trên `main` tại `fe4a693`, V2-16 (thiết lập catalog và ngưỡng) và V2-15 (nhập DICOM và IOS) đã được gộp sau `031033d`. V2-14 (điều khiển đường nướu, giảm mặt và ép sát ở Bước 7) chưa có trong `fe4a693`. Cả ba WP đều nằm ngoài số liệu dưới đây. Các giới hạn của M1-01, M5-01 và M6-01 đến M6-04 được ghi theo cây đã chấm.

| Mức tích lũy | 10/12 · `72c3e11` | 12/12 · `8abe0af` | 14/12 · `031033d` |
|---|---:|---:|---:|
| L0+ | 35/35 (100,0%) | 35/35 (100,0%) | 35/35 (100,0%) |
| L1+ | 30/35 (85,7%) | 33/35 (94,3%) | 33/35 (94,3%) |
| L2+ | 30/35 (85,7%) | 33/35 (94,3%) | 33/35 (94,3%) |
| L3+ | 28/35 (80,0%) | 33/35 (94,3%) | 33/35 (94,3%) |
| L4+ | 15/35 (42,9%) | 30/35 (85,7%) | 30/35 (85,7%) |
| L5+ | 6/35 (17,1%) | 9/35 (25,7%) | 15/35 (42,9%) |
| L6+ | 3/35 (8,6%) | 4/35 (11,4%) | 8/35 (22,9%) |
| L7 | 0/35 (0,0%) | 0/35 (0,0%) | 0/35 (0,0%) |

Số ID **đúng từng mức** L0 đến L7 ngày 14/12 lần lượt là **2, 0, 0, 3, 15, 7, 8, 0**. Có 28 ID giữ nguyên mức. L5+ tăng 6 ID và L6+ tăng 4 ID, trong đó ba ID đi thẳng từ L4 lên L6. Không cộng hai mức tăng này với nhau.

Với các ID đã có mã, CSV ghi file, hàm, commit, test và tài liệu kiểm chứng. Hai dòng L0 ghi lý do thiếu chức năng. Cột `new_level_14_12` là điểm tại mốc này, cũng ghi ở `maturity_level`. Đọc các cặp số theo thứ tự **real_lower / real_upper**. Cột chạy mẫu có 10 dòng “Có”, 19 dòng “Một phần” và 6 dòng “Không”. M2-03 và M6-01 có số đo trên cả hai mẫu nhưng thiếu thao tác widget tương ứng nên dừng ở L4.

## Bảy ID tăng mức

| ID | 12/12 → 14/12 | Bằng chứng quyết định | Giới hạn |
|---|---|---|---|
| M2-02 · MPR | L4 → L6 | A11-24 và V2-UX kiểm bật/tắt bám implant, xoay +30°, sâu 4 mm, kéo rồi trả pose trên cả hai mẫu. Red dịch theo trục, Yellow và Green giữ tâm nền. | Kéo mô phỏng qua MRML. |
| M2-04 · Đo đạc | L4 → L6 | A11-24, A11-33, V2-UX-PREP và V2-UX. Thước 5,000 mm và 90,00° dùng mốc giải tích. GV lấy từ mỗi CBCT đủ 11 độ sâu trên trục và trung bình vòng 4 điểm, bán kính 1,2 mm. | GV chưa hiệu chuẩn. Thiếu số đo tay đối chứng. |
| M4-01 · Ghép tự động | L4 → L6 | A11-24 bấm ghép lại cả khi đã có đề xuất, kiểm đối tượng mới và ma trận IOS trong scene. V2-06 và lần chạy lại ghi RMS bề mặt 0,375316 / 0,386969 mm, fitness 0,48125 / 0,499565. | PCA yaw, ESTIMATED. Chưa có TRE từ mốc độc lập. |
| M5-03 · Gợi ý VNS | L4 → L5 | V2-10 kiểm nút xem thử, kéo để hủy và loại kết quả muộn. [Kiểm chéo](AUDIT_V210.md) ghi 1,75 / 0,62 s. | Cả hai khe tự nhiên trả `NO_MEASURABLE_SEED`. Chỉ cột xương đủ chiều dài với D4 L10 chạy đủ 50 lượt. Không tạo kế hoạch từ vị trí đích hay đổi L8. |
| M7-02 · Đường hoàn tất | L4 → L5 | A11-24 bấm tạo vòng và kiểm node. Chu vi trụ tổng hợp 72 cạnh đạt 5,024953 mm. | IOS thật thiếu mốc nên bị chặn. |
| M7-03 · Đáy mão | L4 → L5 | A11-24 bấm tạo đáy, khe thử 0,2 mm, có mặt và node MRML trên cùng trụ tổng hợp. | [V2-07](AUDIT_V207R.md) đi hết K21/K23 ở 4/5 và 5/6 vùng tự dựng từ mask. Chưa có cùi mài thật với bờ và trục xác định. |
| M7-04 · Ti-base | L5 → L6 | A11-24 chọn `tibase_top` để kiểm riêng phép trừ kênh 2,0 mm. V2-UX và lượt chạy lại đo thể tích lấy đi 11,095 / 14,582 mm³ theo pose từng mẫu. | Mão và Ti-base trụ minh họa. Chưa đối chứng độ khít với sản phẩm hãng. |

Bốn ID đã ở L6 từ 12/12 gồm M1-01, M2-01, M5-02 và M8-01. Nâng cấp thuật toán, thêm phép thử phản ví dụ hay PASS kiểm chéo WP chỉ tăng điểm khi bổ sung lớp bằng chứng còn thiếu của chính tính năng.

## Kiểm chứng Slicer 5.8.1 trên macOS

- [A11-24](../../outputs/agent_mailbox/to_claude/A11-24_DONE.md) ghi nhận Qt headless với `LANG=C`. [V2-UX-PREP](../../outputs/agent_mailbox/to_claude/V2-UX-PREP_DONE.md) cập nhật phép kiểm GV. V2-17 chạy lại [script widget](../../scripts/slicer_l5_widgets_check.py) trên cây này với `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, hai bundle đã phân đoạn qua `IMPLANTVN_DEMO_BUNDLE_DIR`. Cả hai PASS, mã thoát 0. Script xác nhận cổng PDF chính thức đóng và không có bước nào được duyệt. PythonSlicer chạy riêng ghép IOS và lấy mẫu GV. Không chạy lại suy luận GPU.
- Với [luồng tại ghế](../../scripts/slicer_chairside_check.py) và [chuỗi 4→7→6→7→9](../../scripts/slicer_e2e_real_chain.py), V2-17 đối chiếu mã và log trước đó với [bàn giao V2-UX](../../outputs/agent_mailbox/to_claude/V2-UX_DONE.md) và [kiểm chéo V2-UX](AUDIT_V2UX.md). Hai dòng thời gian và dòng PDF dưới đây dùng lượt kiểm chéo. PDF nháp hàm trên của người triển khai là 23.659 byte, khác 6 byte với lượt kiểm chéo.
- Bốn trang giảm một lần bấm ở cả hai mẫu. Thời gian có cả chờ tính toán, chỉ nhanh hơn ở hàm dưới trong lượt kiểm chéo. Bác sĩ chưa đo thời gian sử dụng. Cả hai lượt kiểm định dừng trước bước 2 vì thiếu duyệt bước 1.

| Phép thử | real_lower | real_upper |
|---|---:|---:|
| 4 trang demo, 6 lần bấm, 3 lần chuyển | 125,80 s | 83,31 s |
| Giao diện 9 bước demo, 7 lần bấm, 3 lần chuyển | 130,65 s | 78,51 s |
| PDF nháp ở cuối chuỗi A11-22 | 23.825 byte | 23.653 byte |
| STL xem thử 0,38 mm, lần chạy V2-17 | 14.556 mặt | 17.868 mặt |
| STL nghiên cứu 0,23 mm, lần chạy V2-17 | 38.496 mặt | 49.036 mặt |
| Thành nhỏ nhất do lượt xuất 0,23 mm báo | 2,638322 mm | 2,622053 mm |
| Số cửa sổ kiểm tra trong metadata xuất | 0 | 0 |

**M6-03 giữ L4** theo phạm vi tổ hợp của ngày 12/12. Script đã kiểm nút xem trước, chặn giá trị undercut sai và xuất thân với một sleeve. Chưa thao tác tạo cửa sổ và đo lỗ trên STL. Phép mở hình thái của vỏ máng không tạo bằng chứng cho cửa sổ kiểm tra. Cổng xuất báo cáo chính thức vẫn đóng. M9-01 giữ L5 vì chỉ kiểm cấu trúc PDF nháp trên hai mẫu, chưa kiểm nội dung báo cáo phẫu thuật và bảng khoan đã duyệt.

## Khoảng cách còn lại so với BlueSkyPlan

Các mức này đo độ phủ thực thi của ImplantVN. Chưa có benchmark cùng đầu vào với BlueSkyPlan để kết luận tương đương về sai số, tốc độ hoặc kết quả lâm sàng.

| Nhóm | Phần còn thiếu để nâng mức |
|---|---|
| L0 · M3-02, M4-03 | Chưa tìm thấy luồng chọn từng răng rồi chạy ToothSeg hoặc tối ưu 6 bậc tự do trực tiếp từ điểm tới thể tích. Gán nhãn và ICP bề mặt là các thao tác khác. |
| L3 · M6-04, M6-05, M7-05 | V2-08 có kiểm tích hợp khi truyền Hugger, mặc định vẫn là `None`. V2-03 kiểm kit và độ sâu nhưng cữ khoan bị chặn. V2-02 có ghép cổ và kiểm sau sửa, đường phục hình chưa truyền `collision_settings` hay dựng cầu. |
| Ảnh, giải phẫu và đăng ký | Thiếu dựng hoặc sửa cung trực tiếp từ shell, kiểm từng nhãn răng, chạy phân đoạn mới, sửa ống và đối chiếu RBH. Hai mẫu thiếu bite riêng, scanbody thật và mốc độc lập. [A11-41R](AUDIT_A11_41R.md) còn ghi nhận vách có khe bị đọc như lỗ thông. |
| Kế hoạch, phục hình và máng | Cần catalog có quyền sử dụng, lựa chọn kit thật, đầu vào phục hình và vùng ghép xác định. Thiếu thao tác hướng lắp, sửa contour trên IOS, kiểm cửa sổ và đối chứng hiệu quả hug. An toàn của pose xem thử vẫn UNKNOWN. |
| Xuất và nghiệm thu | Thiếu kiểm đủ định dạng mesh qua UI, báo cáo chính thức, hiệu chuẩn và nhập thử thiết bị dẫn đường. Máy trạm Windows, đo đối chứng và bác sĩ xác nhận từng ca vẫn còn mở. |

## Kiểm chéo các WP V2 và giới hạn còn lại

Trong [tracker](../research/BSR_OSS_EXHAUSTION_TRACKER.json), **60/60 mục A** dẫn đến lần kiểm chéo PASS của WP tương ứng. PASS bao gồm cả các quyết định giữ thuật toán hiện hành sau benchmark. Giữ 41 quyết định nhóm B và trạng thái nguồn của cả 101 mục, gồm `R31-01`, `R31-02`, `R31-03` OPEN, 5 REVIEW và 93 mục không có trạng thái nguồn. Bản tổng hợp nghiên cứu R-34 vẫn chờ kiểm riêng theo [thư R-34](../../outputs/agent_mailbox/to_claude/R-34_DONE.md).

[Cổng WP](../../scripts/check_wp_gate.py) với `--exhaustion-status` chỉ đếm 17 nhóm trong `items`. Kết quả `open=0` ở cấp này vẫn có thể đi cùng ba `source_status` OPEN trong `exhaust_gap_backlog.gaps`.

Đã đối chiếu ID và trạng thái từng mục với 20 nguồn. R-25 dùng bảy mục trong `exhaust_gap_backlog.r25_snapshot.gaps` vì JSON gốc ngoài nhánh. SHA-256 của JSON, hồ sơ và tệp phân công R-25 khớp bản chụp. Các tệp BSR, kho OSS và hồ sơ R-25 bên ngoài được đối chiếu tại chỗ. Kiểm tra bằng Python trên cây đã chấm và `main` tại `fe4a693` xác nhận 145 đường dẫn trong repo ở tracker và 228 ở CSV. Phân tích AST khớp lần lượt 131 và 66 cặp tệp và tên hàm hoặc phương thức khác nhau.

Trong 60 mục A, 57 tham chiếu BSR khớp bảng `functions`. Ba mục còn lại dẫn đến hàm Worker có trong `meta_functions` ([R-17](../research/R-17_bspcad_worker_deep_l3.md)), dữ liệu mô tả ImplantPB ([R-13](../research/R-13_bsr_exhaustion_splint_exports.md)) và cấu hình `handpieces.xml` trong kho lưu trữ gốc.

| WP · số mục A | Chứng cứ PASS | Phạm vi và phần còn mở |
|---|---|---|
| V2-01 · 3 | [ac37462](AUDIT_V201R2.md) | F3R đã đóng. [V201R](AUDIT_V201R.md) còn lưu ý P3 tam giác cực mỏng và thông báo khi có mặt sụp. |
| V2-02 · 4 | [06ad167](AUDIT_V202R2.md) | P2 chạm đỉnh hoặc đáy rãnh có thể bị từ chối. [V202](AUDIT_V202.md) và [V202R](AUDIT_V202R.md) còn giới hạn viền thô, IOS, tốc độ theo tải, lỗi VTK native, M2 và tích hợp. P3 có sai số xuyên tùy pose và từ chối sát biên. |
| V2-03 · 6 | [0002e49](AUDIT_V203R.md) | Đã chặn sai kit ở vị trí khác và số nguyên quá lớn. Kit trong phép thử là mô phỏng. |
| V2-04 · 2 | [4b07ecd](AUDIT_V204.md) | P2-1 còn lọt một trục đảo khi có nhiều implant. [V2-UX](AUDIT_V2UX.md) đóng P2-2 về sửa node. [V2-04](../../outputs/agent_mailbox/to_claude/V2-04_DONE.md) từng bị chặn ở vòng vá khi so hai backend. |
| V2-05 · 4 | [6704284](AUDIT_V205.md) | P2 timer cũ có thể kích hoạt sớm, layout mới thiếu observer chuột và cache cũ thiếu phiên bản có thể gây KeyError. |
| V2-06 · 8 | [8cbf2d2](AUDIT_V206R.md) | Đã sửa ba P2. SHOT và nhãn FDI cần cấp ngoài. Phép dò hai mặt phẳng chưa chứng minh tương đương toàn bộ ICP của Launcher. |
| V2-07 · 6 | [f6b356e](AUDIT_V207R.md) | P2 trắc địa KS có thể hụt trên mặt gấp. P3 waxup có thể mất hòa khi quay khứ hồi kèm tịnh tiến lớn. |
| V2-08 · 4 | [d7f5711](AUDIT_V208R.md) | P2-3 thiếu UI cho nướu, giảm mặt và hug. P2-4b hiệu quả hug trên mẫu chưa rõ. P3 còn giới hạn giao gần đồng phẳng và sai số làm tròn. |
| V2-09 · 3 | [e1ccfaa](AUDIT_V209.md) | P3 chỉ số góc có thể bằng 360. ROI hai mẫu giữ nguyên vì thiếu bề rộng hai bên. Gantry nghiêng chỉ kiểm trên phantom. |
| V2-10 · 2 | [9d482fb](AUDIT_V210.md) | VNS chỉ xem. Khóa dùng định danh mask, không phát hiện chỉnh tại chỗ. Một số preset lỗi trả lớp ngoại lệ cha. |
| V2-11 · 8 | [3c65f71](AUDIT_V211.md) | Đối chứng CAD giữ mặc định. Ống hở có thể còn mảnh rời, không xuất. Chưa xác định đường spline tương ứng cho R31-01. |
| V2-12 · 8 | [215b6e9](AUDIT_V212.md) | P3 tích hợp display và dispose, đĩa lấy mẫu theo voxel trên lưới nghiêng và yêu cầu mặt lưới hợp lệ khi dùng cọ cục bộ. |
| V2-13 · 2 | [156b95b](AUDIT_V213.md) | Chỉ synthetic. P3 dung sai inverse riêng, double lặp và đổi đồng thời ID hai cặp marker. Thiếu bảng chuẩn và kiểm thiết bị. |
