# V2-34 · Bước 3 · team/V2-34 từ 7e5a0c2 · Chờ kiểm chéo độc lập
Ngăn NHÁP gập sẵn. Đo hai mốc hoặc đo lại theo implant khi nâng. LiftDraft kiểm cận trước và sau hai lần chạy lõi. Thiếu cận → RBH = UNKNOWN, nâng BLOCKED. Giữ API SinusLiftPlanSpec ngoại tuyến cho kiểm toán cũ.
Độ dày màng tại đỉnh là chênh cao hai vòm paraboloid đồng đáy, giảm về 0 ở mép. Vùng ghép sống hàm là cung ngoài trụ theo mốc hướng, góc mở, dày và cao từ platform về phía chóp, trừ mặt nạ xương. Đây là giả định hình học, không dự báo sinh học.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K5_sinus_graft_bone_dossier.md, x/tech/functions.sqlite BlueSkyPlan.exe!0x1403a6160, 0x1405eb930, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_{wizard,CNNRuntime_models_models}.xml, 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/{wizard.xml,CNNRuntime/models/models.xml}.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/dentistry-implant-planner/dentistry/ridge.py:165–206,285–318, SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py:185–196, Dental-CBCT-Viewer/src/core/safety.ts:107–159.
BSR_VS_OSS: H03/K5 có phồng nướu, không tìm thấy công thức nâng xoang. OSS tách lý do thiếu phép đo và dọn observer. Dùng K11h, simulate_sinus_lift, platform_support, rasterize_occupancy và planned_augmentation trên lưới CBCT_LPS, VTK của Slicer dựng mặt.
GENERALIZATION: Không đổi G1–G3, K11h, ngưỡng hay dung sai lõi. Thử thiếu mốc, ô hỗn hợp, mất cận từng lần, sai affine, biên FOV, NaN/Inf, góc và chiều cao sai. Chỉ dùng cận 5 mm trong kiểm thử bản phẳng giải tích, không gán cho ca mẫu.
| Synthetic | Giải tích (mm³) | Đo (mm³) |
|---|---|---|
| Vòm R=2, H=2 và 1,5 | 12,566 và 9,425 | 12,614 và 9,427 |
| Cung 90°, r=2, R=4, cao 3, xoay 0/35/90/148/180° | 28,274 | 28,259 / 28,346 / 28,378 / 28,231 / 28,107 |
LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1. .venv chung và PythonSlicer import /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-34/ivn/__init__.py.
REAL_CASES: PythonSlicer scripts/slicer_sinus_graft_check.py PASS real_lower / real_upper, tư thế giữa ảnh 19,372 / 19,572 mm³, mỗi ca 2 hạt khí UNKNOWN/BLOCKED. real_lower đặt thử trên voxel xương → BONE, 12,998 mm³.
Slicer 5.8.1 Qt/MRML, Bước 7 → 3. real_lower ghép cao 2 → 3 mm, 9,382 → 10,453 mm³, possible_void, Euler=2, tự giao=0. real_upper 2 hạt khí + mào, RBH UNKNOWN, nâng BLOCKED. Không có ca mẫu đủ cận để dựng vòm.
Kiểm bổ sung riêng trong phiên Slicer trống với bản phẳng synthetic và cận giải tích 5 mm tạm thay kết quả đo. Hai vòm Euler=2, tự giao=0. Chạy lại K11h gốc → BLOCKED, gỡ cả hai vòm.
Đổi ca, đổi bước, Clear(0) gỡ preview, display node và observer. ReviewGraph bất biến. Preview draft_ai / ESTIMATED, cần bác sĩ xác nhận. Chưa nghiệm thu trên Windows hoặc lâm sàng.
pytest -q -n 1 theo 6 file yêu cầu → 222 passed, 1 xfailed (AUDIT-41R P3 có sẵn). Thêm 348 passed trên audit A11-40/41, sinus_a1141, sinus_extra, sinus_lift_extra, wp04b_sinus và k11h_closing.
Slicer 5.8.1 slicer_chairside_check.py PASS cả 2 ca ở luồng 4 và 9 bước demo, kiểm định chặn Bước 2 khi thiếu duyệt Bước 1, đóng scene sạch.
Slicer 5.8.1 slicer_l5_widgets_check.py PASS real_lower và real_upper (exit 0). IOS ESTIMATED, đo 5 mm và 90°, MPR, cùi tổng hợp và mão nháp, xem trước máng 0,38 mm, xuất máng nghiên cứu 0,23 mm và chặn đầu vào sai.
Kiểm tra tĩnh trên macOS đạt yêu cầu. check_windows_readiness.py quét 243 file, 0 cảnh báo. check_portability.py báo 0 vi phạm cả khi chạy mặc định và khi quét riêng 4 file Python của V2-34.
check_wp_gate.py --wp V2-34 --base main → OK.
