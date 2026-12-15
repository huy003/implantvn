# V2-35 · BSP-M3-04 và AUDIT-V231 P2-2 (CanalPanel) · team/V2-35 từ 0fa1db6
Bước 3 cho chọn hàng, sửa L/P/S, kéo điểm MRML, chèn trung điểm, xóa và đổi bán kính. Mỗi thay đổi dựng lại ống VTK, đo cận dưới hình học K10 theo pose Bước 7 và giữ ESTIMATED, requires_doctor_confirmation=True.
Timer kiểm thế hệ và pending trước cả cập nhật nháp lẫn báo lịch sử. Undo/Open, xóa điểm, đổi ca và dispose vô hiệu hóa lượt cũ. Không sửa các timer đăng ký hay SessionAdapter.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K2_canal_dossier.md §3, x/tech/functions.sqlite BlueSkyPlan.exe!0x14000e2c0, 0x140336980, 0x140a94770, 0x140730e80, 0x140aa34c0, 0x140b2eb30, 0x140e19010, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_{wizard,CNNRuntime_models_models}.xml, 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/{wizard.xml,CNNRuntime/models/models.xml}.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/Slicer-FSP/Modules/GenericImplCreator/GenericImplCreator.py:1113, Dental-CBCT-Viewer/src/core/archCurve.ts:10–40, Dental-CBCT-Viewer/src/core/safety.ts:118–128, dentistry-implant-planner/dentistry/plan_safety.py:32–37,69–76.
BSR_VS_OSS: Theo BSR sửa nút, độ rộng và giới hạn hàm. Dùng observer MRML như Slicer-FSP. K17 giữ spline hướng tâm vì benchmark ít vượt biên hơn spline đều. K10 trừ thêm cận dây cung so với khoảng cách polyline của Viewer. Chỉ hiện clearance_canal_path_mm chưa trừ sai số ca, không kết luận an toàn.
GENERALIZATION: Synthetic 3 hướng trụ, hở và giao nhau, số đo thiếu/NaN/Inf, bán kính không hợp lệ, 6 mặt FOV xoay và lệch gốc, không làm tròn IJK, callback cũ và hủy khi đang phát. Giữ G1–G3, ngưỡng và dung sai lõi.
| Dựng kiểm tra với trụ Ø4 mm | Giải tích (mm) | Đo (mm) |
|---|---|---|
| Thẳng cách trục 6, r=1,5 | 6 − 2 − 1,5 | 2,5000000 |
| Kéo nút giữa 1 mm, cận 4/(8×8²) | 5 − 2 − 1,5 − 0,0078125 | 1,4921875 |
| Đổi r=2,2 | 1,4921875 − 0,7 | 0,7921875 |
| Dịch trụ về ống 0,5 mm | 0,7921875 − 0,5 | 0,2921875 |
LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1. .venv chung, PythonSlicer và Slicer 5.8.1 nạp /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-35/ivn/__init__.py.
pytest -q -n 1 theo 6 file yêu cầu → 189 passed, 2 skipped (VTK/MRML trong .venv). PythonSlicer scripts/slicer_canal_edit_check.py PASS lưới real_lower và phân nhánh real_upper.
REAL_CASES: Slicer 5.8.1 slicer_canal_edit_check.py PASS real_lower với mốc kiểm tra giải tích trong CBCT mẫu, sửa tọa độ, kéo, chèn, xóa, đổi r, kiểm lưới và approval_blocker, Undo/Open, ReviewGraph. real_upper ẩn, từ chối ống và đóng scene sạch. Không tự duyệt.
Slicer 5.8.1 slicer_session_roundtrip_check.py PASS real_lower (6 Undo/Redo, 3 điểm), real_upper (5 Undo/Redo, 0 điểm), sai lệch chóp 0,000 mm, graph và log khớp. Ca phòng khám giả lập PASS.
Slicer 5.8.1 slicer_l5_widgets_check.py PASS real_lower và real_upper, MPR, đo 5 mm và 90°, mão nháp, xem trước 0,38 mm, xuất máng nghiên cứu 0,23 mm.
Slicer 5.8.1 scripts/slicer_chairside_check.py PASS real_lower và real_upper ngày 15/12. Mỗi ca qua 4 bước (6 lần bấm) và 9 bước (7 lần bấm), kéo trụ 1 lần mỗi luồng. Audit chặn Bước 2 khi Bước 1 chưa duyệt. Đóng scene PASS, cảnh báo IMK macOS khi thoát, exit 0.
Thêm 82 passed về SessionAdapter, trạng thái phiên, phục hồi, chairside và hồi quy script V2-18.
Kiểm tra lại ngày 15/12 trên bản cuối bằng pytest -q -n 1 với test_v2_35_canal_edit_ui.py, test_canal_step.py và test_v2_ux_chairside.py → 45 passed, 2 skipped (VTK/MRML). Không chạy toàn bộ suite.
PythonSlicer chạy lại scripts/slicer_canal_edit_check.py đạt cả hai ca, exit 0. Cảnh báo `No module named 'logic'` cũng xuất hiện khi chỉ chạy `import slicer` trong PythonSlicer độc lập.
check_portability.py mặc định và riêng 4 file Python có 0 vi phạm. check_windows_readiness.py quét 248 file có 0 cảnh báo. check_wp_gate.py --wp V2-35 --base main → OK.
Chờ kiểm chéo độc lập. Chưa nghiệm thu trên máy Windows hoặc lâm sàng.
