# V2-27 · BSP-M4-04 và BSP-M4-03 · team/V2-27 · chờ kiểm chéo độc lập
Bước 4 bật/tắt tay kéo MRML trên transform IOS nháp, khóa scale cả 2D/3D. Xoay LPS quanh trọng tâm mốc CBCT hoặc tâm thể tích nếu không có mốc. Gỡ observer khi tắt, rời bước, đổi ca hoặc đóng cảnh.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/{coverage_manifest.md,findings/K12_registration_report.md,findings/R_D_bspcad_L3.md} và x/tech/functions.sqlite, BlueSkyPlan.exe!0x140e36830/0x140e36230, 0x140e36d70/0x140e366d0 (xoay/dịch), 0x140b6f860/0x140ed9ab0/0x140eda090 (B11).
Đối chiếu x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml dòng 227, 279, 325 và 01_Original_Archive-004.7z → BlueSkyPlan/BlueSkyPlan4/wizard.xml (Automatic Model Alignment, Manual Alignment, Undo Alignment).
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/{Slicer-FSP/Modules/VirtualProsth/VirtualProsth.py,SlicerAutomatedDentalTools/AREG/AREG_Method/Review.py,SlicerAutomatedDentalTools/Visor/SADTVisu/SADTVisu.py,Dental-CBCT-Viewer/src/core/registration.ts}.
BSR_VS_OSS: Giữ căn chỉnh thủ công sau ghép tự động, hoàn tác về tư thế gốc theo wizard. Dùng editor MRML sẵn có như AREG, giữ transform rời. P2V gọi ivn.reg_p2v V2-23 với CBCT gốc, đa phân giải, khởi tạo bằng tư thế hiện tại và tính lại QC tại ma trận chưa làm tròn.
Chọn đỉnh thân răng theo tư thế gốc, bỏ trùng và đỉnh kiểm định, lấy mẫu theo preset. Iso theo trung vị răng và vỏ lân cận của bench V2-23, hoặc dùng iso men của mốc nếu không có phân đoạn.
GENERALIZATION: Xoay đa trục gồm ±90° quanh Y, tâm lệch, lưới dị hướng, seed từ cặp mốc không mặt nạ, kiểm gương, suy biến, shear, scale bù det=1, NaN/Inf, affine lệch và mất tương phản.
| Phép thử | Đáp án | Đo được |
|---|---|---|
| Tịnh tiến (0.3, −0.4, 0) mm | TRE và RMS 0,5 mm | 0,5 mm |
| Tịnh tiến (0.3006, 0.4008, 0) mm | TRE 0,501 mm, chặn | 0,501 mm, chặn dù hai ô hiện 0,30 và 0,40 |
| Không có mốc kiểm định | TRE null | null, thiếu QC chặn duyệt |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1, Slicer 5.8.1 --no-main-window scripts/slicer_reg_drag_check.py PASS real_lower và real_upper. Bật/tắt, kéo, đồng bộ 6 ô + TRE/RMS, chặn phi cứng, P2V, ReviewGraph bất biến, đổi ca và đóng cảnh sạch.
TRE phục hồi tương đối và RMS P2V (mm) trên real_lower 0,696112 → 0,049571 và 0,345374, trên real_upper 0,853818 → 0,093154 và 0,316796. Mốc kiểm định mô phỏng theo tư thế tự động ESTIMATED, không có mốc lâm sàng độc lập.
PythonSlicer 3.9.10 gọi refine_p2v trên cả hai ca với tư thế gốc và tư thế nhiễu đều trả ESTIMATED. scripts/slicer_l5_widgets_check.py PASS cả hai ca, kể cả xuất máng thử.
.venv dùng chung, PythonSlicer và Slicer in ivn.__file__ = /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-27/ivn/__init__.py.
scripts/slicer_chairside_check.py PASS real_lower và real_upper theo cả luồng 4 và 9 bước. Audit chặn Bước 2 khi Bước 1 chưa duyệt, đóng cảnh sạch.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD" python -m pytest -q -n 1 slicer/ImplantVN/tests/test_v2_27_reg_dragger_p2v_ui.py slicer/ImplantVN/tests/test_reg_step.py tests/test_v2_23_reg_p2v.py tests/test_v2_06_*.py → 149 passed, 1 skipped (VTK) in 11.88s. PythonSlicer + pytest 8.4.2 cùng nhóm → 150 passed in 25.39s.
Khôi phục RegistrationPanel._manual_pose theo ma trận CSV sau lỗi audit V2-17. Chạy lại nhóm bắt buộc cùng tests/test_audit_v217.py → 155 passed, 1 skipped in 32.88s, chạy lại Slicer drag PASS hai ca.
Nhóm bổ sung 11 tệp dùng reg_panel/reg_step → 214 passed, 1 skipped, 1 failed. Lỗi tests/test_audit_v2ux.py::test_vns_autoplan_cancelled_on_step_change_and_pose_drag tái hiện trên git archive main 33f47b3 (1 failed in 3.65s), mock ImplantEditPanel thiếu multi_panel ở ui/implant_edit.py:338. Lead tách sang V2-28.
Hồi quy python -m pytest -q -n 1 tests slicer/ImplantVN/tests thu thập trước khi thêm test V2-27 → 2 failed, 6197 passed, 46 skipped, 3 xfailed, 53 warnings in 3480.98s. Chạy lại đúng hai bài lỗi tại e3329b9 → 1 passed (V2-17), 1 failed (lỗi nền V2-UX chuyển V2-28).
scripts/check_portability.py OK 0 vi phạm, cả mặc định và 4 tệp. scripts/check_wp_gate.py --wp V2-27 --base main OK.
Không nới G1–G3, giữ ESTIMATED và requires_doctor_confirmation=True. Cần Lead kiểm chéo và xác nhận trên Windows, chưa nghiệm thu lâm sàng.
