# V2-27 · BSP-M4-04 và BSP-M4-03 · team/V2-27 · chờ kiểm chéo lại sau AUDIT_V227
Bước 4 bật/tắt tay kéo MRML trên transform IOS nháp, khóa scale cả 2D/3D. Xoay LPS quanh trọng tâm mốc CBCT hoặc tâm thể tích nếu không có mốc. Gỡ observer khi tắt, rời bước, đổi ca hoặc đóng cảnh.
P1-1 · Tắt tay kéo và gỡ observer ngay trong TransformModifiedEvent. QTimer.singleShot(0) tách cha và khôi phục hiển thị sau khi MRML cập nhật xong tham chiếu. Bỏ qua khi cảnh đang đóng, node đã bị xóa hoặc thay thế.
P2-1 · Khi hiện tay kéo, tính lại tâm cục bộ IOS RAS từ tư thế nghịch đảo và tâm CBCT cho mỗi lần hiển thị sau chỉnh ô số, P2V hoặc đặt lại.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/{coverage_manifest.md,findings/K12_registration_report.md,findings/R_D_bspcad_L3.md} và x/tech/functions.sqlite, BlueSkyPlan.exe!0x140af27e0 (C3DModelDraggerHolder), 0x140e36830/0x140e36230, 0x140e36d70/0x140e366d0 (xoay/dịch), 0x140b6f860/0x140ed9ab0/0x140eda090 (B11).
Đối chiếu x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml dòng 227, 279, 325 và 01_Original_Archive-004.7z → BlueSkyPlan/BlueSkyPlan4/wizard.xml (Automatic Model Alignment, Manual Alignment, Undo Alignment).
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/{Slicer-FSP/Modules/SurgicalGuide/SurgicalGuide.py:904,SlicerAutomatedDentalTools/GreedyReg/GreedyReg.py:782-797,1234-1285,SlicerAutomatedDentalTools/AREG/AREG_Method/Review.py,Dental-CBCT-Viewer/src/core/registration.ts}.
BSR_VS_OSS: Giữ căn chỉnh và hoàn tác theo wizard. Dùng observer MRML và chặn cập nhật lặp như GreedyReg, hẹn qua Qt như Slicer-FSP để tránh tái nhập C++ trên Slicer 5.8.1. P2V gọi ivn.reg_p2v V2-23 với CBCT gốc, đa phân giải, khởi tạo bằng tư thế hiện tại và tính lại QC tại ma trận chưa làm tròn.
Chọn đỉnh thân răng theo tư thế gốc, bỏ trùng và đỉnh kiểm định, lấy mẫu theo preset. Iso theo trung vị răng và vỏ lân cận của bench V2-23, hoặc dùng iso men của mốc nếu không có phân đoạn.
GENERALIZATION: Callback chờ khi cảnh đang mở, đóng, mất hoặc đổi node. Xoay đa trục gồm ±90° quanh Y, tâm lệch, lưới dị hướng, kiểm gương, suy biến, shear, scale bù det=1, NaN/Inf, affine lệch và mất tương phản.
| Phép thử | Đáp án | Đo được |
|---|---|---|
| Tịnh tiến (0.3, −0.4, 0) mm | TRE và RMS 0,5 mm | 0,5 mm |
| Tịnh tiến (0.3006, 0.4008, 0) mm | TRE 0,501 mm, chặn | 0,501 mm, chặn dù hai ô hiện 0,30 và 0,40 |
| Không có mốc kiểm định | TRE null | null, thiếu QC chặn duyệt |
| Sai số tâm thế giới trong PythonSlicer ở tư thế gốc, chỉnh tay, P2V và đặt lại | 0 mm | Lớn nhất 1,005 × 10⁻¹⁴ mm (real_lower), 2,701 × 10⁻¹⁵ mm (real_upper) |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1, Slicer 5.8.1 --no-main-window scripts/slicer_reg_drag_check.py PASS real_lower và real_upper, exit 0. Gắn cha dịch (4, −3, 2) mm khi tay kéo đang bật, gỡ observer ngay, sau lượt Qt parent=None, pose, 6 tham số và ReviewGraph bất biến. Tâm khớp sau chỉnh ô số, P2V và đặt lại (atol=1e-9 mm). Đóng cảnh PASS.
TRE phục hồi tương đối và RMS P2V (mm) trên real_lower 0,696112 → 0,049571 và 0,345374, trên real_upper 0,853818 → 0,093154 và 0,316796. Mốc kiểm định mô phỏng theo tư thế tự động ESTIMATED, không có mốc lâm sàng độc lập.
PythonSlicer 3.9.10 gọi refine_p2v từ tư thế nhiễu và đo tâm trên vtkMRMLLinearTransformNode của cả hai ca. Kết quả ESTIMATED, cần bác sĩ xác nhận. scripts/slicer_l5_widgets_check.py PASS cả hai ca, kể cả xuất máng thử, exit 0.
.venv dùng chung, PythonSlicer và Slicer in ivn.__file__ = /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-27/ivn/__init__.py.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD" python -m pytest -q -n 1 slicer/ImplantVN/tests/test_v2_27_reg_dragger_p2v_ui.py slicer/ImplantVN/tests/test_reg_step.py tests/test_v2_23_reg_p2v.py tests/test_v2_06_*.py tests/test_audit_v217.py → 160 passed, 1 skipped in 23.74s.
PythonSlicer 3.9.10 + pytest 8.4.2 chạy nhóm V2-27 và test_vtk_cbct_surface_preserves_ijk_to_lps_affine bị bỏ qua trong .venv → 29 passed in 3.38s.
Theo phạm vi sửa audit, không chạy lại toàn bộ repo. Lỗi nền test_vns_autoplan_cancelled_on_step_change_and_pose_drag đã tái hiện trên main 33f47b3 và tách sang V2-28.
scripts/check_portability.py OK 0 vi phạm, cả mặc định và 3 tệp Python đã sửa. scripts/check_wp_gate.py --wp V2-27 --base main OK.
Không nới G1–G3, giữ ESTIMATED và requires_doctor_confirmation=True. Cần Lead kiểm chéo và xác nhận trên Windows, chưa nghiệm thu lâm sàng.
