# A11-28 · Sửa AUDIT-2728, chờ Lead và kiểm chéo độc lập
BSR_READ: /Users/dinhphuhuy/Desktop/blue/ gồm x/kb/K5_sinus_graft_bone_dossier.md, x/kb/findings/R_B_registration_safety_L3.md, x/tech/functions.sqlite BlueSkyPlan.exe!0x1402ca560 → 0x1402cc1a0 và 0x140b2eb30 → 0x141a2b620, x/tools/output/BlueSkyPlan_Anatomy/{report.json,snippets/texts/BlueSkyPlan4_wizard.xml}, 01_Original_Archive-004.7z (ChangeLog.txt, wizard.xml, CNNRuntime/models/models.xml).
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/ gồm SlicerAutomatedDentalTools/AREG_IOSCBCT/AREG_IOSCBCT.py, dentistry-implant-planner/dentistry/{plan_safety.py,plan_metrics.py,ridge.py}, Dental-CBCT-Viewer/src/core/registration.ts.
BSR_VS_OSS: BSR B04 đo cường độ, B10 đo khoảng cách ống, H03 thiếu công thức RBH. Giữ K11 và kiểm tia tại chỗ, áp dụng cảnh báo nhãn xoang cắt cụt từ ridge.py. Giữ ICP IVN và lọc men từng cặp theo AREG với mức xám thích nghi.
GENERALIZATION: B1 với 3 phép xoay (lệch < 1e-9 mm), 6 mặt × 2 mask, biên ngay trên tia, crop batch, đảo chiều cung và bên, spacing dị hướng, affine xoay, hai pose, LOO và IOS một răng. Giữ G1–G3 cùng ngân sách sai số.
B1 giữ truncated_bone và danh sách mặt trong provenance. Xoang cắt cụt chặn chứng nhận, phần nhô và chiều cao trục. K7 vẫn phát hiện va chạm.
A1 OPEN · CanalContinuity và inward_p95_mm là opt-in, chưa nối UI/pipeline. Cần mẫu theo bên trước nội suy, giới hạn tường minh và p95 đã hiệu chuẩn.
A2 cho phép sai số nhân đúng một ULP của giới hạn dương. A3 trả QC_FAILED kèm tên cổng, RMS tại pose chỉ tính các cặp giữ lại, không tạo ΔRMS khi chưa chạy ICP.
| Phantom | Giải tích | Đo được |
|---|---:|---:|
| B1 xương chạm FOV cách 12 mm, RBH / phần nhô | 7 / 3,5 mm | 7 / 3,5 mm, cận K11h UNKNOWN do ô hỗn hợp |
| B1 xoang chạm FOV, phần nhô | None | None |
| A2 mất 3 / 4 mẫu × 0,1 mm, giới hạn 0,3 | đạt / từ chối | đạt / từ chối, giảm giới hạn 1e-12 cũng từ chối 3 mẫu |
| A3 4 cặp đúng và mốc ngoài ảnh bị loại | RMS 0 mm | 0 ± 1e-9 mm, QC_FAILED khi thiếu răng hoặc độ trải |
| K7, 5 − cận voxel − cận lấy mẫu − 0,71 | 2,486762572 | 2,486762572 mm |
| Dịch ±1,25 mm, drift | 1,25 | 1,25 mm, từ chối |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1, Slicer GUI 5.8.1 scripts/slicer_auto_reg_check.py, real_lower / real_upper đều ESTIMATED pca_yaw, RMS bề mặt 0,3753 / 0,3870 mm, mở ca 58,31 / 34,29 s.
PythonSlicer 3.9.10 với VTK, 12 cặp dò từ pose auto mỗi ca, cố ý đặt reference_tooth_count=1. Cả hai QC_FAILED có reference_tooth_count và không có landmark_pairs.
Cả hai bundle thiếu nhãn xoang, maxilla_skull chạm k_min và k_max, real_lower chạm thêm i_min và i_max. B1 đo phần nhô bằng phantom, chưa xác nhận RBH trên ca mẫu.
Python chung ../../implantvn/.venv/bin/python → /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/A11-28/ivn/__init__.py.
AUDIT-2728/tests/test_audit_a1127_28.py trên A11-28, --runxfail cho B1/A2/A3 và kiểm tra liên quan → 11 passed. A1 chạy riêng → 1 xfailed như dự kiến. Không sửa probe độc lập.
tests/test_a1128_safety_hardening.py → 33 passed. pytest -q -n 6 --dist loadfile tests slicer/ImplantVN/tests → 3291 passed, 41 skipped, 7 xfailed, 44 warnings in 399.61s.
check_portability.py và check_wp_gate.py --wp A11-28 --base main → OK. Chưa xác nhận Windows hay nghiệm thu lâm sàng. Không dùng điều trị.
