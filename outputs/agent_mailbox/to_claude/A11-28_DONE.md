# A11-28 · Chờ Lead và kiểm chéo độc lập
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/findings/R_B_registration_safety_L3.md, x/tech/functions.sqlite BlueSkyPlan.exe!0x1402ca560 → 0x1402cc1a0 và 0x140b2eb30 → 0x141a2b620, x/tools/output/BlueSkyPlan_Anatomy/report.json, 01_Original_Archive-004.7z (ChangeLog.txt, wizard.xml, CNNRuntime/models/models.xml). Matrix B04, H03, H04 và R-08 §1.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/SlicerAutomatedDentalTools/AREG_IOSCBCT/AREG_IOSCBCT.py @ceebe4e (92–102,347–362,847–966,994–998), /Users/dinhphuhuy/Desktop/implant/opensource/dentistry-implant-planner/dentistry/{plan_safety.py,plan_metrics.py,ridge.py} @4934dc0.
BSR_VS_OSS: BSR dùng trung bình hint theo thang CT và khoảng cách tới đoạn ống. R-10 bổ sung chốt từng cặp AREG trên mức xám thích nghi IVN và mask hai hàm, giữ ICP và ngưỡng drift. Không dùng hằng HU hoặc prior p95 của tập OSS. Kiểm đủ đoạn đứt theo bên, kể cả khi chỉ một phần giao cửa sổ.
GENERALIZATION: Affine xoay, spacing dị hướng, đổi thang xám, hai pose, LOO, eval ngoài ảnh, hai chiều cung × hai bên, 6 mặt FOV × 2 mask và crop batch. Không đổi G1–G3.
| Phantom | Giải tích | Đo được |
|---|---:|---:|
| Dịch ±1,25 mm, drift | 1,25 | 1,25 mm, từ chối |
| Seed (0,3 / 0,4 / 0) sau LOO, ΔRMS | −0,5 | −0,5 mm |
| 2 mốc eval, lệch 0 và 5 mm | 5/√2 | 3,535534 mm |
| Slab 7 mm, trừ 0,25 và 0,46 | 6,29 | 6,29 mm hiển thị, cận K11 UNKNOWN |
| K7, 5 − cận voxel − cận lấy mẫu − 0,71 | 2,486762572 | 2,486762572 mm |
| Đứt 6/7 mẫu × 0,5 mm, giới hạn thử 3 | 3/3,5 | 3 mm / lỗi |
K11 trả None cho cả hai cận nếu mask xương hoặc xoang chạm biên, giữ số hiển thị UNKNOWN. Thiếu volume chỉ có QC hình học, thiếu nhãn hai hàm chỉ kiểm được cường độ.
K7 đơn và batch từ chối khoảng hở với xoang cắt cụt. Vẫn ghi collision khi có tâm voxel nằm trong implant. Giữ test phản chiếu cũ với hai mốc mô mềm bị từ chối và kiểm lại trên 4 mốc men đồng phẳng.
inward_p95_mm cần hiệu chuẩn riêng. CanalContinuity cần mẫu bên theo cung trước nội suy và ngưỡng tường minh. Không sửa safety_link, thuật toán tự động không dùng landmark, UI hay contract.
REAL_CASES: UTF-8 real_lower / real_upper, scripts/slicer_auto_reg_check.py bằng Slicer GUI (PythonSlicer thiếu slicer.util), cùng phiên ESTIMATED pca_yaw, RMS 0,3753 / 0,3870 mm, 36,48 / 430,12 s khi máy đang chạy test. Chạy riêng upper 30,03 s, cùng RMS.
PythonSlicer kiểm 24 mốc mask đích + 8 đối diện + 1 ngoài ảnh mỗi ca. real_lower 19 đúng hàm / 8 đối diện / 5 kim loại / 1 ngoài, real_upper 23 / 7 / 2 / 1. Đây là phân loại kỹ thuật trên mask draft_ai.
Hai bundle thiếu nhãn xoang, từ chối RBH. ROI giữa ảnh với preset thử có xương và khí, tia +z không gặp xương ở real_lower và bắt đầu trong khí ở real_upper. Không suy ra RBH lâm sàng.
PythonSlicer VTK → fixed QC, điểm dò từ pose auto. Lượt đầu dừng khi kiểm phản chiếu, U đầy đủ ~440 GB trên 234459 đỉnh. SVD rút gọn giữ 3 hướng phải, chạy lại hết 2 ca (45,71 / 16,79 s).
real_lower / real_upper giữ 10 mốc, loại ID 11 ngoài FOV, ΔRMS +0,02928 / +0,05976 mm. QC_FAILED do thiếu số răng tham chiếu, độ phủ và phân tán dịch chuyển, upper còn trượt TRE. Không tự duyệt.
Python chung ../../implantvn/.venv/bin/python → /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/A11-28/ivn/__init__.py.
pytest -q -n 8 --dist loadfile tests slicer/ImplantVN/tests → 3285 passed, 41 skipped, 7 xfailed, 44 warnings in 469.64s (khởi chạy trước thay đổi SVD).
Sau SVD, pytest -q bộ yêu cầu → 361 passed, 44 warnings in 131.57s. Kiểm thêm phản chiếu/kim loại/reg_step → 39 passed, 1 skipped. check_portability.py và check_wp_gate.py --wp A11-28 OK.
Chưa xác nhận máy trạm Windows, chưa nghiệm thu lâm sàng. Không dùng điều trị.
