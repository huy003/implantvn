# R-21 — Đọc sâu P3 và FUN 1-hop (chỉ tài liệu, RESEARCH ONLY)
Hồ sơ: docs/research/R-21_p3_and_hidden_fun_l3.md, docs/research/R-21_new_gaps.json (4 gap). Không sửa ivn/, slicer/, tracker.
TRACKER_IDS: BSR-MESH-REPAIR BSR-COLLISION BSR-GUIDE-CURVE-DS BSR-SLICE-DICOM BSR-WIZARD-BITE-CATALOG
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/tech/functions.sqlite (immutable=1); hằng từ 3 PE trong 01_Original_Archive-004.7z, SHA-256 khớp x/tools/output/inventory/unique_binaries.csv. CAD 1801b7a50/18027e490/18027f1e0/180169670/1800fcd60, SP 1400dee50/1403826d0, BP 140d477b0/1402f15f0.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/ DentCraft/crates/dentcraft-mesh/src/path.rs:177-206; dentistry-implant-planner/worker/meshes.py:68-90. Chỉ hai tệp này được đọc thân; phần còn lại chỉ grep.
BSR_VS_OSS: Với làm mượt đường trên mặt, BSR (HC đẩy ngược) co ít hơn về giải tích so với Gauss thuần; DentCraft 1-2-1 dùng nhân khác nên chưa so ngang. Đề xuất sàn BSR dạng Jacobi, cần benchmark margin thật.
GENERALIZATION: probe tổng hợp đường tròn n=40/80/200 khớp R'=R(1-(1-k)^2) và 1-2-1. Không đổi code.
ĐỘ PHỦ (chưa vét hết): 1-hop 91/1561 (đủ 15/15 hàm >=2500B, 6 kernel Eigen đọc lướt); P3 35 lớp/1660 mục, 0 mục function. Còn ~1470 hàm 1-hop, 383 lớp, 1242 function chưa đọc; codec gdcm/zlib chưa kiểm mẫu.
Manifest wp=R-21: 152 khóa (132 L2, 20 L3), mark-batch. Khóa đã L3 của R-G2-verify/R-12 không bị ghi đè.
Kết quả chính: HCSmoothPoints (chưa có trong docs), cảnh báo lệch catalog scanbody, chọn đỉnh cho cọ. xDistanceMap/đáy mão là xác nhận lại K23.
Lưu ý: BSR đẩy ngược HC ghi tại chỗ đa luồng (suy từ mã, chưa chạy) — không chép.
PYTEST: import ivn trỏ worktree R-21; pytest -n 4 (tests + slicer/ImplantVN/tests): 3431 passed, 43 skipped (484 s).
Chờ kiểm chéo độc lập; chưa nghiệm thu lâm sàng.
