# R-22 — Đọc tiếp P3 và FUN 1-hop (chỉ tài liệu, RESEARCH ONLY)
Hồ sơ: docs/research/R-22_p3_and_fun_part2.md, docs/research/R-22_new_gaps.json (3 gap). Không sửa ivn/, slicer/, tracker.
TRACKER_IDS: BSR-MESH-REPAIR BSR-COLLISION BSR-GUIDE-CURVE-DS BSR-SLICE-DICOM BSR-WIZARD-BITE-CATALOG
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/tech/functions.sqlite (immutable=1); hằng từ 3 PE trong 01_Original_Archive-004.7z. SP 1405eb1c0/1405ea290/1405eac20/1405ebc90/1403ee000, BP 14065a650/140eda990, CAD 1801a5480/1801ca470.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/ DentCraft/crates/dentcraft-design/src/inner.rs:325-353, contacts.rs:150-197; Dental-CBCT-Viewer/src/core/archCurve.ts:1-36. Phần còn lại chỉ grep.
BSR_VS_OSS: Dexel BSR giữ đủ khoảng hai phía, DentCraft chỉ bao trên nhưng cầu đúng và có bước sửa; ivn dùng SDF. Sàn BSR nên làm backend đối chiếu rồi đo trên ca thật. Catmull-Rom: ivn/pano.py chính xác hơn, giữ.
ĐỘ PHỦ (CHƯA vét hết): P3 lớp 134/383; P3 hàm 9/1242; 1-hop 85/1470 (1000-2499B: 79/677). Còn 863 hàm 1-hop không có khóa, 522 chỉ [L1] cũ, 249 lớp chỉ [L1] cũ.
Manifest wp=R-22: 273 khóa (244 L2, 29 L3) qua mark-batch; có lô vượt 30-50 mục. Không chạm khóa R-19/20/21.
Kết quả chính: công thức SE ellipsoid + hợp khoảng bucket của Splint; trừ hàm đối kháng 1403ee000; cọ cos²; CAvg7 là nhân tam giác.
Không chạy pytest (WP thuần tài liệu, theo đề bài). Chỉ check_wp_gate và check_portability. Chưa chạy binary BSR; chờ kiểm chéo độc lập.
