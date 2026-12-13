# R-18 — Đọc tĩnh Splint và ba bộ xuất điều hướng
Hồ sơ ở docs/research/R-18_splint_exports_deep_l3.md và docs/research/R-18_new_gaps.json, gồm sáu điểm cần kiểm độc lập.
TRACKER_IDS: BSR-WIZARD-BITE-CATALOG BSR-GUIDE-CURVE-DS BSR-REPORT-DRILL BSR-VNS-BITE-UNCLASSIFIED
BSR_READ: /Users/dinhphuhuy/Desktop/blue/ gồm x/kb/exhaust/inspect_db.py, x/tech/functions.sqlite immutable=1, x/tools/output/inventory/unique_binaries.csv và 01_Original_Archive-004.7z. SP 1403b9710/1403cf460/1403d7e30, BP 14077e180/140781c40/140b0ff80, XN 14015f760/1401638e0, NV 140110bc0, MN 140120b60. Sáu SHA-256 khớp inventory.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/ gồm dentistry-implant-planner/worker/rtstruct.py:89–98, Dental-CBCT-Viewer/src/core/dicomLoader.ts:67–82, DentCraft/crates/dentcraft-design/src/axis.rs:114–156.
BSR_VS_OSS: Dùng BSR để xác lập thứ tự nhân và điều kiện ghi trường. OSS giúp đối chiếu affine và undercut, chưa xác nhận frame hãng hoặc lợi thế tốc độ.
GENERALIZATION: A tịnh tiến cho cùng gốc, thêm quay Z 90° cho NV−XN=(−5,−1,0) mm. Kiểm spacing bất đẳng hướng và ba giá trị sát biên cache 0,001. Không đổi G1–G3.
Manifest khớp 10 lô wp=R-18, 184/184 lớp (173 L2, 11 L3) và 169/2.257 FUN (159 L2, 10 L3), gồm 54/54 hàm một bước của ba bộ xuất. Còn 2.088 FUN ngoài đợt đọc.
R-13-03 truy được nguồn A và p, chưa xác lập tương đương CBCT_LPS. R-13-04 xác nhận điều kiện ghi, chưa xác nhận payload hiệu chuẩn. Mẫu R-11..R-15 không lệch hằng.
PYTHONPATH=$PWD, import ivn → /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/R-18/ivn/__init__.py
pytest -q -n 4 --dist loadfile tests slicer/ImplantVN/tests → 3431 passed, 43 skipped, 50 warnings in 580.91s (0:09:40).
Chỉ tài liệu và probe tổng hợp. Không sửa runtime hoặc tracker, không chạy ca Slicer. Chờ kiểm chéo độc lập, chưa nghiệm thu lâm sàng.
