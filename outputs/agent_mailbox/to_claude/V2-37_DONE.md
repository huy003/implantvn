# V2-37 · team/V2-37 từ 91b7118 · Chờ kiểm chéo độc lập
Bước 6 có ngăn gập sẵn. Mão vuông, bầu dục, tam giác, răng bên, đối khớp và mẫu mặt trong đều minh họa. Hướng B-L lấy theo bán kính cung IOS tại platform. Khe mô phỏng chỉnh được, không đo khớp cắn thật.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/findings/{R_D_bspcad_L3,R_G2_verification}.md, x/kb/exhaust/shards/R-15_BlueSkyPlan_remaining_L3.jsonl, x/tech/functions.sqlite EXE!0x140bc4840, CAD!0x18027dd50, 0x18027f6f0, 0x180105200, 0x180106b10, 0x180108510, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_ChangeLog.txt, 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/{wizard.xml,CNNRuntime/models/models.xml}.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/DentCraft/crates/{dentcraft-design/src/contacts.rs,dentcraft-anatomy/src/library.rs,dentcraft-mesh/src/smooth.rs}, CrownBench/evaluators.py, Slicer-FSP/Modules/SurgicalGuide/SurgicalGuide.py, dentistry-implant-planner/worker/meshes.py, Dental-CBCT-Viewer/src/core/guideBuilder.ts.
BSR_VS_OSS: D01–D08/D10. Dùng SDF khoảng cách tam giác và FlyingEdges của K17, Taubin + quadric và kiểm patch toàn lưới. Giữ cổ mão bằng ThicknessProfile, analyze_crown_contacts gọi resolve_collisions_bsr, so với khoảng cách pháp tuyến cục bộ DentCraft. Không thêm thư viện, CNN hay tài sản BSR.
GENERALIZATION: Hai pose của tấm phẳng, ba hình thái xoay, lưới hở có mảnh rời, từ chối NaN/Inf, bề dày không dương/quá lớn, mặt cắt nhau, hướng 0, chỉ số sai. G1–G3 và dung sai lõi giữ nguyên. Mẫu in dùng một lỗ thoát để nối hai mặt, kiểm sau xử lý trong CBCT_LPS.
| Synthetic | Giải tích | Đo |
|---|---|---|
| Hộp 10×10×6, thành 1,5, lỗ Ø3 mm | 442,397 mm³ | 442,957 mm³, min lấy mẫu 1,150 mm |
| Hộp 10×10×4, thành 1, lỗ Ø2 mm | 268,858 mm³ | 268,073 mm³, min lấy mẫu 0,767 mm |
| Xuyên đối khớp 0,02 mm | Dịch 4 × 0,005 mm | 0,020 mm, khe 0, cổ cố định |
REAL_CASES: UTF-8 PythonSlicer và Slicer 5.8.1 real_lower / real_upper, ghép IOS → đặt pose → Bước 6. Mỗi ca Euler 2, 1 mảnh, 0 tự giao, 1 vòng Taubin, giảm 5% mặt. Thành danh nghĩa 1,5 mm, min lấy mẫu 1,358 mm cả hai. Ba mẫu mão và kiểm ReviewGraph, dọn khi rời bước, đổi ca, Clear(0).
Slicer real_lower / real_upper có 125126 / 133640 mặt, diện tích 12297,59 / 13154,99 mm², thể tích 9402,55 / 10055,30 mm³. Bỏ 109 / 157 mặt lỗi hoặc rời trước khi chiếu mặt nhai, lấp lẹm và thêm đế. Bước lưới 0,5 mm, min đo từ đỉnh trong tới tam giác ngoài trừ vành thoát. Cảnh báo khi dưới mục tiêu.
Mức ESTIMATED · chỉ nghiên cứu, cần bác sĩ xác nhận. Chưa nghiệm thu trên máy trạm hay lâm sàng. Không tự duyệt.
PYTHONPATH="$PWD" · ivn.__file__ = /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-37/ivn/__init__.py (.venv dùng chung và PythonSlicer). OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1, pytest -q -n 1 đúng 5 file → 102 passed, 1 skipped in 127.11s. Test VTK bỏ qua trong .venv, kiểm MRML trực tiếp trong Slicer.
slicer_l5_widgets_check.py PASS cả hai ca. check_portability 0 lỗi, check_windows_readiness 250 file 0 phát hiện, check_wp_gate.py --wp V2-37 --base main OK.
Đối chiếu thêm · PythonSlicer xoay cả hai IOS theo rotvec (0,15 / 0,27 / 0,91) rad và tịnh tiến, đặt thành 2 mm → min 1,798 mm, Euler 2, 1 mảnh, 0 tự giao cả hai. Widget Slicer thử riêng dịch dọc trục và co M-D, mảng đỉnh float64 và mặt trong MRML khớp chính xác QC.
slicer_chairside_check.py PASS 4 bước (6 click) và 9 bước (7 click) trên cả hai ca, audit chặn S2 khi S1 chưa duyệt, scene close PASS. PythonSlicer kiểm tương đương test VTK roundtrip bị bỏ qua trong .venv đạt. Kiểm độc lập còn chờ Lead.
