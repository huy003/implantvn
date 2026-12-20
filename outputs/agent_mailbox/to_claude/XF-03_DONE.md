# XF-03 — Dò giới hạn sống hàm, gỡ phân loại mật độ
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/findings/DEEP-B12A_verify.md §9, x/tech/functions.sqlite (metadata BP!141453bf0, BP!1414532a0), x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml, 01_Original_Archive-004.7z (danh mục wizard.xml, models.xml). Công thức từ DEEP-B12A_dossier §9, verified_L3.json và DEEP-B12A/.team/inputs/pseudocode_L3/functions.txt.
OSS_READ: ~/Desktop/implant/opensource/dentistry-implant-planner/dentistry/ridge.py và ~/Desktop/implant/opensource/Dental-CBCT-Viewer/src/core/boneQuality.ts.
BSR_VS_OSS: Giữ quét vòng, cực đại cột có dấu và hiệu 5 cặp BP!141452f50/141a08df0/141a08ea0/141453bf0. Ngưỡng tương đối theo vòng bất biến gain, không cần mốc khí như ridge.py. Loại phân lớp theo GV của Viewer (F06).
GENERALIZATION: Phantom nghiêng 0/30/90/121/165°, hai hàm, 3 phép xoay SE(3) + dịch 1000 mm, spacing 0.2×0.3×0.5, gain 0.5–2, cột âm cùng tổng, ngưỡng bằng, nối vòng, nhóm cuối, FOV, sai affine mask, trụ phẳng, sống hẹp. Không đổi G1–G3 / ReviewGraph.
| Góc pháp tuyến / giới hạn giải tích (mm) | Đo được (bước 0.25 mm) |
|---|---|
| 0° / ±4 | 0° / −4.25, 4.00 |
| 30° / ±4 | 29.745° / −4.25, 3.50 |
| 90° / ±4 | 90° / −4.25, 4.00 |
Khác BSR: dùng mm từng trục, kiểm FOV, dự phòng cần cặp vòng ổn định, dây qua góc 0, giữ nhóm cuối, loại đuôi gradient giả (phantom rộng 4 mm), chiếu vô hướng tránh chia vy, thiếu biên trả None. Trục chưa định dấu giải phẫu.
REAL_CASES: Slicer trên Mac --no-main-window --python-script, LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1. Ở 3 mm dưới mào, real_lower lệch 38.53°, width_profile 11.15 → 9.00 mm, dịch 0 → −0.10 mm. real_upper lệch 55.53°, 11.25 → 12.90 mm, dịch −2.25 → −4.55 mm.
So trục hướng tâm find_arch_site với trục mask chiếu vuông góc trục implant. width_profile nhận hướng từ ngoài. Dịch tham chiếu từ bone_wall_profile, dịch dự đoán từ trung bình hai giới hạn, cùng quy ước dấu.
Ở 1 mm real_upper mask trả None. Ở 5/8 mm real_lower có hướng từ cực đại cột nhưng width_profile trả None. Không dùng phép chiếu thay bề rộng an toàn.
Preset kỹ thuật bsr_observed tách mục literature theo LIT_THRESHOLDS #1, #6. IAN/chóp 2 mm, vách má/lưỡi 1.5/1 mm, thước đối xứng giữ 1.5 mỗi bên. F06 #11 bỏ phân lớp dù bật cờ hiệu chuẩn.
Ngoài phạm vi chính: sửa kỳ vọng D1–D4 trái F06 và truyền tham số CT tường minh trong test_s3_ai_7_bone_site_analyzer, test_cluster_f_ai_implant_pipeline, test_s3_ux_2_ai_studio_panel. Không sửa contract.
Mức kiểm chứng: synthetic + bench module Slicer hai ca mẫu, chưa nghiệm thu Windows/lâm sàng. XF-05/06/15 nối planner và UI. Chờ Lead kiểm chéo.
PYTEST: PYTHONUTF8=1 .venv chung, import ivn → /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/XF-03/ivn/__init__.py. -q -n 2 -p no:cacheprovider. XF-03 18 passed. Ba module trực tiếp 140 passed.
Nhóm mở rộng 737 passed, 1 failed. Cùng lỗi trước sửa (163 passed, 1 failed) test_s3_wire_3_measure_3d_tools_ui.py:506 do except/pass trong reslice_measure_panel.py:1488. Chưa chạy toàn repo.
