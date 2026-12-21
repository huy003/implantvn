# XF-03 — Dò giới hạn sống hàm, gỡ phân loại mật độ (vòng 17)
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/findings/DEEP-B12A_verify.md §9, x/tech/functions.sqlite (metadata BP!141453bf0, BP!1414532a0), x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml, 01_Original_Archive-004.7z (danh mục wizard.xml, models.xml). Công thức từ DEEP-B12A_dossier §9, verified_L3.json và DEEP-B12A/.team/inputs/pseudocode_L3/functions.txt.
OSS_READ: ~/Desktop/implant/opensource/dentistry-implant-planner/dentistry/ridge.py và ~/Desktop/implant/opensource/Dental-CBCT-Viewer/src/core/boneQuality.ts.
BSR_VS_OSS: Giữ quét vòng, cực đại cột có dấu và hiệu 5 cặp BP!141452f50/141a08df0/141a08ea0/141453bf0. Ngưỡng tương đối theo vòng bất biến gain, không cần mốc khí như ridge.py. Loại phân lớp theo GV của Viewer (F06).
GENERALIZATION: Phantom nghiêng 0/30/90/121/165°, hai hàm, 3 phép xoay SE(3) + dịch 1000 mm, spacing 0.2×0.3×0.5, gain 0.5–2, cột âm cùng tổng, ngưỡng bằng, nối vòng, nhóm cuối, FOV, sai affine mask, trụ phẳng, sống hẹp. Không đổi G1–G3 / ReviewGraph.
P0: Theo BP!141455ef0/141453bf0 (DEEP-B12A §9) và BP!1414368c0/14144d600/14144dc00 (DEEP-B6A §12b–13), sửa nhãn đảo trong XFER_PLAN. 0/lower hướng −Z, 1/upper +Z trong LPS. Chiếu hướng chóp lên pháp tuyến lát, truyền apical_dir_lps khi xoay giải phẫu. Hướng vuông góc trả None.
P1: BP!1414532a0 loại giao trùng tại khuyết một mẫu. BP!141453bf0 bỏ vectơ suy biến, theo dõi tuần hoàn cả bốn khe và giữ đầu dải đỉnh bằng nhau qua 0°. Probe 360 góc × (−2°, 0°, 2°) sai tối đa 1°, dịch 4° bị loại 360/360 theo 0.05 rad. Phantom bán không gian cả hai hàm đảo i,k và xoay 135°.
P2: Từ chối bool ở cờ và cường độ, chấp nhận mask bool riêng. Quét vòng và tia theo min(sx,sy) để không bỏ voxel. Đảo bước 0.2 × 0.6 mm, hướng 0°/90° đều đo −4.2 và 4.0 mm cho giới hạn ±4 mm.
| Góc pháp tuyến / giới hạn giải tích (mm) | Đo được (bước 0.25 mm) |
|---|---|
| 0° / ±4 | 0° / −4.25, 4.00 |
| 30° / ±4 | 29.745° / −4.25, 3.50 |
| 90° / ±4 | 90° / −4.25, 4.00 |
Khác BSR: dùng mm từng trục, kiểm FOV, dự phòng cần cặp vòng ổn định, dây qua góc 0, giữ nhóm cuối, loại đuôi gradient giả (phantom rộng 4 mm), chiếu vô hướng tránh chia vy, thiếu biên trả None. Trục chưa định dấu giải phẫu.
REAL_CASES: Slicer trên Mac --no-main-window --python-script, LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1. Ở 3 mm dưới mào, real_lower lệch 47.14°, width_profile 11.15 → 9.55 mm, dịch 0 → 1.70 mm. real_upper lệch 19.12°, 11.25 → 10.05 mm, dịch −2.25 → −4.025 mm.
So trục hướng tâm find_arch_site với trục từ mask sau khi chiếu cả hai vuông góc trục implant. Dịch tham chiếu từ bone_wall_profile, dịch dự đoán từ trung bình hai giới hạn, cùng quy ước dấu. Đã chạy cả mask và mức xám ở 1/3/5/8 mm.
Ở 1 mm real_upper mask có hướng, width_profile theo hướng này 0.8 mm. Ở 5/8 mm real_lower width_profile trả None, real_upper dò bằng mask trả None. Không dùng phép chiếu thay bề rộng an toàn.
P2 UI: Sửa tối thiểu ai_studio_panel.py ngoài danh sách vì đổi mã UNVERIFIED sẽ báo sai về hiệu chuẩn. AIStudioPanel.run_bone_profile với mask hai ca trong Slicer, thử cả hai trạng thái cờ, đủ mẫu hiển thị ESTIMATED · CHƯA PHÂN LOẠI khi bật cờ. Đây chỉ là kiểm thử hiển thị.
Preset kỹ thuật bsr_observed tách mục literature theo LIT_THRESHOLDS #1, #6. IAN/chóp 2 mm, vách má/lưỡi 1.5/1 mm, thước đối xứng giữ 1.5 mỗi bên. F06 #11 bỏ phân lớp dù bật cờ hiệu chuẩn.
Ngoài phạm vi chính: sửa kỳ vọng D1–D4 trái F06 và truyền tham số CT tường minh trong test_s3_ai_7_bone_site_analyzer, test_cluster_f_ai_implant_pipeline, test_s3_ux_2_ai_studio_panel. Không sửa contract.
Mức kiểm chứng: synthetic + bench module Slicer hai ca mẫu, chưa nghiệm thu Windows/lâm sàng. XF-05/06/15 nối planner và UI. Chờ Lead kiểm chéo.
PYTEST: PYTHONUTF8=1 .venv chung, import ivn → /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/XF-03/ivn/__init__.py. -q -n 2 -p no:cacheprovider. 181 passed in 59.81s (5 module, gồm 29 XF-03).
Toàn repo đang chạy -q -n 2 -p no:cacheprovider --tb=no --disable-warnings.
