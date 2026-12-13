# A11-36 · M1–M4 trên team/AUDIT-34 e17c181 · Chờ kiểm chéo độc lập và Lead
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/findings/R_G2_crown_bottom_L3.md, x/tech/functions.sqlite BSP_CAD.dll!0x180cac380, 0x180cb0fb0, 0x1800fcd60, 0x180106b10, 0x180108510, x/tools/output/inventory/unique_binaries.csv, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml và 01_Original_Archive-004.7z → BlueSkyPlan/BlueSkyPlan4/wizard.xml (Position Crowns).
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/DentCraft/crates/dentcraft-design/src/{margin,crown,contacts}.rs, dentcraft-mesh/src/bvh.rs và /Users/dinhphuhuy/Desktop/implant/opensource/CrownBench/evaluators.py. Không thêm phụ thuộc.
BSR_VS_OSS: Giữ snap, chi phí BSR, mode 0/1/2, bước 0,005 mm và hệ số 0,995. F07 một click dùng độ dốc suy từ TAPERED_WALL của DentCraft trên đĩa tới điểm click. Cắt nhánh theo max_axial_range_mm và thử lại theo dấu gờ đã snap khi vòng đổi dấu sau chia lưới.
M2 khóa tới mẫu cao nhất và các mặt hướng đáy khi thiếu profile. Mẫu thưa giới hạn toàn vỏ theo max_margin_gap_mm. Với profile, theo dõi điểm chiếu gốc bằng tọa độ barycentric để đo trượt, giữ cả kiểm khe và độ dày.
M3 dùng cặp AABB của BVH, kiểm diện tích đồng phẳng bằng trục tách, xác minh mặt đỡ trên toàn bộ hai lưới. Nếu chưa phân định, chỉ kết luận xuyên khi có bằng chứng bên trong, còn lại raise CrownError. Không nới G1–G3.
GENERALIZATION: tests/test_a1136_crown.py 15 passed. Quét thêm 1.080 cặp hộp xoay, tịnh tiến, hoán vị mặt (seed 36), chạm mặt/cạnh/đỉnh, xuyên và hở 1e-7 mm, khớp 1.080/1.080.
Nhiễu 0,02 mm, 3 pose seed 5/17/36, chưa chia cạnh, 9/9 click vai trụ kênh 1/1,5/2 mm và 15/15 click mép nghiêng về vai. Sai lệch lớn nhất 0,172 mm tại điểm snap (seed 36) và 0,070 mm ở nhóm mép nghiêng.
| Phantom | Đáp án giải tích | Đo |
|---|---|---|
| M1 kênh 1–2 mm, kể cả lỗ mở lệch trục, nhiễu 0,02 mm | vai r=5, z=3 | sạch <1e-6 mm, 4 seed khi chia cạnh 0,1 mm sai tối đa 0,071 mm |
| M2 cổ nghiêng 2 mm, dịch nhai 0,1/0,8 mm có và thiếu profile | cổ cố định | 0 mm cả 4 phép thử |
| M2 trượt dọc thành, điểm cách đáy 1/4 chiều cao, đáy dời 0,8 mm | 0,6 mm | 0,6 mm, vượt 0,35 mm |
| M3 cầu nghiêng 57.120 mặt | chạm x/cực, trùng, xuyên 1e-7 mm | False/False/True/True trong 0,014/0,141/0,001/0,011 s |
| M4 mép nhai thấp, độ dốc 0,05/0,10/0,15/0,20 | vòng vai | sai tối đa <1e-12 mm trên phantom gốc |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer 3.9.10, real_lower 320.896 mặt và real_upper 327.552 mặt. ROI 41³ tại cực đại EDT mask răng, marching cubes, windowed sinc, Loop ×2, bản sao phản chiếu tại mặt đỡ nghiêng.
_overlaps sau dựng chỉ mục, theo thứ tự dưới/trên, chạm khít False 0,030/0,050 s (audit >150 s), xuyên 0,005 và 0,008 mm đều True ≤0,043 s. Hai bước mode 1 mất 2,85/2,43 s, dời 0,010 mm.
Mode 0 hai bước, 6 mẫu trong, dời 0,010 mm và 80.770/99.917 đỉnh vùng đáy giữ nguyên. Click trên ROI bị từ chối do lặp đỉnh/thiếu gờ vai liên tục. Hình học có kiểm soát, ESTIMATED, chưa nghiệm thu GUI, Windows hoặc lâm sàng.
Venv chung và PythonSlicer đều import /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/A11-36/ivn/__init__.py.
Sáu tệp yêu cầu pytest -q → 131 passed. Thêm test_a1131_dicom_crown.py và test_a1136_crown.py → 162 passed. Đã gỡ đủ 6 xfail và giữ nguyên assertion của audit.
python scripts/check_portability.py → OK, 0 violations.
python -m pytest -q -n 4 --dist loadfile tests slicer/ImplantVN/tests → 3528 passed, 43 skipped, 54 warnings in 833.68s (0:13:53).
python scripts/check_wp_gate.py --wp A11-36 --base team/AUDIT-34 → OK.
