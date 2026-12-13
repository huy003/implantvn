# A11-38 · N1–N4 trên team/AUDIT-36 (4301fcf) · Chờ kiểm chéo độc lập
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/findings/R_G_prosthetic_L3.md, x/tech/functions.sqlite BSP_CAD.dll!0x180106b10, 0x180ca7df0, 0x180cac380, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml và 01_Original_Archive-004.7z → BlueSkyPlan/BlueSkyPlan4/wizard.xml (Position Crowns).
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/DentCraft/crates/dentcraft-design/src/{contacts,crown,margin,margin_smooth}.rs (70882f9).
BSR_VS_OSS: Giữ bước BSR 0,005 mm, co 0,995, snap và Dijkstra. Theo DentCraft giữ cổ cố định. Thiếu profile thì ước lượng dải đáy dày min_wall_mm và nối các mặt có thành phần pháp tuyến hướng đáy lớn hơn thành phần ngang. Không dùng trần intaglio làm mốc.
N2 tách điều kiện độ cao vượt snap và độ dốc TAPERED_WALL. Click sát trục đi qua đề xuất chỏm. Với một click, từ chối vòng có H trung bình không dương hoặc lệch cục bộ theo bán kính và chiều cao quá snap so với hai bên cách 0,75 mm dọc vòng (DentCraft PEAK_REACH_MM). Giữ nguyên kiểm G1–G3.
GENERALIZATION: Quét lại 192 ca nhiễu 0,03/0,04 mm của AUDIT-36 (h=0,2/0,35, 8 seed, 3 góc, 2 bộ tham số), 115 vòng sai số <0,3 mm và 77 từ chối, 0 vòng sai. Riêng 0,04 mm h=0,2 từ chối 44/48.
Thêm 192 pose (seed 9–40, xoay và tịnh tiến, 3 mức nhiễu × 2 mật độ), 124 vòng sai số ≤0,279 mm và 68 từ chối. M4 đúng 48/48 phương vị và độ dốc.
| Phantom | Đáp án giải tích | Đo |
|---|---|---|
| N1/N1b trụ, mẫu trần z=7, 5 pose × nhiễu 0/0,002/0,01 mm | bờ dưới cố định, giải tiếp xúc | 0 mm, dời tối đa 0,035/0,035/0,055 mm, không khóa vách 3<z<7 |
| M2 đáy nghiêng 2 mm, ép 0,1/0,8 mm, có/thiếu profile | 0 mm | 0 mm cả 4, thêm 481 đỉnh đáy chia lưới đều bị khóa ở cả 5 pose |
| M1 kênh r=1/2/3/3,8 mm, lệch 0/0,8 mm | bờ vai hoặc vượt giới hạn chiều cao | 32/32 đúng ở 0°/5°, 32/32 từ chối ở 10°/20° |
| N2 vai 1 mm, thành 0,6 mm | r=5, z=3 | sai số <0,002 mm cả hai bộ tham số |
| N3 seed 8 và N4 hố sâu 2,5 mm | bờ vai hoặc lỗi | N3 từ chối lệch cục bộ, N4 preset từ chối vòng lõm, BSR không chia cạnh về vai |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer 3.9.10, real_lower 320896 và real_upper 327552 mặt. ROI mask răng 41³, VTK Loop ×2, bản sao phản chiếu lấn 0,008 mm. N1 theo AUDIT-36 không profile, mỗi ca mode (1,1), 0,010 mm trong 4,6 s.
Theo A11-36 mode (0,0) và (1,1) đều 0,010 mm trên cả hai ca. Dải đáy mode 0 giữ nguyên 1224/570 đỉnh dưới/trên. Đây là bench CAD có kiểm soát, ESTIMATED, chưa nghiệm thu GUI, Windows hay lâm sàng.
Click trên ROI răng nguyên bị từ chối do lặp đỉnh (dưới) hoặc thiếu vòng gờ liên tục (trên). Sai số bờ vai chỉ đo trên phantom.
Venv chung và PythonSlicer import /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/A11-38/ivn/__init__.py. Gỡ 5 xfail, giữ nguyên assertion.
pytest -q tám tệp yêu cầu → 200 passed. Sau khi buộc click sát trục qua nhánh chỏm, chạy lại tám tệp và test_a1131_dicom_crown.py → 216 passed in 64.44s.
python -m pytest -q -n 4 --dist loadfile tests slicer/ImplantVN/tests → 3582 passed, 43 skipped, 54 warnings in 810.02s (0:13:30). Khởi chạy trước chỉnh click sát trục, nhóm 216 kiểm lại sau chỉnh.
python scripts/check_portability.py → OK, 0 violations. python scripts/check_wp_gate.py --wp A11-38 --base team/AUDIT-36 → OK.
