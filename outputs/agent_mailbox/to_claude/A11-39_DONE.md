# A11-39 · P1 và P2 từ team/AUDIT-38 (67a76b1) · Chờ AUDIT-39
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/findings/R_G_prosthetic_L3.md, x/tech/functions.sqlite BSP_CAD.dll!0x180106b10, 0x180108510, 0x180cac380, 0x180cb0fb0, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml và 01_Original_Archive-004.7z → BlueSkyPlan/BlueSkyPlan4/wizard.xml (Position Crowns).
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/DentCraft/crates/dentcraft-design/src/{contacts,crown,margin,margin_smooth}.rs và CrownBench/evaluators.py (evaluate_margin).
BSR_VS_OSS: Giữ bước BSR 0,005 mm, co 0,995, Meyer, snap và Dijkstra. DentCraft dùng viền tường minh, CrownBench không báo số khi thiếu viền. IVN yêu cầu profile nếu mặt đáy không xác định hoặc có mảng đáy rời khỏi dải cổ.
P1 Khi ước lượng, khóa đến đỉnh cao nhất của đáy, kiểm cả dải và mọi mặt hướng xuống kể cả mép vát mỗi bước theo max_margin_gap_mm. Mẫu thưa dùng cận trên toàn mặt. Vách nhiễu có thể làm cận trên lớn hơn độ dịch viền thật.
P2 Giữ tầm 0,75 mm của DentCraft. Khi vượt snap chỉ nhận nếu mọi đỉnh vòng có độ cong dương cao hơn toàn bộ láng giềng ngoài vòng ở 1-ring. Không đổi G1–G3, ngưỡng snap, giới hạn dịch hoặc sàn bề dày.
GENERALIZATION: Ba tư thế (gốc, xoay và tịnh tiến seed 34, 71). Preset N3 36 ca nhiễu xoay lẻ và N4 24 ca hố sâu đều trả vòng đúng giới hạn hoặc từ chối.
| Phantom | Đáp án giải tích / yêu cầu | Đo |
|---|---|---|
| Mép vát nghiêng 5 ca và gai đáy 1,2 mm | Cố định hoặc từ chối | 6/6 CrownError yêu cầu profile |
| Trụ sạch, tiếp xúc bên | Cổ đứng yên | 0 mm, vách dịch tối đa 0,035 mm |
| Trụ nhiễu 0,002 mm | 7 bước × 0,005 mm, kiểm trần | Báo 0,035 mm khi trần 0,04 mm, chặn tại 0,03 và 0 mm |
| Superellipse mũ 10 và bậc 0,6 mm | Khoảng cách tới vòng mẫu <0,3 mm | Tối đa 0,01391 và 0,03111 mm qua cả ba tư thế |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer, real_lower và real_upper, theo AUDIT_A11_38 dòng 20. Cắt dốc 0,3 và 0,8, soi gương lấn 0,008 mm hai phía. 8/8 CrownError yêu cầu profile trước khi dịch, không trả số 0 giả. Mặt cắt nhân tạo trên mask, chưa có viền bác sĩ.
Venv chung và PythonSlicer import ivn từ /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/A11-39/ivn/__init__.py.
pytest -q -n 4 --dist worksteal trên 9 tệp được giao → 296 passed in 37.87s, gồm 8 probe bỏ xfail. check_portability.py → 0 vi phạm.
Chưa chạy toàn bộ suite, GUI, Windows hay nghiệm thu lâm sàng. Chờ kiểm chéo độc lập.
