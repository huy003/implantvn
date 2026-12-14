# A11-41 sau AUDIT-41 (ef41752) · team/A11-41 · Chờ kiểm chéo độc lập
P1 · Một lõi chứa hạt phải chiếm ≥5% tổng khí liên thông 6 hướng. Hạt sát vách chỉ được tới một lõi. Mỗi vùng cửa biên cần chứa một khối khí liền rộng hơn cổ trên cả ba trục. Chặn khi thiếu bằng chứng.
P2a/b · floor sau bù sai số tương đối 1e-12. max_outlet_width_mm=1 và min_chamber_core_fraction=0,05 có nguồn ivn_synthetic_check, cần bác sĩ xác nhận.
P2c · Ngoài mặt nạ luôn bỏ cả hai cận RBH. GV trên trung điểm hai ngưỡng và dưới ngưỡng xương → nhắc kiểm tra xương xốp. GV thấp hơn hoặc bằng trung điểm → cảnh báo khoảng rỗng. Ngoài ROI → nhắc mở rộng. Giữ cảnh báo khảo sát ổ nhổ độc lập.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K5_sinus_graft_bone_dossier.md §S6, x/tech/functions.sqlite BlueSkyPlan.exe!0x141439020, 0x14144e590, 0x1406d5470, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_{wizard,CNNRuntime_models_models}.xml và 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/{wizard.xml,CNNRuntime/models/models.xml}.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/dentistry-implant-planner/dentistry/quality.py:208–221 (thành phần ≥5% khối lớn nhất), ridge.py:97–135 (mốc GV tương đối).
BSR_VS_OSS: H03/K5 không cho ngưỡng cổ hoặc khoảng rỗng. Dùng ý tưởng lọc theo tỷ lệ OSS, lấy mẫu số lớn hơn là toàn vùng khí để loại mảnh vụn. Trung điểm GV chỉ chọn lời cảnh báo, không thay mặt nạ hoặc phép đo K11.
GENERALIZATION: 576/576 tổ hợp 6 hướng, 6 lưới, cổ/hầm, hai bề rộng, lệch/tâm, hạt vách/tâm. 450 ống xiên ngẫu nhiên → 402 chặn, 48 không thông biên, 0 WARN. 54/54 ổ rộng. Giữ B2, G1–G3, K11h.
| Phantom | Đáp án giải tích | Đo được |
|---|---|---|
| Cổ 5 voxel × 0,20000000000000107 mm, rồi 0,20000000298 mm | WARN rồi chặn | WARN rồi chặn |
| Xoang cắt rộng + 6 voxel nhiễu, thành nhám 10%, ống xiên không có buồng thứ hai | Chặn nâng | 0 WARN trên các probe AUDIT-41 |
| Ổ bán kính 3 mm sâu 3 / 3,5 mm, sàn tại 5,25 mm | RBH tham khảo 2,5 / 2 mm | 2,5 / 2 mm, cả hai cận UNKNOWN |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer run_sinus_step bật/tắt khớp 60/60 real_lower, 105/105 real_upper. 105/165 ngoài ROI. Không có cận RBH. Mô phỏng 0 / 4 lượt, cả 4 ở hốc kín 212.
real_lower tại +2 mm có 5/5 điểm trong ROI là khí ≤ −400 GV, vẫn cảnh báo. real_upper tại +2 mm có 4/12 điểm GV trung gian được nhắc kiểm tra xương xốp.
real_upper 263/467/421 → 0 WARN trong 279/200/233 lượt. Lõi trong lớn nhất 206/5809, 9/3634, 14/2115 voxel, đều dưới 5%. Hai hạt ở hốc 263 cần dời vào trong.
PYTHONPATH=$PWD:$PWD/slicer/ImplantVN · .venv chung và PythonSlicer 3.9.10 import ivn → /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/A11-41/ivn/__init__.py
AUDIT-40/41 → 223 passed. Từ bản audit chỉ gỡ 5 decorator xfail (7 ca), giữ nguyên báo cáo, logic và assertion.
pytest -q 19 tệp sinus/graft/RBH/K11/audit → .venv 980 passed, 18 skipped (131,61 s), PythonSlicer 980 passed, 18 skipped (261,65 s). pytest 8.4.2 cho Python 3.9 đặt tạm ngoài repo.
Slicer 5.8.1 Qt/MRML scripts/slicer_e2e_real_chain.py PASS real_lower (STL 14556 mặt, PDF 23823 byte) và real_upper (17868 mặt, 23656 byte). Luồng này không chạy bước xoang.
Giới hạn lưới của AUDIT-41 còn áp dụng. Cổ tròn xiên 1,4 mm trên lưới 0,5 mm vẫn cho WARN 57/60 khi có buồng thứ hai, còn cổ 1,8 mm chặn 60/60. Mô phỏng chỉ ESTIMATED.
Mở rộng 51 tệp .venv 1844 passed, 18 skipped, 1 xfailed. PythonSlicer 1807 passed, 19 skipped, 1 xfailed, 21 lỗi môi trường UI/PDF/CLI → chạy lại đúng 21 bài headless với matplotlib tạm và Git macOS, 21 passed.
pytest -q -n 4 --dist loadfile tests slicer/ImplantVN/tests → 4082 passed, 43 skipped, 1 xfailed (P3 AUDIT-39), 54 warnings in 699.92s.
python scripts/check_portability.py và quét riêng các tệp Python thay đổi → 0 vi phạm. python scripts/check_wp_gate.py --wp A11-41 --base main → OK.
Kiểm kỹ thuật trên macOS với pose giả định. Chưa kiểm Windows, chưa nghiệm thu lâm sàng.
