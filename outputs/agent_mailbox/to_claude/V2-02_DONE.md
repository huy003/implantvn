# V2-02 · Sửa sau AUDIT-V202 76d23ca · chờ kiểm chéo độc lập
TRACKER_IDS: R-12-03, R-17-06, R-12-04, R-25-01 và P3-1 AUDIT_A11_39. Giữ M2 mở, bảo toàn tọa độ bờ đáy.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/findings/R_G2_crown_bottom_L3.md, x/tech/functions.sqlite BSP_CAD.dll!18003d3f0,1801726e0,18024b3b0,180108510,180100f40,180049e00,18004ae70→180043ff0,1800577a0. x/tools/output/inventory/unique_binaries.csv (0A36E0CD3BAC), x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml và 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/wizard.xml (Position Crowns).
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/DentCraft/crates/dentcraft-design/src/contacts.rs:491–543, crown.rs:995–1028,1419–1446 và /Users/dinhphuhuy/Desktop/implant/opensource/CrownBench/evaluators.py:75–102.
BSR_VS_OSS: Giữ cờ ID, nửa offset, bước 0,005 mm và hệ số co 0,995. Kiểm mặt phẳng đỡ trên toàn hai lưới. Chỉ dừng chia nhỏ sớm khi độ xuyên đo dương đạt cận trên hộp bao trong sai số số học 10⁻¹² mm.
Ghép theo thứ tự cạnh DentCraft, dùng phân giác tránh gập 31/9. Viền bậc thang phải quấn một vòng và tách theo trục mới thử chiều dài cung. BVH kiểm dải với hai patch và chính dải, kể cả chồng đồng phẳng. Giữ kiểm kín, thể tích, khe 2 chiều và xuyên sau ghép.
Mẫu trên đáy đo tới mặt ngoài và dải. Mẫu trong vật liệu vẫn kiểm đủ biên, mẫu ngoài bị từ chối. Thành chỉ đo tại mẫu, giữ ngưỡng vật liệu và G1–G3.
GENERALIZATION: Tái hiện 8 lỗi với --runxfail. So với team/AUDIT-V202 chỉ bỏ 5 decorator xfail, giữ nguyên assertion và báo cáo. Kiểm đảo toán hạng, nhiều vỏ, góc xoay, hai mật độ viền và bộ fuzz độc lập.
| Phantom | Đáp án | Đo |
|---|---|---|
| Đỉnh–mặt 4 pose và evaluate | 0 mm | 0 mm |
| Đáy nghiêng 0,3 P3-1 | bậc <0,1 mm | 0,09085 mm, giữ assertion |
| Viền đúng thứ tự / lệch cao độ | không tự cắt | 0/397 và 0/213 lưới trả về tự cắt |
| Mão rỗng, trần trước/sau | 1,00/0,99 mm | đúng, 3 pose khác đo 0,99 mm và chặn thiếu thành |
| vtk_boolean và vtk_loop, khối trong vật liệu, hợp/hiệu | 2/3 vỏ, 448/447 mm³ | đúng, khối trong hốc 3/2 vỏ, 456/448 mm³ |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer 3.9.10, IMPLANTVN_DEMO_BUNDLE_DIR, real_lower / real_upper. ROI mask DentalSegmentator 13576/13600 mặt → 12218/12240, χ2. Khoét hốc χ4, dịch 0,010 mm, bờ 0, khe kiểm 0,110 mm.
Contour 36/72 từ mask → 108 mặt χ2, khe hai chiều <4×10⁻¹⁵ mm, thành mẫu 0,59/1,04 mm theo cấu hình bench, xuyên 0. Hàng xóm và đối diện giả. Không có viền bác sĩ.
P2-2 cải thiện một phần. Lát voxel thô real_lower 2/6 ghép được, mỗi dải 240 mặt, đếm độc lập 0 tự cắt. real_upper 0/6. Chặn 5 dải tự cắt, 1 giao patch, 4 sai topology.
P2-4 ROI audit còn 10486/14858 mặt, hai nhãn giả xuyên 0,30 và 0,01 mm đo đúng. measure_mesh_contacts 1,11/5,20 s, evaluate_crown_contacts 2,04/5,72 s. Máy tải thay đổi, chưa kết luận tốc độ tổng quát.
P2-3 làm sạch IOS và P2-5 nối pipeline/UI ngoài phạm vi. Chưa xử lý lỗi VTK native khi cắt ROI giao nhau đã có ở gốc. Chỉ kiểm CAD nội bộ macOS, chưa GUI, Windows hoặc nghiệm thu lâm sàng.
Venv chung và PythonSlicer đều import /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-02/ivn/__init__.py.
pytest -q nhóm crown / mesh_decimate / audit_a1139 / audit_v202 → 369 passed, 1 skipped (VTK trong venv), 0 xfail, 4 warnings (fixture suy biến) in 2710.88s.
Kiểm bổ sung phantom Ti-base của test bị skip bằng PythonSlicer, SDF 435,96246 mm³, vtk_boolean và vtk_loop cùng 436,07544 mm³, lệch 0,026% < 3%.
pytest -q -n 4 --dist loadfile tests slicer/ImplantVN/tests → 3811 passed, 43 skipped, 54 warnings in 4859.56s (1:20:59).
check_portability.py → 0 vi phạm. check_wp_gate.py --wp V2-02 --base main → OK. Chờ kiểm chéo độc lập.
