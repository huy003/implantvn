# V2-02 · Sửa sau AUDIT-V202R 2edfbdf · chờ kiểm chéo độc lập
TRACKER_IDS: R-12-03, R-17-06, R-12-04, R-25-01 và P3-1 AUDIT_A11_39. Giữ nguyên tọa độ bờ đáy, M2 vẫn chờ tích hợp.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/findings/R_G2_crown_bottom_L3.md §7–8, x/tech/functions.sqlite BSP_CAD.dll!18003d3f0,1801726e0,18024b3b0,180106b10,180108510,1800577a0,180180f60. x/tools/output/inventory/unique_binaries.csv (0A36E0CD3BAC), x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml và 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/BSP_CAD.dll (ComputeContacts, btGjkCollisionDescription).
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/DentCraft/crates/dentcraft-design/src/contacts.rs:62–100,242–274, dentcraft-mesh/src/topology.rs:45–89 và /Users/dinhphuhuy/Desktop/implant/opensource/CrownBench/evaluators.py:75–102.
BSR_VS_OSS: Giữ cờ ID, nửa offset và vòng sửa BSR. Dấu theo pháp tuyến gần nhất của DentCraft có thể bỏ sót chạm giữa hai cạnh. Sau trục mặt, thử tích có hướng từ tối đa 32 cặp tam giác BVH × 9 cặp cạnh. Lọc cạnh suy biến, chuẩn hóa, kiểm hai chiều trên toàn lưới.
vtk_loop có thể làm mất hốc dù lưới kín. Kiểm thành phần trước bộ lọc, phân loại vỏ rời/lồng bằng winding, từ chối rõ nhiều vỏ có giao tuyến. Giữ ngưỡng số học 10⁻¹² mm, vật liệu và G1–G3.
GENERALIZATION: Tái hiện 4 lỗi P1 với --runxfail và lỗi 508/444 mm³ trên PythonSlicer. Giữ nguyên AUDIT_V202R.md và test_audit_v202.py. Diff test_audit_v202r.py so với 2edfbdf chỉ bỏ 3 decorator xfail, giữ mọi assertion.
| Phantom PythonSlicer | Đáp án | Đo |
|---|---|---|
| Cạnh–cạnh 30° và ngẫu nhiên 15–75°, dịch ±250 mm, đảo toán hạng, hoán vị mặt | khe và xuyên 0 mm | measure_mesh_contacts và evaluate_crown_contacts đều 12/12 + 40/40 đúng 0 |
| Cạnh–cạnh 45°, dịch +0,1 / −0,1 mm | khe 0,1 / xuyên 0,1/√2 mm | 0,1 / 0,0707106781 mm, mỗi API 12/12 |
| P3 cạnh–cạnh 45°, dịch −10⁻¹² và −10⁻⁹ mm | từ chối nếu chưa đo được độ xuyên | mỗi mức 24/24 CrownEvalError, không ép về 0 |
| Nhiều vỏ cắt nhau, trừ/hợp và đổi thứ tự | gồm 444 và 461 mm³ | vtk_boolean đúng 7/7, vtk_loop từ chối 7/7. Rời, lồng và một vỏ đúng 4/4 mỗi backend |
| Ti-base một vỏ | lệch SDF <3% | SDF 435,96246 mm³, vtk_boolean và vtk_loop cùng 436,07544 mm³, lệch 0,026% |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer 3.9.10, IMPLANTVN_DEMO_BUNDLE_DIR, real_lower / real_upper. ROI mask DentalSegmentator 13576/13600 mặt → 12218/12240, χ2. Khoét hốc χ4, dịch 0,010 mm, bờ 0, khe kiểm 0,110 mm.
Contour 36/72 từ mask → 108 mặt χ2, khe hai chiều <4×10⁻¹⁵ mm, thành mẫu 0,59/1,04 mm, xuyên 0. Hàng xóm và đối diện giả. Không có viền bác sĩ.
P2-4 ROI audit 10486/14858 mặt, hai nhãn giả xuyên 0,30 và 0,01 mm đo đúng. measure_mesh_contacts 0,35/1,43 s, evaluate_crown_contacts 0,48/1,75 s. Thời gian phụ thuộc tải máy.
P2-2 còn hạn chế trên lát voxel thô theo audit. P2-3 làm sạch IOS và P2-5 nối pipeline/UI ngoài phạm vi. Chưa xử lý lỗi VTK native khi cắt ROI giao nhau. Chỉ kiểm CAD macOS, chưa GUI, Windows hoặc nghiệm thu lâm sàng.
Venv chung và PythonSlicer đều import /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-02/ivn/__init__.py. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.
pytest -q -n 2 --dist loadfile nhóm crown / mesh_decimate / audit_a1139 / audit_v202 / audit_v202r → 349 passed, 2 skipped in 193.32s, 0 xfail. Hai ca cần VTK kiểm riêng bằng PythonSlicer ở trên.
pytest -q -n 2 --dist loadfile tests slicer/ImplantVN/tests → 3859 passed, 44 skipped, 54 warnings in 1022.76s (0:17:02).
check_portability.py → 0 vi phạm. check_wp_gate.py --wp V2-02 --base main → OK. Chờ kiểm chéo độc lập.
