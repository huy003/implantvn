# V2-08 · Sửa AUDIT-V208 trên team/V2-08 từ 0666714
TRACKER_IDS: R11-GUIDE-CURVE-SUGGEST, R-12-07, R14-GUIDE-COMPONENT-FILTER, R-27-02.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/{K3_guide_dossier.md,K9_prosthetic_mesh_dossier.md,findings/R_F_bsp_guide_body_L3.md}, x/tech/functions.sqlite EXE!140c527e0→140b08cb0→140b09d30, 140b0f150, 140bbeb50, 140bc0a30, 1403e9490, CAD!180042f90.
Đối chiếu x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/{BlueSkyPlan4_wizard.xml,Launcher_docs_html5_en-us_Splint_Module.htm} và 01_Original_Archive-004.7z → BlueSkyPlan/BlueSkyPlan4/wizard.xml.
OSS_READ: ~/Desktop/implant/opensource/DentCraft/crates/dentcraft-mesh/src/{decimate.rs,bvh.rs}, ~/Desktop/implant/opensource/DentCraft/crates/dentcraft-design/src/margin_smooth.rs, ~/Desktop/implant/opensource/CrownBench/evaluators.py.
BSR_VS_OSS: Giữ thứ tự BSR giảm mặt trước hug, lọc 0,3f và ID điểm–vector cùng nhau. Dùng arch_ordinal nội bộ cho FDI. Theo DentCraft khóa lâu dài đỉnh bảo vệ và xét lại lân cận sau mỗi co, thêm cận STL và đo lại toàn lưới.
P1-1 dùng dấu chính xác trên hình chiếu. Trên tam giác đối diện, chỉ ID chung được nằm trên đường phân cách. Kiểm cùng phía xét sai số làm tròn tọa độ. Không nới G1–G3, cận độ dày, khe hoặc ống.
P2-1 giữ hai đầu mỗi nửa vòng mở, thay mốc sát đuôi, kiểm đa giác kín trước và sau. P2-2 báo tỷ lệ yêu cầu, thực đạt và lý do dừng. P2-4 cho cấu hình góc khóa đến 90° (tích vô hướng mất dấu dương, quy tắc hình học IVN).
P2-3 ngoài phạm vi ivn/, cần tách riêng với V2-UX. Chưa nối nút Slicer cho gợi ý, giảm mặt và hug. Không sửa slicer/, config/, cổng hoặc xfail của auditor.
GENERALIZATION: Hình quạt chung góc và cạnh, chồng 2D, xuyên 3D, nếp 45–100°, bảo vệ chỏm, vòng nướu 101–104 và 126 mốc cách 0,1 mm. Quét riêng 300 pose × 3 mức xuyên/chồng bắt 900/900.
| Phép thử | Đáp án | Đo |
|---|---|---|
| Nướu x=0/0,30/0,31/0,62 mm | ID ghép 0/2/3, con trỏ BSR 0/1/2 | Khớp 7 pose |
| Cầu 5.120 mặt | Giữ 50% / 25%, Euler 2 | 2.560 / 1.280, Euler 2, chỏm đứng yên, LPS và STL 0 tự giao |
| Nếp 60°, khóa từ 45° | Khe đầu 0,7 cos(30°), đích 0,2 mm | RMS 0,606218 → 0,200404 mm sau 15 vòng, biên và nếp dịch 0 mm, thoát max_iterations |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer 3.9.10, IMPLANTVN_DEMO_BUNDLE_DIR, real_lower / real_upper. Cả .venv và Slicer trỏ /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-08/ivn/__init__.py (A dùng bản lưu 73459bb trong .venv/v208r/base).
run_guide_from_pose theo scripts/bench_a11_21_guide_speed.prepare. u=−axis, MD=unit(u×X), BL=u×MD. p0, MD ±0,6, BL +0,6, sâu 0,7 mm và nghiêng ±6° theo BL. Preview dùng offset 0,38 mm như panel và export_guide_preview.
A/B với 73459bb khớp 42/42. Số pose đạt trong 7 ở 0,23 / 0,38 / 0,22 mm là 5 / 7 / 4 hàm dưới và 5 / 7 / 1 hàm trên. Giữ 29/29 lượt hợp lệ, cùng số mặt, STL kín 1 mảnh và 0 tự giao. Cùng 13 lượt chặn do thành mỏng.
Hồi quy real_lower dịch −MD và nghiêng +6° ở 0,23 mm đạt 37.928 và 40.040 mặt. Dịch +BL ở 0,38 / 0,22 mm đạt 15.164 / 44.336 mặt. real_upper nghiêng +6° ở 0,22 vẫn chặn thành 2,5104 mm như bản gốc.
test_v2_08_guide_prep_margin.py --spacing 0.23 với mốc nướu và FDI kề mô phỏng, thêm --manual dùng vòng theo pose. Qua block-out, giảm mặt, hug và đọc lại STL đều kín 1 mảnh, LPS/STL 0 cặp.
Gợi ý 38.680→37.712 / 49.056→47.830 mặt, sửa tay 38.496→37.534 / 49.036→47.810. Cả bốn đạt mục tiêu 97,5%, thành tối thiểu 2,6161–2,7030 mm, khe quét 0,18400–0,18531 mm.
RMS cùng ID đỉnh trước→sau hug (mm), gợi ý 0,199091→0,199092 / 0,199640→0,199637, sửa tay 0,199248→0,199246 / 0,199720→0,199715. Gần đích 0,2 sẵn, reach 0,205, dịch tối đa 0,00047 mm sau 1 vòng.
Ở 0,22 mm real_upper, gợi ý và sửa tay đã qua kiểm tự giao, vẫn chặn thành mỏng 2,5582 và 2,5563 mm dưới cận 2,6177 mm.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=$PWD .venv/bin/pytest -q -n 2 --dist loadfile nhóm V2-08/04/07, audit_v204/v207, guide* → 370 passed, 4 skipped, 2 xfailed. tests/ còn lại 4368 passed, 38 skipped, 2 xfailed. Riêng --runxfail tests/test_audit_v208.py → 60 passed.
check_portability.py → 0 vi phạm. check_wp_gate.py --wp V2-08 --base main → OK. ESTIMATED trên macOS, chờ AUDIT-V208R gỡ xfail và kiểm chéo. Chưa nghiệm thu Windows hoặc lâm sàng.
