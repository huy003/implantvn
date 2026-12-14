# V2-07 · Sửa sau AUDIT-V207 (728af90) · chờ kiểm chéo lại
TRACKER_IDS: R-12-01, R-12-02, R-17-07, R-17-08, R-17-10, R-25-02. Đợt sửa cập nhật R-12-02 và R-17-07, giữ independent_review=pending.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/findings/R_G2_crown_bottom_L3.md §2, x/kb/exhaust/shards/R-17_BSPCAD_Worker_L23.jsonl, x/tech/functions.sqlite BSP_CAD.dll!1800bc070,1800badc0,1800fc800,1800e1550,1800caf10,1800cab60. x/tools/output/inventory/unique_binaries.csv (0A36E0CD3BAC), 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/BSP_CAD.dll (vtkSelectPolyData2, vtkFastMarchingGeodesicDistance, xAbutmentWaxup), wizard.xml và CNNRuntime/models/models.xml.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/DentCraft/crates/ (70882f9), dentcraft-mesh/src/path.rs:89–128, dentcraft-design/src/inner.rs:353–363 và 731–776, dentcraft-design/src/margin.rs:38–77. Đối chiếu SlicerAutomatedDentalTools/FlexReg/FlexReg_utils/mgl_patch.py:492 và CrownBench/evaluators.py:75–91.
BSR_VS_OSS: Giữ K21 theo độ cong, hai đoạn cạnh mẫu gần nhất chỉ dùng cho Gaussian. K23 giữ nguồn ID hoặc scalar hữu hạn ≤0 và Dijkstra + KS. DentCraft đo tới cả đa tuyến cho lớp đầu. Ở đây chỉ dùng khoảng cách đó làm cận dưới vì đoạn gần có thể thuộc lá khác.
GENERALIZATION: Trước sửa --runxfail tái hiện 4 lỗi (0,26 mm, √0,5 mm, ID 3 và 7). Sau sửa mới bỏ đúng 3 decorator cho 4 ca, giữ nguyên mọi assertion của 728af90. G1–G3, cổng đo lại K23, V2-02 P1-2/P1-3, crown.py, crown_eval.py, preset và contract giữ nguyên.
| Phantom và phép đo | Đáp án | Kết quả |
|---|---|---|
| Cạnh 0,8 và 4 mm không đều | 0,04 và 0,20 mm | Khớp trong 10⁻¹² mm, kể cả dựng đáy kín cạnh 0,8 và cạnh nối cuối vòng 4 mm xoay, đảo chiều, cutoff 0,3. |
| Góc lõm gấp 3D, lá cách 0,5 mm | 1 mm | 36 lượt xoay, đảo, lặp ID sai tối đa 5,56×10⁻¹⁶ mm. Hai nguồn chỉ nội suy nếu kề nhau trên vòng. |
| Hai vòng phẳng, nhiễu tọa độ 3 seed | w ≥ khoảng cách tới toàn vòng | Chỉ lọc cạnh nguồn còn hụt tới 0,154 mm. Lọc ứng viên từng mặt trước khi lấy min còn sai số làm tròn ≤2,23×10⁻¹⁶ mm. Không gán cận thay trắc địa. |
| Waxup 5/7/8/11/32, ±X/Y/Z, 12 phép quay khứ hồi | Hòa giữ 0, lệch 10⁻⁹ mm chọn 1 | 360/360 mỗi nhóm. Dùng γ₇ theo chuẩn tọa độ để tính sai số làm tròn cả khi quay về trục tọa độ. |
| V2-07 gốc | Hai lá 10⁻⁷ mm, góc tù, GW, cell 31/32 | Giữ 24 ID trên một lá, chiều cao 10⁻⁹ mm đúng cutoff và inf dưới 1 ULP. GW 9/10/10001 thử 0/1/1000. Ba scalar hữu hạn ≤0 mới nhận cell. Chặn topology đổi sau clean. |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer 3.9.10 VTK 9.2.20230607, IMPLANTVN_DEMO_BUNDLE_DIR real_lower / real_upper. Chọn ROI liên tục từ mask răng DentalSegmentator, lấy biên xuyên tâm từng lát, làm mượt, đóng hai đầu, 5568 mặt, 12 mốc → run_prosthetic_pipeline preset gốc, khe thử 0,2 mm.
So lại 7cc3d1f trên cùng ROI, từng phương pháp giữ nguyên ID. Gaussian 96/96 đỉnh, greedy trùng vtkSelectPolyData 96/98 đỉnh. Hausdorff đỉnh Gaussian↔greedy theo hai chiều lần lượt 0/0 và 0,17756/0,17756 mm.
K21 219/312 đỉnh, chu vi 17,4608/21,8006 mm. K23 49536/70760 mặt kín, mỗi lưới 1 thành phần χ=2, sai số khe tối đa 0,009911/0,010243 mm. Pipeline 39,04/59,88 s, RSS đỉnh chung 2,91 GB.
Trắc địa trên cùng lưới trước→sau 1,80→2,03 s và 2,21→2,57 s (một lượt). 436/256 đỉnh thay đổi >10⁻¹² mm, tối đa 0,02298/0,02192 mm. Không đỉnh nào dưới cận quá 10⁻¹² mm.
ESTIMATED trên ca mẫu kỹ thuật, chưa có đường biên chuẩn do bác sĩ xác nhận cho hai ROI. Chưa nghiệm thu máy trạm hay lâm sàng.
.venv và PythonSlicer in ivn.__file__ = /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-07/ivn/__init__.py. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.
PythonSlicer pytest 8.4.2 -q tests/test_v2_07_* tests/test_audit_v207.py → 64 passed in 4.93s.
.venv pytest -q -n 2 --dist loadfile test_v2_07_*, test_v2_02_*, test_audit_v202*, test_audit_v207.py, test_prosthetic_step.py → 260 passed, 4 skipped, 1 xfailed in 67.86s. Xfail cũ P2 test_audit_v202r2 về chạm đáy rãnh.
.venv pytest -q -n 2 --dist loadfile tests slicer/ImplantVN/tests → 4825 passed, 46 skipped, 2 xfailed, 54 warnings in 1235.75s (0:20:35). Không thêm xfail.
scripts/check_portability.py → OK, 0 vi phạm. scripts/check_wp_gate.py --wp V2-07 --base main → OK. Chờ Lead và kiểm chéo độc lập.
