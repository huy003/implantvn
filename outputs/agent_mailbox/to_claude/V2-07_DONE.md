# V2-07 · Đường hoàn tất và đáy mão · chờ kiểm chéo độc lập
TRACKER_IDS: R-12-01, R-12-02, R-17-07, R-17-08, R-17-10, R-25-02. Đã cập nhật đúng sáu mục, giữ independent_review=pending.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/findings/R_G2_crown_bottom_L3.md §2, x/tech/functions.sqlite?immutable=1 BSP_CAD.dll!1800bc070,1800badc0,180167720,1800fc800,1800e1550,1800caf10,1800cab60,1800d3180,18009d850,18009fe10,18004c3e0. SHA-256 của 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/BSP_CAD.dll khớp x/tools/output/inventory/unique_binaries.csv (0A36E0CD3BAC).
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/DentCraft/crates/ (70882f9), dentcraft-mesh/src/path.rs:69–160, dentcraft-mesh/src/region.rs:41–95, dentcraft-design/src/inner.rs:90–127, dentcraft-design/src/margin.rs:99–165, dentcraft-design/src/crown.rs:848–854.
BSR_VS_OSS: Giữ K21 theo độ cong. Khi tuyến đi qua mốc thứ ba dù đã hoãn, chặn các mốc khác như DentCraft và thử Gaussian theo đỉnh đến. Nhánh greedy kẹt bỏ toàn đoạn và chạy lại Dijkstra theo độ dài. K23 dùng ID vòng trên lưới gốc. Chỉ lấy mọi scalar ≤0 khi được cấp trường chọn, không suy dải đệm.
GENERALIZATION: tests/test_v2_07_margin_crown_bottom.py kiểm nhiều pose, biên float, vòng lõm, khe hẹp, sau clean. G1–G3 giữ nguyên. Kiểm hai đoạn kề mẫu gần nhất có thể loại cả cập nhật KS hợp lệ khi mẫu không đều. Vẫn kiểm độc lập mọi đoạn và đo lại khe.
| Phantom và phép đo | Đáp án | Kết quả |
|---|---|---|
| Hai lá cách 10⁻⁷ mm, vòng lõm 6 mốc | 24 ID, một vòng, tách hai miền trên lá chọn | Gaussian, greedy, DentCraft và vtkSelectPolyData khớp ID, Hausdorff đỉnh hai chiều 0/0 mm. IVN từ chối mốc lặp dù VTK bỏ qua. |
| Đường kẹt ở khe, quay về đầu đoạn | 5+√2 mm | Đúng, chỉ chạy lại đoạn 0. Trên hai lá cùng đồ thị, trung bình 30 lượt Gaussian/greedy/DentCraft 0,536/0,424/0,922 ms, đỉnh cấp phát tracemalloc 25225/8476/24320 byte. |
| Phẳng xoay 3 pose, x=3 so với x≤3 | abs(x−3) và max(0,x−3) | 27/81 đỉnh khác, đúng cả hai trường. Tam giác tù cao 0,25 và 10⁻⁹ mm đúng tại cutoff, dưới một ULP trả inf. |
| Góc lõm quay 2 pose, cạnh chéo giữa hai nguồn không liên tiếp | 1 mm | 1 mm thay vì √0,5. Trước sửa preset có 93/125 đỉnh dưới cận Euclid. Loại nội suy đi tắt ngay trong tam giác, không ép kết quả bằng cận. |
| Waxup 7/8/11/32, trục đảo và quay chung | Lệch π, giữ cặp đầu khi hòa | Vòng kín đủ mẫu, n lẻ nội suy qua cuối vòng. Hòa khoảng cách giữ ID đỉnh cuối, từ chối ID âm dù khoảng cách hữu hạn. |
| GW n=9/10/10001 với duy nhất ID cuối hợp lệ | 0/1/1000 lần thử | Dãy 0..budget−1 bỏ sót 8/9/10000, vét cạn tìm đủ. Mức 9999 không chạm 10000. Nguồn rỗng bị chặn. |
| ID 31/32 và −0, 0, nextafter(0,+∞) | Ba đỉnh hữu hạn ≤0 | Cell [0,3] rồi [1,3]. Chặn riêng giao rỗng/hở/lồng/tự cắt. vtkCleanPolyData đổi 162→81 đỉnh khi gộp 10⁻⁶ mm. K23 chặn lưới đổi sau K21 bằng SHA-256. |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer 3.9.10, VTK 9.2.20230607. IMPLANTVN_DEMO_BUNDLE_DIR real_lower / real_upper → ROI từ mask răng 3D DentalSegmentator, lấy biên xuyên tâm từng lát, làm mượt, đóng hai đầu, 12 mốc → run_prosthetic_pipeline preset gốc, khe thử 0,2 mm, ESTIMATED.
Mỗi ROI có 5568 mặt, Gaussian/greedy trên lưới gốc khớp 96 ID, Hausdorff đỉnh 0/0 mm. Sau chia nhỏ K21 219/209 đỉnh, chu vi 15,529/14,436 mm. K23 42296/37174 mặt kín, mỗi lưới 1 thành phần χ=2, sai số khe tối đa 0,009947/0,010647 mm. Pipeline 33,56/31,71 s, RSS đỉnh chung 1,99 GB.
Hai bộ mẫu không có bờ chuẩn bác sĩ trên ROI này. Chỉ kiểm chứng kỹ thuật, chưa nghiệm thu lâm sàng hay trên máy trạm. Không đổi crown.py, crown_eval.py, contract hoặc trạng thái duyệt.
.venv và PythonSlicer in ivn.__file__ = /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-07/ivn/__init__.py. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.
PythonSlicer pytest -q test_v2_07_* test_audit_v202* test_v2_02_* → 220 passed, 1 xfailed in 113.11s. V2-07 riêng 33 passed in 2.79s. Xfail P2 có sẵn của test_audit_v202r2 về chạm đáy rãnh.
.venv pytest -q -n 2 --dist loadfile nhóm test_v2_02_*, test_audit_v202*, test_crown*, e2e phục hình và prosthetic_step → 286 passed, 3 skipped, 1 xfailed in 420.38s trước sửa dây cung. Bộ đầy đủ chạy lại sau sửa.
.venv pytest -q -n 2 --dist loadfile tests slicer/ImplantVN/tests → 4795 passed, 45 skipped, 2 xfailed, 54 warnings in 1146.78s (0:19:06). Không sửa xfail.
scripts/check_portability.py → OK, 0 vi phạm. scripts/check_wp_gate.py --wp V2-07 --base main → OK. Chờ Lead kiểm chéo và bác sĩ xác nhận riêng.
