# V2-08 · Tiền xử lý và đường viền máng · team/V2-08
TRACKER_IDS: R11-GUIDE-CURVE-SUGGEST, R-12-07, R14-GUIDE-COMPONENT-FILTER, R-27-02
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K3_guide_dossier.md, x/kb/findings/R_F_bsp_guide_body_L3.md, x/tech/functions.sqlite EXE!140276f50, 140b585d0→140aa1210, 140c527e0→140b08cb0→140b09d30, Launcher!1403f01c0→140757960→1407586f0/140845090.
Đối chiếu x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml và Launcher_docs_html5_en-us_Splint_Module.htm, 01_Original_Archive-004.7z → BlueSkyPlan/BlueSkyPlan4/{wizard.xml,BlueSkyPlan.exe}, float tại 14279f0f8 = 0,30000001192092896 và 14279f160 = 0,5.
OSS_READ: ~/Desktop/implant/opensource/Dental-CBCT-Viewer/src/core/guideBuilder.ts, ~/Desktop/implant/opensource/DentCraft/crates/dentcraft-design/src/{inner.rs,margin_smooth.rs}, ~/Desktop/implant/opensource/DentCraft/crates/dentcraft-mesh/src/topology.rs.
BSR_VS_OSS: BSR cho hai biên nướu, hai số răng, thứ tự giảm mặt rồi hug và ngưỡng lấy mẫu. Dùng thứ tự cung như guideBuilder, kẹp theo FDI có mốc. Theo DentCraft giữ chung ID đỉnh, khóa biên và đếm theo cạnh. Không xóa theo 50% số mặt.
GingivalCurve cần cặp mốc tại vị trí mất răng. Bù theo hướng má–lưỡi chiếu dọc trục và một lượt Jacobi tùy chọn là ước lượng IVN. Vòng tay luôn ưu tiên, kiểm vòng trước crop và sau lọc. Không đổi chữ ký V2-07.
GENERALIZATION: tests/test_v2_08_guide_prep_margin.py kiểm 7 pose ghép cặp, hai đầu cung, qua đường giữa, NaN/Inf, sửa tay, gấp mặt lõm, tự cắt dù đa tạp kín, biến dạng do STL và mảnh sát ống. Giữ G1–G3 và các cổng khe/độ dày/ống của V2-04.
| Phép thử | Đáp án | Đo |
|---|---|---|
| x = 0 / 0,30 / 0,31 / 0,62 mm | điểm 0/2/3, con trỏ vector BSR 0/1/2 | đúng cả 7 pose, ghép đỉnh IVN 0/2/3 |
| Hai khối 12+12 mặt, khối 80+12 sát ống | 2 mảnh, 0 xóa theo mặt | 2 và 2, giữ mảnh 12. Trường 3 cụm → 2 khi chỉ loại đốm mỏng xa ống |
| Tấm lõm | khe 0,2 mm, biên và nếp đứng yên | trong ±0,02 mm, đỉnh khóa dịch 0 mm ở cả 2 pose |
| Cầu kéo đỉnh xuyên mặt đối diện | vẫn kín nhưng phải chặn | từ chối tự giao ở cả 2 pose |
Cả .venv và PythonSlicer in ivn.__file__ = /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-08/ivn/__init__.py. PYTHONPATH=$PWD, OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1, pytest -q -n 2 --dist loadfile.
V2-08 + V2-04 + audit_v204 + V2-07 + audit_v207 + test_guide*.py → 322 passed, 4 skipped, 2 xfailed, 2 warnings in 390.27s. Hai xfail P2 cũ V2-04.
Phần còn lại tests + slicer/ImplantVN/tests chạy tách nhóm. Lượt đầu 4555 passed, 40 skipped, 2 xfailed, 2 failed. Đã sửa thứ tự kiểm kit V2-03 và test lỗi chạy lại đạt.
Còn một lỗi nền ngoài WP, test_real_chain_e2e.py:102 đọc ASCII scripts/slicer_l5_widgets_check.py. Tái hiện byte 4698 trên Git blob 73459bb và main 4a33133, không sửa script.
Chạy lại nhóm mở rộng gồm opening/insertion/mesh/margin, V2-03/04/07/08/12 và audit liên quan → 463 passed, 4 skipped, 2 xfailed in 69.69s. Lượt cuối V2-04/07/08 và audit → 182 passed, 2 skipped, 2 xfailed in 29.58s.
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer 3.9.10 tests/test_v2_08_guide_prep_margin.py --spacing 0.23, IMPLANTVN_DEMO_BUNDLE_DIR, thứ tự real_lower / real_upper.
Ước lượng mốc nướu trên IOS đã ghép, FDI gợi ý và hai nhãn kề mô phỏng. Biên 1/2 mm, mở rộng 2 răng mỗi phía trong giới hạn mốc, Jacobi 0,5 → 20/20 điểm. Giảm mặt 0,975 với sai số 0,0001 mm, hug reach 0,205 mm.
Thêm --manual giữ nguyên vòng theo pose làm bản sửa tay mô phỏng. 38496→37610 / 49036→48310 mặt. Cả ba bước và STL đọc lại đều 1 mảnh kín, 0 cặp tự giao, 0 mảnh xóa theo số mặt.
Vòng sửa mô phỏng có tỷ lệ undercut 0/0, khe trường quét sau hug 0,18400/0,18484 mm, RMS hug 0,19925/0,19971 mm, sai lệch 0,000326/0,000413 mm, thành mỏng nhất 2,6383/2,6221 mm.
Đường gợi ý 38680→37732 / 49056→48298 mặt, mỗi bước và STL đọc lại 1 mảnh kín, 0 tự giao. RMS hug 0,19909/0,19964 mm, thành 2,7030/2,6161 mm. Ở bước 0,20 chặn thành mỏng 1,8173/2,6125 mm. Ở 0,22 chặn thành mỏng hàm dưới và 1 cặp nghi tự giao hàm trên dù STL 0 cặp.
check_portability.py → 0 vi phạm. check_wp_gate.py --wp V2-08 --base main → OK. ESTIMATED, chờ kiểm chéo độc lập, chưa nghiệm thu máy trạm hoặc lâm sàng.
