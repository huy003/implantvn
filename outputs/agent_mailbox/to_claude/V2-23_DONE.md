# V2-23 · BSP-M4-03 · team/V2-23 · chờ kiểm chéo độc lập
`ivn/reg_p2v.py` nhận IOS và CBCT [k,j,i], affine IJK→CBCT_LPS (mm), iso, pose SE(3) hoặc cặp mốc Kabsch. Điểm gọi là `scripts/bench_v2_23_reg_p2v.py --real`. Phạm vi WP chưa nối pipeline/UI.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/{K1_dicom_dossier.md,findings/R_B_registration_safety_L3.md,findings/R_D_bspcad_L3.md}, x/tech/functions.sqlite BlueSkyPlan.exe!0x140b6f860/140e20a10/140e22210/140ed9ab0/140eda090/140ec5700/140b723f0/140e26340/141a3ccb0/140939380. B11 và R-09 §VNS.
Đã đối chiếu x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml dòng 225–247 và 01_Original_Archive-004.7z → BlueSkyPlan/BlueSkyPlan4/wizard.xml, Automatic Model Alignment.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/{SlicerAutomatedDentalTools/AREG_IOSCBCT/AREG_IOSCBCT.py,Dental-CBCT-Viewer/src/core/registration.ts,DentCraft/crates/dentcraft-design/src/contacts.rs}.
BSR_VS_OSS: Giữ trung bình khối 8/4/2/1, Rodrigues, Huber và bước giảm giá. Thay lắc VNS bằng Gauss–Newton xác định để bất biến hoán vị. Tính DT có dấu tại tám đỉnh ô theo giao cạnh iso, nội suy tam tuyến tính và đạo hàm theo mm. Kiểm hạng 6 theo AREG và kiểm thêm gradient CBCT gốc để chặn đối xứng giả do lưới.
GENERALIZATION: 15% ngoại lai, nhiễu ±8° và ±3 mm mỗi trục, quay độc lập hai frame, voxel dị hướng. Hoán vị cho pose và ma trận thông tin giống hệt. Đảo pháp tuyến toàn bộ vẫn khớp. Kiểm gương, shear, NaN/Inf/bool, thiếu độ trải, đồng phẳng, hết lượt, ngoài FOV và mốc giữ riêng.
| Phantom | Đáp án | Đo được |
|---|---|---|
| Ellipsoid 4 pose seed 11, 23, 51, 103 | TRE 0 mm, yêu cầu <0,1 mm | 0,00493 / 0,01042 / 0,00369 / 0,00545 mm |
| Mặt phẳng nghiêng, voxel 0,35 mm | 0 / −0,70 / 0,35 mm | Sai số ≤1e−12 mm |
| 850 điểm hợp lệ và 150 ngoài FOV | fitness 0,85 | 0,85 và chặn khi yêu cầu 0,851 |
| Mặt cầu đơn | Thiếu bậc tự do quay | RegistrationError |
Probe bổ sung 25 seed liên tục, 25 nhị phân, 10 cụm bốn mặt cầu. TRE lớn nhất từng nhóm 0,01044 / 0,08681 / 0,00347 mm.
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer 3.9.10 scripts/bench_v2_23_reg_p2v.py --real với IMPLANTVN_DEMO_BUNDLE_DIR. real_lower RMS 0,331642 mm, TRE 5,920342→0,053127 mm, fitness 0,98950, 27 vòng, 3,483 s. real_upper RMS 0,311341 mm, TRE 5,979912→0,074710 mm, fitness 0,97625, 30 vòng, 2,827 s.
Hai ca dùng pose tham chiếu ESTIMATED của reg_step, loại trùng tọa độ, lấy 4.000 đỉnh thân răng và giữ riêng 1.000 đỉnh. CBCT gốc, iso giữa trung vị răng và vỏ lân cận (1664 / 1279). Nhiễu 8° và (3,−3,3) mm. TRE đo phục hồi so với tham chiếu, không có mốc lâm sàng độc lập. Thời gian chuẩn bị riêng 112,045 / 54,462 s.
Ba mức 4/2/1 thử ban đầu kẹt nghiệm cục bộ trên real_upper (4,044 mm). Thêm mức 8 theo BSR cho cả hai hàm. Bench kiểm TRE với preset, không dùng TRE để chọn pose.
.venv dùng chung và PythonSlicer đều in ivn.__file__ = /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-23/ivn/__init__.py.
PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q -n 2 --dist loadfile tests/test_v2_23_reg_p2v.py tests/test_v2_06_*.py tests/test_audit_v206*.py tests/test_reg*.py → 215 passed in 118.46s. check_portability.py OK, 0 vi phạm.
PythonSlicer 3.9.10 + pytest 8.4.2 ngoài Slicer → tests/test_v2_23_reg_p2v.py 66 passed in 5.60s. python scripts/check_wp_gate.py --wp V2-23 --base main OK.
Hồi quy python -m pytest -q -n 2 --dist loadfile tests slicer/ImplantVN/tests → 6027 passed, 46 skipped, 3 xfailed, 54 warnings in 1810.56s. Thu thập trước khi tạo tệp test mới, 66 test V2-23 đã chạy riêng trong nhóm 215 ở trên.
Không thay G1–G3, không cấp passed. Kết quả ESTIMATED, requires_doctor_confirmation=True. Cần Lead kiểm chéo và kiểm trên máy trạm Windows, chưa nghiệm thu lâm sàng.
