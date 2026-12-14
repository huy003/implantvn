# V2-06 · team/V2-06 · Chờ kiểm chéo độc lập và kiểm trên máy trạm
TRACKER_IDS: R-12-05 R-12-06 R14-REG-TOOTH-ID-INIT R14-REG-ROTATION-PENALTY R-17-01 R-17-02 R-17-03 R-17-04
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/exhaust/shards/R-{12,14,17}*, x/tech/functions.sqlite?immutable=1 · BSPWorker!140047b00/140049420/14004a4c0/140046d60/140049100/140049700/14004aa40, BlueSkyPlan!140b88580 (x/kb/findings/R_B_verification.md §14)/140b6bb90/140b6a810/140b6a910/140b6b760/140b723f0, BlueSkyLauncher!1403c00a0.
Đối chiếu x/tools/output/inventory/binaries.csv, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml, 01_Original_Archive-004.7z → BlueSkyPlan/BlueSkyPlan4/{BSPWorker.exe,BlueSkyPlan.exe,wizard.xml,CNNRuntime/models/models.xml}. Worker!14003bbe0 thiếu pseudo, dùng ASM trong hồ sơ R-17 và kiểm .rdata 2cf768/7a0/7a8/7c8 của PE có SHA c0cf729c7b3a… .
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/{Dental-CBCT-Viewer/src/core/registration.ts,SlicerAutomatedDentalTools/AREG_IOSCBCT/AREG_IOSCBCT.py,Slicer-FSP/Modules/RegisterModule/RegisterModule.py,DentCraft/crates/dentcraft-design/src/margin.rs,DentCraft/crates/dentcraft-mesh/src/adjacency.rs}.
BSR_VS_OSS: Giữ thứ tự ΔICP·TSAC·Tbox, hạng và phép chiếu có dấu theo Worker. Dùng Kabsch và kiểm nhãn như AREG, yêu cầu trùng toàn bộ tập FDI, bác hệ thiếu hạng, SAC thất bại dừng trước ICP. Không suy diễn score từ ngưỡng gờ của DentCraft. Không thay ngưỡng QC/G1–G3. B02 ưu tiên số inlier rồi tổng d², so mơ hồ với nghiệm cuối. Kiểm từng quạt mặt vì đếm cạnh theo DentCraft không phát hiện hai vỏ kín chung đỉnh.
GENERALIZATION: tests/test_v2_06_reg_bite_hardening.py kiểm FDI, gương, hai lỗ, đảo winding, biên 40°, hạng floor(0,05N)/floor(0,95N), hai đầu đóng 0,60/0,95, NaN từng bin/trục/xyz, heap < và reciprocal ≤, hòa, k>n, thiếu cặp, MSE 0, hết lượt, bite ngắn/mất hàm. Sau AUDIT-V206 kiểm hòa 4–4, đối thủ xa, 100 hoán vị, yaw 180° trong mặt phẳng nghiêng 55° và N=2…20.
| Phantom | Đáp án giải tích | Đo trên Mac |
|---|---|---|
| Tâm răng FDI, 3/4 cặp, 145°/−37° | Sai số lớn nhất 0 mm | 4,44e−15 / 6,40e−15 mm |
| Scanbody 65°, đảo winding B | Sai số 0 mm, det +1 | 5,33e−15 mm, det ≈1, B/A 92/22 đỉnh, 19 cặp SAC, voxel 1,199269 mm |
| Bite sạch seed 13 | Lỗi pose 0 mm | max lower/bite 3,66e−14/1,74e−14 mm, bước plane trên/dưới 1,33e−14/2,47e−14 mm |
| Nghiệm sai 15°, hai mốc ±20 mm | 40 sin(7,5°) mm mỗi bên | 5,22105 mm mỗi bên. Trọng số 3°/15° là 1,013166/1,0 |
| SAC 14/20, 100 hoán vị | 14 inlier, cùng pose, lỗi 0 mm | Pose giống hệt, lỗi tối đa 7,32e−15 mm |
| SAC 93/93, 129766 bộ ba | 93 inlier, lỗi 0 mm | 93 inlier, lỗi tối đa 1,59e−14 mm |
| FDI gương phẳng, hạng 5% = 0, hai vỏ chung đỉnh | Bác cả ba | RegistrationError, cả A và B đều chặn đỉnh thắt |
Kết quả kỹ thuật cho 8 mục. Lệnh gọi EXE!140b6b70c dùng smoothstep(π,ngưỡng,|góc|). Chỉ ghi hai trọng số vì prior sai có thể đảo thứ tự hai RMS 0,200 và 0,202 mm. Không tự duyệt.
Phạm vi còn mở cho Lead. FDI và SHOT352 cần dữ liệu gắn nhãn từ caller. Chưa sinh SHOT, chưa kiểm scanbody thật. Diện tích hỗn hợp theo Meyer. Bite dùng bước kiểm hai mặt phẳng đối xứng tại nghiệm point-to-triangle, chưa chứng minh tương đương toàn bộ CPlanePlaneICP của Launcher.
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer · real_sample.get_real_bundle → reg_step.propose_auto_registration. real_lower ESTIMATED RMS 0,375316 mm fitness 0,48125 trọng số 1,005019/1. real_upper ESTIMATED RMS 0,386969 mm fitness 0,499565 trọng số 1/1. Cùng PCA yaw, 3/3 restart hội tụ mỗi ca, RMS như trước sửa. Không có bite riêng trong hai bundle. Chưa nghiệm thu lâm sàng.
Cả .venv dùng chung và PythonSlicer in ivn.__file__ = /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-06/ivn/__init__.py. PythonSlicer + pytest 8.4.2 test_reg_step 21 passed. check_portability.py OK, 0 vi phạm.
FDI phẳng cần hai pháp tuyến cùng chiều sau đăng ký. Nếu đảo hướng thì tooth_initial_pose báo lỗi, đề xuất tự động UNKNOWN. SAC duyệt C(N,3) nên chi phí tăng với số cặp.
AUDIT-V206R cần kiểm lại. Lead cho phép đổi đúng 3 quan sát P2 của 88fd64d sang pytest.raises(reg.RegistrationError). So AST giữ nguyên đầu vào và mọi assertion khác. P1 chỉ gỡ xfail sau khi --runxfail qua. test_audit_v206.py 14 passed.
Nhóm 14 tệp .venv pytest -q -n 2 --dist loadfile → 452 passed, 1 skipped, 0 xfail trong 1547,02 s. Test VTK đã chạy trong PythonSlicer.
pytest -q -n 4 --dist loadfile tests slicer/ImplantVN/tests → 3523 passed, 43 skipped, 5 xfailed, 54 warnings trong 3798,23 s. Cả 5 xfail ngoài nhóm 14 tệp.
check_wp_gate.py --wp V2-06 --base main OK. Chờ AUDIT-V206R và xác nhận trên máy trạm.
