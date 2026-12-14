# V2-10 · Mão tự sinh và gợi ý implant · team/V2-10 · chờ kiểm chéo
TRACKER_IDS: R11-CROWN-SIZE-GUARD, R15-AUTOPLAN-UI-BRANCH
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/findings/R_A_{autoplacement_L3,verification}.md và x/kb/exhaust/shards/R-{11,15}*.jsonl. x/tech/functions.sqlite?immutable=1 EXE!1414444d0,1406d5470,14143b0e0,141439880,1414368c0,141438510,141439020,14144eef0,141435db0,141477ad0,14144e590,14144e370,141487f40,141487840. x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_{CNNRuntime_models_models.xml,wizard.xml}. 01_Original_Archive-004.7z → BlueSkyPlan/BlueSkyPlan4/{CNNRuntime/models/models.xml,wizard.xml,BlueSkyPlan.exe}, PE 7427c8405226.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/Dental-CBCT-Viewer/src/core/toothSetup.ts và /Users/dinhphuhuy/Desktop/implant/opensource/dentistry-implant-planner/dentistry/plan_safety.py.
BSR_VS_OSS: toothSetup kiểm chiều theo PCA. Dùng ba chiều cục bộ BSR và chuẩn Euclid cho dịch tâm, giữ nguyên lưới. plan_safety tách số đo hình học khỏi giả định. Giữ cấu trúc VNS BSR, tối đa hóa độ dư nhỏ nhất K15 bằng mm. Loại phạt voxel khỏi chọn, kiểm và duyệt do gain làm đổi chi phí.
Đối chiếu tĩnh BSR. UI 1406d5470 → 14143b0e0(1) đặt +2e1 → 141439880 → 1414368c0, VNS 141435db0 → 141477ad0. Ngưỡng histogram 141439020 → 14144eef0, phạt 14144e590 → 14144e370 → 141487f40 → 141487840. Cờ 0 đi 141438510, chỉ so riêng bằng compare_r11. Không chạy ứng dụng BSR.
IVN build_demo_bundle → run_demo.run_case_pipeline → _run_full_chain_pipeline → plan_default → refine_candidates_vns → _search_bsr → vns_bsr_maximize. Bước 7 đọc provenance. Pipeline rà lại slack và safety_guard_ok kể cả K10 trước khi giữ ứng viên. Xem thử trên mẫu giữ D/L cố định, không tạo Candidate, không ghi L8 hay đổi ReviewGraph.
GENERALIZATION: Ba phép xoay seed 7/18/26, nextafter hai phía mọi biên, preset sai nguồn, bool/NaN/Inf, trục phản chiếu, affine đổi, va chạm, mất số đo và optimizer khai cải thiện giả. Giữ kiểm giao mới G1–G2, thành mỏng G3 và P1/P2 V2-02. Không đổi dung sai, logic duyệt hoặc mục B.
| Kiểm synthetic | Đáp án giải tích | Đo được |
|---|---|---|
| BL, MD, cao (mm) | X − 0,2 ∈ [2,5–25], Y ∈ [1–20], Z ∈ [3–25] | Lưới gốc nhận X 2,7–25,2 và Y/Z đúng biên, từ chối ngay 1 ULP ngoài |
| Độ dời tâm | ‖(9,0,12)‖ = 15 mm, ‖(9,1,12)‖ > 15 | Nhận 15, chặn cả hai trường hợp vượt gồm nextafter(15,+∞) |
| Gain 0,47 / 1 / 2,6 | 100 voxel, ngưỡng 0 / 400 / 1000. Một voxel vỏ ở 0,5 mm cho 0 / 37,5 / 37,5 | Khớp. Cùng seed 15, K15 giữ nguyên ứng viên, vị trí và trục |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer 3.9.10 PASS real_lower / real_upper. Đăng ký IOS ESTIMATED, mão Ti-base 258 đỉnh, 512 mặt, cao 9,1713 / 11,4799 mm. Kiểm biên ba chiều và dời tâm 14,99 / 15,01 mm đều đúng. Tại khe trên cung, đo thành xương không đầy đủ nên NO_MEASURABLE_SEED cho cả hai.
Kiểm kỹ thuật bổ sung trên từng ca bằng cột mask đủ chiều dài gần vị trí thử, D4 L10. Mỗi gain 0,47 / 1 / 2,6 đều đủ 50 lượt K15, gợi ý ESTIMATED trùng nhau (Δ 0 mm, 0°), an toàn UNKNOWN, không duyệt.
Slicer 5.8.1 Qt/MRML PASS cả hai ca 4→7→6→7. Kéo 3D, dựng Ti-base kín, phục hồi pose, kiểm gợi ý trên editor ở khe và cột đủ xương. Lần đầu thoát ngay gặp callback main_shell sau hủy nút, chạy lại đợi Qt xử lý hết rồi thoát 0 sạch.
.venv và PythonSlicer import /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-10/ivn/__init__.py. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.
Lõi trước khi thêm nút Qt, pytest -q -n 2 --dist loadfile tests slicer/ImplantVN/tests → 4926 passed, 44 skipped, 4 xfailed, 54 warnings in 1243.49s (0:20:43). Kiểm bổ sung gồm G1–G3 và V2-02/12 → 499 passed, 4 skipped, 1 xfailed.
Sau khi thêm nút, pytest -q -n 2 --dist loadfile V2-10, V2-02/12 và audit, implant_edit, real_implant_scene, prosthetic_step → 317 passed, 2 skipped, 1 xfailed in 102.17s. Xfail cũ test_box_resting_on_groove_floor_measures_zero. PythonSlicer chạy lại real_lower/real_upper 50 lượt, 43,885 / 0,679 s.
Qt/MRML sau khi thêm nút Bước 7, bấm thật cả hai ca PASS 4→7→6→7, gợi ý ESTIMATED ở cột đủ xương, bỏ kết quả khi kéo giữa lúc tính, báo cáo an toàn tách riêng, không đổi pose/L8/ledger, thoát 0.
Base thực tế team/V2-10 là main 087ab46. check_portability.py → 0 lỗi. check_wp_gate.py --wp V2-10 --base main → OK.
Chờ Lead và kiểm độc lập. Chưa thử trên Windows hoặc nghiệm thu lâm sàng.
