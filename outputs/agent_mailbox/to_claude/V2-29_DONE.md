# V2-29 · BSP-M6-05 · team/V2-29 từ 1e95d37 · Chờ kiểm chéo độc lập
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K3_guide_dossier.md E4–6, x/tech/functions.sqlite BlueSkyPlan.exe!0x1402567f0, 0x1406fbc80, 0x1407c4190, 0x1407d4410, 0x140970a70, 0x140973210, 0x140973ae0, 0x140974d90.
BSR_FILES: /Users/dinhphuhuy/Desktop/blue/x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml và BlueSkyPlan4_ChangeLog.txt, 01_Original_Archive-004.7z → BlueSkyPlan/BlueSkyPlan4/wizard.xml, CNNRuntime/models/models.xml. Ma trận D09, E15–16.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/Dental-CBCT-Viewer/src/core/guideGeom.ts, guideValidate.ts, guideBuilder.ts, Slicer-FSP/Modules/SurgicalGuide/SurgicalGuide.py và Modules/GenericImplCreator/GenericImplCreator.py.
BSR_VS_OSS: Giữ kit theo catalog, góc mở, kiểm D ≥ A + 2m và chiều dài tới chóp. Dùng mesh theo tiết diện như guideGeom, QC bằng mesh_topology_report và self_intersections(check_patch=True). Không lấy overshoot cố định OSS hoặc tự đổi kit khi thiếu.
ProtocolKitSpec mở rộng DrillKitSpec bằng danh sách mũi có nguồn cho đúng ref implant, ống và phiên bản. check_catalog_drill và drill_depth_mm giữ nguyên. Cữ nháp cao bằng chiều dài làm việc trừ độ sâu tới chóp, phải dương.
Vòng chữ C có hai mặt cắt kín cho Euler 2. Vòng xuyên đủ 360° có Euler 0. Hướng mở do bên gọi cấp trong CBCT_LPS. Giữ chặn hốc drill_stop trong guide_window, không thay đường xuất hoặc cổng quét nắp, đo thành G1–G3.
K14 build_k14_sections(case, drilling_sequence=seq) chỉ đọc, giữ schema. Đã validate_case trước/sau trên fixture nháp. Panel Qt độc lập có refresh, clear, dispose. Không sửa shell, ghi PDF, lưu node hay duyệt artifact.
GENERALIZATION: Synthetic với 5 phép quay và tịnh tiến, thể tích đa giác giải tích, có/không lip, shaping và final, ±1 ULP ở biên chạm, dư ≤0, sai pose/kit/catalog, cờ xác nhận giả và đa giác chạm mũi đều bị kiểm tra.
| Phép thử | Giải tích | Đo |
|---|---|---|
| Synthetic có lip 1,5 mm, cữ danh định / chóp / cao cữ bước 2 (mm) | 18,5 / 19 / 3 | 18,5 / 19 / 3 |
| Fixture không lip, thể tích cữ bước 1, 64 đoạn (mm³) | 14,835912640937785 | 14,835912640937783 |
| V − E + F, thành phần, tự giao | 260 − 774 + 516 = 2, 1, 0 | 2, 1, 0 |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 IMPLANTVN_DEMO_BUNDLE_DIR · PythonSlicer 3.9.10 scripts/bench_v2_29_drill_protocol.py --real và Slicer 5.8.1 Qt/MRML --python-script cùng file PASS real_lower và real_upper, exit 0.
Hai mẫu dùng khe cung, trục nhai, đỉnh xương từ phân đoạn CBCT. Mỗi mẫu 3 bước ESTIMATED, requires_doctor_confirmation=True, danh định 17 mm, chóp 17,5 mm, Euler 2, 0 tự giao, SO(3) đạt. Góc sai, thiếu chiều dài hoặc mũi → BLOCKED.
Kit mô phỏng V2-03, góc và thành theo config/presets/guide_bsr_observed.json. Chỉ lấy mẫu Ø từ [Blue Sky Bio](https://blueskybio.com/store/biomax-guided-surgical-kit). Thứ tự mô phỏng, chưa có kit hãng xác nhận cho hai ca.
Đổi hàng Qt thay node đúng hình, lỗi xóa bảng và node. Đã sửa lỗi thoát 139 khi PythonQt hủy widget bằng ngắt callback trước deleteLater, kiểm chạy lại thoát 0.
PYTHONPATH=$PWD · .venv chung, PythonSlicer và Slicer nạp /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-29/ivn/__init__.py · OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.
python -m pytest -q -n 1 tests/test_v2_29_drill_protocol.py tests/test_guide.py tests/test_report_k14.py tests/test_v2_03_catalog_sleeve_kit.py tests/test_safety_link.py → 143 passed in 27.03s.
check_portability.py → 0 violations. check_windows_readiness.py → 234 files, 0 findings. Quét riêng 5 tệp Python cũng 0 và AST 3.9 đạt. Chưa chạy máy trạm Windows, chưa nghiệm thu lâm sàng.
python scripts/check_wp_gate.py --wp V2-29 --base main → OK. git diff --cached --check sạch.
