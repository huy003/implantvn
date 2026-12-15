# V2-33 · BSP-M6-01, BSP-M6-05 · team/V2-33 · Chờ kiểm chéo codex2/gpro
GuideExportPanel Bước 7 giữ hướng tự động theo mặt nhai của vùng cắt quanh trục implant. Đường tham chiếu dùng hai điểm thế giới qua ivn.frames. Vector LPS đi từ miệng vào mô.
Đo nháp trên vùng phủ với khe 0,38 mm. Đổi hướng hủy kết quả và tác vụ cũ. Mỗi lần dựng và xuất đều tự đo lại theo preset riêng. Không thay đổi ReviewGraph hoặc cổng G1–G3.
DrillProtocolPanel tạo khi bung nhóm, xóa cữ khi đổi kit, pose, ca và dispose khi gập hoặc rời bước. Chỉ dùng kit V2-03 và ống mô phỏng độc lập với máng trên ca mẫu, trụ ngoài catalog Ø4 × 10 mm.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/findings/R_H_insertion_nav_L3.md §1 và x/kb/K3_guide_dossier.md, x/tech/functions.sqlite Splint.exe!0x14034d6f0, 0x14087d400, 0x14105bfd0 và BlueSkyPlan.exe!0x1405eb930, 0x1407ecf80. Ma trận E07–10, E15.
BSR_FILES: /Users/dinhphuhuy/Desktop/blue/x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/Launcher_docs_html5_en-us_Splint_Module.htm §Remove Undercuts và 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/wizard.xml · Surgical Guide Wizard.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/DentCraft/crates/dentcraft-design/src/axis.rs, DentCraft/crates/dentcraft/src/axis_step.rs, Dental-CBCT-Viewer/src/core/guideValidate.ts, Slicer-FSP/Modules/SurgicalGuide/SurgicalGuide.py.
BSR_VS_OSS: Giữ dấu z theo hàm, kiểm cùng chiều trục và mặt nhai, 5 tia VTK của ivn.insertion trên lưới kín. Giữ kết quả mới nhất như DentCraft. Không lấy ngưỡng góc tìm kiếm hoặc độ sâu khoan cố định OSS. Đối chiếu catalog V2-29.
Hướng thủ công chỉ quét độ sâu theo ios_crop_ivn với strict_cut và nắp vuông góc, không tự xoay về vành hở. Panel cửa sổ riêng chỉ hỗ trợ hướng tự động, chặn thay hướng âm thầm.
GENERALIZATION: Synthetic hai hàm, vector 0/NaN/Inf/ngược/vuông góc, line thiếu điểm, đổi rồi hoàn tác, hủy worker, sai catalog/kích thước hoặc ca phòng khám, mọi độ sâu lỗi đều bị chặn.
| Phép thử | Giải tích | Đo |
|---|---|---|
| Hộp, bốn tam giác đầu mút thuộc vùng phủ, hai hàm | 36/72 mm² | 50%, đạt ở 0,5 và BLOCKED dưới 1 ULP |
| Kit mô phỏng, chóp và đặc trưng Euler | 17,5 mm và 2 | 17,5 mm và 2 |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 IMPLANTVN_DEMO_BUNDLE_DIR · PythonSlicer 3.9.10 scripts/slicer_insertion_and_drill_check.py PASS VTK tự động → nghiêng 5° real_lower 0,097758% → 0,024306%, real_upper 0% → 0,277407%.
Slicer 5.8.1 cùng script PASS hai ca, 2 preview mỗi ca khớp hướng, tỷ lệ và nắp. Line LPS đúng, 0/NaN/ngược/thiếu kit BLOCKED, 3 cữ Euler 2. Đổi pose, ca, bước gỡ node. ReviewGraph bất biến.
Slicer 5.8.1 scripts/slicer_l5_widgets_check.py nguyên vẹn PASS hai mẫu, preview 0,38 mm và xuất 0,23 mm, chặn đầu vào lỗi.
scripts/slicer_chairside_check.py PASS cả hai mẫu, 4 và 9 bước demo, audit chặn S2 khi S1 chưa duyệt, đóng scene sạch.
Qt 5 ép NaN vào đầu mút spin. Dành hai biên ±1000 làm giá trị lỗi, hỗ trợ thu nhỏ vector. Đây là giới hạn ô nhập.
PYTHONPATH=$PWD · .venv chung, PythonSlicer và Slicer dùng /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-33/ivn/__init__.py · OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.
pytest -q -n 1 nhóm 5 file theo thư → 99 passed, 2 skipped (VTK ngoài Slicer), 1 cảnh báo API start_index cũ, 38,40 s.
pytest -q -n 1 slicer/ImplantVN/tests → 450 passed, 4 skipped, 3 warnings. Kiểm AST Python 3.9 đạt.
check_portability.py → 0 violations. check_windows_readiness.py → 243 files, 0 findings. check_wp_gate.py --wp V2-33 --base main → OK.
Mọi kết quả ESTIMATED, requires_doctor_confirmation=True. Chưa chạy máy trạm Windows hoặc nghiệm thu lâm sàng.
