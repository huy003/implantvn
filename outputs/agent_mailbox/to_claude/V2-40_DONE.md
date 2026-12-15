# V2-40 · team/V2-40 từ main 3a4d05f · chờ kiểm chéo độc lập
ProstheticPanel giữ presenter, margin, đáy mão và Ti-base thủ công cùng ca kiểm định. Đổi pose, FDI hoặc IOS chỉ hủy nháp phụ thuộc và tác vụ in. Thiếu bước 6 chặn tạo và công bố mẫu in.
GuideExportPanel chỉ cho phép thao tác khi vai trò clinician và is_intake_blocked is False. Giữ require_export, kiểm lại đầu vào khi công bố và giữ nguyên ReviewGraph, G1–G3.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/{K3_guide,K9_prosthetic_mesh}_dossier.md, x/tech/functions.sqlite BlueSkyPlan.exe!0x1400454e0, 0x140261570 và BSP_CAD.dll!0x18004ae70, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_ChangeLog.txt, 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/wizard.xml.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/Slicer-FSP/Modules/VirtualProsth/VirtualProsth.py:1062–1105 và SurgicalGuide/SurgicalGuide.py:938–979.
BSR_VS_OSS: Wizard BSR dọn mão và máng theo điều kiện đầu vào. Slicer-FSP tách ngắt quan sát khi rời module và đặt lại node khi đóng cảnh. Giữ vòng đời ca của ImplantVN và kiểm riêng phụ thuộc của nháp.
GENERALIZATION: tests/test_v2_40_panel_regressions.py kiểm đổi pose, FDI, IOS, rời bước, có hoặc thiếu Ti-base, kết quả muộn, thiếu bước 6, gate khóa, thiếu hoặc không xác định trong demo và kiểm định.
PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 · import ivn; print(ivn.__file__) → /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-40/ivn/__init__.py (.venv chung, PythonSlicer và Slicer).
pytest -q -n 1 · 4 lỗi trước vá → 4 failed in 1.66s · sau vá → 4 passed in 1.22s · 4 file cũ + V2-40 → 110 passed, 1 xfailed in 29.86s (AUDIT-V204 P2-1 có sẵn).
pytest -q -n 1 tests/test_v2_37_* slicer/ImplantVN/tests → 577 passed, 4 skipped, 3 warnings in 171.65s (0:02:51). V2-33 nằm tại slicer/ImplantVN/tests/test_v2_33_guide_insertion_drill_ui.py.
python -m pytest -q -n 1 tests → 5946 passed, 42 skipped, 3 xfailed, 50 warnings in 2508.67s (0:41:48)
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles · PythonSlicer 3.9.10 PASS real_lower và real_upper.
scripts/slicer_prosthetic_print_check.py · PythonSlicer real_lower F=125126, real_upper F=133640, cả hai Euler=2 components=1 hits=0 sampled_min=1.358.
Slicer 5.8.1 cùng script · real_lower / real_upper 3 templates, collisions, MRML, ReviewGraph PASS. Kiểm dọn node khi rời bước, đổi ca và Clear(0).
scripts/slicer_insertion_and_drill_check.py · PythonSlicer real_lower 0.097758% -> 0.024306%, real_upper 0.000000% -> 0.277407%, backend=vtk steps=3 Euler=2.
Slicer 5.8.1 cùng script · real_lower / real_upper PASS 2 previews, reference, 0/NaN/reverse/kit BLOCKED, steps=3 Euler=2, pose clear, dispose, ReviewGraph unchanged. Case switch PASS.
check_portability.py → OK: 0 portability violations found. check_windows_readiness.py ivn slicer scripts → Windows readiness: 254 files, 0 findings (advisory)
python scripts/check_wp_gate.py --repo "$PWD" --wp V2-40 --base main → OK: WP V2-40 passed anti-shortcut & anti-overfit gate.
Chỉ kiểm thử kỹ thuật trên macOS, ESTIMATED. Chưa chạy máy trạm Windows hoặc nghiệm thu lâm sàng.
