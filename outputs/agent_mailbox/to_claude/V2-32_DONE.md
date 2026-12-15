# V2-32 · BSP-M2-03 · team/V2-32 · Chờ kiểm chéo codex2/gpro
Nâng cao → Bước 2 → Cung hàm & Pano / CPR · NHÁP. Chọn cung hoặc đặt ≥3 mốc trên lát ngang. Sau lần dựng đầu, chỉnh điểm xóa ảnh cũ ngay và dựng lại sau 220 ms.
PanoStepWidget dùng display_node CBCT hiện hành. PanoStepPresenter riêng, không truyền mask. Qt hiển thị MIP và lát dọc pháp tuyến, trượt theo chiều dài cung. ESTIMATED, draft_ai, requires_doctor_confirmation=True.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K2_canal_dossier.md, x/kb/exhaust/shards/R-31_final_exhaust.jsonl, x/tech/functions.sqlite BlueSkyPlan.exe!0x1408adad0 (kiểm tra cung), 0x1402b99f0 (PanoramicRTG), 0x1401e3bf0 (bề dày), 0x1401f16d0 (CCurvedSlice), 0x140d4e2d0 (mốc), 0x1409e05b0 và 0x1409e0a60 (cửa sổ).
Đã đối chiếu x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml và 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/wizard.xml (centerCurvedSlice, setUpWorkSpace3DPanoramicCS). Tracker R31-02, R32-01.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/Slicer-FSP/Modules/DentImplImaging/DentImplImaging.py, SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py, Dental-CBCT-Viewer/src/core/{cprEngine,cprMath,archCurve,archDetect}.ts, dentistry-implant-planner/dentistry/plan_geometry.py.
BSR_VS_OSS: Giữ cảnh báo kiểm cung và cửa sổ BSR. Dùng Markups như Slicer-FSP và trượt theo cung như Dental-CBCT-Viewer. Giữ spline, pháp tuyến, nội suy và kiểm FOV của ivn.pano với affine đầy đủ vì cprEngine.ts giả định ảnh thẳng trục.
GENERALIZATION: Phantom lưới không đẳng hướng xoay 0°, 30°, 180°, đảo thứ tự mốc. Từ chối điểm chưa đặt, trùng, NaN, ngoài FOV, chỉ số sai. Đổi ca, khóa bước, tư vấn đều gỡ panel. Không đổi G1–G3 hay contract.
| Phantom | Giải tích | Đo |
|---|---|---|
| CPR, 3 tư thế × đầu/giữa/cuối cung | GV = 500 + x + 2y + 3z, LPS mm | Δ tối đa 3,0471 × 10⁻⁵ GV sau float32 |
PYTHONPATH=$PWD, OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1. .venv chung, PythonSlicer 3.9.10 và Slicer đều nạp /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-32/ivn/__init__.py.
pytest -q -n 1 test_v2_32_pano_cpr_ui.py test_wp02_pano.py test_v2_ux_chairside.py test_slicer_shell.py → 79 passed in 14.26s. Bổ sung test_pano_step.py test_v2_12_autoplan_interaction.py test_pano_extra.py → 76 passed in 22.32s.
pytest -q -n 1 slicer/ImplantVN/tests → 444 passed, 4 skipped, 3 warnings in 232.49s. Cảnh báo auto_window_specs từ guide_window_step.
pytest -q -n 1 toàn repo (tests/) dừng theo chỉ đạo Lead tại 55% → 3306 passed, 5 skipped, 3 xfailed, 48 warnings in 1755.89s. Chưa kết luận toàn bộ repo.
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 · PythonSlicer kiểm giá trị và Slicer 5.8.1 --no-main-window scripts/slicer_pano_cpr_check.py PASS real_lower (16 mm), real_upper (16 mm vượt FOV bị chặn, chọn 6 mm qua UI).
Hai ca dùng mốc thao tác mô phỏng theo mask tại chỗ. Sửa mốc đổi cả hai hash, trượt đổi lát, thay cửa sổ không đổi voxel, FDI và ReviewGraph bất biến.
Rời bước, tắt nâng cao, đổi ca và Clear(0) khi còn hẹn giờ đều gỡ observer, hủy ảnh, xóa node cung và display tạm, giữ cung ngoài panel khi rời bước.
scripts/slicer_chairside_check.py nguyên bản PASS real_lower và real_upper, four=6, nine-demo=7. Audit chặn Bước 2 trước khi duyệt Bước 1. Đóng scene PASS.
check_portability.py mặc định và 5 file Python → 0 vi phạm. check_windows_readiness.py → 244 file, 0 phát hiện. check_wp_gate.py --wp V2-32 --base main → OK.
Thử nghiệm kỹ thuật trên macOS. Chưa chạy máy trạm Windows, chưa nghiệm thu lâm sàng.
