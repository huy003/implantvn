# V2-UX-PREP · team/V2-UX-PREP · 14/12/2026
Gốc 087ab46. Sửa riêng scripts/slicer_l5_widgets_check.py và viết docs/design/V2_UX_CHAIRSIDE_PLAN.md. Không sửa ivn/, slicer/, contract hoặc preset.
M2-04 so nguyên nhãn khoảng cách, bấm nút thật theo tên mới, kiểm hai nhãn cảnh báo, tiêu đề, bán kính, 11 độ sâu, trục/vòng hữu hạn và dấu chóp.
Thiết kế 4 trang ánh xạ 9 bước, giữ ReviewGraph, WorkflowGate, mốc và ngưỡng theo hàm. Đường gợi ý và đóng gói là đề xuất cho V2-UX.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K5_sinus_graft_bone_dossier.md, x/tech/functions.sqlite BlueSkyPlan.exe!0x1406967a0, 0x140ee9b30, 0x140cff2a0, 0x140c7cba0, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml và 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/wizard.xml (8 wizard, 85 bước).
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/Dental-CBCT-Viewer/src/core/measureStats.ts, Dental-CBCT-Viewer/src/core/boneQuality.ts, DentCraft/crates/dentcraft-workflow/src/lib.rs, SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py, Slicer-FSP/Modules/RegisterModule/RegisterModule.py.
BSR_VS_OSS: Giữ thước mm và đo góc tách với GV. Đối chiếu vòng 60% bán kính với boneQuality.ts, giữ từ chối thiếu mẫu, không phân loại xương theo GV. Tách trang UI khỏi đồ thị duyệt.
GENERALIZATION: Thước 3–4–5 → 5.000 mm, góc vuông → 90.00°, MPR +30° sâu 4 mm. Test chọn lọc kiểm affine xoay, voxel bất đẳng hướng, thiếu vòng, NaN và ngoài ảnh.
Môi trường LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1, IMPLANTVN_DEMO_BUNDLE_DIR cục bộ. .venv chung và PythonSlicer import ivn tại /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-UX-PREP/ivn/__init__.py.
REAL_CASES: PythonSlicer kiểm GV trục và vòng 11/11 trên real_lower và real_upper. Slicer 5.8.1 Qt/MRML thật chạy slicer_l5_widgets_check.py PASS 2/2, exit 0. Dùng bundle đã phân đoạn.
Slicer --no-splash --no-main-window --additional-module-paths slicer/ImplantVN --python-script scripts/slicer_l5_widgets_check.py
M4-01 ESTIMATED không có TRE độc lập. M2-04, M2-02 PASS cả hai. M7-02/M7-03 chặn IOS thiếu mốc, đối chứng dương chỉ trên trụ tổng hợp (5,024953 mm). M7-04 Ti-base nháp PASS.
STL real_lower 38 496 mặt, dày tối thiểu 2,638 mm. real_upper 49 036 mặt, 2,622 mm. Đối chiếu header, kích thước tệp và metadata tại chỗ.
M6-03 chặn undercut sai. Preview 0,38 mm tách STL 0,23 mm RESEARCH ONLY. Không bước nào approved, can_export_report() vẫn false.
python -m pytest -q slicer/ImplantVN/tests/test_reslice_measure_step.py tests/test_a1133_bone_graft_catalog.py tests/test_audit_a1133.py -k 'reslice_measure_step or profile' → 36 passed, 44 deselected. Không chạy full pytest theo yêu cầu.
python scripts/check_portability.py → OK, 0 vi phạm.
Cần review độc lập. Chưa chạy Windows hoặc nghiệm thu lâm sàng. Không dùng điều trị thật.
