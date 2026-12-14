# V2-22 · BSP-M3-02 · team/V2-22 · Chờ kiểm chéo độc lập codex2/gpro
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K8_segmentation_dossier.md và x/tech/functions.sqlite · BlueSkyPlan.exe!0x140d65f80, 0x140d77720, 0x140d798e0, 0x140856130, 0x140847b80 (mô hình, biên patch, hủy, hàm và láng giềng), Splint.exe!0x1403da610 (truyền ID). Ma trận C05/C08.
/Users/dinhphuhuy/Desktop/blue/x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_CNNRuntime_models_models.xml và 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/CNNRuntime/models/models.xml · CT_teeth_segmentation, CT_tooth_seg_i_3d.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/ToothSeg/toothseg/toothseg/postprocess_predictions/border_core_to_instances.py và assign_majority_tooth_labels.py, ToothSeg/toothseg/datasets/toothfairy2/gt_instances.py, SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py:441–499.
Cùng kho OSS · dentistry-implant-planner/dentistry/instances.py và merge.py (tách theo hàm), Dental-CBCT-Viewer/src/core/toothSetup.ts:31–65 (PCA), Dental-Segment/code/nnUNetTrainer_noMirror.py, SlicerAutomatedDentalTools/AMASSS_CLI/AMASSS_CLI.py:469–477.
BSR_VS_OSS: Giữ điểm chọn, liên thông 6, trạng thái hủy và hòa V2-11. Giữ nhãn theo hàm 3/4 của DentalSegmentator, chấp nhận instance FDI hoặc ánh xạ tường minh. Tách vùng dính theo khoảng cách vật lý 3D, kiểm lại thành phần chứa seed. Không dùng đảo lớn nhất hay suy FDI từ ID tùy ý.
ivn.tooth_isolate.isolate_tooth kiểm lưới và miền của runner_fn. SDF có dấu từ hai EDT trên ROI, mesh_offset.iso_surface dùng VTK Flying Edges trong Slicer, marching tetrahedra ở .venv. Kiểm manifold, Euler, tự giao cả cặp chung đỉnh trên đỉnh LPS.
ToothSegStep.submit → measurements, set_context/cancel loại tác vụ cũ kể cả A→B→A. ESTIMATED, draft_ai, requires_doctor_confirmation=True. Không sửa ReviewGraph, UI shell hoặc G1–G3.
GENERALIZATION: 4 pose × 2 hàm, 160 phép so với khoảng cách bình phương nguyên trên 4 lưới, cạnh tranh khác lát, ID 70001, chạm chéo, FOV, lỗ xuyên, phản chiếu, shear, NaN/Inf, nhầm hàm, runner sai affine hoặc lấn mask đều có kiểm riêng. 20 pose chặn click đúng biên nửa voxel và lệch 1e−8 voxel ngoài mask.
| Phantom | Giải tích | Đo |
|---|---|---|
| 345 voxel, bước 0,5 × 0,75 × 1,25 mm | 161,71875 mm³, dài 21,25 mm, eo k=10 | đúng cả 8 tư thế, 1 mảnh χ2, 0 tự giao |
| Đảo nhỏ có seed, cạnh răng khác | 3 × 3 × 11 mm³ | 99 mm³ |
| Chuyển tiếp xương k<12, bước 1 mm | cổ k=11,5 | 11,5 mm. Không có xương hoặc eo trên trụ đều → null |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer 3.9.10 scripts/bench_v2_22_tooth_isolate.py --real qua IMPLANTVN_DEMO_BUNDLE_DIR · real_lower và real_upper dùng mask DentalSegmentator lưu sẵn. Điểm chọn mô phỏng từ hai cực đại độ sâu cạnh khe. FDI gợi ý, chưa có nhãn chuẩn từng răng.
real_lower · cạnh khe 47, chọn 46. Mask 465,880 mm³, mặt ngoài 465,443 mm³, giữ khoang kín 0,256 mm³ trong mask. Trục LPS (0,001332, −0,170259, 0,985398), dài 22,529 mm, chóp đến mốc cổ 13,557 mm, 27.532 mặt.
real_upper · cạnh khe 25, chọn 24. Mask 482,215 mm³, mặt ngoài 480,366 mm³. Trục LPS (0,060268, 0,032337, −0,997658), dài 19,037 mm, chóp đến mốc cổ 9,519 mm, 9.380 mặt.
Cả hai kín 1 mảnh χ2, 0 tự giao. VTK stencil khớp vỏ ngoài từng voxel. Xoay và dịch giữ mask, đỉnh và mốc sai số ≤1e−10 mm. Chặn seed nền, seed đối hàm, FDI lệch hàm và kết quả muộn.
Chóp và đỉnh thân là cực chiếu trên trục PCA. Mốc cổ ước lượng qua thay đổi tiếp xúc xương, chưa đo CEJ. Một click vào nhãn dính giữ cả thành phần nếu thiếu seed cạnh tranh hoặc runner. Chưa chạy ToothSeg GPU, widget, Windows hay nghiệm thu lâm sàng.
PYTHONPATH=$PWD · .venv chung và PythonSlicer nạp /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-22/ivn/__init__.py. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.
pytest -q -n 2 --dist loadfile · V2-22 (54 bài), V2-05, V2-11, test_seg_post*, test_fdi* → 223 passed in 23.75s.
pytest -q -n 2 --dist loadfile toàn kho, thu thập trước khi thêm tệp test mới → 5678 passed, 42 skipped, 3 xfailed, 50 warnings in 1771.00s. Bộ 223 bài chạy trên bản cuối.
check_portability.py → 0 vi phạm cả mặc định và quét riêng 4 file Python. check_wp_gate.py --wp V2-22 --base main → OK. git diff --cached --check sạch.
