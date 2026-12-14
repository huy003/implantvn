# V2-24 · team/V2-24 từ 654e029 · Chờ kiểm chéo độc lập
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K4_multi_implant_dossier.md, K9_prosthetic_mesh_dossier.md và x/tech/functions.sqlite · BlueSkyPlan.exe!0x1405eb930/0x140b2e640/0x140e18670/0x1407ebe50, BSP_CAD.dll!0x180106b10/0x180108510/0x18004ae70.
Đối chiếu x/tools/output/BlueSkyPlan_Anatomy/report.json, snippets/texts/BlueSkyPlan4_wizard.xml (Position Crowns), inventory/all_files.csv và 01_Original_Archive-004.7z → BlueSkyPlan/BlueSkyPlan4/{wizard.xml,CNNRuntime/models/models.xml,catalog/teeth/catalog_Mitch_Hurst_Pontic_Library.bsc (danh mục)}.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/Dental-CBCT-Viewer/src/core/guideValidate.ts:69–140, dentistry-implant-planner/dentistry/implants.py:60–86, DentCraft/crates/{dentcraft-case/src/case.rs:215–255,dentcraft-workflow/src/lib.rs:362–381,dentcraft-design/src/contacts.rs:22–50}, SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py:185,423.
BSR_VS_OSS: B08/B09/H02, D10/F14. Nhãn theo cặp và kit như BSR. Dùng GJK của V2-21 cho cả cặp song song, xa, đảo trục và thân/lip sleeve. Tách khe, cận dưới và độ xuyên UNKNOWN. Sắp nhịp theo cung như DentCraft, không lấy mặc định cho phép xuyên.
Bước 7 đóng mặc định. Trụ nháp dùng PlacementEditor riêng. Gập ngăn ẩn trụ, đổi kit, bước hay ca xóa nháp. Khi đổi đầu vào, xóa node và kết quả đồng bộ, hủy qua Event giữa các lượt đo. Lệnh native đang thực thi có thể chạy hết trước điểm hủy kế tiếp.
Đo riêng dùng check_common_insertion_path và planner._site_clearances do API tổng hợp yêu cầu mão đã xác nhận. Xem cầu chạy evaluate_multi_implant_plan, giữ blocked khi thiếu giải phẫu. Node ESTIMATED không lưu cùng cảnh, không ghi ReviewGraph.
GENERALIZATION: Synthetic 2–6 trụ (1–15 cặp), qua đường giữa, 3 phép quay, phản chiếu, sai kit/cỡ, thiếu và rỗng mask xoang, va sleeve, hủy trước lẫn sau khi worker trả về. Giữ G1–G3 và mọi ngưỡng của lõi.
| Phantom | Đáp án giải tích | Đo |
|---|---|---|
| Trụ song song Ø4 mm, sleeve Ø6 mm, bước 8 mm | tâm/mép/ống 8/4/2 mm, 0° | 8/4/2 mm, 0° |
| Mão BL 6, MD 5,5, cao 5 mm | cổ rộng 90%, z=2,5 mm | 32 đỉnh biên, đúng cả hai trụ |
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 · IMPLANTVN_DEMO_BUNDLE_DIR · PythonSlicer 3.9.10 và Slicer 5.8.1 Qt/MRML scripts/slicer_multi_implant_check.py PASS real_lower R45–47 và real_upper R14–16.
Mép 9,45808 mm, phân kỳ 6°, khe sleeve 8,42691 mm. Cầu kín 1 mảnh, Euler 2, 0 tự giao, 12.520/9.532 mặt. Cả hai BLOCKED, hàm trên sinus_unknown và xoang UNKNOWN. Kéo trụ xóa cầu cũ, không đổi trạng thái hay phiên bản ReviewGraph.
Qt/MRML đã thử hủy giữa chừng khi kéo trụ còn lại, đổi kit, nạp real_upper từ real_lower, rời S7 về S5. Ẩn/hiện khi gập ngăn và xóa transform khi rời bước đều PASS.
FDI, kit, pose, ngưỡng, mốc và xác nhận mô phỏng. Dùng bao lồi phần cổ IOS đăng ký làm đại diện nướu, đối diện từ mask. Cầu ngoài cùng cỡ mão, kiểm tĩnh. Chưa kiểm trên Windows hay nghiệm thu lâm sàng.
PYTHONPATH=$PWD · .venv chung và PythonSlicer nạp /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-24/ivn/__init__.py. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.
python -m pytest -q -n 2 --dist loadfile · 6 tệp V2-24, implant_edit, V2-UX, AUDIT-V210, V2-21, AUDIT-V221 → 136 passed in 41.29s.
Pytest mặc định (tests/) chạy song song quá trình triển khai → 5678 passed, 42 skipped, 3 xfailed, 50 warnings in 1721.42s. Toàn bộ slicer/ImplantVN/tests trên bản cuối → 371 passed, 4 skipped, 4 warnings in 136.05s.
Slicer 5.8.1 · slicer_implant_edit_check.py PASS R46 phantom. slicer_l5_widgets_check.py PASS real_lower/real_upper, lát cắt 30° và 4 mm, Ti-base, xem thử máng 0,38 mm và xuất nghiên cứu 0,23 mm.
slicer_chairside_check.py PASS real_lower và real_upper, 6 lần bấm (4 bước), 7 lần (9 bước), audit chặn S2 trước rà soát S1. Đóng cảnh PASS. Có cảnh báo IMK macOS khi thoát, mã thoát 0.
check_portability.py mặc định và quét riêng tệp Slicer → 0 vi phạm. check_wp_gate.py --wp V2-24 --base main → OK. git diff --cached --check sạch.
