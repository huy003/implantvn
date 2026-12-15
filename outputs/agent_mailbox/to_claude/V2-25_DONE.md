# V2-25 · team/V2-25 · 15/12/2026 · Chờ kiểm chéo độc lập
Mốc main 33f47b3, cây 7e7cde6. Chỉ thêm CSV và báo cáo 15/12, hai panel S7, test V2-25 và thư này. Giữ nguyên tài liệu cũ và tracker.
TRACKER_IDS: 60/60 nhóm A của 13 WP có kiểm chéo PASS. Giữ 41 mục B, 3 OPEN và 5 REVIEW ở nguồn. Kiểm path / AST / commit trên cây main bằng test_main_snapshot_paths_ast_and_commit_ancestry.
Tracker | 145 | 131 | 14
CSV | 288 | 92 | 82
35/35 vượt L0, tăng 7, giữ 28. L4+ 34, L5+ 20, L6+ 12, L7 0. M3-02 và M4-03 có E2E PythonSlicer, chưa có widget. M6-05 vẫn L3 vì drill_stop bị chặn.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/ · x/kb/K3_guide_dossier.md, x/tech/functions.sqlite BlueSkyPlan.exe!0x14025d990, 0x140b532d0, 0x140b51fb0, 0x140bbeb50, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml và 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/wizard.xml.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/ · SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py, Slicer-FSP/Modules/SurgicalGuide/SurgicalGuide.py, Dental-CBCT-Viewer/src/core/guideBuilder.ts, DentCraft/crates/dentcraft/src/contacts_step.rs.
BSR_VS_OSS: Giữ vòng đời cửa sổ trong wizard BSR. Dùng tín hiệu Qt/MRML như SegmentationWidget để gỡ ngay bản xem trước hết hiệu lực. Không đổi thuật toán CAD, G1–G3 hay cổng duyệt.
GENERALIZATION: 5 tín hiệu, đổi trong lúc chờ worker, áp kích thước, giữ ô đang nhập, thay bundle trùng mã và vùng nhớ mảng, ép id trùng, thiếu hoặc khuyết thông số làm khít, giữ cảnh báo chưa hội tụ.
V219 thay id bằng tham chiếu chỉ so đồng nhất cùng mã ca. Có thông báo thiếu thông số ở UI. P2-2 trong biên bản về tham số thừa khi tắt làm khít ở chairside_export.py nằm ngoài phạm vi được giao.
PYTHONPATH=$PWD, OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1. Venv chung và PythonSlicer đều nạp /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-25/ivn/__init__.py.
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1, IMPLANTVN_DEMO_BUNDLE_DIR, Slicer 5.8.1 Qt/MRML scripts/slicer_window_check.py và PythonSlicer --read-back PASS real_lower / real_upper. FDI, pose, hai mốc mô phỏng.
Cửa sổ đặt 2 × 2 / 1,5 × 1,5 mm. VTK đo 2,010636 × 2,042426 / 1,500458 × 1,526196 mm. 47.876 / 62.012 mặt, Euler −2, 1 mảnh, 0 cạnh biên và 0 tự giao.
Thành 2,604453 / 2,602917 mm ≥ 2,601168. Hở sleeve ≥ 4,740080 / 1,443040 mm. Cả hai chặn đè sleeve, thành mỏng và đo dưới 3 mm, không xuất tệp bị chặn.
Slicer --python-code chạy lại _run_case từ slicer_window_check, dựng nháp mới rồi đổi từng điều khiển. 10/10 lần trên hai hàm gỡ node ngay, khóa xuất và giữ kích thước đang nhập trước poll. Đổi về giá trị cũ vẫn phải dựng lại.
Slicer scripts/slicer_l5_widgets_check.py PASS cả hai, exit 0. GV 11 độ sâu chưa hiệu chuẩn, Ti-base 11,095 / 14,582 mm³, preview 0,38 và xuất 0,23 mm, chặn đầu vào sai.
pytest -q -n 1 nhóm giao → 101 passed, 1 warning in 387.69s (0:06:27). Mẫu tests/test_v2_17_*.py không có tệp, dùng tests/test_audit_v217.py. Cảnh báo start_index cũ.
Lỗi nền tests/test_audit_v2ux.py::test_vns_autoplan_cancelled_on_step_change_and_pose_drag tái hiện riêng cả main 33f47b3 lẫn V2-25. Test bỏ qua __init__, thiếu multi_panel trong ui/implant_edit.py:338. Ngoài phạm vi sửa, chặn merge.
Slicer 5.8.1 test_v2_14_guide_ui_options.py PASS real_lower / real_upper. 41.176 / 54.256 mặt, 1 mảnh, 0 tự giao, RMS khớp V2-14, giữ đường viền sửa tay.
check_portability.py mặc định và quét riêng 3 tệp Python → OK, 0 vi phạm. check_windows_readiness.py 227 tệp, 1 cảnh báo SUBPROCESS_UTF8 có sẵn ở check_wp_gate.py:92. check_wp_gate.py --wp V2-25 --base main → OK.
Kết quả kỹ thuật ESTIMATED, không thay nhãn duyệt. Chưa thử Windows, suy luận nnU-Net mới trên hai ca, hiệu chuẩn hoặc nghiệm thu lâm sàng.
Hồi quy pytest -q -n 1 tests slicer/ImplantVN/tests → 1 failed, 6198 passed, 46 skipped, 3 xfailed, 53 warnings in 3483.65s (0:58:03). Chỉ lỗi nền multi_panel nêu trên, Lead giao V2-28.
Lượt toàn bộ thu thập trước khi thêm test V2-25. Tệp mới trên bản cuối → 17 passed in 7.85s. Lặp slicer_l5_widgets_check.py trên bản cuối → real_lower và real_upper PASS, exit 0.
