# V2-28 · team/V2-28 từ 33f47b3 · Chờ kiểm chéo độc lập
Tái hiện test_vns_autoplan_cancelled_on_step_change_and_pose_drag trước sửa, AttributeError ở _clear_autoplan khi kéo trụ.
ImplantEditPanel đọc multi_panel và multi_box qua getattr. _drop_multi giữ tên gọi cũ _close_multi và tách panel trước khi gập để tránh dọn hai lần khi Qt phát tín hiệu.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K4_multi_implant_dossier.md §2.2, x/tech/functions.sqlite BlueSkyPlan.exe!0x1406d5470 và !0x1405eb930, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml và 01_Original_Archive-004.7z → BlueSkyPlan/BlueSkyPlan4/wizard.xml.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py:258,684 và Slicer-FSP/Modules/DentImplImaging/DentImplImaging.py:777,1555–1568.
BSR_VS_OSS: Giữ luồng gợi ý và kiểm tra cặp riêng như BSR. Theo mẫu Slicer kiểm tra thành phần tùy chọn trước khi gọi, vẫn hủy VNS và cập nhật tay kéo chính khi thiếu ngăn nhiều trụ. Không thay đổi thuật toán hoặc ngưỡng.
GENERALIZATION: 4 test synthetic dùng object.__new__ với widget chưa dựng, gợi ý cũ khi refresh, tay kéo chính, MultiImplantPanel có trụ nháp. Kiểm tra đổi pose, rời bước và dọn lại chỉ dispose một lần.
PYTHONPATH=$PWD · .venv dùng chung nạp /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-28/ivn/__init__.py · OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1.
python -m pytest -q -n 1 · test_audit_v2ux.py, test_v2_28_implant_edit_new_guard.py, test_v2_24_multi_implant_ui.py, test_implant_edit.py → 66 passed in 4.57s.
python -m pytest -q -n 1 slicer/ImplantVN/tests → 381 passed, 4 skipped, 3 warnings in 147.33s. Cảnh báo DeprecationWarning từ auto_window_specs(start_index=...).
python -m pytest -q -n 1 (tests/) → 5822 passed, 42 skipped, 3 xfailed, 50 warnings in 2721.80s (0:45:21).
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 · IMPLANTVN_DEMO_BUNDLE_DIR · Slicer 5.8.1 Qt/MRML scripts/slicer_multi_implant_check.py PASS real_lower và real_upper, kéo, hủy, đổi kit, đổi ca hoặc bước, ReviewGraph không đổi.
PythonSlicer 3.9.10 nạp đúng ivn từ V2-28, scripts/slicer_multi_implant_check.py PASS real_lower và real_upper với cùng kết quả như Qt/MRML.
Cả hai BLOCKED, real_upper sinus_unknown. Cầu kín 12.520 và 9.532 mặt, góc 6°, khe trụ 9,45808 mm và khe sleeve 8,42691 mm. Pose, kit và ngưỡng mô phỏng, chưa nghiệm thu lâm sàng hoặc kiểm trên Windows.
Slicer 5.8.1 scripts/slicer_chairside_check.py PASS real_lower và real_upper. Mỗi ca kéo trụ trong cả hai luồng demo, 6 lần bấm ở 4 bước, 7 lần ở 9 bước. Audit chặn S2 trước rà soát S1, đóng cảnh PASS.
check_portability.py mặc định và quét riêng hai tệp sửa đều 0 vi phạm. Kiểm tra AST Python 3.9 không còn điểm đọc trực tiếp self.multi_panel hoặc self.multi_box.
python scripts/check_wp_gate.py --wp V2-28 --base main → OK. git diff --cached --check sạch.
