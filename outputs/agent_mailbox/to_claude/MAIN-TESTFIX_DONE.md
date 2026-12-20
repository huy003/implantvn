# MAIN-TESTFIX · team/MAIN-TESTFIX từ 9da1d406 · chờ kiểm chéo độc lập
- Mẫu hãng tách ba ví dụ, để trống kích thước và không tự xác nhận. Không đổi validator, hợp đồng, dung sai hay cổng duyệt.
- Bản gốc bị ngắt khi chạy toàn bộ tại 98% (29 dấu F, mất log khi máy khởi động lại). Ba tệp tái hiện trước sửa đạt 49, lỗi 4. Sau sửa đạt 53/53 và 80/80 test_import_vendor_catalog.py.
- .venv dùng chung, import ivn = /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/MAIN-TESTFIX/ivn/__init__.py. pytest-timeout 2.4.0 chỉ dùng tại .team/verification/pytest-plugin.
- BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K3_guide_dossier.md E5/E10, x/tech/functions.sqlite BlueSkyPlan.exe!0x140b532d0 → 0x140b51fb0, 0x1402567f0, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml:255, 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/wizard.xml (removeGuideWindows, lockImplantsAndTeeth) và catalog/implants/catalog_*.bsc (danh sách).
- OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/Slicer-FSP/Modules/GenericImplCreator/GenericImplCreator.py:347,1100–1130 (loadLibraryData, PointModifiedEvent).
- BSR_VS_OSS: BSR đồng bộ trạng thái cửa sổ theo bước. Slicer-FSP theo dõi biến đổi qua observer. Gọi refresh trong callback pose hiện có để tính lại quyền dựng/xuất ngay sau xóa quyết định.
- GENERALIZATION: init-templates → build → validate_commercial_catalog_bundle cho 3 chế độ × 3 bước hoặc 2 bước có lý do. Mẫu chưa điền bị chặn. Chốt c_stop cần vai dương, hai cữ cơ khí cho phép vai phẳng theo 5f3c13be.
- REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1. Slicer 5.8.1 Qt/MRML real_lower rồi real_upper PASS mở đồng bộ/bất đồng bộ, Bước 4 ghép ESTIMATED → 7 kéo/trả pose, refresh đồng bộ, vector 0 bị chặn, xuất khóa, không duyệt. Trước sửa thiếu refresh ở real_lower.
- PythonSlicer 3.9.10 (launcher báo lỗi executable, dùng python-real với --launcher-dump-environment), slicer_insertion_and_drill_check.py PASS real_lower và real_upper, 88° bị chặn, 3 bước, Euler 2. Chưa chạy Windows hoặc kiểm định lâm sàng.
| Test | Loại | Sửa / kết luận |
|---|---|---|
| test_smoke_checks_selected_case_and_closes_scene[real_lower-real_lower] và [real_upper-real_lower] | b | tests/test_v2_26_launcher.py:208 kiểm async_load=False khi smoke đọc scene ngay (c1abfe7a, merge 453572e0). |
| test_main_shell_wires_guide_window_dispose_and_proactive_refresh_on_load_and_approval | a | slicer/ImplantVN/ImplantVNLib/ui/main_shell.py:2586 làm mới bảng cửa sổ ngay khi đổi pose. |
| test_vector_edit_cancels_worker_preview_and_package_even_if_undone | b | slicer/ImplantVN/tests/test_v2_33_guide_insertion_drill_ui.py:115 khai báo hai picker rỗng theo kiểm tra IOS/trục thủ công (b0861794, merge 9aa6e5d4). |
