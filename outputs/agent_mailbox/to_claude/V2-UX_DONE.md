# V2-UX · Bốn bước tại ghế nha · team/V2-UX từ 4a33133
Mặc định 4 trang, chi tiết đóng. S7 dùng chung editor. Kiểm định vẫn có đủ 9 bước. Không đổi ReviewGraph, schema phiên, phép đổi hệ hay ngưỡng.
Dùng lại FDI, nhập L8, VNS, MPR và CAD. Khóa kết quả theo ca, pose, IOS, điểm đường viền, cấu hình và phiên bản. Hủy khi đổi ngữ cảnh. Dựng lại STL rồi kiểm tệp và đổi tên thư mục chứa trọn gói.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K2_canal_dossier.md, K3_guide_dossier.md, x/tech/functions.sqlite BlueSkyPlan.exe!0x14045acc0, x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml và 01_Original_Archive-004.7z!BlueSkyPlan/BlueSkyPlan4/wizard.xml.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/DentCraft/crates/dentcraft-workflow/src/lib.rs, SlicerDentalSegmentator/DentalSegmentator/DentalSegmentatorLib/SegmentationWidget.py, Slicer-FSP/Modules/DentImplImaging/DentImplImaging.py.
BSR_VS_OSS: Giữ bước có điều kiện và quay lại theo wizard BSR, nhóm công cụ theo nhu cầu như DentCraft, tái dùng widget và timer của Slicer. Cổng hiện có quyết định quyền.
GENERALIZATION: Synthetic cả hai hàm, FDI sai hàm, báo cáo cũ/pending, khóa chỉ đọc, hủy trước và trong worker, PDF thiếu, STL cụt, ghi lỗi, đổi phiên trước công bố. Giữ G1–G3.
LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 IMPLANTVN_DEMO_BUNDLE_DIR cục bộ. .venv chung và PythonSlicer import /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-UX/ivn/__init__.py.
scripts/slicer_l5_widgets_check.py chỉ escape Unicode để qua test đọc ASCII, so AST với 4a33133 giống hệt. Giữ nguyên E2E. Thêm scripts/slicer_chairside_check.py chạy Slicer --no-splash --no-main-window --additional-module-paths slicer/ImplantVN --python-script scripts/slicer_chairside_check.py.
REAL_CASES: PythonSlicer real_lower và real_upper có cache draft_ai, S1→S7→S7→S9, đổi audit bị khóa, đóng ca PASS. L5 Qt/MRML Slicer 5.8.1 hai hàm exit 0, 0 traceback, M4-01 ESTIMATED chưa có TRE độc lập.
M2-04 đo 5,000 mm, 90°, GV chưa hiệu chuẩn 11 độ sâu đúng dự kiến. M2-02 +30° sâu 4 mm. M7-02/03 chặn IOS thiếu mốc, đối chứng trụ tổng hợp 5,024953 mm. Ti-base PASS.
M6-03 xem trước riêng 0,38 mm, dựng lại 0,23 mm RESEARCH ONLY, chặn undercut sai. Không có bước nào được duyệt, can_export_report() false.
Đo Qt thực 350 px, một lượt mỗi đường với cache, gồm chờ tính và có chạy kiểm tra song song. Tính nút từ Nạp ca, 1 kéo mô phỏng, bỏ chọn combo, đổi chế độ và hộp thoại lưu (tiêm đường dẫn tạm). Không suy ra thời gian bác sĩ.
real_lower 4 trang đóng ngăn 6 nhấp, 3 chuyển (2→3→4), chồng ảnh/xem trước/gói 58,84/90,83/127,93 s. UI 9 bước demo 7 nhấp, 3 chuyển (4→7→9), 56,84/90,84/123,16 s.
real_upper 4 trang đóng ngăn 6 nhấp, 3 chuyển (2→3→4), 34,51/54,09/79,51 s. UI 9 bước demo 7 nhấp, 3 chuyển (4→7→9), 34,23/51,57/74,50 s. Giảm 1 nhấp, thời gian đo tăng trên cả hai hàm.
Audit thật 9 bước dừng S2 do thiếu duyệt S1, 2 nhấp, 0 chuyển, real_lower 25,11 s và real_upper 7,57 s. Không suy diễn thời gian hoàn tất. Đóng scene PASS, script 4 trang exit 0, 0 traceback.
scripts/slicer_e2e_real_chain.py exit 0, cả hai không traceback. STL/PDF real_lower 14 556 mặt/23 825 byte, real_upper 17 868 mặt/23 659 byte. Log có cảnh báo VTK và IMK macOS.
Mở rộng toàn slicer/ImplantVN/tests và test_audit_v210, test_v2_10_crown_guard_autoplan, test_v2_04_sleeve_collision_jaw_axis, test_audit_a1121_22, test_audit_a1127_28 → 475 passed, 4 skipped (thiếu VTK), 4 cảnh báo deprecated.
pytest -q -n 2 --dist loadfile với OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 theo 11 tệp yêu cầu → 182 passed, 1 skipped. Phép thử chuyển lưới VTK chạy riêng PythonSlicer khớp 114 đỉnh/224 mặt.
AUDIT-V204 P2-2 ở tests/test_audit_v204.py báo XPASS(strict) vì khóa nay đọc điểm thay cho chỉ MTime. Probe riêng --runxfail đạt 1 passed. Giữ nguyên test độc lập, Lead cần bỏ marker khi kiểm chéo trước merge.
Phạm vi ca mẫu cục bộ và phantom. Chưa có nhập DICOM/IOS phòng khám mới, đề xuất plan_default từ mục tiêu phục hình được kiểm định, chọn kit thật hoặc preview audit. Chặn catalog chưa có kit, giữ VNS chỉ xem.
Chưa chạy toàn repo, máy Windows, inference không cache hoặc nghiệm thu lâm sàng. Cần kiểm chéo độc lập. Chỉ nghiên cứu, không dùng điều trị.
Portability 0 vi phạm. scripts/check_wp_gate.py --wp V2-UX --base main → OK.
