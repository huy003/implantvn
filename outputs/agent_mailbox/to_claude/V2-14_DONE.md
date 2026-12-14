# V2-14 · S7 dùng chung · team/V2-14 từ eaa8bfb
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/{K3_guide_dossier.md,findings/R_F_bsp_guide_body_L3.md}, x/tech/functions.sqlite BlueSkyPlan.exe!1400454e0 → 140276f50, 140b0f150 → 140b0ff80.
Đối chiếu x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_wizard.xml và 01_Original_Archive-004.7z → BlueSkyPlan/BlueSkyPlan4/wizard.xml (Draw Guide Curve, suggestAutomaticCurve, hasClosedCurve).
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/Slicer-FSP/Modules/SurgicalGuide/SurgicalGuide.py, Dental-CBCT-Viewer/src/core/guideBuilder.ts, DentCraft/crates/dentcraft-mesh/src/decimate.rs.
BSR_VS_OSS: Giữ nút gợi ý tường minh và thứ tự giảm mặt rồi làm khít của BSR. Dùng Closed Curve chỉnh được như Slicer-FSP, khóa biên như DentCraft. V2-08 giữ mốc má–lưỡi và kiểm khe, không suy chúng từ đường tâm cung của guideBuilder.
Nâng cao mặc định đóng, các tùy chọn tắt. run_guide_from_pose vẫn chạy mặc định. Khi bật, dùng lại check_jaw_orientation, close_research_scan, sleeve_input_for_pose và run_guide_pipeline. G1–G3, thành mỏng, khe, lỗ, tự giao giữ nguyên.
Mốc nướu theo cặp trên IOS đã ghép, cùng một FDI tại vị trí trụ. Chiếu lên mặt phẳng viền của ROI. Chặn thiếu mốc, sai hàm, mốc ngoài mặt, lỗ trong vùng cắt và vòng lỗi. Ưu tiên điểm đã sửa, không ghi đè.
Thông số thử V2-08 giữ 97,5%, cận co 0,0001 mm, tầm kéo bằng khe + 0,005 mm. Ghi thông số, RMS trước/sau, cờ hội tụ và lý do dừng. Chưa hội tụ phải hiện cảnh báo. Mỗi lượt dùng Hugger riêng.
GENERALIZATION: Box giải tích, vòng tự cắt, bỏ nắp, lỗ đã vá, sai FDI, mốc lẻ và ngoài IOS. Đảo từng tùy chọn và kéo rồi hoàn tác mốc cùng vòng sự kiện hủy preview, gợi ý, gói và xóa kết quả. Đổi ca giữ riêng đường đã sửa.
| Phép thử | Đáp án | Đo |
|---|---|---|
| Hai cặp tại x=±3, y=±3, mở rộng mỗi bên 3,5 mm | x=±3, y=±6,5 mm | Khớp 4 điểm |
| Preset tổng hợp khe 0,4 mm | Tầm kéo 0,405 mm, tỷ lệ yêu cầu 0,975 | Khớp, từ chối gói sai tùy chọn |
PYTHONPATH=$PWD, .venv chung và PythonSlicer đều import /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-14/ivn/__init__.py.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest -q -n 2 --dist loadfile (8 tệp giao) → 209 passed, 1 xfailed (AUDIT-V204 P2-1), 1 cảnh báo API cũ. Nhóm V2-14 và test_u1_u4_lifecycle → 16 passed.
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1, IMPLANTVN_DEMO_BUNDLE_DIR, Slicer 5.8.1 Qt/MRML thật real_lower / real_upper. Pose kéo và cặp mốc nướu trên đỉnh IOS mô phỏng, không phải mốc đã xác nhận.
slicer_l5_widgets_check.py PASS cả hai, preview 0,38 mm, xuất 0,23 mm và chặn undercut sai. slicer_e2e_real_chain.py PASS, preview 14.556 / 17.868 mặt, PDF nháp 23.823 / 23.656 byte.
test_v2_14_guide_ui_options.py qua --python-script PASS cả hai. Gợi ý + giảm mặt + làm khít, xuất gói rồi đọc lại STL 0,23 mm, 41.176 / 54.256 mặt, kín một mảnh, 0 tự giao. Toggle hai lần xóa bản cũ, bấm gợi ý sau khi kéo giữ nguyên điểm.
RMS khe mm trước → sau 0,199059 → 0,199084 / 0,199648 → 0,199650, cả hai good_enough, đích 0,2 mm. Chưa có bằng chứng hiệu quả lâm sàng.
slicer_chairside_check.py PASS real_lower / real_upper, 4 bước 6 lần nhấp, 9 bước 7 lần nhấp, audit chặn S2 khi S1 chưa duyệt, đóng cảnh PASS.
PythonSlicer lặp với cùng 5 cặp mô phỏng dọc vùng tựa IOS, real_lower 42.232 → 41.176, real_upper 55.648 → 54.256 mặt. RMS và số mặt khớp panel. Lần đầu thử vùng hẹp hơn trên real_lower bị chặn đúng do không có đỉnh đích, không nới cổng.
Kiểm thêm toàn bộ slicer/ImplantVN/tests cùng tests/test_audit_v208.py và tests/test_guide_pipeline.py → 528 passed, 4 skipped, 4 cảnh báo API cũ. Chưa chạy toàn bộ tests/ của backend.
check_portability.py → 0 vi phạm. check_wp_gate.py --wp V2-14 --base main → OK. Kiểm kỹ thuật trên macOS, chờ kiểm chéo độc lập, máy trạm Windows và bác sĩ.
