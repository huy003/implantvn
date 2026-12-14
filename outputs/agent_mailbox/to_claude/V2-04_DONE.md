# V2-04 · team/V2-04 · 14/12/2026 · Chờ codex2/gpro kiểm chéo
TRACKER_IDS: R16-GUIDE-SLEEVE-MODEL-COLLISION, R31-03. Giữ source_status của R-34, thêm bằng chứng triển khai.
BSR_READ: /Users/dinhphuhuy/Desktop/blue/x/kb/K3_guide_dossier.md, K8_segmentation_dossier.md, exhaust/shards/R-16_hidden_FUN_L23.jsonl và R-31_final_exhaust.jsonl, x/tech/functions.sqlite?immutable=1 BlueSkyPlan.exe!140b2b240/140b2f340/140b2c690/140a2be00 và 140275540/140269860/14095bf80/140283440/1409eb110/1409d03e0.
x/tools/output/BlueSkyPlan_Anatomy/snippets/texts/BlueSkyPlan4_ChangeLog.txt và BlueSkyPlan4_wizard.xml, x/tools/output/inventory/unique_binaries.csv khớp 01_Original_Archive-004.7z/BlueSkyPlan/BlueSkyPlan4/BlueSkyPlan.exe SHA-256 7427c8405226b12e7497a5de3fdc93e7224be82659558def966b005d3df59a2a. Đọc PE 14279f388/f450/f578 và 14279f0f8/f1d8.
OSS_READ: /Users/dinhphuhuy/Desktop/implant/opensource/Dental-CBCT-Viewer/src/core/guideValidate.ts và implantGeometry.ts (3251032, MIT).
BSR_VS_OSS: Giữ trục platform → chóp của IVN/OSS, kiểm trước CAD như OSS. Đo từng ống với mô hình như R-16. Không lấy khoảng cách giữa đường khoan và polyline thay cho khối trụ hữu hạn, không dùng dung sai 1,5 mm quan sát làm ngưỡng lâm sàng.
Đo mới trên khối đã đóng và bề mặt gốc trước crop, trước CAD và ngay trước ghi STL. Khoảng hở lưu cận trên min_signed_mm và cận dưới lower_bound_mm. Chỉ cận dưới dương vượt sai số số học mới qua. Giữ các cổng G1–G3, ReviewGraph và trạng thái draft.
GENERALIZATION: Hộp lớn lệch tâm, thân/đáy/lip, hai chiều chứa, biên xiên, 5 tư thế mỗi cấu hình, lỗi đo, kit và pose thay đổi. Kiểm thêm 48 mặt đỡ ngẫu nhiên × 3 khoảng cách (seed 407) ngoài bộ pytest.
| Phép thử | Chuẩn | Đo |
|---|---|---|
| Thân, đáy và lip trên hộp, mm | −0,125 / 0 / +0,125 | 45/45 đúng dấu và sai số ≤ 2e−12 mm |
| Mặt phẳng nghiêng xoay/dịch, mm | −1e−6 / 0 / +1e−6 | 144/144 đúng dấu, sai số lớn nhất phía hở 5,17e−14 mm |
| z > 0,1 và trục +Z của pose cứng | 299/300/301, 699/700/701 trên 1.000 | Chỉ <0,3 hoặc >0,7 dùng ngay, biên xét nhãn hay diện tích mô hình. Đảo trục/thiếu hàm dừng, yêu cầu bác sĩ kiểm lại, không đổi hàm |
| Thiếu lưới, hở, suy biến, đảo mặt, NaN, hủy, thiếu cận | UNKNOWN | Cả 7 đúng, hủy ở lần đo cuối chặn STL dù tắt cảnh báo |
PYTHONPATH=$PWD · .venv chung và PythonSlicer 3.9.10 cùng nạp /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/V2-04/ivn/__init__.py.
Slicer 5.8.1 Qt/MRML · real_lower và real_upper đạt Bước 4 → Bước 7 → kéo implant → xem thử 0,38 mm → từ chối trường sai → xuất 0,23 mm → kéo lại xóa kết quả. Lượt đầu thoát ngay sau kéo còn timer gọi nút Qt đã hủy. Lượt cuối đợi debounce và refresh kết thúc, thoát 0, không traceback.
GuideExportStep đã reset trước mỗi lần xuất. GuideWindowStep chỉ dựng nháp riêng. UI chuyển lỗi pipeline cho bác sĩ. Các trường sleeve thủ công được đọc và đo lại khi yêu cầu xuất. Không bổ sung đo nền mỗi lần gõ.
Giới hạn ngoài phạm vi WP · guide_export_panel._run_from_pose mặc định pathway khác mandible thành upper. Cần Lead xét chặn pathway lạ trước khi quy đổi. Hàm API từ chối nhãn thiếu hoặc lạ.
REAL_CASES: LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PythonSlicer · run_guide_from_pose · real_lower / real_upper, kit mô phỏng, pose chuẩn cách 0,5 mm, cận dưới 0,430713 / 0,440619 mm. STL ESTIMATED ở 0,23 mm kín 1 mảnh, 0 tự cắt, 38.496 / 49.036 mặt, dày tối thiểu 2,63832 / 2,62205 mm. Dựng và kiểm STL sau ghép 29,64 / 25,27 giây.
Cả hai chặn dịch pose 0,5 mm gây CONTACT 0 mm. Dịch 0,75 mm hoặc đổi sang kit B giảm offset 0,75 mm đều đo lại và chặn COLLISION −0,237432 / −0,25 mm. Chặn sai kit, đảo hướng implant, đổi nhãn hàm. Không có thư mục xuất khi lỗi.
pytest -q -n 2 --dist loadfile tests slicer/ImplantVN/tests với OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 → 4607 passed, 43 skipped, 2 xfailed, 54 warnings in 1081.18s. Không thêm xfail.
Sau tinh chỉnh lấy điểm trên vành xiên, 7 tệp hồi quy guide/kit/Slicer ở .venv → 108 passed, 2 skipped, 1 warning in 11.32s. PythonSlicer không có pytest. Chạy trực tiếp 144 phép thử mặt đỡ trong PythonSlicer đạt đủ, sai số phía hở tối đa 3,86e−14 mm.
check_portability.py → OK, 0 vi phạm. check_wp_gate.py --wp V2-04 --base main → OK. Chỉ kiểm kỹ thuật trên macOS, chưa nghiệm thu Windows hay lâm sàng.
