# V2-45 DONE — cache phân đoạn M3-03 + 4 P2 giao diện Slicer (nhánh team/V2-45, nền main 112f7aa)
Mức kiểm chứng: unit/synthetic (fake Qt/MRML) + Slicer 5.8.1 thật trên real_lower/real_upper; chưa nghiệm thu lâm sàng.
- M3-03 `real_segmentation.py`: `_model_version()`; `load_segmentation` + `_legacy_cache` raise `RealSampleError` (thiếu/None/không phải str/rỗng/blank; hết KeyError, không tin cache cũ).
- V224 P2-2 `multi_implant_panel._sync`: add_button chỉ bật khi count<6 và catalog dict có `items` không rỗng + ≥1 component `sleeve` (catalog thật là dict); `_guard` giữ nguyên.
- V230 P2-1 `tooth_seg_panel._sync`: node `GetScene() is None` coi như không có node.
- V234 P2-1/2 `sinus_panel`: `_draft_collapsed()/_set_draft_collapsed()` an toàn cho QGroupBox thiếu `.collapsed` (khởi tạo gập); `get_bone()` trả None khi bundle/masks None → `plan_ridge_graft` raise ValueError.
- V228 P2-1 `implant_edit._drop_multi`: `hasattr(box,"collapsed")` trước khi gán.
BSR_READ: không đổi thuật toán/ngưỡng BSR; chỉ guard metadata/UI (không có công thức BSR liên quan) — không nới cổng an toàn nào.
OSS_READ: không có thuật toán OSS liên quan (guard UI/metadata thuần Python); đối chiếu logic cache với `ivn/seg_runner._load_from_cache` (so khớp model_version).
BSR_VS_OSS: không có lựa chọn BSR vs OSS/VTK; giữ nguyên logic hiện hữu, chỉ thêm guard fail-closed.
GENERALIZATION: 32 test tham số hoá (7 model_version xấu, 8 dạng catalog thiếu, node rời cảnh/None/live, 2 kiểu fake group box, bundle None/masks None, ngoài 2 ca mẫu); trên mã HEAD 22 test fail, sau sửa 32 pass.
TRACKER_IDS: không (không phải WP R-*). Không còn mục chờ truy vết BSR nào.
TEST: gói yêu cầu 6 file `pytest -q -n 1` = 128 passed; check_portability 0 vi phạm; check_windows_readiness 255 file 0 findings.
REAL_CASES: Slicer app 5.8.1 `--no-main-window` PASS trên real_lower + real_upper: slicer_tooth_seg_check (R46/R24), slicer_sinus_graft_check, slicer_multi_implant_check (Qt/MRML); PythonSlicer PASS real_lower + real_upper: sinus_graft, multi_implant; PythonSlicer không chạy được slicer_tooth_seg_check (thiếu `slicer.modules.implantvn`), đã chạy bằng Slicer app thay thế.
