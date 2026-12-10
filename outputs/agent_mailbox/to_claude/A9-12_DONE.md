# A9-12 DONE — Nút "Nạp ca demo (phantom R46/R16)" trong module ImplantVN

Nhánh `wp/A9-12`. Phantom tổng hợp, không dùng lâm sàng. Không sửa `ivn/` lõi.

## Đã làm
- `scripts/run_demo.py`: tách hàm public `run_case_pipeline(case_key, tmp_path)`; `run_demo` gọi lại hàm này (không nhân bản logic). `tests/e2e/test_e2e_full_chain.py`: chỉ thêm ghi vào `trace` (volume, mask, mesh IOS, phương án, giá, quyết định); kết quả cũ không đổi.
- `slicer/ImplantVN/logic/demo_case.py`: `build_demo_bundle()` -> `DemoCaseBundle` (volume + affine LPS, mask xương/răng kề/ống thần kinh|xoang/vùng ghép, mesh IOS đã đưa về CBCT_LPS, mão từ `ivn.crown`, trụ chọn, phương án, số đo, đăng ký TRE/fitness, chi phí, PDF) và `build_decision_slot_context()` cho Bước 8 (KB mới, chưa review).
- `logic/demo_scene.py`: volume, segmentation (màu cố định), model mão/IOS/trụ implant (hình trụ từ D, L, trục), markup trục; ẩn/hiện node theo cổng duyệt. `logic/mrml_bridge.py`: thêm `model_node_from_mesh_lps`, `line_markup_from_points_lps`, `segmentation_node_from_masks_lps` (LPS->RAS qua `ivn.frames`).
- `logic/demo_steps.py` (nội dung Bước 1,3-7,9), `logic/shell_logic.py` (`load_demo_bundle`, `export_demo_report` qua cổng Bước 9, `bind_demo_decision_panel` chỉ khi Bước 8 mở), `ui/main_shell.py` (nút nạp, thanh cảnh báo phantom luôn hiện, ô nội dung từng bước, nút xuất PDF), `ImplantVN.py` (`loadDemoCase`).
- Không có tự approve: cổng mới, mọi bước chờ bác sĩ.
- `scripts/slicer_smoke.py`: thêm `demo_scene_r46`, `demo_scene_r16` (SKIP ngoài Slicer). `docs/RUNBOOK_SLICER.md`: thêm "Bước 4 — chạy demo" (đánh số lại 5, 6).

## Kiểm chứng
- `slicer/ImplantVN/tests/test_demo_scene.py` (9 test, fake slicer/vtk): round-trip tọa độ volume/mesh/markup, màu segment, hình học trụ giải tích, cổng hiển thị, cổng xuất PDF, nối Decision Panel, nội dung bước.
- `test_slicer_smoke_offline.py` cập nhật: 6 PASS + 2 SKIP.
- Full pytest: 2570 passed, 18 skipped, 0 failed (23 phút). `check_portability`: 0 violation.

## CHỈ kiểm được trong Slicer thật (chưa chạy)
`slicer.util.updateSegmentBinaryLabelmapFromArray`, `AddEmptySegment`, `CreateClosedSurfaceRepresentation`, vtk polydata thật, `vtkMRMLMarkupsLineNode`, giao diện Qt (nút, ô nội dung, panel Bước 8), thời gian nạp (~10-20 s đồng bộ). Cần chạy `scripts/slicer_smoke.py` (kỳ vọng PASS 8/8, cần `matplotlib`) và thao tác tay theo RUNBOOK Bước 4.

## Giới hạn trung thực
- Mesh IOS đến từ phantom đăng ký riêng, không trùng khít xương phantom CBCT lập kế hoạch.
- R16 không có mask răng kề; cờ chạm đáy xoang của phương án nâng xoang hiển thị đúng số của pipeline.
- Kích thước mão minh họa là tham số demo (10x10 mm, cao = prosthetic_space), không phải số đo lâm sàng.
