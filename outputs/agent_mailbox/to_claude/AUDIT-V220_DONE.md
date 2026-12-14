VERDICT: PASS
# AUDIT-V220 · thanh tra độc lập team/V2-20 (9defa66, gốc b3a5f13) · 15/12/2026 · 0 P0, 0 P1, 3 P2
Báo cáo: docs/audit/AUDIT_V220.md. Probe: tests/test_audit_v220.py (13/13 passed). Không sửa mã sản phẩm, không push.
Phạm vi V2-20 (b3a5f13..9defa66): đúng 7 tệp (guide_window.py, guide_window_step.py, guide_window_panel.py, slicer_window_check.py, 2 test, V2-20_DONE.md).
import ivn: .venv và PythonSlicer 3.9.10 đều trỏ /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V220/ivn/__init__.py.
pytest -q -n 1 (8 nhóm: test_audit_v220, test_v2_20_window_inspection, test_guide_window_step, test_guide_window, test_v2_08_guide_prep_margin, test_v2_04_*, test_u1_u4_lifecycle, test_slicer_shell): 232 passed, 4 warnings in 576.60s.
Slicer 5.8.1 Qt/MRML (UTF-8): slicer_window_check (exit 0, 0 traceback; real_lower 2.010636x2.042426 mm wall=2.604453 Euler=-2; real_upper 1.500458x1.526196 mm wall=2.602917 Euler=-2) + PythonSlicer --read-back PASS.
Slicer 5.8.1 Qt/MRML: slicer_l5_widgets_check (exit 0, 0 traceback) + slicer_chairside_check (exit 0, 0 traceback; 4/9 bước + audit chặn S2).
Probe SO(3) + float32 STL: 0°, 23°, 90°, -41°, nghiêng 3D 6°, SE(3) (-58° & 29°) kín 1 mảnh Euler=-2, 0 boundary/non-manifold/SI, oracle khớp measure_window_stl.
Chặn biên: ±0.01 mm quanh sleeve+lip+housing_inflate, thành 2.59<2.60 mm, notch Euler=0, thiếu/sai FDI, start_index warning, đảo hàm/mặt không STL rác, đổi cửa sổ/pose hủy draft & không duyệt ReviewGraph.
P2-1: GuideWindowPanel giữ nút export_btn bật/chưa dọn preview_node ngay khi đổi spinbox/pose trước lúc bấm xuất (nhưng on_export/_poll fail-closed qua _preview_key).
P2-2: _opening_profile lọc SAT suốt trục Z; ngoài V2-20, fallback marching_tets ở .venv chặn 1 pose SE(3) 37° khi lượng tử float32 (VTK flying_edges ở PythonSlicer qua sạch).
P2-3: 2 lỗi test_audit_a1121_22 ở log V2-20 là lỗi nền b3a5f13 đã sửa ở V2-19 trên main.
check_portability.py -> 0 vi phạm; check_wp_gate.py --wp AUDIT-V220 --base team/V2-20 -> OK. Chưa chạy Windows/lâm sàng.
