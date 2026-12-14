VERDICT: PASS — P0: 0 · P1: 0 · P2: 3

# AUDIT-V220: thanh tra chéo độc lập `team/V2-20` (`9defa66`, gốc `b3a5f13`)

Ngày 15/12/2026. Thanh tra độc lập (Antigravity / Gemini) chỉ thao tác trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V220` (nhánh `team/AUDIT-V220`, gốc `team/V2-20` `9defa66`), không sửa mã sản phẩm (`ivn/`, `slicer/`, `config/`, `scripts/`) hoặc `check_wp_gate.py` / `check_portability.py`, không push. Mức kiểm chứng: kỹ thuật trên macOS (`.venv` Python 3.14.6 + `PythonSlicer` 3.9.10 + Slicer 5.8.1 Qt/MRML headless trên `real_lower`, `real_upper` và các mẫu hình học giải tích `SO(3)`); **chưa** chạy trên máy trạm Windows thật, **chưa** nghiệm thu lâm sàng.

## 1. Xác nhận môi trường và phạm vi diff

- **Worktree ban đầu sạch:** `git status --short` rỗng trước khi thêm tệp audit.
- **Đường dẫn import `ivn`:**
  - `.venv` (`PYTHONPATH="$PWD"`): `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V220/ivn/__init__.py`
  - `PythonSlicer` 3.9.10 (`PYTHONPATH="$PWD"`): `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V220/ivn/__init__.py`
- **Phạm vi `git diff b3a5f13..9defa66` (đúng 7 tệp của `V2-20`):**
  - [guide_window.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V220/ivn/guide_window.py)
  - [guide_window_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V220/slicer/ImplantVN/ImplantVNLib/logic/guide_window_step.py)
  - [guide_window_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V220/slicer/ImplantVN/ImplantVNLib/ui/guide_window_panel.py)
  - [slicer_window_check.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V220/scripts/slicer_window_check.py)
  - [test_v2_20_window_inspection.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V220/tests/test_v2_20_window_inspection.py)
  - [test_guide_window_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V220/slicer/ImplantVN/tests/test_guide_window_step.py)
  - [V2-20_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V220/outputs/agent_mailbox/to_claude/V2-20_DONE.md)

## 2. Phát hiện thanh tra (Findings)

- **P0:** 0
- **P1:** 0
- **P2 (3 mục ghi nhận kỹ thuật & hậu kiểm):**
  1. **UI `GuideWindowPanel` giữ nút `export_btn` bật và chưa dọn `preview_node` ngay khi đổi spinbox/pose trước lúc bấm xuất:** Trong [guide_window_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V220/slicer/ImplantVN/ImplantVNLib/ui/guide_window_panel.py#L215-L360) và [main_shell.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V220/slicer/ImplantVN/ImplantVNLib/ui/main_shell.py#L502-L514), sửa cửa sổ (`on_add`, `on_apply_size`, `on_remove`, `on_auto`) gọi ngay `step.invalidate()` (tăng `revision`, xóa `last_result` và gỡ `preview_node` khỏi scene), nhưng chưa gọi `self._clear()`, nên `self.export_btn` vẫn bật cho tới khi người dùng bấm xuất; tương tự, đổi `clearance_spin` / `wall_spin` / `arch_margin_spin` / `implant_combo` hoặc kéo lại pose ở Bước 7 không tự xóa ngay `preview_node` trên cảnh 3D. Tuy nhiên cơ chế xuất và `_poll()` đều **fail-closed tuyệt đối**: `self._preview_key != self._key(guide)` từ chối xuất ngay, gọi `self._fail()` → `self._clear()` xóa `_draft`, gỡ `preview_node`, tắt `export_btn` và không ghi tệp nào.
  2. **Chiếu SAT toàn trục Z trong `_opening_profile` và nhạy cảm `marching_tets` ở `guide_body.py` nền:**
     - [`_opening_profile`](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V220/ivn/guide_window.py#L441-L467) lọc tam giác theo hình chiếu 2D `[-half[:2]-tol, half[:2]+tol]` mà không cắt theo `q[:, 2]` nhằm ép đường nhìn suốt trục Z không bị che trên máng đoạn cung (`real_lower`/`real_upper`). Nếu mở rộng sang máng toàn hàm có thành lưỡi đối diện nằm ngay sau hướng Z của cửa sổ ngoài `[-half[2], half[2]]`, phép kiểm SAT sẽ chặn là bị che.
     - Ngoài phạm vi diff V2-20: trên một tư thế hộp góc vuông xoay `SE(3)` đặc thù (`37°` quanh `(1,2,-3)` + `(14.2,-9.5,6.8)`), backend fallback `marching_tets` (khi không có VTK trong `.venv`) gặp lượng tử hóa `float32` ở cạnh sắc và tự chặn fail-closed trong [guide_body.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V220/ivn/guide_body.py#L1551) (`iso-surface tự cắt`), trong khi chạy cùng ca đó qua VTK `flying_edges` (`PythonSlicer`) cho lưới sạch `32 092` mặt, `0` tự giao.
  3. **Bối cảnh merge lên `main`:** 2 lỗi `tests/test_audit_a1121_22.py::test_preview_cleanup_and_no_promotion` được ghi trong log `V2-20_DONE.md` xuất phát từ nền `b3a5f13` và đã được `main` sửa ở `V2-19`, không phải hồi quy của `V2-20`.

## 3. Probe phản ví dụ độc lập ([test_audit_v220.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V220/tests/test_audit_v220.py))

Đã viết và chạy 13 ca kiểm chứng độc lập:
- **Oracle hình học & đa pose `SO(3)` + `float32` STL (7 biến thể: `0°`, `23°`, `90°`, `-41°`, nghiêng 3D `6°` và hai pose `SE(3)` `(-58°, -21.7/13.4/-5.1)` & `(29°, 18.5/-11.2/7.4)`):** kiểm cả `float64` LPS lẫn `float32` STL đọc trực tiếp từ nhị phân đều kín 1 mảnh, `Euler = -2`, `0` cạnh biên, `0` non-manifold, `0` mặt diện tích 0, `_brush_intersection_count == 0`; oracle tự cắt cạnh tam giác STL độc lập đo `width_mm` / `height_mm` khớp kích thước đặt `(4.0 × 3.0 mm)` trong cận lưới `2 * tol + f32_eps` và khớp `measure_window_stl` trong `1e-5 mm`.
- **Chặn biên chặt (fail-closed):**
  - Khoảng cách tới sleeve ở biên `±0.01 mm` (tính cả vành `LipSpec(10.0, 1.0)`, `housing_inflate_mm = 0.33`, và `2 * tol = 0.50`) cho cả `minimum_mm = 1.0` và `0.0`, cùng `build_guide_with_windows` chặn đè vành `-0.01 mm`.
  - Thành mỏng `2.59 mm < 2.60 mm` bị chặn fail-closed ở `measure_window_stl` và `InspectionDraft.export` không để lại tệp STL rác.
  - Cửa sổ chạm mép ngoài gây khuyết mép (`Euler = 0`, 1 mảnh kín) bị chặn đúng với `Euler=0`.
  - Thiếu `implant_fdi`, FDI sai/khác hàm, thiếu/sai `window.fdi` bị chặn fail-closed; `start_index` phát đúng `DeprecationWarning`.
  - Đổi chiều hàm (`jaw` ngược trục implant/răng) và đảo mặt tam giác (thể tích có hướng âm) bị chặn fail-closed và `InspectionDraft.export` không ghi tệp STL rác ra thư mục đích.
- **UI & Session (`GuideWindowPanel` + `GuideWindowStep`):** đổi thông số cửa sổ hoặc đổi pose / `clearance_spin` sau khi xem trước đều hủy kết quả/bản nháp cũ khi xuất hoặc hoàn tất `_poll()`, gỡ `preview_node`, không bao giờ duyệt `ReviewGraph` (`mark_approved` luôn ném `GuideWindowStepError`).

## 4. Kết quả thực thi bắt buộc

- **Pytest (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD" .venv/bin/pytest -q -n 1`, không chạy full suite):**
  - 8 nhóm (`tests/test_audit_v220.py`, `tests/test_v2_20_window_inspection.py`, `slicer/ImplantVN/tests/test_guide_window_step.py`, `tests/test_guide_window.py`, `tests/test_v2_08_guide_prep_margin.py`, `tests/test_v2_04_sleeve_collision_jaw_axis.py`, `slicer/ImplantVN/tests/test_u1_u4_lifecycle.py`, `slicer/ImplantVN/tests/test_slicer_shell.py`): **232 passed, 4 warnings in 576.60s** (4 `DeprecationWarning` từ các test kiểm tra `start_index` cũ).
- **Slicer 5.8.1 Qt/MRML thật (`LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`):**
  1. `scripts/slicer_window_check.py`: exit 0 (5m25s), 0 traceback — `real_lower` (chặn đè sleeve, chặn thành 4 mm, chặn thành `< 3 mm` không xuất rác; VTK PASS `2.010636 × 2.042426 mm`, `azimuth=164.50487°`, `wall=2.604453 >= 2.601168 mm`, `clearance>=4.740080 mm`, `triangles=47876`, `Euler=-2`, `components=1`, `boundary=0`, `self=0`) và `real_upper` (chặn đè sleeve, chặn thành 4 mm, chặn thành `< 3 mm` không xuất rác; VTK PASS `1.500458 × 1.526196 mm`, `azimuth=-6.64341°`, `wall=2.602917 >= 2.601168 mm`, `clearance>=1.443040 mm`, `triangles=62012`, `Euler=-2`, `components=1`, `boundary=0`, `self=0`).
  2. `PythonSlicer scripts/slicer_window_check.py --read-back ...`: exit 0, `real_lower` & `real_upper` VTK PASS khớp đúng số đo trên.
  3. `scripts/slicer_l5_widgets_check.py`: exit 0 (4m42s), 0 traceback — cả `real_lower` & `real_upper` qua `M4-01`, `M2-04`, `M2-02`, `M7-02/M7-03`, `M7-04`, `M6-03` preview & export.
  4. `scripts/slicer_chairside_check.py`: exit 0 (7m39s), 0 traceback — `real_lower` (`four`, `nine-demo` PASS; `audit` chặn S2 đòi S1) + `real_upper` (`four`, `nine-demo` PASS; `audit` chặn S2 đòi S1) + `scene close PASS`.
- **Portability & WP Gate:**
  - `scripts/check_portability.py`: `OK: 0 portability violations found.`
  - `scripts/check_wp_gate.py --wp AUDIT-V220 --base team/V2-20`: chạy sau khi ghi nhận báo cáo (xem xác nhận cuối).
