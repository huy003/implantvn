VERDICT: PASS — P0: 0 · P1: 0 · P2: 2 (không chặn merge)

# AUDIT-V233: kiểm chéo độc lập `team/V2-33` (`7287d87`, nền `main` `7e5a0c2`)

Ngày 15/12/2026. Thanh tra độc lập thực hiện trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V233` (nhánh `team/AUDIT-V233` từ `team/V2-33` `7287d87`), không sửa mã sản phẩm, chỉ thanh tra diff, chạy kiểm thử hồi quy, probe giải tích/phản ví dụ (`Python` `.venv`, `PythonSlicer`, `Slicer 5.8.1` Qt/MRML headless), rồi ghi nhận báo cáo này.

Mức kiểm chứng: kỹ thuật trên macOS (`.venv` Python, `PythonSlicer 3.9.10`, `Slicer 5.8.1` Qt/MRML headless trên `real_lower`, `real_upper` và khối lăng trụ chữ U tổng hợp); chưa chạy trên Windows thật và chưa chạy toàn bộ `tests/` ngoài nhóm 5 tệp targeted/hồi quy.

## 1. Phạm vi diff và tính toàn vẹn kiểm thử

- **Đường dẫn nạp mô-đun:** `.venv` (`PYTHONPATH="$PWD"`) và `PythonSlicer` / `Slicer 5.8.1` đều nạp đúng `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V233/ivn/__init__.py`.
- **Tệp nền giữ nguyên:** `git diff --stat main...HEAD -- scripts/slicer_l5_widgets_check.py scripts/slicer_chairside_check.py ivn/ tests/` rỗng.
- **Kiểm tra cú pháp Python 3.9 (`PythonSlicer` `ast.parse`):** 4 tệp Python thay đổi đều hợp lệ (`AST_PY39_OK`).
- **Phạm vi `git diff main...HEAD` (5 tệp, `+818 / -35` dòng):**
  - [guide_export_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V233/slicer/ImplantVN/ImplantVNLib/logic/guide_export_step.py) (`+153/-...`)
  - [guide_export_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V233/slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py) (`+274/-...`)
  - [slicer_insertion_and_drill_check.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V233/scripts/slicer_insertion_and_drill_check.py) (`+223`)
  - [test_v2_33_guide_insertion_drill_ui.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V233/slicer/ImplantVN/tests/test_v2_33_guide_insertion_drill_ui.py) (`+179`)
  - [V2-33_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V233/outputs/agent_mailbox/to_claude/V2-33_DONE.md) (`+24`)

## 2. Xác minh checklist thanh tra

1. **Hướng lắp mặc định, cắt nắp vuông góc (`strict_cut`) và cổng `GuideWindowPanel`:**
   - `GuideExportPanel.insertion_mode` mặc định là chỉ số `0` ("Tự động theo trục implant"), `GuideOptions.insertion_direction` mặc định `None` và `GuideOptions().active == False`; các kịch bản `slicer_l5_widgets_check.py` và `slicer_chairside_check.py` chạy không đổi và đạt trên cả `real_lower` lẫn `real_upper`.
   - Khi có hướng lắp thủ công (`insertion_mode` `1` hoặc `2`), `prepare_pose()` gọi `_close_fixed_direction()` ([guide_export_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V233/slicer/ImplantVN/ImplantVNLib/logic/guide_export_step.py#L93-L120)), truyền `site.up_lps` vào `ios_crop.crop_candidates(site.up_lps, points, preset)` không kèm `vertices`/`faces` (chỉ quét độ sâu, không sinh thêm ứng viên `open_rim`), gọi `gp._close_scan(..., strict_cut=True)` và ghi `plane_normal_source="selected_direction"` cùng `up_lps == -direction`. Thất bại đóng lưới ném `GuidePipelineError`, không lùi âm thầm về hướng tự động.
   - `GuideWindowStep.prepare_inspection()` ([guide_window_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V233/slicer/ImplantVN/ImplantVNLib/logic/guide_window_step.py#L364)) gọi `options.postprocess(settings.spacing_mm, preset)` với mặc định `direction_applied=False`, ném `GuidePipelineError("Chọn hướng lắp tự động trước khi dựng máng có cửa sổ kiểm tra.")` nếu `insertion_direction is not None`.
2. **Cổng chặn vector lỗi, hủy kết quả cũ, bất biến `ReviewGraph` & nhãn `ESTIMATED`:**
   - `checked_direction()` và `_direction_override()` + `prepare_pose()` chặn đầy đủ vector `0` / gần `0`, giới hạn spinbox Qt `±1000` (`_COMPONENT_BOUND = 1000.`), `NaN`, `±Inf`, vector ngược dấu `z` theo hàm, `z == 0`, vector vuông góc/ngược chiều `implant_axis`, vector không hướng từ mặt nhai vào mô (`dot(direction, up) >= 0`), đường tham chiếu thiếu điểm / trùng 2 điểm / điểm `PositionUndefined`.
   - Mọi thay đổi ở `insertion_mode`, `direction_spins`, hoặc đường tham chiếu (kể cả khi hoàn tác về giá trị cũ) đều làm thay đổi `_direction_key()` trong `_export_key()`, kích hoạt ngay `_revision += 1`, `_reset_insertion()`, `_clear_preview()` (gỡ `preview_node` khỏi scene và xóa `last_preview`), `cancel_package()`, `_cancel_suggestion()` và `step.reset()`, đồng thời vô hiệu hóa `preview_button` và `export_button` khi `_insertion_error` tồn tại.
   - `InsertionEstimate.status` trả `"ESTIMATED"` khi `check.passed` và `"BLOCKED"` khi trượt; `requires_doctor_confirmation=True`. `ReviewGraph` và cổng G1–G3 giữ nguyên (`vars(graph)` bất biến qua `slicer_insertion_and_drill_check.py`).
3. **Ngăn `DrillProtocolPanel` lồng trong Bước 7:**
   - `drill_box.collapsed = True` mặc định; `_drill_available()` chỉ mở trên ca mẫu (`demo_mode`, `is_real_case()`, `layers.mode == "clinician"`, `not gate.is_intake_blocked`, `is_real_key`, `data_kind == REAL_DATA_KIND`) và `simulated_drill_inputs()` chặn mọi trụ có `catalog_ref` hoặc khác `Ø4 × 10 mm`.
   - Đổi pose, đổi kit hoặc đổi ca gọi `clear()` (gỡ `preview_node` ngay); gập `drill_box`, chuyển khỏi Bước 7, `clear_scene()`, `dispose()` hoặc tín hiệu `widget.destroyed(QObject*)` đều gọi `dispose()` ngắt callback PythonQt trước khi Qt hủy `QTableWidget`, không phát sinh lỗi `139`.

## 3. Phát hiện thanh tra (Findings)

- **P0:** 0
- **P1:** 0
- **P2: 2 (lưu ý kỹ thuật nhỏ, không chặn merge)**
  1. **P2-1 ([guide_export_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V233/slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py#L354-L375), [L894-L904](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V233/slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py#L894-L904)):** Ở chế độ nhập thủ công (`self.ios` / `self.rim` / `self.implant_axis` được chọn), nút `insertion_button` vẫn bật; nếu người dùng bấm kiểm hướng lắp lúc đó, `_check_insertion()` ném lỗi thiếu pose tự động và đặt `self._insertion_error`, làm khóa `export_button` cho tới khi người dùng đổi một trường để `_reset_insertion()` chạy lại (hành vi fail-closed an toàn, chỉ hơi bất tiện về UX).
  2. **P2-2 ([guide_export_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V233/slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py#L329), [L346-L347](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V233/slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py#L346-L347)):** Khi chọn chế độ `1` hoặc `2` với vector hợp lệ nhưng chưa bấm kiểm tra, dòng nhắc mặc định ở `_reset_insertion()` vẫn ghi `"Hướng tự động theo mặt nhai quanh trục implant."`; đồng thời kiểm tra `np.dot(direction, occlusal_up) < 0` nằm ở `prepare_pose()` chứ chưa chạy trong `_direction_override()` (vẫn fail-closed khi bấm đo, xem trước hoặc xuất).

## 4. Kết quả chạy kiểm thử & probe độc lập

### 4.1. Pytest (`.venv`, `-q -n 1`, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`)

- Nhóm 5 tệp (`slicer/ImplantVN/tests/test_v2_33_guide_insertion_drill_ui.py`, `slicer/ImplantVN/tests/test_guide_export_step.py`, `slicer/ImplantVN/tests/test_v2_14_guide_ui_options.py`, `tests/test_insertion.py`, `tests/test_v2_29_drill_protocol.py`):
  → **99 passed, 2 skipped, 1 warning in 29.84s** (exit `0`; 2 test bỏ qua là các test VTK chỉ chạy trong Slicer).

### 4.2. `PythonSlicer` & `Slicer 5.8.1` Qt/MRML headless (`LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`)

1. **`PythonSlicer scripts/slicer_insertion_and_drill_check.py`:** exit `0` (`2m17s`).
   - `[V2-33] real_lower PythonSlicer PASS 0.097758% -> 0.024306% backend=vtk steps=3 Euler=2`
   - `[V2-33] real_upper PythonSlicer PASS 0.000000% -> 0.277407% backend=vtk steps=3 Euler=2`
2. **`Slicer 5.8.1 --no-splash --no-main-window --additional-module-paths slicer/ImplantVN --python-script scripts/slicer_insertion_and_drill_check.py`:** exit `0` (`5m25s`).
   - `[V2-33] real_lower auto=0.097758% tilted=0.024306%` → `PASS 2 previews, reference, 0/NaN/reverse/kit BLOCKED, steps=3 Euler=2, pose clear, dispose, ReviewGraph unchanged`
   - `[V2-33] case switch PASS`
   - `[V2-33] real_upper auto=0.000000% tilted=0.277407%` → `PASS 2 previews, reference, 0/NaN/reverse/kit BLOCKED, steps=3 Euler=2, pose clear, dispose, ReviewGraph unchanged`
3. **`Slicer 5.8.1 --no-splash --no-main-window --additional-module-paths slicer/ImplantVN --python-script scripts/slicer_l5_widgets_check.py`:** exit `0` (`5m15s`).
   - Đạt toàn bộ `M4-01`, `M2-04`, `M2-02`, `M7-02/M7-03`, `M7-04`, `M6-03 preview (0.38 mm)` và `M6-03 export (0.23 mm)` trên cả `real_lower` và `real_upper`.
4. **`Slicer 5.8.1 --no-splash --no-main-window --additional-module-paths slicer/ImplantVN --python-script scripts/slicer_chairside_check.py`:** exit `0` (`8m16s`).
   - Đạt cả `four` (`6` clicks, `[2, 3, 4]`), `nine-demo` (`7` clicks, `[4, 7, 9]`), `audit` (`BLOCKED S2 requires S1 review`) trên cả `real_lower` và `real_upper`, cùng `scene close PASS`.

### 4.3. Probe giải tích, độ vuông góc nắp VTK, phản ví dụ & cổng kiểm tra

- **Probe giải tích độc lập (`.venv` backend=`numpy` & `PythonSlicer` backend=`vtk`, lăng trụ chữ U kín đa tạp `480.0 mm³`):**
  - Biên tỷ lệ undercut `96/192 = 0.5`: `PASS` (`ESTIMATED`) tại `0.5` và `FAIL` (`BLOCKED`) tại `np.nextafter(0.5, 0.0)`; nghiêng `45°` làm đáy rãnh chữ U lẹm vào thành bên, đổi tỷ lệ thành `128/192` (`horiz_faces`) và `96/240 -> 152/240` (`FootprintSpec`).
  - Xác nhận 12 trường hợp vector lỗi bị từ chối ở `checked_direction` và `GuideOptions.postprocess(..., direction_applied=False)` ném `GuidePipelineError`.
- **Probe độ vuông góc nắp cắt VTK trên ca thật (`PythonSlicer`, exit `0`, `2m33s`):**
  - `real_lower`: `64021` tam giác nắp phẳng tại mặt cắt chọn tay `7°`, `min_dot=1.000000000`, `max_dev=2.22e-16`; góc nghiêng cực đoan `88°` bị chặn `GuidePipelineError` không fallback.
  - `real_upper`: `25321` tam giác nắp phẳng tại mặt cắt chọn tay `7°`, `min_dot=1.000000000`, `max_dev=4.44e-16`; góc nghiêng cực đoan `88°` bị chặn `GuidePipelineError` không fallback.
- **Probe phản ví dụ Qt/MRML trong `Slicer 5.8.1` (exit `0`, `2m23s`):**
  - Trên cả `real_lower` và `real_upper`: kiểm chứng trực tiếp qua `QDoubleSpinBox` (`0`, `±1000`, `NaN`, `±Inf`, ngược hàm, vuông góc) và `vtkMRMLMarkupsLineNode` (`0` điểm, `1` điểm, `2` điểm trùng nhau, `UnsetNthControlPointPosition` làm điểm không xác định) đều vào `BLOCKED`, khóa nút preview/xuất; `GuideWindowPanel.on_build()` từ chối hướng lắp thủ công (`"hướng lắp tự động"`); thu gọn `drill_box` và `shell.dispose_panels()` hủy `DrillProtocolPanel` sạch, không crash `139`.
- **`scripts/check_portability.py`:** `OK: 0 portability violations found.` (exit `0`).
- **`scripts/check_windows_readiness.py`:** `Windows readiness: 243 files, 0 findings (advisory)` (exit `0`).
- **`scripts/check_wp_gate.py --wp V2-33 --base main`:** `OK: WP V2-33 passed anti-shortcut & anti-overfit gate.` (exit `0`).
