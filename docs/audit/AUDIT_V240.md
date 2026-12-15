VERDICT: PASS — P0: 0 · P1: 0 · P2: 2 (không chặn merge)

# AUDIT-V240: kiểm chéo độc lập `team/V2-40` (`2461d71`, nền `3a4d05f`)

Ngày 15/12/2026. Thanh tra viên độc lập (Antigravity / Gemini — khác hãng với tác giả `V2-40`) chỉ thao tác trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V240` (nhánh `team/AUDIT-V240` từ `team/V2-40` `2461d71`, gốc `3a4d05f`). Không sửa mã sản phẩm (`ivn/`, `slicer/`, `scripts/`, `config/`, `tests/`), không đụng `main` hay worktree `V2-40`, không push.

Mức kiểm chứng: kỹ thuật trên macOS (`.venv` Python 3.14.6, `PythonSlicer` 3.9.10, `Slicer 5.8.1` Qt/MRML headless trên `real_lower` và `real_upper` tại `/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles` với nhãn `ESTIMATED`). Không chạy lại toàn bộ `tests/` (tác giả ghi `5946 passed, 42 skipped, 3 xfailed` trong `V2-40_DONE.md`); chưa chạy trên máy trạm Windows thật và chưa nghiệm thu lâm sàng.

## 1. Phạm vi diff và không xung đột V2-39

- **Đường dẫn nạp `ivn`:** cả `.venv` (`PYTHONPATH="$PWD"`), `PythonSlicer` và `Slicer 5.8.1` đều nạp `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V240/ivn/__init__.py`.
- **`git diff --stat 3a4d05f..HEAD` (4 tệp, `+168 / -19` dòng):**
  - `A` [V2-40_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V240/outputs/agent_mailbox/to_claude/V2-40_DONE.md) (`+19`)
  - `M` [guide_export_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V240/slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py) (`+17 / -16`)
  - `M` [prosthetic_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V240/slicer/ImplantVN/ImplantVNLib/ui/prosthetic_panel.py) (`+12 / -3`)
  - `A` [test_v2_40_panel_regressions.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V240/tests/test_v2_40_panel_regressions.py) (`+120`)
- **Kiểm xung đột với `main` / V2-39:** `git merge-tree --write-tree main team/V2-40` cho tree `0e27772603ef9afe50b1ae7de09d75af4cc1df68` sạch không xung đột; cả `git diff --name-only $(git merge-base main team/V2-40)..team/V2-40` và `git diff --name-only main..$(git merge-tree --write-tree main team/V2-40)` chỉ liệt kê đúng 4 tệp trên, không chạm bất kỳ tệp nào của V2-39 (`canal_panel.py`, `run_release_gate.py`).

## 2. Audit `ProstheticPanel` & probe phản ví dụ

Kiểm tra [prosthetic_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V240/slicer/ImplantVN/ImplantVNLib/ui/prosthetic_panel.py#L215-L476):

1. **Chế độ kiểm định (`demo_mode=False`) khi đổi `real_fdi_confirmed`, `current_real_pose()`, hoặc IOS đã ghép:**
   - `refresh()` tách `previous[:2] != self._inputs[:2]` (`demo_bundle`, `demo_mode`) khỏi `self._inputs[2:]` (`pose`, `FDI`, `registered_ios_key`).
   - Probe xác nhận `panel.presenter`, `panel._nodes` (margin, đáy mão) và `panel._tibase_node` thủ công giữ nguyên (không gọi `dispose()`, không xóa node thủ công khỏi scene), trong khi `_draft_nodes` (`CrownContact`, `PrintModel`), `last_collision`, `last_print`, `_print_future` bị hủy/dọn sạch và `_ios_observers` được gỡ khi `_tibase_node is None`.
2. **Đổi `demo_bundle` hoặc bật/tắt `demo_mode`:**
   - Probe xác nhận `previous[:2] != self._inputs[:2]` hoặc `self.session.demo_mode` kích hoạt `self.dispose()`, đặt lại `presenter`, dọn toàn bộ `_nodes`, `_tibase_node`, `_draft_nodes`, hủy `_print_future` và gỡ `_ios_observers`.
3. **Stub `SimpleNamespace` thiếu `current_step`:**
   - `refresh()` dùng `getattr(self.session, "current_step", 6) != 6` nên không crash và không phá hỏng trạng thái/node thủ công.
   - `_registered_mesh()` và `_finish_print()` đều dùng `getattr(self.session, "current_step", None) != 6`, nên vẫn fail closed: `_registered_mesh()` ném `ProstheticStepError`, còn `_finish_print()` không gọi `future.result()` và không công bố lưới.
4. **Kết quả muộn ở `_finish_print()` sau khi rời bước hoặc đổi đầu vào trước `refresh()`:**
   - `_finish_print()` gọi `_drop_print()` rồi kiểm tra `getattr(self.session, "current_step", None) != 6 or self._input_key() != self._inputs` trước khi gọi `future.result()`. Probe xác nhận với `current_step=7`, đổi `pose`, `real_fdi_confirmed`, hoặc `registered_ios_key` trước `refresh()`, `_finish_print()` không gọi `future.result()` và giữ `_print_future = last_print = None`.

## 3. Audit `GuideExportPanel` (fail-closed IntakeGate & vai trò)

Kiểm tra [guide_export_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V240/slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py#L274-L1169):

- `_clinician_allowed()` (dòng 274–277) kiểm tra chặt:
  `getattr(gate, "is_intake_blocked", None) is False and getattr(layers, "mode", None) == "clinician"`.
  Việc dùng `is False` chặn hoàn toàn bypass theo truthiness (`None`, `0`, `""`, `[]`, `"False"`).
- Probe phản ví dụ độc lập chạy trên cả `demo` (`demo_mode=True`) và `audit` (`demo_mode=False`) với đủ các nút/khối (`export_button`, `preview_button`, `insertion_mode`/`insertion_box`, `drill_box`, `advanced`) cho 10 trạng thái lỗi:
  `gate=None`, thiếu thuộc tính `gate`, `is_intake_blocked=True`, `is_intake_blocked=None`, `is_intake_blocked=0`, `""`, `[]`, `"False"`, `layers.mode="reviewer"`, `layers.mode=None`.
  - `refresh()` tắt `export_button`, `preview_button`, `insertion_box`, `advanced`, trả `_drill_available() is False` và `_preview_key() is None`.
  - `_on_preview()`, `_on_export()`, `_check_insertion()`, `_suggest_gingival()` đều từ chối (không gọi `_export_from_pose` hay `_executor.submit`).
  - `start_package()` kiểm tra `if not self._clinician_allowed(): raise WorkflowGateError(...)` trước `require_export(self.session, actor)`.
- Xác nhận không có đường tắt qua IntakeGate hoặc `ReviewGraph`: trên phiên `audit` thật với `is_intake_blocked is False` và `layers.mode == "clinician"` nhưng `ReviewGraph` chưa duyệt, `start_package()` vẫn ném `WorkflowGateError` qua `require_export`.

## 4. Phát hiện thanh tra (Findings)

- **P0:** 0
- **P1:** 0
- **P2: 2 (ghi chú kỹ thuật nhỏ, không chặn merge)**
  1. **P2-1 ([guide_export_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V240/slicer/ImplantVN/ImplantVNLib/ui/guide_export_panel.py#L869)):** Trong `refresh()`, biểu thức `demo = self.session.demo_mode and self.session.is_real_case() and self.session.layers.mode == "clinician"` vẫn truy cập trực tiếp `self.session.layers.mode` (khác với `getattr(self.session, "layers", None)` ở `_clinician_allowed()`). Khi probe với stub `demo_mode=True` và `layers=None` hoặc thiếu `layers`, `refresh()` ném `AttributeError` (fail closed nhưng không nhất quán với `_clinician_allowed()`). Ở phiên `ShellSession` chuẩn, `layers` luôn tồn tại.
  2. **P2-2 ([prosthetic_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V240/slicer/ImplantVN/ImplantVNLib/ui/prosthetic_panel.py#L466-L471)):** Khi rời Bước 6 hoặc đổi `pose`/`FDI`/`IOS` trong chế độ kiểm định lúc đã có `_tibase_node` thủ công, điều kiện `if self._tibase_node is None: self._unwatch_ios()` giữ lại `_ios_observers` nếu `_watch_ios()` từng được gắn từ nháp trước đó (lành tính vì `_on_ios_change` chỉ gọi `refresh()` và dọn nháp nếu có). Ngoài ra kiểm thử thực hiện trên macOS; chưa chạy toàn bộ `tests/` toàn repo, chưa chạy máy trạm Windows và chưa nghiệm thu lâm sàng.

## 5. Lệnh kiểm chứng và kết quả nguyên văn

Tất cả lệnh chạy trong `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V240`:

1. **Đường dẫn nạp `ivn` & Probe phản ví dụ (`.venv`):**
   - `PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -c "import ivn, sys; print('ivn:', ivn.__file__)"`
     → `ivn: /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V240/ivn/__init__.py`
   - Probe độc lập `ProstheticPanel` & `GuideExportPanel`:
     - `PROBE_PROSTHETIC: PASS`
     - `LAYERS_REFRESH_layers_none: AttributeError: 'NoneType' object has no attribute 'mode'`
     - `LAYERS_REFRESH_layers_missing: AttributeError: 'ShellSession' object has no attribute 'layers'`
     - `PROBE_GUIDE_GATE: PASS`

2. **Pytest (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, `-q -n 1`):**
   - `tests/test_a1132_canal_prosthetic.py tests/test_audit_a1127_28.py tests/test_audit_v204.py tests/test_v2_04_sleeve_collision_jaw_axis.py tests/test_v2_40_panel_regressions.py tests/test_v2_37_print_model_prosthetic.py slicer/ImplantVN/tests` (chú thích: thư mục `slicer/ImplantVN/tests` bao gồm `test_v2_33_guide_insertion_drill_ui.py`; tên tệp V2-37 thật trong repo là `tests/test_v2_37_print_model_prosthetic.py`):
     → `687 passed, 4 skipped, 1 xfailed, 3 warnings in 153.91s (0:02:33)` (exit `0`)
   - `tests/test_v2_40_panel_regressions.py tests/test_audit_v214.py`:
     → `21 passed in 12.03s` (exit `0`)

3. **`PythonSlicer` (`LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PYTHONPATH="$PWD" IMPLANTVN_DEMO_BUNDLE_DIR="/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles"`):**
   - `PythonSlicer -c "import ivn; print('PythonSlicer ivn:', ivn.__file__)"`
     → `PythonSlicer ivn: /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V240/ivn/__init__.py`
   - `PythonSlicer scripts/slicer_prosthetic_print_check.py` (exit `0`):
     - `[V2-37] real_lower F=125126 Euler=2 components=1 hits=0 area=12297.50 volume=9402.47 sampled_min=1.358 removed=109`
     - `[V2-37] PythonSlicer real_lower PASS`
     - `[V2-37] real_upper F=133640 Euler=2 components=1 hits=0 area=13155.18 volume=10055.14 sampled_min=1.358 removed=157`
     - `[V2-37] PythonSlicer real_upper PASS`
   - `PythonSlicer scripts/slicer_insertion_and_drill_check.py` (exit `0`):
     - `[V2-33] real_lower PythonSlicer PASS 0.097758% -> 0.024306% backend=vtk steps=3 Euler=2`
     - `[V2-33] real_upper PythonSlicer PASS 0.000000% -> 0.277407% backend=vtk steps=3 Euler=2`

4. **`Slicer 5.8.1` (`--no-splash --no-main-window --additional-module-paths "$PWD/slicer/ImplantVN" --python-script ... --exit-after-startup`):**
   - `scripts/slicer_prosthetic_print_check.py` (exit `0`):
     - `[V2-37] /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V240/ivn/__init__.py`
     - `[V2-37] real_lower F=125126 Euler=2 components=1 hits=0 area=12297.59 volume=9402.55 sampled_min=1.358 removed=109`
     - `[V2-37] Slicer real_lower 3 templates, collisions, MRML, ReviewGraph PASS`
     - `[V2-37] real_upper F=133640 Euler=2 components=1 hits=0 area=13154.99 volume=10055.30 sampled_min=1.358 removed=157`
     - `[V2-37] Slicer real_upper 3 templates, collisions, MRML, ReviewGraph PASS`
   - `scripts/slicer_insertion_and_drill_check.py` (exit `0`):
     - `[V2-33] real_lower auto=0.097758% tilted=0.024306%`
     - `[V2-33] real_lower PASS 2 previews, reference, 0/NaN/reverse/kit BLOCKED, steps=3 Euler=2, pose clear, dispose, ReviewGraph unchanged`
     - `[V2-33] case switch PASS`
     - `[V2-33] real_upper auto=0.000000% tilted=0.277407%`
     - `[V2-33] real_upper PASS 2 previews, reference, 0/NaN/reverse/kit BLOCKED, steps=3 Euler=2, pose clear, dispose, ReviewGraph unchanged`

5. **Portability, Windows Readiness & WP Gate:**
   - `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py`
     → `OK: 0 portability violations found.`
   - `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_windows_readiness.py "$PWD/ivn" "$PWD/slicer" "$PWD/scripts"`
     → `Windows readiness: 254 files, 0 findings (advisory)`
   - `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_wp_gate.py --repo "$PWD" --wp V2-40 --base 3a4d05f`
     → `OK: WP V2-40 passed anti-shortcut & anti-overfit gate.`
