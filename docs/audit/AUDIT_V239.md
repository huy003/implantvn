VERDICT: PASS — P0: 0 · P1: 0 · P2: 2 (lưu ý nhỏ, không chặn merge)

# AUDIT-V239: kiểm chéo độc lập `team/V2-39` (`763ddad`, nền `f5d94ef`, đối chiếu `main` `3a4d05f`)

Ngày 15/12/2026. Thanh tra độc lập thực hiện trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V239` (nhánh `team/AUDIT-V239` từ `team/V2-39` `763ddad`, gốc `f5d94ef`). Không sửa mã sản phẩm; chỉ đọc `AGENTS.md`, `V2-39_DONE.md`, kiểm tra toàn bộ diff `f5d94ef..HEAD` và tương thích `main` (`3a4d05f`), chạy probe đối chứng `ShellSessionAdapter` + `CADCommandStack` + `ReviewGraph`, chạy kiểm thử hồi quy `pytest`, static gates, `PythonSlicer`, và toàn bộ 14 script `Slicer 5.8.1` qua `scripts/run_release_gate.py --slicer`.

Mức kiểm chứng: kỹ thuật trên macOS (`.venv` Python, `PythonSlicer`, `Slicer 5.8.1` Qt/MRML headless trên `real_lower` và `real_upper` qua `IMPLANTVN_DEMO_BUNDLE_DIR`); chưa chạy trên Windows thật hoặc nghiệm thu lâm sàng.

## 1. Phạm vi `git diff f5d94ef..HEAD` và tương thích `main`

- **4 tệp (`+361 / -7` dòng):**
  - [canal_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V239/slicer/ImplantVN/ImplantVNLib/ui/canal_panel.py) (`+38 / -7`)
  - [run_release_gate.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V239/scripts/run_release_gate.py) (`+105`)
  - [test_v2_39_release_gate_and_canal_p2.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V239/tests/test_v2_39_release_gate_and_canal_p2.py) (`+199`)
  - [V2-39_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V239/outputs/agent_mailbox/to_claude/V2-39_DONE.md) (`+20`)
- **Tương thích `main` (`3a4d05f` sau V2-38):** `git merge-tree main team/V2-39` sạch (`13a69b3aab34df1ca2921f74af8f9def64fd9830`, 0 xung đột). Thay đổi của `main` ở `session_adapter.py` (`_SessionDebounce._timer`, `on_plan_edit_attached`) và `shell_logic.py` trực giao với 4 tệp của V2-39.

## 2. Kết quả thanh tra chi tiết

### 2.1. `CanalPanel` (`AUDIT-V235 P2-1`)

- **Bảo vệ `ReviewGraph` trên draft chưa hợp lệ ([canal_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V239/slicer/ImplantVN/ImplantVNLib/ui/canal_panel.py#L286-L347)):**
  - `_update_draft()` gọi `self._record_partial_history()` khi `self._scene.draft is None` (kể cả khi `changed` là `False` trên scene 0 điểm mới mở) và chỉ gọi `gate.mark_ai_regenerated` / `gate.record_placement_edit` khi `self._scene.draft is not None`.
  - `_record_partial_history()` kiểm tra đủ guard (`adapter is not None`, `adapter._canal is self`, `not adapter.suppressed`, `adapter.panel._bound.gate is self.session.gate`, `adapter.can_edit()`, `not is_intake_blocked`, `not is_ai_actor`, `math.isfinite(radius) and radius > 0`, bắt `GEOMETRY_ERRORS` từ `adapter._canal_inputs()`), rồi đẩy `CADState` vào `CADCommandStack` qua `adapter.panel.record_edit(target, applied=True)` để `_sync_inputs()` → `_live_edit()` không ghi gián tiếp vào `ReviewGraph`.
- **Đối chứng trực tiếp với `ShellSessionAdapter` + `CADCommandStack` + `ReviewGraph` thật:**
  - 0 điểm (`r=1.5`), 1 điểm (`[-1, -2, 3]` RAS → `[1, 2, 3]` LPS), `r <= 0` (`0.0`, `-2.0`), vượt FOV (`z=10.0001` ngoài extent `[0, 10]`), và `_sync_inputs()` sau debouncer/timer: `ReviewGraph` (`anatomy_canal` `v1`, `draft_ai`, `13` log) **không đổi** (`0` mutation).
  - Trên draft 1 điểm, `can_undo` là `True` nhờ `record_edit(applied=True)`; `Undo` trả về baseline sạch `((), None)` (`can_undo=False, can_redo=True`, `panel._scene=None`); `Redo` khôi phục 1 điểm; thêm điểm hợp lệ thứ 2 tăng `ReviewGraph` đúng `+1` (`edited_by_clinician`); lặp lỗi `r <= 0` / ngoài FOV bị chặn sạch (`SessionStateError` / `CanalStepError`) không tạo ghost entry; `panel.dispose()` và `adapter.panel.unbind()` dọn sạch `_scene`, `_timer.pending` và `_stack`.
  - `session_*`, `CADCommandStack`, `approval_blocker()`, kiểm FOV, xóa ống lỗi và cổng chặn duyệt không bị thay đổi ngoài ý muốn.

### 2.2. `scripts/run_release_gate.py`

- **An toàn & ẩn log ([run_release_gate.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V239/scripts/run_release_gate.py#L46-L105)):**
  - Dùng `launcher.SafeParser(..., allow_abbrev=False)` (exit `2` khi sai cờ, không phản hồi tham số/đường dẫn); dùng `subprocess.run` dạng list args (`shell=False`), `timeout=1800`, `check=False`, `encoding="utf-8", errors="replace"`.
  - Ép `PYTHONUTF8=1`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1` trong mọi tiến trình con; gỡ `IMPLANTVN_NO_AUTOLOAD` và `PYTHONOPTIMIZE` trước khi chạy Slicer (bảo đảm `assert` trong 14 script kiểm tra đều chạy).
  - JSON stdout chỉ gồm `{"ok": bool, "steps": [{"step": ..., "status": ...[, "exit_code": ...]}]}` với các trạng thái `passed`, `failed`, `missing_evidence`, `launch_error`, `timeout`, `missing_executable`, `missing_bundles`; không rò rỉ stdout/stderr/đường dẫn nội bộ.
- **Kiểm tra đủ 2 bundle & evidence:**
  - `--slicer` kiểm tra `IMPLANTVN_DEMO_BUNDLE_DIR` qua `launcher.build_environment(ROOT)` và bắt buộc cả `real_lower/manifest.json` lẫn `real_upper/manifest.json` tồn tại; dừng ngay tại bước lỗi đầu tiên (`break`); đòi hỏi cả mã thoát `0` lẫn đủ marker của cả `real_lower` và `real_upper` trên toàn bộ 14 script (`SLICER`).

## 3. Phát hiện thanh tra (Findings)

- **P0:** 0
- **P1:** 0
- **P2: 2 (lưu ý nhỏ, không chặn merge)**
  1. **P2-1 ([canal_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V239/slicer/ImplantVN/ImplantVNLib/ui/canal_panel.py#L286-L325)):** Khi scene 0 điểm mới mở và `_sync_inputs()` chạy, `_record_partial_history()` đẩy `CADState((), 1.5)` với `applied=True` (`can_undo=True` trước khi đặt điểm đầu). Việc này giữ `ReviewGraph` bất biến khi đồng bộ scene trống, nhưng nếu người dùng bấm `Undo` từ trạng thái 0 điểm hoặc 1 điểm đó, `CADCommandStack.undo()` đi qua `_apply(...)` và ghi phiên bản mới `edited_by_clinician` lên `ReviewGraph` (nhất quán với hành vi `Undo` chung của `CADCommandStack` và `PlacementEditor`).
  2. **P2-2 ([run_release_gate.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V239/scripts/run_release_gate.py#L90-L101)):** Script luôn in JSON chuẩn ra stdout và không nhận cờ `--json` (truyền `--quick --json` bị `SafeParser` trả exit `2`: `Invalid options. Use --help.`). Ngoài ra, vì JSON chủ động ẩn stdout/stderr để chống lộ đường dẫn/PHI, khi có lỗi cần chạy lại riêng script bị fail để xem traceback.

## 4. Kết quả chạy kiểm thử & cổng phát hành (trên `AUDIT-V239`)

### 4.1. Pytest (`.venv`, `-q -n 1`, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, `import ivn` → `.../AUDIT-V239/ivn/__init__.py`)

- `tests/test_v2_39_release_gate_and_canal_p2.py`: **9 passed in 1.03s** (exit `0`).
- `tests/test_v2_39_release_gate_and_canal_p2.py slicer/ImplantVN/tests/test_v2_35_canal_edit_ui.py slicer/ImplantVN/tests/test_canal_step.py slicer/ImplantVN/tests`: **564 passed, 4 skipped, 3 warnings in 121.12s** (exit `0`).
- `tests/test_v2_39_release_gate_and_canal_p2.py tests/test_canal.py tests/test_canal_bsr.py slicer/ImplantVN/tests`: **624 passed, 4 skipped, 3 warnings in 120.44s** (exit `0`).
- **4 lỗi pre-existing ngoài phạm vi V2-39** (tái hiện trên `f5d94ef` và `main` `3a4d05f`; kiểm tra trực tiếp trên `AUDIT-V239`: `4 failed, 90 passed, 1 xfailed in 25.88s`):
  - `tests/test_a1132_canal_prosthetic.py::test_audit_keeps_manual_nodes_state_until_case_switch` (`prosthetic_panel.py:464`: `SimpleNamespace` thiếu `current_step`).
  - `tests/test_audit_a1127_28.py::test_manual_crown_bottom_survives_fdi_confirmation_in_audit_mode` (`tests/test_audit_a1127_28.py:246`: đổi `real_fdi_confirmed` làm tạo lại `presenter` và mất node thủ công).
  - `tests/test_audit_v204.py::test_panel_key_follows_rim_control_points` (`guide_export_panel.py:894`: `SimpleNamespace` thiếu `gate`).
  - `tests/test_v2_04_sleeve_collision_jaw_axis.py::test_panel_blocks_unlabelled_jaw_and_invalidates_manual_inputs` (`guide_export_panel.py:894`: `SimpleNamespace` thiếu `gate`).
  - *Khuyến nghị:* xử lý 4 test mock `ProstheticPanel` / `GuideExportPanel` này trong một hotfix riêng trên `main`.

### 4.2. Static gates & `run_release_gate.py --quick`

- `scripts/check_portability.py`: `OK: 0 portability violations found.` (exit `0`).
- `scripts/check_windows_readiness.py "$PWD/ivn" "$PWD/slicer" "$PWD/scripts"`: `Windows readiness: 255 files, 0 findings (advisory)` (exit `0`).
- `scripts/check_wp_gate.py --repo "$PWD" --wp V2-39 --base f5d94ef`: `OK: WP V2-39 passed anti-shortcut & anti-overfit gate.` (exit `0`).
- `scripts/check_wp_gate.py --repo "$PWD" --wp V2-39 --base main`: `OK: WP V2-39 passed anti-shortcut & anti-overfit gate.` (exit `0`).
- `scripts/run_release_gate.py --quick`: exit `0`, JSON:
  `{"ok": true, "steps": [{"step": "check_portability.py", "status": "passed"}, {"step": "check_windows_readiness.py", "status": "passed"}, {"step": "check_wp_gate.py", "status": "passed"}]}`
  (Lưu ý: truyền thêm `--json` trả `Invalid options. Use --help.` với exit `2` vì JSON luôn là định dạng mặc định.)

### 4.3. `PythonSlicer` & `Slicer 5.8.1` Qt/MRML (`real_lower` + `real_upper`)

- **`PythonSlicer scripts/slicer_canal_edit_check.py`** + **`Slicer --python-script scripts/slicer_canal_edit_check.py`** (exit `0`, `2m48s`):
  - `PythonSlicer`: `[V2-35] ivn=.../AUDIT-V239/ivn/__init__.py`, `[V2-35] PythonSlicer real_lower geometry/pathway PASS`, `[V2-35] PythonSlicer real_upper geometry/pathway PASS`.
  - `Slicer 5.8.1` Qt/MRML: `[V2-35] real_lower K10 mm 2.5000000 -> 1.4921875 -> 0.7921875`, `[V2-35] real_lower PASS drag/edit/insert/delete, FOV, Undo/Open, graph`, `[V2-35] real_upper PASS hidden/refused, scene closed`.
- **`scripts/run_release_gate.py --slicer`** (`IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`, exit `0`, `49m22s`):
  - **14/14 PASS**, `ok: true`:
    `slicer_session_roundtrip_check.py`, `slicer_canal_edit_check.py`, `slicer_reg_fit_bite_check.py`, `slicer_prosthetic_print_check.py`, `slicer_sinus_graft_check.py`, `slicer_pano_cpr_check.py`, `slicer_tooth_seg_check.py`, `slicer_reg_drag_check.py`, `slicer_multi_implant_check.py`, `slicer_insertion_and_drill_check.py`, `slicer_window_check.py`, `slicer_e2e_real_chain.py`, `slicer_l5_widgets_check.py`, `slicer_chairside_check.py`.
