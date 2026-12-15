VERDICT: PASS — P0: 0 · P1: 0 · P2: 2 (không chặn merge)

# AUDIT-V235: kiểm chéo độc lập `team/V2-35` (`0615e29`, nền `main` `91b7118` / gốc nhánh `0fa1db6`)

Ngày 15/12/2026. Thanh tra độc lập thực hiện trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V235` (nhánh `team/AUDIT-V235` từ `team/V2-35` `0615e2962daaeba1dcef5f38d0c99227301a1a83`, merge-base `0fa1db65ef5177d02e0e2abb08c9328ad83021e4`, `main` `91b7118519b0d5f22b888093b105413d74dcbd43`), không sửa mã sản phẩm, chỉ kiểm tra diff, chạy kiểm thử hồi quy, probe phản ví dụ giải tích & Qt/MRML trên `.venv`, `PythonSlicer`, `Slicer 5.8.1`, rồi ghi nhận báo cáo này.

Mức kiểm chứng: kỹ thuật trên macOS (`.venv` Python, `PythonSlicer`, `Slicer 5.8.1` Qt/MRML headless trên `real_lower`, `real_upper` với `IMPLANTVN_DEMO_BUNDLE_DIR`); chưa chạy trên Windows thật và chưa chạy toàn bộ `tests/` ngoài nhóm targeted/hồi quy.

## 1. Phạm vi `git diff main...HEAD`

- **5 tệp (`+654 / -51` dòng):**
  - [canal_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V235/slicer/ImplantVN/ImplantVNLib/logic/canal_step.py) (`+98` dòng trong diff tổng hợp)
  - [canal_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V235/slicer/ImplantVN/ImplantVNLib/ui/canal_panel.py) (`+199` dòng trong diff tổng hợp)
  - [slicer_canal_edit_check.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V235/scripts/slicer_canal_edit_check.py) (`+278`)
  - [test_v2_35_canal_edit_ui.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V235/slicer/ImplantVN/tests/test_v2_35_canal_edit_ui.py) (`+106`)
  - [V2-35_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V235/outputs/agent_mailbox/to_claude/V2-35_DONE.md) (`+24`)
- Các script kiểm tra dùng chung (`scripts/slicer_session_roundtrip_check.py`, `scripts/slicer_l5_widgets_check.py`, `scripts/slicer_chairside_check.py`) nguyên vẹn không đổi.

## 2. Xác minh checklist kiểm định

1. **Sửa điểm điều khiển & bán kính ống thần kinh, giữ `ESTIMATED` và cổng duyệt:**
   - Trong [canal_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V235/slicer/ImplantVN/ImplantVNLib/ui/canal_panel.py#L107-L144) và [canal_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V235/slicer/ImplantVN/ImplantVNLib/logic/canal_step.py#L226-L291): chọn hàng (`_sync_selection`), sửa L/P/S (`edit_coordinate` đọc hai trục còn lại ở độ chính xác đầy đủ, không làm tròn theo spinbox 4 chữ số thập phân), kéo điểm MRML (`PointModifiedEvent` cùng các sự kiện add/remove/defined/undefined/transform), chèn trung điểm (`insert_midpoint`), xóa điểm (`_delete_point`), đổi bán kính (`_radius_changed`) đều dựng lại ống VTK (`tube_polydata_ras`) và tính lại cận dưới hình học K10 `clearance_canal_path_mm` (`CanalDraft.implant_gap_mm` với `error_budget_mm=0.0`) theo pose Bước 7 (`current_real_pose()` hoặc `plan_edit.current_pose`).
   - Mọi bản nháp giữ `status="ESTIMATED"`, `requires_doctor_confirmation=True`, `user_edited=True` trên `CanalDraft`, provenance và thuộc tính node MRML; không tự động duyệt bước nào; `approval_blocker()` ([canal_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V235/slicer/ImplantVN/ImplantVNLib/ui/canal_panel.py#L346-L356)) flush các chỉnh sửa đang chờ và chặn duyệt nếu `draft is None` hoặc lỗi đo `_measurement_error`.
2. **Cổng fail-closed đầu vào & trường hợp hàm trên / thiếu pose Bước 7:**
   - Từ chối `r <= 0`, `NaN`, `Inf`, `bool`/`np.bool_`, `< 2` điểm, điểm trùng nhau, và điểm ngoài FOV trên cả 6 mặt FOV xoay/không đồng nhất dùng tọa độ IJK liên tục không làm tròn (`_check_fov`, [canal_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V235/slicer/ImplantVN/ImplantVNLib/logic/canal_step.py#L31-L38)).
   - Khi thiếu pose Bước 7 (`current_real_pose() is None`), `clearance_mm` giữ `None` (`"Chưa có implant để đo khoảng cách."`) và `approval_blocker()` trả `None`.
   - Ca hàm trên (`real_upper`, `pathway == "maxilla"`, `anatomy_canal` không có trong `gate.graph.a`) ẩn panel, khóa nút vẽ/bán kính, từ chối `_toggle_placement(True)` / `_queue_update()`, `draft` và `clearance_mm` giữ `None`.
3. **Đóng `AUDIT-V231 P2-2` (`_CanalTimer` generation & `pending`):**
   - `_CanalTimer` ([canal_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V235/slicer/ImplantVN/ImplantVNLib/ui/canal_panel.py#L20-L57)) gắn số `generation` và cờ `pending` cho từng lượt `start(0)` và tăng `generation` + xóa `pending` ở `stop()`, đồng thời kiểm tra `generation != self.generation` giữa các callback trong `_fire()` để chặn callback `ShellSessionAdapter` khi `dispose()` chạy tái nhập.
   - Đã kiểm chứng cả trong pytest lẫn Slicer 5.8.1: callback cũ lọt hàng đợi Qt sau `_delete_point`, `sp.undo()`, `sp.open()`, đổi ca (`real_lower` -> `real_upper`) và `mrmlScene.Clear(0)` không ghi đè bản nháp mới hay lịch sử phiên.

## 3. Phát hiện thanh tra (Findings)

- **P0:** 0
- **P1:** 0
- **P2: 2 (lưu ý kỹ thuật, không chặn merge)**
  1. **P2-1 ([canal_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V235/slicer/ImplantVN/ImplantVNLib/ui/canal_panel.py#L294-L305), [canal_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V235/slicer/ImplantVN/ImplantVNLib/logic/canal_step.py#L255-L291)):** `CanalPanel._update_draft` chỉ kiểm tra `if not self._scene.update(self._radius.value): return` mà không kiểm tra `self._scene.draft is not None` trước khi ghi `ReviewGraph`. Vì `SlicerCanalScene.update()` trả `True` ngay cả khi kiểm định thất bại (`draft is None`, `self.error` được đặt), probe trên `.venv` và `Slicer 5.8.1` xác nhận đặt điểm đầu tiên (`< 2` điểm), đặt `r = 0.0`, hoặc kéo điểm ra ngoài FOV đều gọi `gate.record_placement_edit(ARTIFACT_ID, ...)` — làm tăng version `anatomy_canal` và đẩy các artifact downstream sang `superseded`/`draft_ai` dù thao tác thất bại (với ngoài FOV còn lệch khỏi `CADCommandStack` vì `cad_changed_on_fov=False`). Tương tự nếu `self._scene` đã tồn tại và `actor` chuyển sang AI (`is_ai_actor(actor)`), `_update_draft` vẫn gọi `gate.mark_ai_regenerated(ARTIFACT_ID)`. Mọi cổng an toàn vẫn fail-closed (`draft=None`, ống VTK bị xóa, `approval_blocker()` chặn duyệt, không bao giờ tự duyệt).
  2. **P2-2 ([canal_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V235/slicer/ImplantVN/ImplantVNLib/logic/canal_step.py#L31-L38) & phạm vi kiểm chứng):** Trong `_check_fov`, phép giải `np.linalg.solve(affine_lps[:3, :3], ...)` trên affine xoay không chẵn góc (ví dụ xoay 37°) có thể lệch dấu phẩy động ~`1e-16` và từ chối điểm đặt đúng trên mặt biên `extent` (fail-closed). Kiểm chứng thực hiện trên macOS; chưa chạy trên Windows thật và chưa chạy toàn bộ `tests/` ngoài nhóm targeted/hồi quy.

## 4. Kết quả chạy kiểm thử & probe độc lập

### 4.1. Pytest (`.venv`, `-q -n 1`, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`)

- Nhóm 6 tệp yêu cầu (`slicer/ImplantVN/tests/test_v2_35_canal_edit_ui.py`, `slicer/ImplantVN/tests/test_canal_step.py`, `tests/test_canal.py`, `tests/test_canal_bsr.py`, `tests/test_safety_link.py`, `tests/test_v2_11_cad_algorithms.py`):
  → **189 passed, 2 skipped in 4.65s** (exit `0`; 2 skipped là test VTK/MRML trong `.venv`, đã chạy trong `PythonSlicer`/`Slicer 5.8.1`).
- Nhóm hồi quy phiên & chairside (`slicer/ImplantVN/tests/test_v2_31_session_roundtrip.py`, `slicer/ImplantVN/tests/test_session_adapter.py`, `slicer/ImplantVN/tests/test_v2_ux_chairside.py`):
  → **32 passed in 1.51s** (exit `0`).

### 4.2. Probe giải tích & phản ví dụ độc lập

- **`.venv` Python (`audit_v235_probe.py` ngoài repo):** exit `0`.
  - Oracle giải tích K10 qua 4 hướng trục (kể cả trục nghiêng tổng quát): thẳng `r=1.5` (`2.5000000 mm`) -> kéo nút giữa `1 mm` (`1.4921875 mm`, khớp `5 - 2 - 1.5 - 4/(8*8^2)`) -> đổi `r=2.2` (`0.7921875 mm`) -> dịch trụ `0.5 mm` (`0.2921875 mm`), sai lệch `< 1e-9 mm`; `implant_gap_mm(None) is None`.
  - Chặn `r` thuộc `{0.0, -0.0, -1.5, NaN, Inf, -Inf, True, False, np.bool_(True)}`, `< 2` điểm, điểm trùng, và 6 mặt FOV với ma trận xoay 37° + spacing dị hướng + `extent` lệch gốc không làm tròn IJK.
  - Xác nhận P2-1: `PROBE_INVALID_EDIT_MUTATED_GRAPH: True state=edited_by_clinician ver=2`, `PROBE_AI_INVALID_MUTATED_GRAPH: True state=draft_ai ver=2`.
- **`Slicer 5.8.1` (`slicer_audit_v235_probe.py` ngoài repo):** exit `0` (`1m15s`).
  - Xác nhận thiếu pose Bước 7 giữ `clearance_mm=None` (`missing_step7_pose_clearance_none=PASS`), sửa spinbox một trục bảo toàn nguyên bit hai trục còn lại (`spinbox_full_precision_other_axes=PASS`), và ghi nhận `mutated_on_1pt=True`, `mutated_on_r0=True`, `mutated_on_fov=True` (`cad_changed_on_fov=False`).

### 4.3. `PythonSlicer` & `Slicer 5.8.1` Qt/MRML headless (`LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`)

1. **`PythonSlicer scripts/slicer_canal_edit_check.py`:** exit `0`, PASS `real_lower` và `real_upper` (`ivn` nạp từ worktree `AUDIT-V235`).
2. **`Slicer 5.8.1` `scripts/slicer_canal_edit_check.py`:** exit `0` (`2m42s`).
   - `[V2-35] real_lower K10 mm 2.5000000 -> 1.4921875 -> 0.7921875`
   - `[V2-35] real_lower PASS drag/edit/insert/delete, FOV, Undo/Open, graph`
   - `[V2-35] real_upper PASS hidden/refused, scene closed`
3. **`Slicer 5.8.1` `scripts/slicer_session_roundtrip_check.py`:** exit `0` (`3m20s`).
   - `real_lower PASS undo/redo x6, apex=0.000 mm, canal=3, landmarks=4 groups, window=1, graph+log exact`
   - `real_upper PASS undo/redo x5, apex=0.000 mm, canal=0, landmarks=4 groups, window=1, graph+log exact`
   - `clinic synthetic PASS opaque reference, relocated store, no source paths`
4. **`Slicer 5.8.1` `scripts/slicer_l5_widgets_check.py`:** exit `0` (`4m58s`), PASS toàn bộ `real_lower` và `real_upper` (`M4-01`, `M2-04`, `M2-02`, `M7-02/03/04`, `M6-03` preview `0.38 mm` và export `0.23 mm`).
5. **`Slicer 5.8.1` `scripts/slicer_chairside_check.py`:** exit `0` (`8m7s`), PASS `real_lower` (`four` `clicks=6`, `nine-demo` `clicks=7`, `audit` `BLOCKED S2 requires S1 review`) và `real_upper` (`four` `clicks=6`, `nine-demo` `clicks=7`, `audit` `BLOCKED S2 requires S1 review`), `[V2-UX] scene close PASS`.

### 4.4. Portability, Windows Readiness & WP Gate

- `scripts/check_portability.py`: `OK: 0 portability violations found.` (exit `0`).
- `scripts/check_windows_readiness.py`: `Windows readiness: 248 files, 0 findings (advisory)` (exit `0`).
- `scripts/check_wp_gate.py --wp V2-35 --base main`: `OK: WP V2-35 passed anti-shortcut & anti-overfit gate.` (exit `0`).
