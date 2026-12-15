VERDICT: PASS — P0: 0 · P1: 0 · P2: 2 (không chặn merge)

# AUDIT-V231: kiểm chéo độc lập `team/V2-31` (`a24cb1d`, nền `main` `b455273`)

Ngày 15/12/2026. Thanh tra độc lập thực hiện trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V231` (nhánh `team/AUDIT-V231` từ `team/V2-31` `a24cb1d`), không sửa mã sản phẩm, chỉ thanh tra diff, chạy kiểm thử hồi quy, probe phản ví dụ (SHA-256 tamper, PHI/path portability, timer cancellation, `LOCAL_CLINIC_CBCT`), chạy `PythonSlicer` và `Slicer 5.8.1` Qt/MRML headless, rồi ghi nhận báo cáo này.

Mức kiểm chứng: kỹ thuật trên macOS (`.venv` Python `3.14.6`, `PythonSlicer`, `Slicer 5.8.1` Qt/MRML headless trên `real_lower`, `real_upper`, `r46` và ca `LOCAL_CLINIC_CBCT` tổng hợp từ phantom); chưa kiểm trên Windows thật và chưa chạy toàn bộ `tests/` ngoài nhóm targeted/hồi quy 8 tệp.

## 1. Phạm vi diff và tính toàn vẹn kiểm thử

- **Đường dẫn nạp mô-đun:** `.venv` (`PYTHONPATH="$PWD"`) và `PythonSlicer` / `Slicer 5.8.1` đều nạp đúng `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V231/ivn/__init__.py`.
- **`tests/test_audit_v215.py` nguyên vẹn:** `git diff main...HEAD -- tests/test_audit_v215.py` rỗng; `test_audit_v215.py` chạy cùng nhóm hồi quy và đạt toàn bộ.
- **Phạm vi `git diff main...HEAD` (5 tệp, `+974 / -33` dòng):**
  - [session_state.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V231/slicer/ImplantVN/ImplantVNLib/logic/session_state.py) (`+99`)
  - [session_adapter.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V231/slicer/ImplantVN/ImplantVNLib/ui/session_adapter.py) (`+351`)
  - [slicer_session_roundtrip_check.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V231/scripts/slicer_session_roundtrip_check.py) (`+310`)
  - [test_v2_31_session_roundtrip.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V231/slicer/ImplantVN/tests/test_v2_31_session_roundtrip.py) (`+229`)
  - [V2-31_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V231/outputs/agent_mailbox/to_claude/V2-31_DONE.md) (`+18`)

## 2. Xác minh checklist thanh tra

1. **SHA-256, lịch sử lệnh trống khi mở lại, QC đăng ký, không tự duyệt, giữ nguyên từ chối `V2-15`:**
   - `load_session` ([session_state.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V231/slicer/ImplantVN/ImplantVNLib/logic/session_state.py#L449-L469)) đọc JSON qua `_unique_keys`, đối chiếu `content_sha256` với `_content_sha256(raw)`, và gọi `_decode(raw, path)` để dựng lại và kiểm chứng cấu trúc `ReviewGraph` theo log.
   - `load_session_bundle` ([session_state.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V231/slicer/ImplantVN/ImplantVNLib/logic/session_state.py#L471-L513)) đối chiếu SHA-256 của `manifest.json` với `state.bundle_manifest_sha256` và khớp `(case_id, data_kind, pathway)` trước khi cho phép cài đặt cảnh.
   - `SessionPanel.open` ([session_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V231/slicer/ImplantVN/ImplantVNLib/ui/session_panel.py#L149-L156)) khởi tạo `CADCommandStack(state.cad, state.gate, self._apply_cad)` với `_past = []`, `_future = []` (Undo/Redo rỗng khi mở lại; `editor.ledger == []`), không tự chuyển bất kỳ artifact nào sang `"approved"`.
   - `ShellSessionAdapter._restore_registration` ([session_adapter.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V231/slicer/ImplantVN/ImplantVNLib/ui/session_adapter.py#L334-L375)) xóa `self.session.registration_qc = None` và đặt trạng thái `"Cần kiểm tra lại đăng ký IOS."`, qua đó `ShellSession.approval_blocker(4)` buộc phải chạy lại QC đăng ký trước khi duyệt Bước 4.
   - `save_session` ([session_state.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V231/slicer/ImplantVN/ImplantVNLib/logic/session_state.py#L423-L425)) giữ nguyên từ chối `V2-15`: nếu `data_kind == "LOCAL_CLINIC_CBCT"` và `path.parent.resolve().is_relative_to(root)`, ném `SessionStateError` và không ghi tệp (kể cả thư mục con lồng bên trong thư mục ca).

2. **Hủy timer (`AUDIT-V205`) & độ khớp chính xác `0.000 mm`:**
   - `_SessionDebounce` ([session_adapter.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V231/slicer/ImplantVN/ImplantVNLib/ui/session_adapter.py#L34-L68)) cấp một `Debouncer` dùng một lần (có cờ `pending` và `QTimer` độc lập) cho mỗi lượt `schedule()`; callback cũ từ trước `Undo`/`Redo`/lượt sửa trước chỉ đọc cờ `pending = False` trên thực thể đã nghỉ, không thể chốt đè lên lượt sửa mới.
   - `_pose` ([session_state.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V231/slicer/ImplantVN/ImplantVNLib/logic/session_state.py#L141-L158)) giữ nguyên bit vector đơn vị `axis_lps` khi `hypot(*axis)` đã bằng `1.0` trong `2 * ulp(1.0)`, loại bỏ sai số làm tròn chóp khi lưu/mở nhiều vòng.
   - Đã kiểm chứng chuỗi `Edit -> queued timer -> Undo -> immediate Edit -> stale timer -> Redo -> Save -> Clear(0) -> Reopen` đạt sai lệch chóp `0.000 mm` cả trong probe Python lẫn `Slicer 5.8.1`.

3. **PHI & tính di động đường dẫn (`LOCAL_CLINIC_CBCT`):**
   - `_bundle_root` và `_clinic_metadata` ([session_state.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V231/slicer/ImplantVN/ImplantVNLib/logic/session_state.py#L235-L283)) xác thực khóa `clinic_<jaw>_<32-hex>`, đối chiếu `case_id = "IVN-" + ref[-32:].upper()` và `pathway`, chặn symlink thư mục gốc cũng như symlink từng tệp bundle (`manifest.json`, `arrays.npz`, `meta.json`, `seg.npz`, `seg_meta.json`).
   - Toàn bộ ghi chú tự do trong `gate["log"]` bị loại (chỉ giữ `"create"`, `"new version <N>"`, `"upstream <aid> v<N>"` hoặc `""`), tác nhân tùy chỉnh bị băm SHA-256 thành `"reviewer-<64-hex>"`, `intake_block_reasons` bị thay bằng chuỗi cố định `"Hồ sơ đang khóa QC tại máy."`, `graft_type` và `catalog_ref` bị kiểm tra theo danh mục cục bộ.
   - Di chuyển kho ca sang thư mục khác và cập nhật `IVN_CLINIC_CASE_DIR` mở lại sạch `bundle`, `gate`, `cad` và giữ nguyên trạng thái khóa QC.

## 3. Phát hiện thanh tra (Findings)

- **P0:** 0
- **P1:** 0
- **P2: 2 (lưu ý kỹ thuật, không chặn merge)**
  1. **P2-1 ([session_adapter.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V231/slicer/ImplantVN/ImplantVNLib/ui/session_adapter.py#L65-L68), [L173-L176](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V231/slicer/ImplantVN/ImplantVNLib/ui/session_adapter.py#L173-L176), [L289](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V231/slicer/ImplantVN/ImplantVNLib/ui/session_adapter.py#L289)):** `bind_case()` chạy lúc nạp ca khi `s.plan_edit` còn là `None` (editor Bước 7 tạo lười về sau). Nếu người dùng thực hiện chỉnh sửa không đi qua spinbox/catalog (hoặc gọi `editor.set_platform` + `editor.undo()` trực tiếp trước khi spinbox/SessionPanel gọi `_guard_timer`), `editor._debounce` vẫn là `Debouncer` gốc chưa bọc `_SessionDebounce`, nên callback cũ trước `editor.undo()` vẫn có thể kích nếu đến muộn (đã tái hiện ở Probe 3: `pending=False`). Trên mọi luồng qua spinbox/catalog hoặc `SessionPanel` (`save`/`undo`/`redo`), `_guard_timer` đều được gọi kịp thời.
  2. **P2-2 ([session_adapter.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V231/slicer/ImplantVN/ImplantVNLib/ui/session_adapter.py#L159-L163), [L340](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V231/slicer/ImplantVN/ImplantVNLib/ui/session_adapter.py#L340), [L383](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V231/slicer/ImplantVN/ImplantVNLib/ui/session_adapter.py#L383)):** `ShellSessionAdapter._sync_timer`, `RegistrationPanel._timer` và `CanalPanel._timer` chỉ gọi `.stop()` chứ chưa bọc thế hệ/cờ `pending` riêng như `_SessionDebounce`. Với `_sync_timer` và `CanalPanel._timer`, callback đọc trạng thái live hiện tại (`target == cad`) nên an toàn; riêng `RegistrationPanel._timer` nếu timeout đã lọt vào hàng đợi Qt trước khi `sp.undo()` / `sp.open()` gọi `reg._timer.stop()` thì `_recheck_pose()` có thể chạy lại trên pose đã khôi phục (hoặc xóa `_preview_pose` trong nhánh `except _QC_ERRORS` nếu đang ở bước khác Bước 4).

## 4. Kết quả chạy kiểm thử & probe độc lập

### 4.1. Pytest (`.venv`, `-q -n 1`, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`)

- Nhóm 8 tệp targeted & hồi quy (`slicer/ImplantVN/tests/test_v2_31_session_roundtrip.py`, `slicer/ImplantVN/tests/test_session_state.py`, `slicer/ImplantVN/tests/test_session_adapter.py`, `tests/test_v2_05_labels_state_cancel.py`, `tests/test_audit_a1127_28.py`, `tests/test_audit_v205.py`, `tests/test_audit_v215.py`, `slicer/ImplantVN/tests/test_v2_15_clinic_import.py`):
  → **187 passed in 5.49s** (exit `0`).

### 4.2. `PythonSlicer` & `Slicer 5.8.1` Qt/MRML headless (`LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`)

1. **`PythonSlicer scripts/slicer_session_roundtrip_check.py`:** exit `0` (`32s`).
   - `[V2-31] PythonSlicer real_lower bundle + segmentation PASS`
   - `[V2-31] PythonSlicer real_upper bundle + segmentation PASS`
   - `[V2-31] clinic synthetic PASS opaque reference, relocated store, no source paths`
2. **`Slicer 5.8.1 --no-splash --no-main-window --additional-module-paths slicer/ImplantVN --python-script scripts/slicer_session_roundtrip_check.py --exit-after-startup`:** exit `0` (`2m13s`).
   - `[V2-31] real_lower PASS undo/redo x6, apex=0.000 mm, canal=3, landmarks=4 groups, window=1, graph+log exact`
   - `[V2-31] real_upper PASS undo/redo x5, apex=0.000 mm, canal=0, landmarks=4 groups, window=1, graph+log exact`
   - `[V2-31] clinic synthetic PASS opaque reference, relocated store, no source paths`
3. **`Slicer 5.8.1 --no-splash --no-main-window --additional-module-paths slicer/ImplantVN --python-script scripts/slicer_session_check.py --exit-after-startup`:** exit `0` (`16s`).
   - `[SESSION] open: platform (1.5, -0.75, -20.75) apex (1.5, -0.75, -30.75) windows=1 scene-center err=0.000 mm`
   - `[SESSION] PASS`

### 4.3. Probe phản ví dụ độc lập, Portability & WP Gate

- **Probe độc lập (`.venv`, script tạm ngoài repo):**
  - `PROBE 1 (PHI, tamper, relocation, symlink, V2-15 refusal): PASS` — xác nhận không rò đường dẫn/tên tệp/ghi chú tự do/mã bác sĩ tùy chỉnh (`reviewer-<sha256>`), chặn lưu trong thư mục ca và thư mục con (`V2-15`), chặn tamper `content_sha256` và tái băm ghi chú/actor/path/catalog/graft/jaw/case_id, mở lại sau khi dời `IVN_CLINIC_CASE_DIR`, chặn symlink `manifest.json`.
  - `PROBE 2 (timer cancellation, rapid undo->edit->redo->save->reopen 0.000 mm): PASS` — xác nhận timeout cũ từ trước `sp.undo()` và double-delivery không ghi đè lượt sửa mới; mở lại khớp `apex_lps` `0.0 mm` và ngăn xếp Undo/Redo rỗng.
  - `PROBE 3 (unguarded non-spinbox lazy editor + local editor.undo()): pending=False, current=(12.0, -5.0, 2.0)` — ghi nhận ở P2-1.
- **`scripts/check_portability.py`:** `OK: 0 portability violations found.` (exit `0`).
- **`scripts/check_wp_gate.py --wp V2-31 --base main`:** `OK: WP V2-31 passed anti-shortcut & anti-overfit gate.` (exit `0`).
