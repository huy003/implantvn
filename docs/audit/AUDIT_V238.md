VERDICT: PASS — P0: 0 · P1: 0 · P2: 2 (không chặn merge)

# AUDIT-V238: kiểm chéo độc lập `team/V2-38` (`9c1fef9`, nền `main` `f5d94ef`)

Ngày 15/12/2026. Thanh tra viên độc lập (Antigravity / Gemini — khác hãng với tác giả `V2-38`) chỉ thao tác trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V238` (nhánh `team/AUDIT-V238` từ `team/V2-38` `9c1fef9`, gốc `main` `f5d94ef`). Không sửa mã sản phẩm (`ivn/`, `slicer/`, `scripts/`, `config/`, `tests/`), không sửa `main` hoặc worktree `V2-38`, không push.

Mức kiểm chứng: kỹ thuật trên macOS (`.venv` Python 3.14.6, `PythonSlicer`, `Slicer 5.8.1` Qt/MRML headless trên `real_lower`, `real_upper` và ca `LOCAL_CLINIC_CBCT` tổng hợp tại `/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles` vì worktree không chứa `outputs/demo_bundles`); chưa chạy thực nghiệm `.bat` trên Windows thật, chưa chạy toàn bộ `tests/` toàn repo ngoài các tệp targeted/hồi quy, chưa chạy suy luận nnU-Net mới với trọng số lâm sàng và chưa nghiệm thu lâm sàng.

## 1. Xác nhận môi trường, phạm vi diff và tính toàn vẹn lịch sử

- **Đường dẫn nạp `ivn`:** cả `.venv` (`PYTHONPATH="$PWD"`) và `PythonSlicer` / `Slicer 5.8.1` đều nạp `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V238/ivn/__init__.py`.
- **Phạm vi `git diff --name-status main..HEAD` (8 tệp, `+442 / -6` dòng):**
  - `A` [FEATURE_PARITY_UPDATE_2026-12-15_FINAL.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V238/docs/audit/FEATURE_PARITY_UPDATE_2026-12-15_FINAL.md) (`+71`)
  - `A` [IMPLANTVN_PARITY_MATRIX_2026-12-15_FINAL.csv](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V238/docs/audit/IMPLANTVN_PARITY_MATRIX_2026-12-15_FINAL.csv) (`+36`)
  - `A` [V2-38_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V238/outputs/agent_mailbox/to_claude/V2-38_DONE.md) (`+18`)
  - `M` [Launch_ImplantVN.bat](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V238/scripts/Launch_ImplantVN.bat) (`+2`)
  - `M` [chairside_export.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V238/slicer/ImplantVN/ImplantVNLib/logic/chairside_export.py) (`+7 / -3`)
  - `M` [shell_logic.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V238/slicer/ImplantVN/ImplantVNLib/logic/shell_logic.py) (`+13 / -1`)
  - `M` [session_adapter.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V238/slicer/ImplantVN/ImplantVNLib/ui/session_adapter.py) (`+9 / -2`)
  - `A` [test_v2_38_final_parity_and_p2.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V238/tests/test_v2_38_final_parity_and_p2.py) (`+286`)
- **Bảo toàn các bản parity trước & tracker:** không sửa bất kỳ tệp nào trong 8 tệp lịch sử (`IMPLANTVN_PARITY_MATRIX_2026-12-12.csv`, `FEATURE_PARITY_UPDATE_2026-12-12.md`, `IMPLANTVN_PARITY_MATRIX_2026-12-14.csv`, `FEATURE_PARITY_UPDATE_2026-12-14.md`, `IMPLANTVN_PARITY_MATRIX_2026-12-15.csv`, `FEATURE_PARITY_UPDATE_2026-12-15.md`, `docs/research/BSR_OSS_EXHAUSTION_TRACKER.json`, `docs/PARITY_BACKLOG.md`).

## 2. Xác minh chấm lại parity `2026-12-15_FINAL`

- **Số liệu phân bố mức trưởng thành (35 ID):**
  - Đếm trực tiếp từ [IMPLANTVN_PARITY_MATRIX_2026-12-15_FINAL.csv](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V238/docs/audit/IMPLANTVN_PARITY_MATRIX_2026-12-15_FINAL.csv): `L4`: `2`, `L5`: `10`, `L6`: `23`, `L7`: `0`.
  - Tích lũy khớp báo cáo [FEATURE_PARITY_UPDATE_2026-12-15_FINAL.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V238/docs/audit/FEATURE_PARITY_UPDATE_2026-12-15_FINAL.md): `L4+` `35/35 (100,0%)`, `L5+` `33/35 (94,3%)`, `L6` `23/35 (65,7%)`, `L7` `0/35 (0,0%)`.
- **Đối chiếu cây Git `main` (`f5d94ef062ea8a622f783f27cc15c6ca98782fb6`, tree `204c412ada47cee64a3a280f6481b6eb499a2443`) và `HEAD` (`9c1fef9`):**
  - Toàn bộ `345` đường dẫn nội bộ, `118` cặp `file:symbol` (kiểm tra qua AST) và `95` SHA commit trong CSV đều tồn tại và trỏ duy nhất tới lịch sử `main` `f5d94ef`.
- **Kiểm tra không thổi phồng L-level (14 ID tăng, 21 ID giữ nguyên) so với [PARITY_BACKLOG.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V238/docs/PARITY_BACKLOG.md) và các biên bản `AUDIT_V226`–`AUDIT_V237`:**
  - **11 ID lên L6** (`BSP-M1-02`, `BSP-M2-03`, `BSP-M3-02`, `BSP-M3-04`, `BSP-M4-02`, `BSP-M4-03`, `BSP-M4-04`, `BSP-M6-01`, `BSP-M6-05`, `BSP-M7-01`, `BSP-M8-02`) đều có bằng chứng thao tác qua widget Slicer 5.8.1 và số đo cụ thể trên cả `real_lower` và `real_upper` cùng giới hạn trung thực (như `BSP-M3-04` xét đúng hành vi từ chối hàm trên, `BSP-M6-05` ghi rõ kit mô phỏng và hốc `drill_stop` trong máng cửa sổ còn bị chặn, `BSP-M8-02` ghi rõ cảnh báo thành lấy mẫu `1,358 mm < 1,5 mm`).
  - **3 ID giữ ở L5** (`BSP-M3-05`, `BSP-M5-05`, `BSP-M4-05`) không bị nâng quá mức lên L6 vì cả hai mẫu thiếu cận RBH chứng nhận (giữ `UNKNOWN`/nâng `BLOCKED`) hoặc thiếu lưới cắn/SHOT (`9` tổ hợp bite + `3` scanbody `BLOCKED`).
  - `BSP-M3-01` và `BSP-M3-03` giữ nguyên ở `L4`; toàn bộ `L7` giữ `0/35`.

## 3. Probe phản ví dụ 3 bản sửa P2

1. **`AUDIT-V219 P2-2` ([chairside_export.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V238/slicer/ImplantVN/ImplantVNLib/logic/chairside_export.py#L30-L77)):**
   - `_validate_postprocessing` kiểm `if not isinstance(hugging, dict) and params not in (None, {}): raise ValueError(...)` và `validate_package` luôn gọi `_validate_postprocessing(md, options)` kể cả khi `options=None`.
   - Probe phản ví dụ xác nhận từ chối mọi `hugging` thuộc `(None, False, "absent", True, "no", [], 0)` đi kèm `hugging_parameters` lạc (`{"reach_mm": 0.205}`, `{"target_gap_mm": 0.2}`, `[]`, `""`, `False`, `0`, `True`) cả khi bỏ qua `options` (`options=None`) lẫn khi `options=GuideOptions(hugging=False)`; đồng thời cho phép khi `hugging_parameters` vắng mặt, `None`, hoặc `{}`.
2. **`AUDIT-V226 P2-1` ([Launch_ImplantVN.bat](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V238/scripts/Launch_ImplantVN.bat#L10-L14)):**
   - Thêm `if defined IMPLANTVN_SLICER_EXE set "IMPLANTVN_SLICER_EXE=%IMPLANTVN_SLICER_EXE:"=%"` và `if defined SLICER_EXE set "SLICER_EXE=%SLICER_EXE:"=%"` trước hai dòng `if exist "%...%"`, dưới `setlocal EnableExtensions DisableDelayedExpansion` và không nằm trong khối ngoặc đơn `(...)`.
   - Kiểm tra tĩnh xác nhận an toàn với đường dẫn có khoảng trắng, ngoặc đơn `(x86)`, `&`, `!`, và giá trị rỗng `""` (gỡ biến sạch trước `if defined`), giữ thứ tự ưu tiên `IMPLANTVN_SLICER_EXE` > `SLICER_EXE` > tự tìm `Slicer 5.*`.
   - Kiểm tra toàn repo xác nhận chỉ có duy nhất `scripts/Launch_ImplantVN.bat` (không có bản `.bat` khởi chạy nào khác trong repo; bản tại `/Users/dinhphuhuy/Desktop/implant/implantvn/scripts/Launch_ImplantVN.bat` đang ở `main` `f5d94ef` chưa merge `V2-38`).
3. **`AUDIT-V231 P2-1` ([shell_logic.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V238/slicer/ImplantVN/ImplantVNLib/logic/shell_logic.py#L152-L195), [session_adapter.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V238/slicer/ImplantVN/ImplantVNLib/ui/session_adapter.py#L41-L133)):**
   - `ShellSession.plan_edit` là `@property` bọc `_plan_edit` và kích hoạt `on_plan_edit_attached(editor)` khi gán `editor is not None`; `ShellSessionAdapter.__init__` gán `session.on_plan_edit_attached = _guard_timer` (hàm cấp module không giữ tham chiếu `self`) và gọi `_guard_timer(session.plan_edit)`.
   - Probe phản ví dụ độc lập xác nhận:
     - **Không rò rỉ bộ nhớ (`weakref` + `gc.collect()`):** `ShellSession` không giữ sống `ShellSessionAdapter`; `drop_plan_edit()` giải phóng hoàn toàn `PlacementEditor`; `_SessionDebounce.schedule()` gọi `deleteLater()` trên các timer đã nghỉ (`deleted == 2` sau 2 lần gán).
     - **Không phát lặp / phát trễ sau Undo/Redo/đóng ca:** `_guard_timer` bất biến khi gán lặp (`editor._debounce is guard`), chặn callback cũ (`retired`) và gọi lặp callback mới (`latest()` ×2 chỉ commit 1 lần), đồng thời chặn callback còn tồn đọng sau `close_case()`.
     - **An toàn ngoại lệ ở `drop_plan_edit()`:** khi `editor.dispose()` ném `RuntimeError`, `session.plan_edit` đã được đặt về `None` trước đó.
     - **Tương thích thuộc tính thường:** gán `None`, chuỗi, đối tượng không có `_debounce`, hoặc `Debouncer` đồng bộ (`_timer=None`) đều hoạt động bình thường.

## 4. Phát hiện thanh tra (Findings)

- **P0:** 0
- **P1:** 0
- **P2: 2 (ghi chú kỹ thuật nhỏ, không chặn merge)**
  1. **P2-1 ([Launch_ImplantVN.bat](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V238/scripts/Launch_ImplantVN.bat#L10-L13) & phạm vi kiểm chứng):** Chỉ tồn tại duy nhất một tệp `scripts/Launch_ImplantVN.bat` trong repo; sửa đổi chỉ mới được kiểm tra tĩnh trên macOS (chưa chạy trên `cmd.exe` Windows thật).
  2. **P2-2 ([session_adapter.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V238/slicer/ImplantVN/ImplantVNLib/ui/session_adapter.py#L44), [shell_logic.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V238/slicer/ImplantVN/ImplantVNLib/logic/shell_logic.py#L192-L195)):** `_SessionDebounce.__init__` tạo lại timer mới bằng `type(previous._timer)()`, phù hợp với `qt.QTimer` và mock 0-tham số, nhưng sẽ giả định lớp timer khởi tạo không tham số; ngoài ra `drop_plan_edit()` gọi `editor.dispose()` (`cancel()`) chứ không gọi `deleteLater()` trên timer cuối cùng (tương tự `Debouncer` gốc, dựa vào GC của Python/Qt cho `QTimer` không có parent).

## 5. Lệnh kiểm chứng và kết quả nguyên văn

Tất cả lệnh sau chạy trong `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V238`:

1. **Đường dẫn nạp `ivn`:**
   - `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -c "import ivn; print(ivn.__file__)"`
     → `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V238/ivn/__init__.py`
   - `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PYTHONPATH="$PWD" /Users/dinhphuhuy/Applications/Slicer.app/Contents/bin/PythonSlicer -c "import ivn; print(ivn.__file__)"`
     → `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V238/ivn/__init__.py`

2. **Pytest targeted & hồi quy (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, `-q -n 1`):**
   - Nhóm 6 tệp (`tests/test_v2_38_final_parity_and_p2.py tests/test_v2_25_parity_and_p2_polish.py tests/test_audit_v217.py slicer/ImplantVN/tests/test_v2_31_session_roundtrip.py slicer/ImplantVN/tests/test_session_adapter.py tests/test_audit_v219.py`):
     → `110 passed in 21.17s` (exit `0`)
   - Nhóm mở rộng 11 tệp (thêm `tests/test_v2_26_launcher.py tests/test_v2_19_hardening.py slicer/ImplantVN/tests/test_slicer_shell.py slicer/ImplantVN/tests/test_session_state.py slicer/ImplantVN/tests/test_implant_edit.py`):
     → `225 passed in 23.97s` (exit `0`)

3. **`PythonSlicer` & `Slicer 5.8.1` (`LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, `IMPLANTVN_DEMO_BUNDLE_DIR="/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles"`):**
   - `PythonSlicer scripts/slicer_session_roundtrip_check.py` (exit `0`, `31s`):
     - `[V2-31] ivn=/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V238/ivn/__init__.py`
     - `[V2-31] PythonSlicer real_lower bundle + segmentation PASS`
     - `[V2-31] PythonSlicer real_upper bundle + segmentation PASS`
     - `[V2-31] clinic synthetic PASS opaque reference, relocated store, no source paths`
   - `Slicer --no-splash --no-main-window --additional-module-paths "$PWD/slicer/ImplantVN" --python-script "$PWD/scripts/slicer_session_roundtrip_check.py" --exit-after-startup` (exit `0`, `3m24s`):
     - `[V2-31] ivn=/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V238/ivn/__init__.py`
     - `[V2-31] Slicer 5.8.1`
     - `[V2-31] real_lower PASS undo/redo x6, apex=0.000 mm, canal=3, landmarks=4 groups, window=1, graph+log exact`
     - `[V2-31] real_upper PASS undo/redo x5, apex=0.000 mm, canal=0, landmarks=4 groups, window=1, graph+log exact`
     - `[V2-31] clinic synthetic PASS opaque reference, relocated store, no source paths`

4. **Probe phản ví dụ & đối chiếu parity độc lập (`.venv`):**
   - `PROBE_PROTECTED_FILES: PASS (0/8 prior parity/tracker files touched)`
   - `PROBE_PARITY_COUNTS: PASS L4+=35/35 L5+=33/35 L6=23/35 L7=0/35 dist={'L4': 2, 'L5': 10, 'L6': 23}`
   - `PROBE_CSV_REFS: PASS paths=345 symbols=118 shas=95 all verified on main & HEAD`
   - `PROBE_V219_P2_2: PASS (all orphan hugging_parameters counterexamples rejected; missing/None/{} allowed)`
   - `PROBE_V226_P2_1: PASS (no parenthesized block hazard; DisableDelayedExpansion + quote stripping before if exist)`
   - `PROBE_V231_P2_1: PASS (no adapter/editor leaks, deleteLater called, duplicate/stale blocked, drop_plan_edit safe on exception, plain attr compat)`

5. **Portability, Windows Readiness & WP Gate:**
   - `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py`
     → `OK: 0 portability violations found.`
   - `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_windows_readiness.py "$PWD/ivn" "$PWD/slicer" "$PWD/scripts"`
     → `Windows readiness: 254 files, 0 findings (advisory)`
   - `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_wp_gate.py --repo "$PWD" --wp V2-38 --base main`
     → `OK: WP V2-38 passed anti-shortcut & anti-overfit gate.`
