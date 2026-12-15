VERDICT: PASS — P0: 0 · P1: 0 · P2: 2 (không chặn merge)

# AUDIT-V228: kiểm chéo độc lập `team/V2-28` (`db13ad6`, nền `main` `4f98b14`)

Ngày 15/12/2026. Thanh tra độc lập thực hiện trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V228` (nhánh `team/AUDIT-V228` từ `team/V2-28` `db13ad606e40252a63c9dc1c688c700c4adacf36`), không sửa mã sản phẩm, chỉ kiểm tra diff/AST, chạy kiểm thử độc lập, probe phản ví dụ `object.__new__` và Qt/CTK `Slicer 5.8.1`, rồi ghi nhận báo cáo này.

Mức kiểm chứng: kỹ thuật trên macOS (`.venv` Python 3.14.6, `PythonSlicer` 3.9.10, `Slicer 5.8.1` Qt/MRML headless trên `real_lower` và `real_upper`); chưa chạy trên Windows thật và chưa chạy lại toàn bộ `tests/` toàn repo ngoài nhóm targeted và `slicer/ImplantVN/tests`.

## 1. Phạm vi diff, đường dẫn `ivn` và rà soát AST

- **Đường dẫn nạp mô-đun:** `.venv` nạp `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V228/ivn/__init__.py` và `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V228/slicer/ImplantVN/ImplantVNLib/ui/implant_edit.py`; `Slicer 5.8.1` nạp đúng `AUDIT-V228/ivn/__init__.py`.
- **`tests/test_audit_v2ux.py` không bị sửa:** `git diff main...HEAD -- tests/test_audit_v2ux.py` rỗng.
- **Phạm vi `git diff main...HEAD` (3 tệp, `+183 / -37` dòng):**
  - [implant_edit.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V228/slicer/ImplantVN/ImplantVNLib/ui/implant_edit.py) (`+53 / -37`)
  - [test_v2_28_implant_edit_new_guard.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V228/slicer/ImplantVN/tests/test_v2_28_implant_edit_new_guard.py) (`+113`)
  - [V2-28_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V228/outputs/agent_mailbox/to_claude/V2-28_DONE.md) (`+17`)
- **Quét AST (`ast.parse` trên Python 3.14.6 và `PythonSlicer` 3.9.10):**
  - **0** điểm đọc trực tiếp (`ast.Load`) của `self.multi_panel` hoặc `self.multi_box` trong [implant_edit.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V228/slicer/ImplantVN/ImplantVNLib/ui/implant_edit.py).
  - Các điểm gán (`ast.Store`) hợp lệ nằm tại dòng `75, 76, 184, 196, 225`; mọi điểm đọc đều đi qua `getattr(self, "multi_panel" | "multi_box", None)`.

## 2. Xác minh checklist kiểm định

1. **Bảo toàn 100% hành vi khởi tạo qua `__init__`:**
   - Trong `_build()` ([implant_edit.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V228/slicer/ImplantVN/ImplantVNLib/ui/implant_edit.py#L184-L189)), `multi_box` gập mặc định (`collapsed = True`) và `multi_panel = None`.
   - Mở ngăn (`collapsed = False`) tạo `MultiImplantPanel(self)`, gắn vào `multi_layout`, và gọi `show_drafts(True)`; gập ngăn (`collapsed = True`) gọi `show_drafts(False)` mà không `dispose()`; đổi `primary_pose` cập nhật `primary_pose` và gọi `invalidate()`.
   - `_drop_multi()` / `_close_multi()` ([implant_edit.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V228/slicer/ImplantVN/ImplantVNLib/ui/implant_edit.py#L192-L205)) gán `self.multi_panel = None` trước khi đặt `box.collapsed = True`, sau đó mới tháo widget và gọi `panel.dispose()`, đảm bảo khi Qt `ctkCollapsibleButton.toggled` kích đồng bộ `_refresh_multi()` không dọn hai lần (`dispose()` gọi đúng 1 lần).
   - `_on_handles_toggled()` ([implant_edit.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V228/slicer/ImplantVN/ImplantVNLib/ui/implant_edit.py#L405-L412)) kiểm tra `getattr(self, "multi_box", None) is not None` trước `panel.active()` để tránh đọc `self.owner.multi_box` trong `MultiImplantPanel.active()`.
2. **`test_vns_autoplan_cancelled_on_step_change_and_pose_drag` & probe phản ví dụ `object.__new__`:**
   - `tests/test_audit_v2ux.py::test_vns_autoplan_cancelled_on_step_change_and_pose_drag` đạt **1 passed in 0.87s** mà không sửa `tests/test_audit_v2ux.py`.
   - Probe phản ví dụ độc lập trên `object.__new__(ImplantEditPanel)` chạy sạch không `AttributeError` qua tất cả `_clear_autoplan()`, `refresh()`, `_on_handles_toggled(True/False)`, `_on_editor_change()` (`preview_only=False` và `True`), `_drop_multi()`, `_close_multi()`, `_refresh_multi()`, cũng như trường hợp `multi_panel` tồn tại nhưng thiếu `multi_box`.

## 3. Phát hiện thanh tra (Findings)

- **P0:** 0
- **P1:** 0
- **P2: 2 (ghi chú nhỏ, không chặn merge)**
  1. **P2-1 ([implant_edit.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V228/slicer/ImplantVN/ImplantVNLib/ui/implant_edit.py#L197-L198)):** `_drop_multi()` gán `box.collapsed = True` không điều kiện khi `box is not None`. Với `ctk.ctkCollapsibleButton` thật (đã kiểm chứng trên `Slicer 5.8.1`), gán trùng trạng thái không phát lại `toggled`; chỉ lưu ý nếu một mock tùy biến tự phát `_refresh_multi()` trên mọi phép gán `collapsed = True` khi `allowed=False` thì có thể lặp vô hạn. Không ảnh hưởng hành vi thực tế và không chặn merge.
  2. **P2-2 (phạm vi kiểm chứng):** Thanh tra không chạy trên Windows thật và không chạy lại toàn bộ `tests/` toàn repo (đã chạy nhóm targeted, trọn bộ `slicer/ImplantVN/tests`, cả hai script Slicer 5.8.1, probe Qt/CTK Slicer 5.8.1, `check_portability.py`, và `check_wp_gate.py`).

## 4. Kết quả chạy kiểm thử & probe độc lập

### 4.1. Pytest (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, `-n 1`)

- **Test V2-10 từng lỗi trước sửa (`tests/test_audit_v2ux.py::test_vns_autoplan_cancelled_on_step_change_and_pose_drag`):**
  → **1 passed in 0.87s** (exit `0`).
- **Nhóm targeted (`tests/test_audit_v2ux.py slicer/ImplantVN/tests/test_v2_28_implant_edit_new_guard.py slicer/ImplantVN/tests/test_v2_24_multi_implant_ui.py slicer/ImplantVN/tests/test_implant_edit.py`):**
  → **66 passed in 3.44s** (exit `0`).
- **Toàn bộ `slicer/ImplantVN/tests`:**
  → **381 passed, 4 skipped, 3 warnings in 133.80s (0:02:13)** (exit `0`; 3 `DeprecationWarning` từ `auto_window_specs(start_index=...)`).

### 4.2. `Slicer 5.8.1` Qt/MRML headless (`LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`)

1. **`scripts/slicer_multi_implant_check.py`:** exit `0` (`3m24s`)
   - `[V2-24] real_lower PASS blocked=True sinus_unknown=False edge=9.45808 angle=6.00 sleeve=8.42691 faces=12520 closed=1 Euler=2` + `Qt/MRML PASS drag, cancel, kit, case, ReviewGraph unchanged`
   - `[V2-24] real_upper PASS blocked=True sinus_unknown=True edge=9.45808 angle=6.00 sleeve=8.42691 faces=9532 closed=1 Euler=2` + `Qt/MRML PASS drag, cancel, kit, step, ReviewGraph unchanged`
2. **`scripts/slicer_chairside_check.py`:** exit `0` (`8m7s`)
   - `real_lower`: `four` (`clicks=6`, `elapsed=132.83s`), `nine-demo` (`clicks=7`, `elapsed=117.48s`), `audit` (`BLOCKED S2 requires S1 review`, `clicks=2`, `elapsed=21.01s`).
   - `real_upper`: `four` (`clicks=6`, `elapsed=75.43s`), `nine-demo` (`clicks=7`, `elapsed=75.75s`), `audit` (`BLOCKED S2 requires S1 review`, `clicks=2`, `elapsed=8.16s`).
   - `[V2-UX] scene close PASS`.
3. **Probe Qt/CTK độc lập trên `Slicer 5.8.1` (`__init__` với `ctk.ctkCollapsibleButton` & `MultiImplantPanel` thật trên `real_lower`):** exit `0` (`32s`)
   - `[SLICER-QT-PROBE] PASS: __init__, collapse/expand, MultiImplantPanel, single dispose` — xác nhận gập mặc định, mở rộng tạo `MultiImplantPanel`, thu gọn giữ panel (`_visible=False`, `dispose=0`), và `_drop_multi()` khi đang mở kích tín hiệu `toggled` đồng bộ nhưng `dispose()` chỉ chạy đúng 1 lần (lần gọi `_close_multi()` kế tiếp giữ nguyên `dispose=1`).

### 4.3. Probe phản ví dụ Python, Portability & WP Gate

- **AST scan (`.venv` 3.14.6 & `PythonSlicer` 3.9.10):** `AST direct reads: []` (exit `0`).
- **Counterexample & lifecycle probe (`.venv`):** `ALL COUNTEREXAMPLE & LIFECYCLE PROBES PASS` (exit `0`).
- **`scripts/check_portability.py` (mặc định & scoped 2 tệp sửa):** `OK: 0 portability violations found.` (exit `0`).
- **`scripts/check_wp_gate.py --wp V2-28 --base main`:** `OK: WP V2-28 passed anti-shortcut & anti-overfit gate.` (exit `0`).
