VERDICT: PASS — P0: 0 · P1: 0 · P2: 3 (không chặn merge)

# AUDIT-V224: kiểm chéo độc lập `team/V2-24` (`261781d`, gốc `654e029`)

Ngày 15/12/2026. Thanh tra độc lập thực hiện trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V224` (nhánh `team/AUDIT-V224` từ `team/V2-24` `261781d830f6783070ed39fd0a310136b9aa9596`), không sửa mã sản phẩm, chỉ kiểm tra diff/mã nguồn, chạy kiểm thử, probe phản ví dụ/Qt/MRML độc lập, và ghi nhận báo cáo này.

Mức kiểm chứng: kỹ thuật trên macOS (`.venv` Python 3.14.6, `PythonSlicer` 3.9.10, `Slicer 5.8.1` Qt/MRML headless trên `r46`, `real_lower`, `real_upper`, cùng probe tổng hợp); chưa chạy trên Windows thật, chưa chạy lại toàn bộ `tests/` toàn repo ngoài nhóm tệp liên quan và `slicer/ImplantVN/tests`, chưa nghiệm thu lâm sàng.

## 1. Xác nhận môi trường, phạm vi diff và đường dẫn `ivn`

- **Worktree ban đầu sạch:** `git status --short` rỗng tại `261781d830f6783070ed39fd0a310136b9aa9596`; `git merge-base main HEAD` = `654e029881c33c2904a639529583acece430462d`.
- **Đường dẫn `import ivn`:** `PythonSlicer` nạp `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V224/ivn/__init__.py`.
- **Phạm vi `git diff main...HEAD` (6 tệp, `+1208 / -2` dòng):**
  - [implant_edit.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V224/slicer/ImplantVN/ImplantVNLib/ui/implant_edit.py) (`+56 / -2`)
  - [multi_implant_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V224/slicer/ImplantVN/ImplantVNLib/logic/multi_implant_step.py) (`+287`)
  - [multi_implant_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V224/slicer/ImplantVN/ImplantVNLib/ui/multi_implant_panel.py) (`+406`)
  - [slicer_multi_implant_check.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V224/scripts/slicer_multi_implant_check.py) (`+230`)
  - [test_v2_24_multi_implant_ui.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V224/slicer/ImplantVN/tests/test_v2_24_multi_implant_ui.py) (`+209`)
  - [V2-24_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V224/outputs/agent_mailbox/to_claude/V2-24_DONE.md) (`+22`)

## 2. Xác minh checklist kiểm định

1. **Ngăn Đa-Implant & Cầu đóng mặc định, không làm rối luồng chairside:**
   - [implant_edit.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V224/slicer/ImplantVN/ImplantVNLib/ui/implant_edit.py#L184-L189) khởi tạo `self.multi_box.collapsed = True` và `self.multi_panel = None`; [multi_implant_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V224/slicer/ImplantVN/ImplantVNLib/ui/multi_implant_panel.py#L137-L140) cũng gập mặc định `self.bridge_box.collapsed = True`.
   - `slicer_chairside_check.py` giữ nguyên số lần bấm luồng chính (`four` 6 clicks, `nine-demo` 7 clicks).
2. **Cô lập tay kéo (`PlacementEditor`) giữa trụ nháp và trụ chính:**
   - Mỗi trụ nháp tạo `SlicerImplantScene(None, None, pose)` riêng (`SetSaveWithScene(False)`) và `PlacementEditor(..., preview_only=True)` ([multi_implant_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V224/slicer/ImplantVN/ImplantVNLib/ui/multi_implant_panel.py#L240-L244)).
   - `MultiImplantPanel._handles()` bật tay kéo duy nhất cho trụ nháp đang chọn khi `drag_selected.checked` và `handles_check.checked`, đồng thời ẩn tay kéo trụ chính; khi gập ngăn (`show_drafts(False)`) hoặc bỏ chọn `drag_selected`, tay kéo trụ nháp tắt hết và tay kéo trụ chính được khôi phục; kéo trụ nháp không làm thay đổi `owner.editor.current_pose`.
3. **Hủy worker bất đồng bộ (`evaluate_multi_implant_plan` & `build_bridge`) giữa chừng:**
   - [multi_implant_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V224/slicer/ImplantVN/ImplantVNLib/logic/multi_implant_step.py#L166-L258) dùng `ThreadPoolExecutor(max_workers=1)`, cờ `Event()` (`_cancel`), và `_Cancellable(Sequence)` kiểm tra hủy giữa các trụ/đơn vị cầu/răng kề, kết hợp `_finish()` kiểm tra `active()` và `primary_pose == editor.current_pose` trước khi `_publish()`.
   - Đã xác nhận hủy sạch khi kéo pose trụ nháp, đổi kit, bấm nút hủy, xóa hàng đang chọn, sửa node markups đang theo dõi (`PointModifiedEvent`), chuyển ca `real_lower -> real_upper`, rời Bước 7 sang Bước 5, chuyển chế độ `demo -> audit`, và đóng cảnh (`slicer.mrmlScene.Clear(0)`), kèm gỡ node transform/model/axis/preview khỏi `mrmlScene`.
4. **Cổng an toàn `BLOCKED` & `sinus_unknown` không bao giờ bị vượt qua:**
   - Trên `real_upper`, dù tạo được vỏ cầu xem thử `ESTIMATED` (`9532` mặt, kín `1` mảnh, `Euler = 2`, `requires_doctor_confirmation = True`, `SetSaveWithScene(False)`), kết quả vẫn giữ `sinus_mm = None`, `"sinus_unknown"` trong `clearances`, `"xoang UNKNOWN"` trong báo cáo, `result.blocked = True`, và tiền tố `"BLOCKED · "` trên nhãn trạng thái.
   - Khi chọn `local` catalog, mọi ô `_LIMITS` và `_CAD` để trống (`""`), không điền ngưỡng mặc định; tùy chọn `simulation` chỉ hiển thị khi `session.demo_mode`.
   - `MultiImplantPanel._publish()` từ chối gắn node xem trước nếu `not result.path.compatible`, `bridge.status != "ESTIMATED"`, hoặc `not bridge.requires_doctor_confirmation`.
5. **`ReviewGraph` không bị thay đổi:**
   - Mọi `PlacementEditor` nháp chạy với `preview_only=True`; không gọi `record_placement_edit` hay `record_ai_restore`.
   - Cả `slicer_multi_implant_check.py` lẫn probe Slicer độc lập xác nhận `(state, version)` của toàn bộ node trong `session.gate.graph.a` và `len(graph.log)` bất biến trước và sau toàn bộ thao tác đa trụ/cầu.

## 3. Phát hiện thanh tra (Findings)

- **P0:** 0
- **P1:** 0
- **P2: 3 (ghi chú nhỏ, không chặn merge)**
  1. **P2-1 ([multi_implant_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V224/slicer/ImplantVN/ImplantVNLib/logic/multi_implant_step.py#L255-L257)):** `MultiImplantStep.dispose()` gọi `self._pool.shutdown(wait=False)` để không treo luồng UI khi rời bước/đóng ngăn lúc EDT/BVH native đang chạy. Nếu người dùng mở lại ngăn ngay lập tức và bấm tính toán mới trước khi luồng cũ thoát khỏi lệnh native, hai `MultiImplantStep` có thể chạy song song trên CPU với dữ liệu đầu vào chỉ đọc tách biệt (không đụng MRML/Qt hay trạng thái dùng chung).
  2. **P2-2 ([multi_implant_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V224/slicer/ImplantVN/ImplantVNLib/ui/multi_implant_panel.py#L194-L195), [L237-L245](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V224/slicer/ImplantVN/ImplantVNLib/ui/multi_implant_panel.py#L237-L245)):** `add_button` chỉ kiểm `count < 6 and self.catalog is not None` mà chưa kiểm `self.implant.count > 0 and self.sleeve.count > 0`. Nếu một catalog nội bộ rỗng item hoặc sleeve, nhấn thêm vẫn fail-closed qua `_guard` (hiện `BLOCKED`), không gây crash.
  3. **P2-3 (phạm vi nền tảng):** Chưa chạy kiểm chứng Slicer trên Windows thật và chưa chạy lại toàn bộ `tests/` toàn repo (đã chạy trọn bộ `slicer/ImplantVN/tests`, các test `V2-21`/`V2-24` liên quan và cả 4 script Slicer 5.8.1).

## 4. Kết quả kiểm chứng và probe độc lập

### 4.1. Pytest (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, `-n 1`)

- **Nhóm targeted V2-24 / Slicer UI / V2-21:**
  `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -n 1 slicer/ImplantVN/tests/test_v2_24_multi_implant_ui.py slicer/ImplantVN/tests/test_implant_edit.py slicer/ImplantVN/tests/test_v2_ux_chairside.py slicer/ImplantVN/tests/test_v2_15_clinic_import.py tests/test_v2_21_multi_implant_bridge.py tests/test_audit_v221.py tests/test_multi_implant.py`
  → **140 passed in 45.37s** (exit `0`).
- **Toàn bộ `slicer/ImplantVN/tests`:**
  `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -n 1 slicer/ImplantVN/tests`
  → **371 passed, 4 skipped, 4 warnings in 120.10s (0:02:00)** (exit `0`).

### 4.2. `PythonSlicer` 3.9.10 & `Slicer 5.8.1` Qt/MRML headless

Biến môi trường chung: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`; dùng `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1` cho các script UTF-8 và `LANG=C` cho `slicer_implant_edit_check.py`.

1. **`PythonSlicer` (`scripts/slicer_multi_implant_check.py`):** exit `0` (`1m34s`)
   - `[V2-24] real_lower PASS blocked=True sinus_unknown=False edge=9.45808 angle=6.00 sleeve=8.42691 faces=12520 closed=1 Euler=2`
   - `[V2-24] real_upper PASS blocked=True sinus_unknown=True edge=9.45808 angle=6.00 sleeve=8.42691 faces=9532 closed=1 Euler=2`
2. **`Slicer 5.8.1` (`scripts/slicer_multi_implant_check.py`):** exit `0` (`3m1s`)
   - `real_lower` & `real_upper` PASS (`blocked=True`, `sinus_unknown=False/True`, `edge=9.45808`, `angle=6.00`, `sleeve=8.42691`, `faces=12520/9532`, `closed=1`, `Euler=2`, `drag, cancel, kit, case/step, ReviewGraph unchanged`).
3. **`Slicer 5.8.1` (`scripts/slicer_implant_edit_check.py --repo "$PWD" --bundles /Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`):** exit `0` (`17s`)
   - `[EDIT] PASS` (R46 phantom: `baseline verdict=PASS clearance_canal_eff=3.970`, `+2mm` `FAIL`, `approve blocked on FAIL: ok`, `gizmo drag 2.700 mm`, `diameter 3.0->4.0 UNKNOWN`, `undo + restore AI`, `approved step reopened by edit`).
4. **`Slicer 5.8.1` (`scripts/slicer_l5_widgets_check.py`):** exit `0` (`4m45s`)
   - `real_lower` & `real_upper` PASS (`M4-01`, `M2-04`, `M2-02` `+30 deg`/`4 mm`, `M7-02/M7-03`, `M7-04` `11.095` / `14.582 mm3`, `M6-03 preview` `0.38 mm`, `M6-03 export` `0.23 mm`).
5. **`Slicer 5.8.1` (`scripts/slicer_chairside_check.py`):** exit `0` (`7m30s`, có dòng log `IMKCFRunLoopWakeUpReliable` của macOS lúc thoát)
   - `real_lower`: `four` (`clicks=6 elapsed=112.20s`), `nine-demo` (`clicks=7 elapsed=113.52s`), `audit` (`BLOCKED S2 requires S1 review clicks=2 elapsed=20.77s`).
   - `real_upper`: `four` (`clicks=6 elapsed=72.33s`), `nine-demo` (`clicks=7 elapsed=73.07s`), `audit` (`BLOCKED S2 requires S1 review clicks=2 elapsed=7.67s`).
   - `[V2-UX] scene close PASS`.

### 4.3. Probe phản ví dụ & Qt/MRML độc lập

- **Python counterexample probe (`.venv`):** exit `0` (`[COUNTEREXAMPLE] ALL PYTHON PROBES PASS`) — kiểm chứng `span` qua đường giữa đảo thứ tự (`[32, 42] -> (32, 31, 41, 42)`), trụ đảo trục `reversed_axis` (`path.compatible=False`, `blocked=True`, `bridge=None`, giữ `sinus_unknown`), mask xương rỗng (`PlannerError`), mask xoang chạm biên FOV (`sinus_unknown` + `blocked=True`), và sai số lượng tâm mão `WaxUp` (`ValueError`).
- **Slicer 5.8.1 Qt/MRML probe (scratch `probe_v224.py`):** exit `0` (`1m52s`, `[AUDIT-PROBE] ALL SLICER PROBES PASS`) — kiểm chứng thực tế trên `real_lower`: ngăn đóng mặc định; `local` catalog giữ trống mọi ô tham số; cô lập tay kéo giữa 2 trụ nháp và trụ chính qua chọn hàng & bật/tắt `drag_selected`; từ chối fail-closed `nan`/`inf`/rỗng ở `height`; observer VTK `PointModifiedEvent` trên node `axis` tự hủy kết quả/bỏ check `confirm`/xóa `preview_node`; hủy giữa chừng bằng `cancel_button` và `remove_button` (xóa sạch `transform_node`, `model_node`, `axis_node`); chuyển sang chế độ `audit` khóa/đóng ngăn; `ReviewGraph` (`state`, `version`, `len(graph.log)`) bất biến; và `slicer.mrmlScene.Clear(0)` hủy worker đang chạy và dọn sạch `multi_panel`.

### 4.4. Portability & WP Gate

- `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py` → `OK: 0 portability violations found.`
- `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py slicer/ImplantVN/ImplantVNLib/ui/implant_edit.py slicer/ImplantVN/ImplantVNLib/logic/multi_implant_step.py slicer/ImplantVN/ImplantVNLib/ui/multi_implant_panel.py scripts/slicer_multi_implant_check.py slicer/ImplantVN/tests/test_v2_24_multi_implant_ui.py` → `OK: 0 portability violations found.`
- `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_wp_gate.py --wp V2-24 --base main` → `OK: WP V2-24 passed anti-shortcut & anti-overfit gate.`
