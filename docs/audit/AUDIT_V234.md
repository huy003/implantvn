VERDICT: PASS — P0: 0 · P1: 0 · P2: 2 (không chặn merge)

# AUDIT-V234: kiểm chéo độc lập `team/V2-34` (`aac7f11`, nền `main` `7e5a0c2`)

Ngày 15/12/2026. Thanh tra độc lập thực hiện trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V234` (nhánh `team/AUDIT-V234` từ `team/V2-34` `aac7f1118655d952af5cb1658cfd41a8d6e04184`, nền `main` `7e5a0c2597c674b257e41adc65dc2985c0221ef7`), không sửa mã sản phẩm, chỉ kiểm tra diff, chạy kiểm thử hồi quy, probe phản ví dụ giải tích & Qt/MRML trên `PythonSlicer` và `Slicer 5.8.1`, rồi ghi nhận báo cáo này.

Mức kiểm chứng: kỹ thuật trên macOS (`.venv` Python, `PythonSlicer`, `Slicer 5.8.1` Qt/MRML headless trên `real_lower`, `real_upper` với `IMPLANTVN_DEMO_BUNDLE_DIR` và lưới tổng hợp); chưa chạy trên Windows thật, và cả hai ca mẫu (`real_lower`, `real_upper`) không có cận dưới đáy xoang đạt chứng nhận `K11h` nên nhánh dựng hai vòm lồng nhau trên Slicer được kiểm chéo trên bản phẳng tổng hợp với bản vá `K11h` tạm trong bộ nhớ rồi xác nhận khóa lại với `K11h` gốc.

## 1. Phạm vi `git diff main...HEAD`

- **5 tệp (`+873 / -86` dòng):**
  - [sinus_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V234/slicer/ImplantVN/ImplantVNLib/logic/sinus_step.py) (`+228/-...`)
  - [sinus_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V234/slicer/ImplantVN/ImplantVNLib/ui/sinus_panel.py) (`+276/-...`)
  - [slicer_sinus_graft_check.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V234/scripts/slicer_sinus_graft_check.py) (`+256`)
  - [test_v2_34_sinus_lift_graft_ui.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V234/slicer/ImplantVN/tests/test_v2_34_sinus_lift_graft_ui.py) (`+178`)
  - [V2-34_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V234/outputs/agent_mailbox/to_claude/V2-34_DONE.md) (`+21`)
- **`scripts/slicer_chairside_check.py` và `scripts/slicer_l5_widgets_check.py` nguyên vẹn:** `git diff main...HEAD -- scripts/slicer_chairside_check.py scripts/slicer_l5_widgets_check.py` rỗng.

## 2. Xác minh checklist kiểm định

1. **Ngăn gập mặc định & bảo toàn luồng Bước 3:**
   - Trong [sinus_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V234/slicer/ImplantVN/ImplantVNLib/ui/sinus_panel.py#L79-L89), ngăn `"Mô phỏng nâng màng xoang & vùng ghép xương · NHÁP"` dùng `ctk.ctkCollapsibleButton()` với `self._draft.collapsed = True` mặc định và nối `toggled` tới `_toggle_draft` (xóa xem trước, ẩn mốc hướng ghép và dừng chế độ đặt điểm khi gập lại).
   - `scripts/slicer_chairside_check.py` và `scripts/slicer_l5_widgets_check.py` chạy nguyên bản đều PASS trên cả `real_lower` và `real_upper` (`clicks=6` cho `four`, `clicks=7` cho `nine-demo`).
2. **Cổng an toàn CỨNG (HARD safety gate) cho RBH & nâng xoang:**
   - Trong [sinus_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V234/slicer/ImplantVN/ImplantVNLib/logic/sinus_step.py#L104-L116), `_has_bound` yêu cầu đầy đủ `CERTIFIED`, `rbh_mm` / `residual_bone_height_mm`, `rbh_after_budget_mm`, `rbh_lower_bound_mm`, `rbh_lower_bound_after_budget_mm` dương hữu hạn và `sinus_floor_lower_bound_point_lps` 3 tọa độ hữu hạn.
   - `SinusPanel.run(simulate=True)` ([sinus_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V234/slicer/ImplantVN/ImplantVNLib/ui/sinus_panel.py#L312-L356)) luôn tạo `LiftDraft`. Trong `run_sinus_step` ([sinus_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V234/slicer/ImplantVN/ImplantVNLib/logic/sinus_step.py#L362-L406)), nếu `outside_mask` hoặc `not _has_bound(rbh)`, hàm trả về ngay với `lift=None`, `rbh_lower_bound_mm=None`, `rbh_lower_bound_after_budget_mm=None` và `lift_error`, không bao giờ gọi `simulate_sinus_lift` hay bịa cận tổng hợp; sau hai lần gọi `simulate_sinus_lift` (vòm ngoài và vòm ghép dưới màng), `_has_bound` được kiểm tra lại và gọi `_blocked_lift` nếu mất cận.
   - Trên `real_upper` (2 hạt giống khí + mào xương) và `real_lower`, `RBH` giữ `UNKNOWN` và nâng xoang giữ `BLOCKED`; vùng ghép sống hàm `plan_ridge_graft` vẫn chạy độc lập với nhãn `status="ESTIMATED"`, `review_status="draft_ai"`, `requires_doctor_confirmation=True`, mọi node MRML đặt `SetSaveWithScene(False)` và không ghi đè `ReviewGraph` hay cổng G1–G3.
3. **Fail-closed đầu vào sai & vòng đời observer/node:**
   - `LiftDraft` ([sinus_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V234/slicer/ImplantVN/ImplantVNLib/logic/sinus_step.py#L90-L101)) và `plan_ridge_graft` ([sinus_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V234/slicer/ImplantVN/ImplantVNLib/logic/sinus_step.py#L428-L483)) chặn `elevation <= 0`, `membrane_mm >= height` hoặc `<= 0`, `height_mm > length_mm`, `angle_deg >= 360` hoặc `<= 0`, `NaN`/`Inf`/`bool`/`np.bool_`, lệch affine (`GeometryError`), trục không đơn vị, mốc hướng nằm trên trục, và vùng/mốc vượt biên FOV CBCT (`ijk` 8 góc hộp bao ngoài `[0, shape - 1]`).
   - Đổi ca, đổi bước (`is_active`), `RemoveAllControlPoints`, `dispose()` và `mrmlScene.Clear(0)` gỡ sạch node xem trước, display node, điểm đánh dấu và toàn bộ observer (`_observers`, `_close_observer`).

## 3. Phát hiện thanh tra (Findings)

- **P0:** 0
- **P1:** 0
- **P2: 2 (lưu ý nhỏ, không chặn merge)**
  1. **P2-1 ([sinus_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V234/slicer/ImplantVN/ImplantVNLib/ui/sinus_panel.py#L80-L88), [L205](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V234/slicer/ImplantVN/ImplantVNLib/ui/sinus_panel.py#L205), [L264](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V234/slicer/ImplantVN/ImplantVNLib/ui/sinus_panel.py#L264)):** Nhánh dự phòng `ImportError` khi thiếu `ctk` tạo `qt.QGroupBox(title)` nhưng không gán thuộc tính `.collapsed = True` trong `__init__` (chỉ gán trong `_reset_fields()` khi `volume_changed` chạy ở `refresh()`, và `QGroupBox` không có tín hiệu `toggled` nối `_toggle_draft`). Trong môi trường Slicer thật luôn có `ctk.ctkCollapsibleButton` nên không ảnh hưởng.
  2. **P2-2 ([sinus_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V234/slicer/ImplantVN/ImplantVNLib/ui/sinus_panel.py#L417-L424)):** `register_sinus_step` → `get_bone()` đọc `bundle.masks` mà chưa kiểm tra `bundle is None`; hiện an toàn vì khi chưa nạp ca `volume_node` là `None` khiến `panel._active == False` và `run_graft()` thoát sớm trước khi gọi `_get_bone()`. (Kèm giới hạn phạm vi: kiểm chứng thực hiện trên macOS, chưa chạy trên Windows thật.)

## 4. Kết quả chạy kiểm thử & probe độc lập

### 4.1. Pytest (`.venv`, `-q -n 1`, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`)

- `slicer/ImplantVN/tests/test_v2_34_sinus_lift_graft_ui.py slicer/ImplantVN/tests/test_sinus_step.py tests/test_audit_a1135.py tests/test_audit_a1141r.py tests/test_graft_region.py tests/contracts/test_wp11b_sinus_lift.py`:
  → **222 passed, 1 xfailed in 30.58s** (exit `0`; 1 `xfail` có sẵn là `AUDIT-41R P3` trong [test_audit_a1141r.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V234/tests/test_audit_a1141r.py#L68)).

### 4.2. Probe giải tích & phản ví dụ độc lập

- **`.venv` Python (`audit_probe.py` ngoài repo):** exit `0`.
  - `[PROBE] Mixed-cell K11h blocked cleanly: status=UNKNOWN`
  - Vòm paraboloid `R=2, H=2` (lý thuyết `12.566 mm³`) và `R=2, H=1.5` (lý thuyết `9.425 mm³`) → đo `12.614 mm³` và `9.427 mm³`, vòm ghép nằm trọn trong vòm nâng.
  - Cung ghép 90° `r=2, R=4, H=3` (lý thuyết `28.274 mm³`) qua xoay `0/35/90/148/180°` → `28.259 / 28.346 / 28.378 / 28.231 / 28.107 mm³`; cung phản 270° (lý thuyết `84.823 mm³`) → `84.732 mm³`.
  - Xác nhận chặn `np.bool_(True)`, `True`, `NaN`, `Inf`, lệch affine (`GeometryError`), mốc hướng ngoài FOV và trụ vượt biên FOV (`ValueError`).
- **`Slicer 5.8.1` (`slicer_audit_probe.py` ngoài repo):** exit `0` (`18s`).
  - Xác nhận `panel._draft.collapsed is True`, `K11h` gốc khóa nâng xoang (`UNKNOWN`/`BLOCKED`), hai vòm lồng nhau trong MRML với bản vá tạm đạt `Euler=2`, `self_intersections=0` (`sinus=(3056, 2, 0)`, `lift=(352, 2, 0)`, `graft=(296, 2, 0)`), `SetSaveWithScene(False)` trên cả node và display node, chạy lại `K11h` gốc gỡ sạch 2 vòm, và `refresh()` rời/vào Bước 3 + `dispose()` dọn sạch observer/node.

### 4.3. `PythonSlicer` & `Slicer 5.8.1` Qt/MRML headless (`LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`)

1. **`PythonSlicer scripts/slicer_sinus_graft_check.py`:** exit `0` (`31s`).
   - `[V2-34] real_lower simulated platform BONE graft=12.998 mm3`
   - `[V2-34] real_lower PythonSlicer demo pose graft=19.372 mm3, 2 UNKNOWN/BLOCKED`
   - `[V2-34] real_upper PythonSlicer demo pose graft=19.572 mm3, 2 UNKNOWN/BLOCKED`
2. **`Slicer 5.8.1` `scripts/slicer_sinus_graft_check.py`:** exit `0` (`2m0s`).
   - `[V2-34] real_lower graft=[9.382, 10.453] mm3 support=possible_void Euler=2 self-int=0 invalid inputs BLOCKED`
   - `[V2-34] real_upper 2 air seeds + crest, RBH UNKNOWN, lift BLOCKED`
   - `[V2-34] step, case, ReviewGraph and Clear(0) PASS`
3. **`Slicer 5.8.1` `scripts/slicer_l5_widgets_check.py`:** exit `0` (`5m23s`), PASS toàn bộ `real_lower` và `real_upper` (`M4-01`, `M2-04`, `M2-02`, `M7-02/03/04`, `M6-03` preview `0.38 mm` và export `0.23 mm`).
4. **`Slicer 5.8.1` `scripts/slicer_chairside_check.py`:** exit `0` (`8m47s`), PASS `real_lower` và `real_upper` (`four` `clicks=6`, `nine-demo` `clicks=7`, `audit` `BLOCKED S2 requires S1 review`, `[V2-UX] scene close PASS`).

### 4.4. Portability, Windows Readiness & WP Gate

- `scripts/check_portability.py` (toàn repo & scoped 4 tệp `V2-34`): `OK: 0 portability violations found.` (exit `0`).
- `scripts/check_windows_readiness.py`: `Windows readiness: 243 files, 0 findings (advisory)` (exit `0`).
- `scripts/check_wp_gate.py --wp V2-34 --base main`: `OK: WP V2-34 passed anti-shortcut & anti-overfit gate.` (exit `0`).
