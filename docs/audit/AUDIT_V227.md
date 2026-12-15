VERDICT: FAIL — P0: 0 · P1: 1 · P2: 3 (chưa đủ điều kiện merge `team/V2-27` lên `main` cho tới khi sửa P1-1)

# AUDIT-V227: kiểm chéo độc lập `team/V2-27` (`4a682d1`, gốc `33f47b3`)

Ngày 15/12/2026. Thanh tra độc lập thực hiện trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V227` (nhánh `team/AUDIT-V227` từ `team/V2-27` `4a682d11b868d246fdc3fd669d6ae57536bb1927`), không sửa mã sản phẩm, chỉ kiểm tra diff/mã nguồn, chạy kiểm thử, probe giải tích/phản ví dụ và Qt/MRML độc lập, và ghi nhận báo cáo này.

Mức kiểm chứng: kỹ thuật trên macOS (`.venv` Python 3.14, `PythonSlicer` 3.9.10, `Slicer 5.8.1` Qt/MRML headless trên `real_lower`, `real_upper`, cùng probe tổng hợp); chưa chạy trên Windows thật, chưa chạy lại toàn bộ `tests/` toàn repo ngoài nhóm bắt buộc và UI liên quan, chưa nghiệm thu lâm sàng.

## 1. Xác nhận môi trường, phạm vi diff và đường dẫn `ivn`

- **Worktree ban đầu sạch:** `git status --short` rỗng tại `4a682d11b868d246fdc3fd669d6ae57536bb1927`; `git merge-base main HEAD` = `33f47b3fc2487a091d4855db65dcd97ab7a2c3f3`.
- **Đường dẫn `import ivn`:** cả `PythonSlicer` 3.9.10 và `Slicer 5.8.1` nạp `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V227/ivn/__init__.py`.
- **Phạm vi `git diff --stat main...HEAD` (5 tệp, `+698 / -54` dòng):**
  - [reg_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V227/slicer/ImplantVN/ImplantVNLib/logic/reg_step.py) (`+118 / -28` theo diff tổng `146` thay đổi)
  - [reg_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V227/slicer/ImplantVN/ImplantVNLib/ui/reg_panel.py) (`+211 / -26` theo diff tổng `237` thay đổi)
  - [slicer_reg_drag_check.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V227/scripts/slicer_reg_drag_check.py) (`+174`)
  - [test_v2_27_reg_dragger_p2v_ui.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V227/slicer/ImplantVN/tests/test_v2_27_reg_dragger_p2v_ui.py) (`+171`)
  - [V2-27_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V227/outputs/agent_mailbox/to_claude/V2-27_DONE.md) (`+24`)

## 2. Phát hiện thanh tra (Findings)

- **P0:** 0
- **P1: 1 (chặn merge)**
  1. **P1-1 — SIGSEGV (exit code `139`) khi gán parent transform cho node kéo đăng ký trong Slicer 5.8.1 ([reg_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V227/slicer/ImplantVN/ImplantVNLib/ui/reg_panel.py#L420-L435)):**
     Trong `RegistrationPanel._transform_changed`, nhánh xử lý lỗi mới viết cho trường hợp `_transform_node` bị gắn vào một transform cha (`if node.GetParentTransformNode() is not None:`) gọi đồng bộ `self._hide_dragger()` rồi **`node.SetAndObserveTransformNodeID(None)`** ngay bên trong callback `TransformModifiedEvent`. Trong Slicer 5.8.1, `vtkMRMLTransformableNode::SetAndObserveTransformNodeID(parentID)` phát `TransformModifiedEvent` đồng bộ khi đang cập nhật danh sách tham chiếu C++; việc gọi tái nhập `node.SetAndObserveTransformNodeID(None)` trên chính `node` đó gây **SIGSEGV (exit `139`)** và làm sập toàn bộ tiến trình Slicer (tái hiện tất định ở `probe_v227_segv.py` và `probe_v227_segv2.py`).
     - Kiểm chứng đối chứng: khi chưa gắn observer `_transform_changed`, `node.SetAndObserveTransformNodeID(parent.GetID())` chạy bình thường (`probe_v227_segv2.py`); khi giữ `self._hide_dragger()` nhưng trì hoãn tách cha qua `qt.QTimer.singleShot(0, ...)` (`probe_v227_segv3.py`), Slicer thoát sạch mã `0` và `node.GetParentTransformNode()` về `None`.
     - Yêu cầu khắc phục: tách thao tác `SetAndObserveTransformNodeID(None)` (và `_display_pose`) ra khỏi stack đồng bộ của `TransformModifiedEvent` (ví dụ qua `qt.QTimer.singleShot(0, ...)` kèm kiểm tra node còn trong scene), và bổ sung bài kiểm tra gắn parent transform vào [slicer_reg_drag_check.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V227/scripts/slicer_reg_drag_check.py).
- **P2: 3 (ghi chú nhỏ, không chặn nếu sửa P1-1)**
  1. **P2-1 ([reg_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V227/slicer/ImplantVN/ImplantVNLib/ui/reg_panel.py#L394-L395)):** `node.SetCenterOfTransformation(...)` chỉ được cập nhật lúc bật checkbox `_dragger` (`_toggle_dragger(True)`). Nếu bác sĩ giữ tay kéo đang bật rồi dịch tư thế qua ô số (`_manual_changed`) hoặc chạy `P2V` (`_refine_p2v`), tâm xoay hiển thị của tay kéo 3D giữ nguyên tọa độ cục bộ cũ cho tới khi tắt/bật lại tay kéo (toán học trong `_manual_pose`/`manual_parameters` vẫn dùng `_pivot()` chính xác).
  2. **P2-2 ([reg_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V227/slicer/ImplantVN/ImplantVNLib/logic/reg_step.py#L461-L462)):** `refine_p2v` khử `eval_ios` bằng so khớp tọa độ chính xác (`np.unique(np.vstack((eval_ios, vertices)))`); nếu bác sĩ chấm mốc kiểm định lên mặt tam giác (không trùng đỉnh lưới), điểm đó không trùng đỉnh `vertices`, tuy nhiên `eval_cbct` không bao giờ đi vào bộ giải `reg_p2v` (đã xác nhận zero-leakage bằng probe).
  3. **P2-3 (phạm vi nền tảng):** Chưa kiểm chứng Slicer trên Windows thật và chưa chạy lại toàn bộ `tests/` toàn repo. Lỗi `tests/test_audit_v2ux.py::test_vns_autoplan_cancelled_on_step_change_and_pose_drag` là lỗi nền có sẵn từ `main` (`33f47b3`) ở `implant_edit.py` đã tách sang `V2-28`.

## 3. Xác minh checklist kiểm định

1. **Tay kéo MRML 3D/2D & vòng đời observer ([reg_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V227/slicer/ImplantVN/ImplantVNLib/ui/reg_panel.py#L367-L455)):**
   - Bật/tắt `vtkMRMLTransformDisplayNode` (`SetEditorVisibility`, `SetEditorVisibility3D`, `SetEditorSliceIntersectionVisibility`), khóa scale 2D/3D (`SetEditorScalingEnabled(False)`, `SetEditorScalingSliceEnabled(False)`), giữ cờ `_updating` chống đệ quy.
   - Observer `TransformModifiedEvent` gỡ sạch (`_transform_observer is None`, `EditorVisibility` tắt) khi tắt checkbox, chuyển bước (`4 -> 5`), chuyển ca (`real_lower -> real_upper`), và đóng cảnh (`StartCloseEvent` / `slicer.mrmlScene.Clear(0)`).
   - **Không đạt ở nhánh parent transform** do P1-1 nêu trên (`SIGSEGV` exit `139`).
2. **Từ chối phi cứng fail-closed ([reg_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V227/slicer/ImplantVN/ImplantVNLib/logic/reg_step.py#L120-L129), [reg_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V227/slicer/ImplantVN/ImplantVNLib/ui/reg_panel.py#L422-L435)):**
   - `_checked_pose` kiểm `np.isfinite`, `frames.assert_rigid(..., tol=1e-9)`, hàng cuối `[0, 0, 0, 1]`, và `RᵀR = I` (`atol=1e-9`).
   - Từ chối và hoàn tác nguyên trạng tư thế trước đó (cả thuần Python lẫn tiêm trực tiếp lên `vtkMRMLLinearTransformNode` trong Slicer) đối với: phản chiếu (`det=-1`), `det=0`, scale (`1.001`, `1.02`), scale bù `det=1` (`diag([1.0001, 1/1.0001, 1, 1])` và `diag([1.000001, 1/1.000001, 1, 1])`), shear (`1e-4`, `0.01`, `0.02`), `NaN`, `Inf`, và nhiễu hàng cuối (`1e-10`, `1e-9`).
3. **Tâm xoay, bảo toàn độ chính xác chưa làm tròn, `TRE=None`, tương thích `_manual_pose`:**
   - `rotation_center` dùng trọng tâm mốc CBCT nếu có, ngược lại dùng tâm thể tích vật lý (kể cả lưới dị hướng/nghiêng chẵn lẻ).
   - `SetCenterOfTransformation` đặt đúng tại điểm IOS tương ứng với `_pivot()` trong RAS (`atol < 1e-9 mm`).
   - Dịch `(0.3006, 0.4008, 0)` mm cho `TRE = 0.501 mm` vẫn bị chặn (`"heldout_tre_mm"` trong `failed_checks`, `gate.passed = False`) dù spinbox hiển thị `0.30` / `0.40`; chỉnh thêm trục `dz` vẫn bảo toàn `0.3006` / `0.4008`.
   - Không có mốc kiểm định (`AutoSurface` lẫn landmark): `heldout_tre_mm` giữ `None`, `"heldout_tre_mm"` nằm trong `failed_checks`, không tự suy diễn/overfit TRE.
   - `RegistrationPanel._manual_pose` giữ nguyên tương thích (`test_audit_v217.py` đạt).
4. **P2V 6-DOF (`ivn.reg_p2v`), nhãn an toàn và bất biến `ReviewGraph` ([reg_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V227/slicer/ImplantVN/ImplantVNLib/logic/reg_step.py#L442-L476), [reg_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V227/slicer/ImplantVN/ImplantVNLib/ui/reg_panel.py#L528-L545)):**
   - Khử `eval_ios` và điểm trùng khỏi tập đầu vào; probe làm nhiễu `eval_cbct` (`+100 mm` trong Slicer và `+150`/`+500 mm` trong Python/`PythonSlicer`) cho ma trận `transform_ios_to_cbct` trùng khớp từng bit (`assert_array_equal`) — không rò rỉ dữ liệu kiểm định.
   - Luôn trả `status="ESTIMATED"`, `requires_doctor_confirmation=True`, không nới G1–G3, và không làm thay đổi `ReviewGraph`.

## 4. Kết quả kiểm chứng và probe độc lập

### 4.1. Pytest (`.venv`, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, `-n 1`)

- **Nhóm bắt buộc:**
  `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q -n 1 slicer/ImplantVN/tests/test_v2_27_reg_dragger_p2v_ui.py slicer/ImplantVN/tests/test_reg_step.py tests/test_v2_23_reg_p2v.py tests/test_v2_06_*.py tests/test_audit_v217.py`
  → **`155 passed, 1 skipped in 25.19s`** (exit `0`; 1 bài skip là `test_vtk_cbct_surface_preserves_ijk_to_lps_affine` do `.venv` không cài `vtk`, đã kiểm lại trong `PythonSlicer`).
- **Nhóm UI bổ sung (không gồm bài lỗi nền `V2-UX` đã tách `V2-28`):**
  `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q -n 1 slicer/ImplantVN/tests/test_slicer_shell.py slicer/ImplantVN/tests/test_u1_u4_lifecycle.py slicer/ImplantVN/tests/test_real_chain_e2e.py slicer/ImplantVN/tests/test_v2_ux_chairside.py`
  → **`58 passed in 6.80s`** (exit `0`).

### 4.2. `PythonSlicer` 3.9.10 & `Slicer 5.8.1` Qt/MRML headless

Biến môi trường: `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`.

1. **`Slicer 5.8.1` (`scripts/slicer_reg_drag_check.py`):** exit `0` (`2m20s`)
   - `real_lower`: `PASS drag, rollback, P2V, graph unchanged. Relative TRE 0.696112 -> 0.049571 mm, P2V RMS 0.345374 mm`
   - `real_upper`: `PASS drag, rollback, P2V, graph unchanged. Relative TRE 0.853818 -> 0.093154 mm, P2V RMS 0.316796 mm`
   - `[V2-27] scene close PASS`
2. **`Slicer 5.8.1` (`scripts/slicer_l5_widgets_check.py`):** exit `0` (`4m59s`)
   - `real_lower` & `real_upper` PASS (`M4-01`, `M2-04`, `M2-02`, `M7-02/M7-03`, `M7-04` `11.095` / `14.582 mm3`, `M6-03 preview` `0.38 mm`, `M6-03 export` `0.23 mm`).
3. **`Slicer 5.8.1` (`scripts/slicer_chairside_check.py`):** exit `0` (`7m55s`)
   - `real_lower`: `four` (`clicks=6 elapsed=119.03s`), `nine-demo` (`clicks=7 elapsed=117.55s`), `audit` (`BLOCKED S2 requires S1 review clicks=2 elapsed=20.04s`).
   - `real_upper`: `four` (`clicks=6 elapsed=78.94s`), `nine-demo` (`clicks=7 elapsed=78.63s`), `audit` (`BLOCKED S2 requires S1 review clicks=2 elapsed=8.27s`).
   - `[V2-UX] scene close PASS`.

### 4.3. Probe giải tích, phản ví dụ & Qt/MRML độc lập (scratch ngoài repo)

- **Python counterexample probe (`probe_v227_py.py`, `.venv`):** exit `0` — xoay đa trục gồm `±90° Y` trên base/pivot bất kỳ (`atol=1e-12`); lưới nghiêng dị hướng `(0.3, 0.5, 0.9) mm` (`rotation_center` & `refine_p2v` `TRE=0.00916 mm`); từ chối đầy đủ phi cứng/bù `det=1`/`NaN`/`Inf`/hàng cuối; `TRE=0.501 mm` bị chặn dù spinbox `0.30/0.40`; `TRE=None` khi thiếu mốc kiểm định; `eval_cbct + 500 mm` cho pose P2V trùng bit.
- **`PythonSlicer` 3.9.10 probe (`probe_v227_pyslicer.py`):** exit `0` (`1m39s`) — xác nhận VTK `cbct_surface_from_volume` giữ affine và gán `iso_value=500.0`; `refine_p2v` với pose nhiễu trên `real_lower` (`init_tre=3.0107 -> tre=0.0208 mm, rms=0.3355 mm`) và `real_upper` (`init_tre=3.5793 -> tre=0.0865 mm, rms=0.3149 mm`), `ESTIMATED`, `requires_doctor_confirmation=True`, zero-leakage khi cộng `+150 mm` vào `eval_cbct`.
- **Slicer 5.8.1 Qt/MRML probes (`probe_v227_slicer.py`, `probe_v227_segv*.py`):**
  - `probe_v227_slicer.py` (không gồm tiêm parent transform): exit `0` (`2m16s`) — xác nhận `SetCenterOfTransformation`, giữ bất biến tâm xoay khi kéo `±90° Y`, bảo toàn độ chính xác không làm tròn qua sửa 1 ô spinbox, từ chối và hoàn tác mọi ma trận phi cứng (`reflection`, `zero_det`, `scale_1.02`, `unit_det_comp_1e-4`, `unit_det_comp_1e-6`, `shear`, `nan`, `inf`, `bottom_row`), zero-leakage P2V (`+100 mm`), `ReviewGraph` bất biến, và gỡ sạch observer khi tắt, đổi bước, đổi ca, đóng cảnh.
  - `probe_v227_segv.py` / `probe_v227_segv2.py` / `probe_v227_segv3.py`: phát hiện và khoanh vùng **P1-1** (`SetAndObserveTransformNodeID(parent.GetID())` làm Slicer SIGSEGV exit `139` khi `_transform_changed` gọi đồng bộ `SetAndObserveTransformNodeID(None)`).

### 4.4. Portability & WP Gate

- `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py` → `OK: 0 portability violations found.`
- `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py slicer/ImplantVN/ImplantVNLib/logic/reg_step.py slicer/ImplantVN/ImplantVNLib/ui/reg_panel.py scripts/slicer_reg_drag_check.py slicer/ImplantVN/tests/test_v2_27_reg_dragger_p2v_ui.py` → `OK: 0 portability violations found.`
- `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_wp_gate.py --wp V2-27 --base main` → `OK: WP V2-27 passed anti-shortcut & anti-overfit gate.`
