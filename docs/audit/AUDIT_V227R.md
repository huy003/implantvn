VERDICT: PASS — P0: 0 · P1: 0 · P2: 2 (đã khắc phục triệt để P1-1 SIGSEGV và P2-1; đủ điều kiện kỹ thuật trên macOS để tiếp tục quy trình merge `team/V2-27`)

# AUDIT-V227R: tái kiểm chéo độc lập `team/V2-27` (`e6d805a`, gốc `33f47b3`)

Ngày 15/12/2026. Tái thanh tra độc lập thực hiện trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V227R` (nhánh `team/AUDIT-V227R` từ `team/V2-27` `e6d805a5d561a1ff79331d6df04a9042780d8fd3`), không sửa mã sản phẩm, chỉ kiểm tra diff, chạy lại kiểm thử bắt buộc, các kiểm tra Slicer 5.8.1, probe Qt/MRML độc lập cho P1-1 và P2-1, và ghi nhận báo cáo này.

Mức kiểm chứng: kỹ thuật trên macOS (`.venv`, `PythonSlicer` 3.9.10, `Slicer 5.8.1` Qt/MRML headless trên `real_lower` và `real_upper`); chưa kiểm chứng trên Windows thật và chưa nghiệm thu lâm sàng.

## 1. Xác nhận môi trường, phạm vi diff và đường dẫn `ivn`

- **Worktree ban đầu sạch:** `git status --short` rỗng tại `e6d805a5d561a1ff79331d6df04a9042780d8fd3`; `git merge-base main HEAD` = `33f47b3fc2487a091d4855db65dcd97ab7a2c3f3`.
- **Đường dẫn `import ivn`:** cả `PythonSlicer` 3.9.10 và `Slicer 5.8.1` nạp `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V227R/ivn/__init__.py`.
- **Phạm vi thay đổi từ `4a682d1` đến `e6d805a` (5 tệp, `+267 / -19` dòng):**
  - [reg_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V227R/slicer/ImplantVN/ImplantVNLib/ui/reg_panel.py) (`+31 / -?` trong diff `31` thay đổi)
  - [slicer_reg_drag_check.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V227R/scripts/slicer_reg_drag_check.py) (`+52` thay đổi)
  - [test_v2_27_reg_dragger_p2v_ui.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V227R/slicer/ImplantVN/tests/test_v2_27_reg_dragger_p2v_ui.py) (`+86` dòng)
  - [AUDIT_V227.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V227R/docs/audit/AUDIT_V227.md) (`+90` dòng)
  - [V2-27_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V227R/outputs/agent_mailbox/to_claude/V2-27_DONE.md) (`+27` thay đổi)

## 2. Xác minh khắc phục các phát hiện từ `AUDIT_V227`

- **P0:** 0
- **P1:** 0 (đã đóng **P1-1**)
  1. **Xác minh P1-1 — Trì hoãn tách parent transform an toàn ([reg_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V227R/slicer/ImplantVN/ImplantVNLib/ui/reg_panel.py#L431-L455)):**
     - Trong `RegistrationPanel._transform_changed`, khi `node.GetParentTransformNode() is not None`, code gọi `self._hide_dragger()` (gỡ `_transform_observer`, tắt `EditorVisibility`, uncheck `_dragger` với `blockSignals(True)`) và lên lịch `qt.QTimer.singleShot(0, partial(self._detach_parent, node))` thay vì gọi đồng bộ `node.SetAndObserveTransformNodeID(None)` bên trong `TransformModifiedEvent`.
     - Trong `_detach_parent(self, node)`, hàm kiểm tra đầy đủ điều kiện an toàn: `node is not self._transform_node or scene is None or scene.IsClosing() or not scene.IsNodePresent(node) or node.GetParentTransformNode() is None`, rồi mới gọi `node.SetAndObserveTransformNodeID(None)` và khôi phục hiển thị qua `self._display_pose(self._preview_pose)` nếu `self._model` vẫn đang quan sát `node`.
     - **Probe Slicer 5.8.1 độc lập (`probe_v227r_slicer.py`, exit `0`):** kiểm chứng không xảy ra SIGSEGV, use-after-free hay lỗi Qt/MRML ở tất cả các tình huống biên:
       - Gắn hai parent liên tiếp `p1 -> p2` ngay trước khi vòng lặp sự kiện Qt chạy `singleShot(0)` (`_wait_until(node.GetParentTransformNode() is None)` đạt).
       - Lặp nhanh 5 chu kỳ bật lại `_dragger` rồi gắn parent `p1` (tư thế và liên kết `_model` bảo toàn).
       - Xóa node cha (`slicer.mrmlScene.RemoveNode(p1)`) trước khi `singleShot(0)` chạy.
       - Xóa chính `_transform_node` (`slicer.mrmlScene.RemoveNode(node)`) trước khi `singleShot(0)` chạy (`not scene.IsNodePresent(node)` chặn sạch).
       - Đóng cảnh (`slicer.mrmlScene.Clear(0)`) trên `real_upper` ngay sau `SetAndObserveTransformNodeID(p.GetID())` và trước khi `singleShot(0)` chạy (thoát sạch không crash, `_transform_node is None`).
- **P2:** 2 (đã đóng **P2-1**; giữ nguyên ghi nhận **P2-2** và **P2-3** từ `AUDIT_V227`)
  1. **Xác minh P2-1 — Đồng bộ `SetCenterOfTransformation` khi giữ `_dragger` bật ([reg_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V227R/slicer/ImplantVN/ImplantVNLib/ui/reg_panel.py#L382-L385), [L466-L468](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V227R/slicer/ImplantVN/ImplantVNLib/ui/reg_panel.py#L466-L468)):**
     - `_display_pose` gọi `self._set_dragger_center(pose)` mỗi khi `self._dragger.checked` đang bật; bao phủ toàn bộ các đường cập nhật tư thế: `_manual_changed` (spinbox), `_refine_p2v` (qua `_show_result`), `_reset_manual` (qua `_zero_axes` -> `_manual_changed(0)`), và `_recheck_pose` (timer QC).
     - **Probe Slicer 5.8.1 độc lập (`probe_v227r_slicer.py`):** giữ `_dragger.checked == True` xuyên suốt khi chỉnh lần lượt từng ô `dx/dy/dz/rx/ry/rz`, sau khi timer QC hoàn tất, sau bấm `_p2v_btn` (tư thế thực sự dịch chuyển), và sau `_reset_manual()` — tâm thế giới của `GetCenterOfTransformation()` luôn khớp `_pivot()` với sai số lớn nhất `2.247e-14 mm` (`< 1e-9 mm`).
  2. **P2-2 (giữ nguyên từ `AUDIT_V227`):** `refine_p2v` khử `eval_ios` bằng so khớp tọa độ đỉnh chính xác (`np.unique`); `eval_cbct` không đi vào bộ giải `reg_p2v`.
  3. **P2-3 (giữ nguyên từ `AUDIT_V227`):** Chưa kiểm chứng Slicer trên Windows thật và chưa chạy lại toàn bộ `tests/` toàn repo ngoài phạm vi bắt buộc của `V2-27`.

## 3. Kết quả kiểm chứng

Biến môi trường chạy kiểm tra: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, cùng `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1` và `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles` cho `PythonSlicer` / `Slicer`.

1. **Pytest (`.venv`, `-n 1`):**
   `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q -n 1 slicer/ImplantVN/tests/test_v2_27_reg_dragger_p2v_ui.py slicer/ImplantVN/tests/test_reg_step.py tests/test_v2_23_reg_p2v.py tests/test_v2_06_*.py tests/test_audit_v217.py`
   → **`160 passed, 1 skipped in 21.87s`** (exit `0`; bài skip duy nhất là `test_vtk_cbct_surface_preserves_ijk_to_lps_affine` do `.venv` không cài `vtk`).
2. **`PythonSlicer` 3.9.10:**
   - Lệnh `PythonSlicer -m pytest -q slicer/ImplantVN/tests/test_v2_27_reg_dragger_p2v_ui.py` báo `No module named pytest` do Python nhúng của Slicer 5.8.1 tại máy hiện tại không cài gói `pytest`.
   - Đã chạy trực tiếp toàn bộ 28 test case trong [test_v2_27_reg_dragger_p2v_ui.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V227R/slicer/ImplantVN/tests/test_v2_27_reg_dragger_p2v_ui.py) cùng `test_vtk_cbct_surface_preserves_ijk_to_lps_affine` trong `PythonSlicer 3.9.10` (`probe_v227r_pyslicer.py`) → **`29 passed`** (exit `0`, `ivn=/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V227R/ivn/__init__.py`).
3. **`Slicer 5.8.1` (`scripts/slicer_reg_drag_check.py`):** exit `0` (`2m2s`)
   - `real_lower`: `PASS drag, rollback, deferred parent detach, pivot, P2V, graph unchanged. Relative TRE 0.696112 -> 0.049571 mm, P2V RMS 0.345374 mm`
   - `real_upper`: `PASS drag, rollback, deferred parent detach, pivot, P2V, graph unchanged. Relative TRE 0.853818 -> 0.093154 mm, P2V RMS 0.316796 mm`
   - `[V2-27] scene close PASS`
4. **`Slicer 5.8.1` probe độc lập (`probe_v227r_slicer.py`):** exit `0` (`2m5s`)
   - `[PROBE-V227R] real_lower PASS (max_pivot_err=2.247e-14 mm, P1-1 edge cases A-D PASS)`
   - `[PROBE-V227R] real_upper scene-close-before-singleShot PASS`
5. **`Slicer 5.8.1` (`scripts/slicer_l5_widgets_check.py`):** exit `0` (`5m1s`)
   - `real_lower` & `real_upper` PASS đầy đủ (`M4-01`, `M2-04`, `M2-02`, `M7-02/M7-03`, `M7-04`, `M6-03 preview`, `M6-03 export`).
6. **Portability & WP Gate:**
   - `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py` → `OK: 0 portability violations found.` (exit `0`).
   - `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py slicer/ImplantVN/ImplantVNLib/logic/reg_step.py slicer/ImplantVN/ImplantVNLib/ui/reg_panel.py scripts/slicer_reg_drag_check.py slicer/ImplantVN/tests/test_v2_27_reg_dragger_p2v_ui.py` → `OK: 0 portability violations found.` (exit `0`).
   - `PYTHONPATH="$PWD" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_wp_gate.py --wp V2-27 --base main` → `OK: WP V2-27 passed anti-shortcut & anti-overfit gate.` (exit `0`).
