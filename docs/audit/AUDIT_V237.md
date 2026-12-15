VERDICT: PASS — P0: 0 · P1: 0 · P2: 2 (không chặn merge)

# AUDIT-V237: kiểm chéo độc lập `team/V2-37` (`6297fc9`, nền `main` `7a96d34`)

Ngày 15/12/2026. Thanh tra độc lập thực hiện trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V237` (nhánh `team/AUDIT-V237` từ `team/V2-37` `6297fc93f9e332924a23d55ef71892ea6abc9127`, nền `main` `7a96d347f510476fb0648317da56180e1223ded3`), không sửa mã sản phẩm, chỉ thanh tra diff, chạy kiểm thử hồi quy, probe giải tích/phản ví dụ (`Python` `.venv`, `PythonSlicer`, `Slicer 5.8.1` Qt/MRML headless), rồi ghi nhận báo cáo này.

Mức kiểm chứng: kỹ thuật trên macOS (`.venv` Python, `PythonSlicer`, `Slicer 5.8.1` Qt/MRML headless trên `real_lower`, `real_upper` với `IMPLANTVN_DEMO_BUNDLE_DIR` và lưới tổng hợp); chưa chạy trên Windows thật.

## 1. Phạm vi `git diff main...HEAD`

- **6 tệp (`+906 / -4` dòng):**
  - [print_model.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V237/ivn/print_model.py) (`+297`)
  - [prosthetic_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V237/slicer/ImplantVN/ImplantVNLib/logic/prosthetic_step.py) (`+112`)
  - [prosthetic_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V237/slicer/ImplantVN/ImplantVNLib/ui/prosthetic_panel.py) (`+190/-4`)
  - [slicer_prosthetic_print_check.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V237/scripts/slicer_prosthetic_print_check.py) (`+150`)
  - [test_v2_37_print_model_prosthetic.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V237/tests/test_v2_37_print_model_prosthetic.py) (`+143`)
  - [V2-37_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V237/outputs/agent_mailbox/to_claude/V2-37_DONE.md) (`+18`)
- **`scripts/slicer_l5_widgets_check.py` và `scripts/slicer_chairside_check.py` nguyên vẹn:** `git diff main...HEAD -- scripts/slicer_l5_widgets_check.py scripts/slicer_chairside_check.py` rỗng.

## 2. Xác minh checklist thanh tra

1. **Ngăn gập mặc định & bảo toàn luồng sẵn có:**
   - Trong [prosthetic_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V237/slicer/ImplantVN/ImplantVNLib/ui/prosthetic_panel.py#L170-L173), ngăn `"Hình thái mão, giải va chạm & Mẫu in 3D · NHÁP"` (`self.draft_box = ctk.ctkCollapsibleButton()`) đặt `self.draft_box.collapsed = True` mặc định.
   - `scripts/slicer_l5_widgets_check.py` và `scripts/slicer_chairside_check.py` chạy nguyên bản đều PASS trên cả `real_lower` và `real_upper`.
2. **Mẫu in 3D làm rỗng (`hollow_print_model` & `clean_print_mesh`):**
   - Trong [print_model.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V237/ivn/print_model.py#L16-L24), `hollow_print_model` và `clean_print_mesh` tái sử dụng trực tiếp `ivn.mesh_offset` (`signed_distance_grid`, `iso_surface`, `min_unsigned_distance_to_mesh`, `MAX_VOXELS_DEFAULT`), `ivn.mesh_ops` (`_check_mesh`, `mesh_topology_report`, `remove_small_components`, `fill_small_holes`, `taubin_smooth`), `ivn.mesh_decimate` (`decimate_quadric`), `ivn.mesh_selfint` (`self_intersections(..., check_patch=True)`), và `ivn.ios_close` (`boundary_loops`, `_weld_exact`, `load_preset`).
   - `CleanMesh` và `PrintModel` ([print_model.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V237/ivn/print_model.py#L26-L43)) cố định `status="ESTIMATED"` và `requires_doctor_confirmation=True` (`init=False`); `_audit` và `_finish` kiểm kín đa tạp (`is_closed_manifold`, `Euler=2` với lỗ thoát nối mặt trong/ngoài, `n_components == 1`, `signed_volume > 0`), và `self_intersections(..., check_patch=True) == 0` trong `CBCT_LPS`.
   - Cảnh báo minh bạch khi thành lấy mẫu mỏng hơn danh nghĩa: `_hollow` đo `min_wall_mm` từ đỉnh trong tới tam giác ngoài (trừ vùng lỗ thoát) trên lưới sau xử lý; trên cả `real_lower` và `real_upper` (`wall_mm=1.5`), `min_wall_mm = 1.358 mm < 1.5 mm` và UI hiển thị `"Thành lấy mẫu mỏng hơn yêu cầu. Mẫu in · ESTIMATED · cần bác sĩ xác nhận."`.
   - Fail-closed đầu vào lỗi (`MeshError` / `FrameError`): chặn `NaN`, `Inf`, `bool`/`np.bool_`, `wall_mm <= 0` hoặc quá lớn, `base_offset_mm <= 0`, `smooth_iterations` âm/`bool`/không nguyên, `decimate_fraction` ngoài `[0, 1)`, `up_lps` bằng 0 hoặc `NaN`, `prepare_open_ios` không phải `bool` hoặc gọi trên lưới kín, lưới suy biến / tự giao, và transform không cứng qua `frames.assert_rigid`.
3. **3 mẫu mão tham số, kiểm va chạm mão đơn, MRML & `ReviewGraph`:**
   - [prosthetic_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V237/slicer/ImplantVN/ImplantVNLib/logic/prosthetic_step.py#L327-L426) cài `morphology_mesh` (`"square"`, `"oval"`, `"triangle"`) kiểm `assert_rigid` + `self_intersections(..., check_patch=True)`, và `solve_draft_crown` gọi `analyze_crown_contacts` (kích hoạt `resolve_collisions_bsr` qua `collision_settings`), giữ cổ mão cố định (`max_margin_displacement_mm == 0`), kiểm không xuyên lấn và không tự giao sau hiệu chỉnh.
   - [prosthetic_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V237/slicer/ImplantVN/ImplantVNLib/ui/prosthetic_panel.py#L225-L244) bảo toàn tọa độ `float64` (`vtk.VTK_DOUBLE`) trong `vtkMRMLModelNode` qua `numpy_to_vtk(lps_to_ras_points(v), deep=True)`, đặt `SetSaveWithScene(False)` trên cả node và display node, gắn `ImplantVN.Provenance`, dọn sạch node nháp khi rời Bước 6, đổi ca (`refresh()` → `dispose()`), và `slicer.mrmlScene.Clear(0)`, đồng thời giữ nguyên `ReviewGraph` và cổng G1–G3.

## 3. Phát hiện thanh tra (Findings)

- **P0:** 0
- **P1:** 0
- **P2: 2 (lưu ý nhỏ, không chặn merge)**
  1. **P2-1 ([prosthetic_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V237/slicer/ImplantVN/ImplantVNLib/ui/prosthetic_panel.py#L280-L335)):** Trong `_drop_crown()`, lệnh `self.collision_label.clear()` được bảo vệ bởi `if self._print_timer is not None:` thay vì kiểm tra trực tiếp `collision_label` (an toàn vì `_build_drafts` khởi tạo cả hai cùng lúc). Ngoài ra, khi đổi `wall_spin` lúc worker 1 luồng (`ThreadPoolExecutor(max_workers=1)`) đang chạy `draft_print_model`, `_drop_print()` gọi `future.cancel()` (không dừng tác vụ đã chạy) nên tác vụ cũ hoàn tất âm thầm và lần bấm kế tiếp sẽ xếp hàng sau nó.
  2. **P2-2 ([print_model.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V237/ivn/print_model.py#L125-L156)):** Trên lưới phẳng chuẩn (`test_flat_roof_with_drain_is_hollow_in_any_pose`), biến đổi cứng `SE(3)` giữ nguyên từng chỉ số mặt và tọa độ sai lệch `< 1e-6` mm. Trên IOS thật `real_lower` / `real_upper` dưới phép xoay+tịnh tiến `rotvec (0.15, 0.27, 0.91)` + `[12.3, -45.6, 78.9]` (`wall=2.0 mm`), `n_faces` (`119540` / `127680`), `removed_scan_faces` (`109` / `157`), `Euler=2`, `hits=0`, và `min_wall_mm = 1.798 mm` trùng khớp, còn sai số khung `_frame` (`9.54e-5` / `9.77e-4`) cùng rời rạc hóa lưới `0.5 mm` tạo chênh lệch thể tích rất nhỏ (`11936.70` vs `11936.64 mm³` và `12826.79` vs `12826.93 mm³`, `< 0.002%`).

## 4. Kết quả chạy kiểm thử & probe độc lập

### 4.1. Pytest (`.venv`, `-q -n 1`, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`)

- `tests/test_v2_37_print_model_prosthetic.py slicer/ImplantVN/tests/test_prosthetic_step.py tests/test_mesh_ops.py tests/test_mesh_offset.py tests/test_crown_extra.py`:
  → **102 passed, 1 skipped in 107.02s** (`0:01:47`, exit `0`; 1 test bỏ qua trong `.venv` là `test_model_node_real_vtk_roundtrip` do thiếu `vtkmodules`, đã kiểm độc lập trong `PythonSlicer`).

### 4.2. Probe giải tích, phản ví dụ & `SO(3)` độc lập

- **`.venv` Python (script probe giải tích & phản ví dụ ngoài repo):**
  - Hộp rỗng `10×10×6`, `wall=1.5`, lỗ `Ø3.000`: giải tích `442.397 mm³` → đo `442.957 mm³` (`+0.560 mm³`), `min_wall=1.150 mm`, `spacing=0.500 mm`, `Euler=2`, `hits=0`.
  - Hộp rỗng `10×10×4`, `wall=1.0`, lỗ `Ø2.000`: giải tích `268.858 mm³` → đo `268.073 mm³` (`-0.786 mm³`), `min_wall=0.767 mm`, `spacing=0.333 mm`, `Euler=2`, `hits=0`.
  - Oracle xuyên lấn mão `0.020 mm` cho cả 3 hình thái (`square`, `oval`, `triangle`): `modes=(0, 0, 0, 0)`, `translation_mm=0.020`, `max_margin_displacement_mm=0.000`, `occlusal_contact.min_signed_distance_mm=0.0000`, không xuyên lấn.
  - Phản ví dụ fail-closed: từ chối sạch `22/22` đầu vào lỗi (`NaN`, `Inf`, `bool`, âm/`0`/quá lớn, hướng `0`/`NaN`, `prepare_open_ios` trên lưới kín, mặt suy biến, `decimate_fraction`/`smooth_iterations` sai, ma trận scale/phản chiếu tại `assert_rigid`, khe mão `bool`/`NaN`/quá âm).
- **`PythonSlicer` (VTK roundtrip + `SO(3)` trên `real_lower` / `real_upper`):** exit `0` (`2m27s`, gồm `slicer_prosthetic_print_check.py`).
  - `[VTK-ROUNDTRIP] PASS` (đối chiếu tương đương `test_model_node_real_vtk_roundtrip` trên `ivn/__init__.py` của `AUDIT-V237`).
  - `SO(3)` `rotvec=(0.15, 0.27, 0.91)` + `[12.3, -45.6, 78.9]`, `wall=2.0 mm`:
    - `real_lower`: `ref_F=119540`, `mov_F=119540`, `removed=109`, `ref_min=1.798`, `mov_min=1.798`, `ref_vol=11936.70`, `mov_vol=11936.64`, `Euler=2`, `hits=0`.
    - `real_upper`: `ref_F=127680`, `mov_F=127680`, `removed=157`, `ref_min=1.798`, `mov_min=1.798`, `ref_vol=12826.79`, `mov_vol=12826.93`, `Euler=2`, `hits=0`.

### 4.3. `PythonSlicer` & `Slicer 5.8.1` Qt/MRML headless (`LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`)

1. **`PythonSlicer scripts/slicer_prosthetic_print_check.py`:** exit `0`.
   - `real_lower`: `F=125126 Euler=2 components=1 hits=0 area=12297.50 volume=9402.47 sampled_min=1.358 removed=109` → PASS.
   - `real_upper`: `F=133640 Euler=2 components=1 hits=0 area=13155.18 volume=10055.14 sampled_min=1.358 removed=157` → PASS.
2. **`Slicer 5.8.1` `scripts/slicer_prosthetic_print_check.py`:** exit `0`.
   - `real_lower`: `F=125126 Euler=2 components=1 hits=0 area=12297.59 volume=9402.55 sampled_min=1.358 removed=109` → `3 templates, collisions, MRML, ReviewGraph PASS`.
   - `real_upper`: `F=133640 Euler=2 components=1 hits=0 area=13154.99 volume=10055.30 sampled_min=1.358 removed=157` → `3 templates, collisions, MRML, ReviewGraph PASS`.
3. **`Slicer 5.8.1` probe Qt/MRML độc lập (`probe_slicer_v237.py` ngoài repo):** exit `0` (`3m31s`).
   - Xác nhận trên cả `real_lower` và `real_upper`: `draft_box.collapsed is True`, thiếu pose & `wall=0` fail-closed, cảnh báo `"Thành lấy mẫu mỏng hơn yêu cầu"` khi `1.358 < 1.5 mm`, `vtk.VTK_DOUBLE` (`float64`) khớp bit-cho-bit trên `PrintModel` và `CrownContact`, `SetSaveWithScene(False)` trên cả node và display node, `ReviewGraph` & trạng thái G1–G7 bất biến, dọn sạch node khi rời Bước 6, đổi ca và `mrmlScene.Clear(0)`.
4. **`Slicer 5.8.1` `scripts/slicer_l5_widgets_check.py`:** exit `0` (`4m41s`), PASS toàn bộ `real_lower` và `real_upper` (`M4-01`, `M2-04`, `M2-02`, `M7-02/M7-03/M7-04`, `M6-03` preview `0.38 mm` và export `0.23 mm`).
5. **`Slicer 5.8.1` `scripts/slicer_chairside_check.py`:** exit `0` (`7m45s`), PASS `real_lower` và `real_upper` (`four` `clicks=6`, `nine-demo` `clicks=7`, `audit` `BLOCKED S2 requires S1 review`, `scene close PASS`).

### 4.4. Portability, Windows Readiness & WP Gate

- `scripts/check_portability.py`: `OK: 0 portability violations found.` (exit `0`).
- `scripts/check_windows_readiness.py`: `Windows readiness: 250 files, 0 findings (advisory)` (exit `0`).
- `scripts/check_wp_gate.py --wp V2-37 --base main`: `OK: WP V2-37 passed anti-shortcut & anti-overfit gate.` (exit `0`).
