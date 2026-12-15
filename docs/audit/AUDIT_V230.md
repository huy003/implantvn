VERDICT: PASS — P0: 0 · P1: 0 · P2: 2 (không chặn merge)

# AUDIT-V230: kiểm chéo độc lập `team/V2-30` (`5fbd5eb`, nền `main` `220545d`)

Ngày 15/12/2026. Thanh tra độc lập thực hiện trong worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V230` (nhánh `team/AUDIT-V230` từ `team/V2-30` `5fbd5ebe3a6576a81908530052cdac037d554799`, nền `main` `220545d3a994d712e9d131580ce7787790c2cb01`), không sửa mã sản phẩm, chỉ kiểm tra diff, chạy kiểm thử độc lập, probe phản ví dụ Python và Qt/MRML `Slicer 5.8.1`, rồi ghi nhận báo cáo này.

Mức kiểm chứng: kỹ thuật trên macOS (`.venv` Python, `PythonSlicer` 3.9.10, `Slicer 5.8.1` Qt/MRML headless trên `real_lower` và `real_upper` với `IMPLANTVN_DEMO_BUNDLE_DIR`); chưa chạy trên Windows thật, chưa chạy toàn bộ `tests/` ngoài nhóm targeted, và FDI đích không có nhãn chuẩn lâm sàng.

## 1. Phạm vi `git diff main...HEAD`

- **5 tệp (`+721` dòng, 0 dòng xóa):**
  - [tooth_seg_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V230/slicer/ImplantVN/ImplantVNLib/ui/tooth_seg_panel.py) (`+306`)
  - [main_shell.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V230/slicer/ImplantVN/ImplantVNLib/ui/main_shell.py) (`+38`)
  - [slicer_tooth_seg_check.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V230/scripts/slicer_tooth_seg_check.py) (`+206`)
  - [test_v2_30_tooth_seg_ui.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V230/slicer/ImplantVN/tests/test_v2_30_tooth_seg_ui.py) (`+150`)
  - [V2-30_DONE.md](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V230/outputs/agent_mailbox/to_claude/V2-30_DONE.md) (`+21`)

## 2. Xác minh checklist kiểm định

1. **Bước 3 gập mặc định & bảo toàn số lượt bấm tại ghế:**
   - Trong [main_shell.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V230/slicer/ImplantVN/ImplantVNLib/ui/main_shell.py#L404-L406), `self.tooth_seg_box = self._collapsible("Tách từng răng 3D · NHÁP", collapsed=True)` gập mặc định và `self.tooth_seg_panel` giữ `None` cho tới khi người dùng mở bung ở Bước 3 với điều kiện `ToothSegPanel.available(self.session)`.
   - `scripts/slicer_chairside_check.py` chạy nguyên bản giữ nguyên số lần bấm: `four` `clicks=6`, `nine-demo` `clicks=7` trên cả `real_lower` và `real_upper`.
2. **An toàn MRML, độ chính xác `float64` và trạng thái nháp:**
   - Mọi node do panel tạo (`_owned_seeds` tại [tooth_seg_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V230/slicer/ImplantVN/ImplantVNLib/ui/tooth_seg_panel.py#L171-L175), model, đường trục `vtkMRMLMarkupsLineNode` và mốc cổ `vtkMRMLMarkupsFiducialNode` qua `_draft_node` tại [tooth_seg_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V230/slicer/ImplantVN/ImplantVNLib/ui/tooth_seg_panel.py#L243-L254)) đều gọi `SetSaveWithScene(False)` trên cả node lẫn display node.
   - Các node bản nháp gắn đầy đủ thuộc tính `ImplantVN.Status = "ESTIMATED"`, `ImplantVN.ReviewStatus = "draft_ai"`, `ImplantVN.RequiresDoctorConfirmation = "True"`, khóa tương tác (`SetSelectable(False)`, `SetLocked(True)`, `SetHideFromEditors(True)` với markups).
   - `_show()` dùng `_fast_model_node` ([real_sample_scene.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V230/slicer/ImplantVN/ImplantVNLib/logic/real_sample_scene.py#L26-L52)) qua `numpy_to_vtk` giữ nguyên `float64` (đối chứng trực tiếp trên `real_upper` R24 xác nhận `model_node_from_mesh_lps` làm tròn `float32` gây `self_intersections=2`, còn `_fast_model_node` đạt `self_intersections=0` và khớp tuyệt đối từng đỉnh/mặt với `V2-22`).
   - `ReviewGraph` (`session.gate.graph`) không bị ghi hoặc sửa ở bất kỳ nhánh nào (`vars(graph)` bất biến).
3. **Hủy bất đồng bộ (`ToothSegStep`) & vòng đời observer/node:**
   - Toàn bộ thao tác MRML nằm trên luồng Qt; luồng nền `ToothSegStep` chỉ chạy `isolate_tooth` trên bản sao dữ liệu.
   - Đã kiểm chứng cả trong `slicer_tooth_seg_check.py` lẫn probe độc lập trên `Slicer 5.8.1`: bấm đúp/gửi lại nhanh (`A -> A`), `PointModifiedEvent` khi di chuyển mốc, đổi FDI, nút Hủy, bỏ chọn `None` rồi đặt lại mốc (`RemoveAllControlPoints`), đổi danh sách mốc ngoài panel, rời Bước 3, đổi ca `real_lower -> real_upper`, bật/tắt `advanced` (`chairside.advanced.toggled -> _drop_tooth_seg`), và `mrmlScene.Clear(0)` khi worker đang chạy đều hủy worker cũ (`SegmentationCancelled`), bỏ kết quả cũ, tháo sạch `_observers`, và chỉ xóa node thuộc panel (giữ nguyên các markups độc lập ngoài panel).

## 3. Phát hiện thanh tra (Findings)

- **P0:** 0
- **P1:** 0
- **P2: 2 (ghi chú nhỏ, không chặn merge)**
  1. **P2-1 ([tooth_seg_panel.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V230/slicer/ImplantVN/ImplantVNLib/ui/tooth_seg_panel.py#L132-L135)):** `_sync()` đọc `node.GetNumberOfDefinedControlPoints()` chỉ kiểm tra `node is not None` mà không kiểm tra `node.GetScene() is not None` (khác với `_submit()` ở dòng 206). Với `qMRMLNodeComboBox` thật của Slicer và cờ `self._disposed = True` trước `setMRMLScene(None)` trong `dispose()`, combo cập nhật đồng bộ nên không phát sinh lỗi ở tất cả probe; chỉ lưu ý khi dùng mock combo tùy biến.
  2. **P2-2 (phạm vi kiểm chứng):** Kiểm chứng thực hiện trên macOS (`.venv`, `PythonSlicer` 3.9.10, `Slicer 5.8.1` headless trên `real_lower` và `real_upper`), chưa chạy trên Windows và chưa chạy toàn bộ `tests/` ngoài nhóm targeted.

## 4. Kết quả chạy kiểm thử & probe độc lập

### 4.1. Pytest (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, `-n 1`)

- `slicer/ImplantVN/tests/test_v2_30_tooth_seg_ui.py tests/test_v2_22_tooth_isolate.py slicer/ImplantVN/tests/test_v2_ux_chairside.py slicer/ImplantVN/tests/test_slicer_shell.py`:
  → **105 passed in 4.10s** (exit `0`).

### 4.2. `PythonSlicer` & `Slicer 5.8.1` Qt/MRML headless (`LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`)

1. **`PythonSlicer scripts/bench_v2_22_tooth_isolate.py --real`:** exit `0` (`31s`)
   - `real_lower` (`target_fdi=46`): `volume_mm3=465.8800000000027`, `enclosed_void_mm3=0.2560000000000015`, `faces=27532`, `components=1`, `euler=2`, `intersections=0`, `neck_method="bone_contact_transition"`.
   - `real_upper` (`target_fdi=24`): `volume_mm3=482.2151250000007`, `enclosed_void_mm3=0.0`, `faces=9380`, `components=1`, `euler=2`, `intersections=0`, `neck_method="bone_contact_transition"`.
2. **`Slicer 5.8.1` `scripts/slicer_tooth_seg_check.py`:** exit `0` (`2m1s`)
   - `[V2-30] real_lower R46 ESTIMATED 465.880 mm3 void=0.256 faces=27532 Euler=2 self_intersections=0` + `PASS Qt/MRML cancel, seed, FDI, selector, step, case, ReviewGraph unchanged`.
   - `[V2-30] real_upper R24 ESTIMATED 482.215 mm3 void=0.000 faces=9380 Euler=2 self_intersections=0` + `PASS Qt/MRML cancel, seed, FDI, selector, step, scene, ReviewGraph unchanged`.
3. **`Slicer 5.8.1` `scripts/slicer_chairside_check.py`:** exit `0` (`7m46s`, cảnh báo `IMKCFRunLoopWakeUpReliable` macOS lúc thoát)
   - `real_lower`: `four` (`clicks=6`, `changes=[2, 3, 4]`, `elapsed=116.01s`), `nine-demo` (`clicks=7`, `changes=[4, 7, 9]`, `elapsed=117.14s`), `audit` (`BLOCKED S2 requires S1 review`, `clicks=2`, `elapsed=23.64s`).
   - `real_upper`: `four` (`clicks=6`, `changes=[2, 3, 4]`, `elapsed=75.22s`), `nine-demo` (`clicks=7`, `changes=[4, 7, 9]`, `elapsed=75.32s`), `audit` (`BLOCKED S2 requires S1 review`, `clicks=2`, `elapsed=8.74s`).
   - `[V2-UX] scene close PASS`.
4. **Probe phản ví dụ độc lập (`.venv` Python & `Slicer 5.8.1` Qt/MRML):**
   - Python `.venv`: `[PY-PROBE] PASS: available guards, _labels validation, rapid A->A cancellation, null neck report` (exit `0`).
   - `Slicer 5.8.1` (`1m57s`, exit `0`):
     - `[SLICER-PROBE] float32 counterexample on real_upper R24: self_intersections=2`
     - `[SLICER-PROBE] real_upper R24 V2-22 parity PASS: verts=4692 faces=9380 Euler=2 si=0`
     - `[SLICER-PROBE] real_upper single-seed fused cluster fail-closed: Invalid tooth mesh: components=1, Euler=-6`
     - `[SLICER-PROBE] real_lower R46 V2-22 parity PASS: verts=13768 faces=27532 Euler=2 si=0`
     - `[SLICER-PROBE] real_lower advanced-toggle mid-worker cancel PASS` (đồng thời xác nhận hủy worker, `tooth_seg_box.collapsed == True`, rỗng `_observers`, xóa sạch preview/seed của panel, giữ nguyên node markups ngoài panel, `neck=None` chỉ tạo 2 node preview với `SetSaveWithScene(False)`, và `ReviewGraph` bất biến).

### 4.3. Portability & WP Gate

- `scripts/check_portability.py` (toàn repo & scoped 4 tệp Python `V2-30`): `OK: 0 portability violations found.` (exit `0`).
- `scripts/check_wp_gate.py --wp V2-30 --base main`: `OK: WP V2-30 passed anti-shortcut & anti-overfit gate.` (exit `0`).
