VERDICT: FAIL

# AUDIT-V271 · Kiểm định đối kháng độc lập `V2-71` (`f91d797..ee29d33`)

**Chưa đủ điều kiện ghép (`0 P0 · 1 P1 · 2 P2`).** `Gemini 4 Neon Extra` kiểm định đối kháng độc lập bản vá `ee29d33` (`7` tệp: `6` mã/test + `V2-71_DONE.md`, `+1717/−65`, `0` chạm `tests/contracts/`, `0` giao cắt `team/V2-70`/`V2-72..V2-75`, `git merge-tree --write-tree main HEAD` → `8ac2c0ba`, `0` xung đột) tại `AUDIT-V271`. Đã xác minh `ivn.__file__` và `ImplantVNLib.__file__` trỏ đúng `AUDIT-V271` ở cả `.venv` (`3.14.6`) và `PythonSlicer` (`3.9.10`, `vtk=True`); không sửa bất kỳ mã/test nào.

## 1. Lỗi chặn merge (`1 P1`)

- **P1-1 (`guide_export_step.py:218-223`, `guide_export_panel.py:434` — `inspect_pose_sleeve_offset` trả `CLEAR` giả cho ống dẫn chìm hoàn toàn trong mô dưới lưới IOS hở):**
  - **Cơ chế:** Nút mới Bước 7 (`_on_check_sleeve_offset`) luôn gọi `inspect_pose_sleeve_offset(mesh, plan, offset_override_mm=..., strict=True)` với `closed_mesh=None` trên lưới IOS **hở** đã ghép. Khi `validate_closed_mesh` ném `MeshError`, hàm rơi sang `gp._surface_gap(placement, vertices, faces)` làm cổng duy nhất — vi phạm trực tiếp bất biến an toàn `ivn/guide_pipeline.py:302` (*"Open IOS can veto, never replace the validated closed solid"*) và chính docstring fail-closed của hàm. Vì `_surface_gap` chỉ đo khoảng cách không định hướng tới mặt hở (không kiểm `_winding_numbers` / phía mô), mọi ống dẫn nằm hoàn toàn phía chóp (bên dưới mặt IOS hở, không cắt mặt) đều bị chứng nhận nhầm là **`CLEAR`** với khe hở dương!
  - **Repro tối thiểu (`.venv` & `PythonSlicer 3.9.10`):**
    - Tấm IOS hở phẳng tại `z=10 mm` (`tissue=10.0 mm`, cùng tầm `real_lower=9.57 mm` / `real_upper=11.38 mm`), `ImplantPlan("standard",4,10,(0,0,0),(0,0,-1),"none")`, `offset_override_mm=0.5` (ống `[0.5, 8.5] mm` chìm hoàn toàn `1.5 mm` dưới mặt IOS): trên hộp kín `z=12` trả **`COLLISION (-1.800 mm)`**, nhưng trên lưới hở `z=10` / `z=12` trả **`CLEAR (+0.439 mm, min_signed=+1.500)`** / **`CLEAR (+2.439 mm, min_signed=+3.500)`**!
    - Trên ca thật **`real_upper`** (IOS hở, `PythonSlicer 3.9.10`), dịch platform sâu về chóp `13..15 mm` (`tissue=24.38..26.38 mm`) với `offset_override_mm=0.5` (ống `[0.5, 8.5] mm` chìm trong hàm): trả **`CLEAR (+0.432..+2.161 mm)`**.
  - **Hướng sửa bắt buộc:** Trên lưới hở (`closed_mesh is None`), `_surface_gap` chỉ được quyền **veto** (`COLLISION`/`CONTACT`); cần kiểm thêm tia về phía miệng (`-axis`) từ thân ống dẫn gặp mặt IOS hở → **`COLLISION`** (ống bị chìm dưới mô), và nếu không chứng minh được ống nằm hoàn toàn phía miệng so với IOS (`offset_mm < tissue` khi không có `closed_mesh`) thì fail-closed **`UNKNOWN`** (`sleeve_clearance_mm=None`), tuyệt đối không trả `CLEAR`. Bổ sung test đối kháng trên lưới IOS hở (chìm + cắt + nổi).

## 2. Kết quả phản biện 4 hạng mục & ghi nhận `2 P2`

- **Mục 1 — `AUDIT-V266 P2-1` (`ivn/guide_pipeline.py:1576-1581`) — PASS (`0 P0/P1/P2`):**
  - **12/12 lát cắt thật** (`real_lower` & `real_upper` × `{full, p50, kennedy2, p25, quad_right, quad_left}`) đạt `C/W/W` ở cả `reference_up_lps=None` và `(0,0,±1)` (`0` hồi quy); khối suy biến `25×8×8` vẫn bị chặn.
  - Mọi đám mây cong bán phần (`is_valid_curved`: `real_lower` `p50`/`kennedy2`, `real_upper` `p50`/`kennedy2`, cộng `real_lower quad_right` & mẫu tổng hợp) lật `Rx(60°)`/`Rx(90°)`/`Ry(60°)`/`Ry(90°)` kèm `ref=(0,0,±1)` đều **100% ném `GuidePipelineError`** (không rơi về PCA). Lưới IOS hở `real_lower`/`real_upper` chặn `100%` `flip`/`Rx(60°)`/`Rx(90°)`/`Rx(180°)`; với điểm thuần lật `Rx(180°)` hoặc đoạn thẳng `p25`/`quad_*`, Lớp 2 (`strict_per_implant=True`) chặn `100%` (`WARNING`).
- **Mục 2 — `Catmull-Rom` & `project_curve_to_mesh` (`ivn/guide_pipeline.py:363-615`) — PASS (`0 P0/P1`, `1 P2`):**
  - Qua mọi điểm điều khiển (`0.0 mm`), đối xứng `C_4` (`<1e-13`), 3 điểm thẳng hàng tỉ lệ tới `1e6:1` (`[0, 1e-5, 10]`, `[0, 0.001, 100]`) không vượt biên/tự cắt (`lat <= 2.22e-13`, `mono=True`), liên tục qua biên `alpha=0/1e-11` (`2.66e-15`), `m=1/nt=1` PASS dưới `PythonSlicer 3.9.10`, fail-closed sạch đầu vào hỏng (`<3`/trùng/`NaN`/`Inf`/`bool`).
  - Lưới IOS thật (`PythonSlicer 3.9.10`): `real_lower` (`466,789 △`) `reproj_max_d=7.22e-15`, `bf_err=3.11e-15`, `SE(3) 1000 mm` `pos=8.45e-13`; `real_upper` (`347,801 △`) `reproj_max_d=5.33e-15`, `bf_err=1.78e-15`, `SE(3) 1000 mm` `pos=4.09e-12`.
- **Mục 3 — Mảng lẹm vô hướng (`ivn/insertion.py`), heatmap VTK & `CS-2` (`guide_export_panel.py`) — `1 P1` (trên), `1 P2`:**
  - Hình nón cụt ngược `20°` (`numpy == vtk` khớp từng chữ số): sai số góc đỉnh `1.01e-5°`, độ sâu `0.0019 mm`, `SE(3) 1000 mm` `4.01e-12°`; trụ nghiêng `25°`: sai số góc `0.0000°`; lưới đóng thật (`real_lower` `155k △`, `real_upper` `90k △`, `vtk`) `SE(3) 1000 mm`: `0` đỉnh đổi nhãn, `Δang <= 4.35e-12°`, `Δdepth = 0.0000 mm`.
  - **Cổng `CS-2` (`V2-61`/`V2-68`) bảo toàn `100%` (`0` bypass):** kiểm chứng độc lập trên ca `CLINIC_DATA_KIND` chưa duyệt, `_on_check_sleeve_offset`/heatmap không đụng `ReviewGraph`, không mở `_on_preview`/`_finish_preview`/`_on_export`/`start_package`; `_finish_package` lỗi dọn `_package_plan = None`; thiếu IOS Bước 4 khóa cả `insertion_button` & `sleeve_check_button`; offset nhập tay hỏng (`abc`/`-2`/`nan`/`inf`) fail-closed `BLOCKED`.
- **Mục 4 — `scripts/slicer_insertion_and_drill_check.py` (`PythonSlicer 3.9.10`) — PASS:**
  - `real_lower PASS 0.170643% -> 1.096986% (tilt=5deg, 88deg=FAIL_CLOSED) backend=vtk steps=3 Euler=2`; `real_upper PASS 0.000000% -> 0.233093% (tilt=30deg, 88deg=FAIL_CLOSED) backend=vtk steps=3 Euler=2` (xác minh không hạ/bỏ assertion; thêm kiểm thật `IOSCloseError` ở `88°`).
- **Ghi nhận `2 P2` (nên đóng cùng bản vá `P1-1`):**
  1. **P2-1 (`guide_export_step.py:294-302,360`):** `build_undercut_heatmap_polydata_ras` chấp nhận `faces` kiểu `bool`/`float` (ép ngầm `int64`), `verts` `bool`, và im lặng rơi từ `scalar_mode="depth_mm"` sang `"undercut_angle_deg"` khi `depth_mm is None` — cần kiểm chặt và ném `GuidePipelineError`.
  2. **P2-2 (`ivn/guide_pipeline.py:192-200`):** tọa độ cực lớn (`1e200`/`1e308`) vào `catmull_rom_closed_curve` dù bị chặn `GuidePipelineError` vẫn phát `2 RuntimeWarning: overflow encountered in multiply` (cần bọc `np.errstate` / giới hạn biên như `V2-69`).

## 3. Pytest đích, cổng tĩnh & mức kiểm chứng

- **Pytest (`resource_guard.py --kind python --wait`, `-q -n 1`, `.venv`):** đủ 9 tệp (`test_v2_71`, `test_v2_58`, `test_v2_66`, `test_v2_68`, `test_v2_61`, `test_v2_33`, `test_guide_export_step`, `test_u1_u4_lifecycle`, `test_v2_14`) → **`241 passed, 0 failed in 52.24s`**.
- **Cổng tĩnh:** `AST_39_OK 6`; `check_portability.py` → `0 violations`; `check_windows_readiness.py ivn slicer scripts` → `266 files, 0 findings`; `check_wp_gate.py --repo "$PWD" --wp V2-71 --base main` → `OK`; `git diff --check f91d797..HEAD` sạch.
- **Mức kiểm chứng:** synthetic + phản ví dụ giải tích (`.venv`) + headless `PythonSlicer 3.9.10` trên 2 ca mẫu `real_lower`/`real_upper` (macOS, không Slicer GUI, không PHI); chưa kiểm Slicer GUI/Windows hay nghiệm thu lâm sàng.
