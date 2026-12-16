VERDICT: PASS

# AUDIT-V271R · Tái kiểm định độc lập `V2-71` R2 (`7c58081..1d6cbb9`)

**Đủ điều kiện ghép (`0 P0 · 0 P1 · 0 P2`).** `Gemini 4 Neon Extra` tái kiểm đối kháng độc lập bản vá R2 `1d6cbb9` (`5` tệp sửa sau `7c58081`: `ivn/guide_pipeline.py`, `guide_export_step.py`, `guide_export_panel.py`, `test_v2_71_*.py`, `V2-71_DONE.md`; `0` chạm `tests/contracts/`, `git merge-tree --write-tree main HEAD` → `95669256`, `0` xung đột, `git diff --check` sạch). Đã xác minh `ivn.__file__` & `ImplantVNLib.__file__` trỏ đúng `AUDIT-V271R` ở cả `.venv` (`3.14.6`) và `PythonSlicer` (`3.9.10`, `vtk=True`); không sửa mã/test.

## 1. Xác minh đóng triệt để `P1-1`, `P2-1`, `P2-2` & bảo toàn `CS-2`

- **P1-1 (`guide_export_step.py:180-315`, `guide_export_panel.py:431-445`) — CLOSED:**
  - `_oral_ray_submersion_veto` dùng `gp.min_rho_clipped` liên tục dọc `-axis` (không khoảng hở lấy mẫu) + cấm lưới IOS hở chứng nhận `CLEAR` (`ivn/guide_pipeline.py:302`).
  - **Tổng hợp + `SE(3)` `1000 mm`:** tấm hở `z=10`/`z=12` với ống chìm `offset=0.5` → **`COLLISION (-5.500/-7.500 mm)`** (`max |Δclr| ≤ 9.86e-14` qua 8 pose `SE(3)`); tam giác mái lớn (`r=42 mm, z=15`), mép quẹt sát thân (`r=5.75<5.80 mm`) và vành lip (`r=4<5 mm`) → **`COLLISION`** (`SE(3)` `≤ 3.55e-15`), dịch ra ngoài biên → **`UNKNOWN`**; lỗ quét `r=6`, cốc hở, ống nổi trên lưới hở (`closed_mesh=None`) → **`UNKNOWN (clr=None)`** (`0` `CLEAR` giả); hộp kín thật → `CLEAR (+0.500 mm, SE(3) 3.34e-14)` khi nổi / `COLLISION (-1.800 mm)` khi chìm; nhồi lưới hở vào `closed_mesh` → fail-closed `GuidePipelineError`/`UNKNOWN`.
  - **Ca thật `PythonSlicer 3.9.10` (`real_lower` & `real_upper`):**
    - `real_lower`: nền hở → **`UNKNOWN (clr=None)`**; dịch sâu `13/14/15 mm` (`off=0.5`) → **`COLLISION (-0.484/-6.576/-7.344 mm, SE(3) 1000 mm = 3.20e-14)`**; đóng ROI thật → **`CLEAR (+0.432 mm)`** (`off=0.5` → `COLLISION -0.704 mm`).
    - `real_upper`: nền hở → **`UNKNOWN (clr=None)`**; dịch sâu `13/14/15 mm` (`off=0.5`) → **`COLLISION (-5.899/-6.841/-7.794 mm, SE(3) 1000 mm = 3.91e-14)`**; đóng ROI thật → **`CLEAR (+0.441 mm)`** (`off=0.5` → `COLLISION -2.595 mm`).
- **P2-1 (`guide_export_step.py:352-505`) — CLOSED:** `10/10` đầu vào hỏng (`faces`/`verts` `bool`/`float`/`object`/`uint64` tràn, `depth_limit_mm=True`, `scalar_mode="depth_mm"` khi `depth_mm=None`) đều raise `GuidePipelineError` trên cả `.venv` và `PythonSlicer 3.9.10`.
- **P2-2 (`ivn/guide_pipeline.py:363-580`) — CLOSED:** `_MAX_CURVE_COORD_MM = 1e150` + `np.errstate`: tọa độ `1e150`/`1e151`/`±1e200`/`±1e308` vào `catmull_rom_closed_curve` & `project_curve_to_mesh` fail-closed với **`0` `RuntimeWarning`**.
- **Bảo toàn `100%` `CS-2` (`V2-61`/`V2-68`):** trên ca `CLINIC_DATA_KIND` chưa duyệt, `_on_check_sleeve_offset` (cả khi có/không có `last_insertion`) không đổi `ReviewGraph`, không mở `_on_preview`/`_on_export`/`start_package` (`_package_plan is None`); đổi `offset` tự xóa `last_insertion` (không tái dùng `closed_mesh` cũ); nhồi lưới hở vào `last_insertion` bị chặn `BLOCKED`.

## 2. Pytest đích, cổng tĩnh & mức kiểm chứng

- **Pytest (`resource_guard.py --kind python --wait`, `-q -n 1`, `.venv`):** đủ 9 tệp (`test_v2_71`, `test_v2_58`, `test_v2_66`, `test_v2_68`, `test_v2_61`, `test_v2_33`, `test_guide_export_step`, `test_u1_u4_lifecycle`, `test_v2_14`) → **`244 passed, 0 failed in 52.72s`** (`0` `RuntimeWarning`).
- **Cổng tĩnh:** `AST_39_OK 6`; `check_portability.py` → `0 violations`; `check_windows_readiness.py ivn slicer scripts` → `266 files, 0 findings`; `check_wp_gate.py --repo "$PWD" --wp V2-71 --base main` → `OK`.
- **Mức kiểm chứng:** synthetic + phản ví dụ `SE(3)` (`.venv`) + headless `PythonSlicer 3.9.10` trên `real_lower`/`real_upper` (macOS, không Slicer GUI, không PHI); chưa kiểm Slicer GUI/Windows hay nghiệm thu lâm sàng.
