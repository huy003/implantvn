VERDICT: PASS

# AUDIT-V270R · Tái kiểm định độc lập `V2-70` R2 (`8996dd0..5fb4272`)

**Đủ điều kiện ghép (`0 P0 · 0 P1 · 0 P2`).** `Gemini 4 Neon Extra` tái kiểm định độc lập bản vá R2 `5fb4272` tại `AUDIT-V270R` (`git diff 8996dd0..HEAD --stat`: đúng `5` tệp mã/test + `V2-70_DONE.md`, `0` chạm `tests/contracts/`, `git merge-tree --write-tree main HEAD` → `b753228f7586994db4c1e7dee22c90b229a86f07`, `0` xung đột). Xác minh `ivn.__file__` & `ImplantVNLib.__file__` tại `AUDIT-V270R` ở cả `.venv` (`3.14`) và `PythonSlicer 3.9.10`; không sửa mã sản phẩm/test.

## 1. Xác minh đóng đủ `3 P1 + 3 P2` từ `AUDIT-V270` (`0` hồi quy, `0` lọt mới)

- **P1-1 & P2-2 (`ivn/reg_p2v.py` — `sigma_vox_min=2.3`, đẳng hướng vật lý theo `s_max`, `truncate=8.5`):**
  - Trụ có nắp (`18` cấu hình, gồm đúng repro R1 `sp=1.0, R=20..30, H=12..16, blur=True/False` & `sp=1.2, R=6..25, H=8..12, uniform/rim`): **`0/18` lọt**, `max obs_ratio = 0.06157 < 0.08`, full `register_points_to_volume` (khởi đầu xoay trục `35°`) bị chặn `Unobservable` **100%**.
  - Mặt cầu dị hướng 3 trục `(0.2, 0.6, 1.2) mm, R=4/5/6 mm`: **`obs_ratio = 0.01899 / 0.01761 / 0.00767`** (`<< 0.08`, chặn 100%; kể cả cực đoan `(0.2, 0.8, 1.5) R=4` chỉ `0.05548 < 0.08`, **`0` lọt**).
  - Nhảy tap `SE(3) 1000 mm`: tại `sp=0.8 mm` giảm từ `1.81e-06` → **`1.53e-16`**; tại biên nguyên chính xác `8.5*(2.0/sp)+0.5 == 21.0` đạt **`2.22e-16`** (`<= 1e-13`).
  - Đối chứng dương `PythonSlicer 3.9.10` (ca thật gộp `1.0 mm` + toàn cung gốc): cung 3 răng `1.0 mm` trên `real_lower` đạt `[0.1162, 0.1815, 0.1896]` (`min=0.1162 > 0.08`), `real_upper` đạt `[0.1419, 0.2132, 0.1257]` (`min=0.1257 > 0.08`); toàn cung `0.46965 / 0.48948` (`SE(3) diff <= 3.28e-15`).
- **P1-2 (`ivn/reg_auto.py` — `compute_shot352` mặt vát phẳng dưới `SO(3)` & `SE(3) 1000 mm`):**
  - Mặt vát phẳng scanbody kín (`x=1.7, r=1.2 mm, 49` đỉnh vát, cả `explicit_normals` & `intrinsic_normals`, cả `||t||=0` & `||t||=1000 mm` + hoán vị đỉnh): **`28/49` bất biến 100%** (`0` mismatch, `max |Δ desc| <= 3.22e-12`, `max |Δ LRF| <= 5.79e-12`); mặt vát tối thiểu ở thuần `SO(3)` (`||t||=0`) giữ **`0/9` hữu hạn** trên mọi pose.
- **P1-3 (`ivn/reg_auto.py` — nhánh suy biến `deg01`/`deg12` & nhánh bù trục `ok_x+ok_y`):**
  - `12` xoay `SO(3)`: `deg01` phẳng (`0/12`), `deg01` 3D đối xứng `z/y` (`0/12`), `deg12` đối xứng `x/z` (`0/12`) đều fail-closed `NaN` nhất quán (hết sạch lật dấu `0.25..0.35`); nhánh mới `ok_x+ok_y → vz=vx×vy` bất biến `SE(3) 1000 mm` (`desc_err=1.97e-13, lrf_err=1.01e-13, det=+1`).
  - Đối chứng dương: pose scanbody `SE(3) 1000 mm` (`normal` & `inverted winding`) đạt **`0.000000 mm < 0.05 mm`**; `V2-57 R-1` (`28%` mảnh răng `real_lower`) vẫn **`UNKNOWN`**; `V2-62` auto-reg trên `real_lower`/`real_upper` vẫn **`ESTIMATED / draft_ai`** (`rms=0.355 / 0.363 mm`).
- **P2-1 & P2-3 (`reg_auto.py`, `reg_step.py`, `reg_panel.py`):**
  - `10**400`, `bool`, `"2.0"`, `keypoint_indices` ragged, `uint64` OOB, `faces` lỗi → **`8/8`** `compute_shot352` (`AutoRegError`), **`8/8`** `ScanbodyFeatures` (fail-closed `UNKNOWN`/`AutoRegError`), **`3/3`** `load_bite_preset` (`RegistrationError`), `0` rò `OverflowError`/`ValueError`.
  - `_show_bite_preview._spawn` khi lỗi ở `model_node_from_mesh_lps` (lần 1 & lần 2) hoặc `set_linear_transform_from_lps` → **`0` node `mdl`/`disp`/`tf` rò**.

## 2. Pytest đích, `PythonSlicer 3.9.10`, cổng tĩnh & mức kiểm chứng

- **Pytest (`resource_guard`, `-q -n 1`, đủ 8 tệp):** `306 passed, 1 skipped, 0 failed in 143.23s`.
- **`PythonSlicer 3.9.10` (`real_lower`/`real_upper`):** `SHOT352 SE(3) 1000 mm err = 5.48e-14 / 6.98e-14`, `min_det = 1.000000`; `reg_p2v` toàn cung & cung 3 răng `1.0 mm` PASS 100%.
- **Cổng tĩnh:** `AST_39_OK 5`; `check_portability.py` → `0 violations`; `check_windows_readiness.py` → `266 files, 0 findings`; `check_wp_gate.py --wp V2-70 --base main` → `OK`; `git diff --check` sạch.
- **Mức kiểm chứng:** synthetic + probe đối kháng độc lập (`.venv`) + `PythonSlicer 3.9.10` headless trên `real_lower`/`real_upper` (macOS, không GUI); chưa kiểm live Slicer GUI/Windows hay nghiệm thu lâm sàng.
