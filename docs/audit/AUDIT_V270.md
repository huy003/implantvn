VERDICT: FAIL

# AUDIT-V270 · Kiểm định đối kháng độc lập `V2-70` (`f91d797..d1a5bba`)

**CHẶN MERGE (`0 P0 · 3 P1 · 3 P2`).** `Gemini 4 Neon Extra` kiểm định độc lập `team/V2-70` (`d1a5bba`, `6` tệp đích + `V2-70_DONE.md`, `0` chạm `tests/contracts/`, `0` giao cắt `V2-71..V2-75`, `git merge-tree --write-tree main HEAD` → `2d5fd6bd7747added0c4b7ce5b2102c7651c4353`, `0` xung đột). Xác minh `ivn.__file__` và `ImplantVNLib.__file__` tại `AUDIT-V270` ở cả `.venv` (`3.14`) và `PythonSlicer 3.9.10`; không sửa mã sản phẩm/test.

## 1. Lỗi chặn merge (`3 P1` — có repro độc lập 100%)

1. **P1-1 (`ivn/reg_p2v.py:40-43, 246-254` — hồi quy trực tiếp `V2-66 P1-1`, mặt trụ có nắp lọt toàn luồng P2V ở `1.0..1.2 mm`):** Hạ `sigma_vox` xuống `1.5` (`_OBS_SMOOTH_SIGMA_VOX_MIN = 1.5`) ở `spacing >= 1.0 mm` làm tăng `~3×` nhiễu bậc thang vành trụ:
   - `sp=1.0 mm, R=25, H=12, blur=True (σ=1)`: `obs_ratio` tăng từ `0.03049` (`V2-66`) lên **`0.09264 >= 0.08`** → gọi đủ `register_points_to_volume` (khởi đầu xoay trục `35°` bất khả quan sát) **PASS `ESTIMATED`** với sai số góc trục **`33.75°`**!
   - `sp=1.0 mm, R=25, H=12, blur=False`: `0.03450` → **`0.11607`**, full P2V **PASS** (`rot_err=32.80°`); `sp=1.0, R=20, H=12..16, blur=False`: `0.02809` → **`0.09552..0.09638`**, full P2V **PASS** (`rot_err=32.41°`).
   - `sp=1.2 mm, R=6..10, H=8..12, blur=False`: `0.01158..0.02858` (`V2-66`) → **`0.08027..0.08666 >= 0.08`** (lọt `check_observability`).
   - *Khắc phục:* nâng sàn `sigma_vox` hoặc cấu hình lọc sao cho trụ có nắp `R=6..25 mm` ở `0.8..1.2 mm` (cả `sharp0` & `blur1`) đều `< 0.08` mà vẫn giữ đoạn 3 răng `1.0 mm` pass an toàn.
2. **P1-2 (`ivn/reg_auto.py:988-997, 548-567` — `compute_shot352` gãy bất biến `SE(3)` & thuần `SO(3)` trên mặt vát phẳng của scanbody):** `_shot_disambiguate_axis` (`if w_abs > 0.0 and abs(w_sum) > 1e-9 * w_abs:`) và `_orient_axis_invariant_status` không có sàn thang theo `rad`. Trên mặt vát phẳng bất đối xứng của scanbody kín (`x=1.7`, `r=1.2 mm`): tư thế gốc `q@vz == 0` exact → `NaN` (`28/49` hữu hạn), nhưng sau `SE(3) 1000 mm` sai số làm tròn `~1e-13` bị nhận thành `ok_z=True` với dấu `±1` ngẫu nhiên → nhảy lên **`49/49` hữu hạn**, sai lệch giữa các pose **`max |Δ desc| = 0.3563`**, **`|Δ LRF| = 2.0000`**. Thậm chí ở thuần `SO(3)` (`||t||=0`), mặt vát phẳng vẫn nhảy `0/9` → `2/9` hữu hạn với **`max |Δ desc| = 0.2791`**.
   - *Khắc phục:* thêm sàn độ lớn hình chiếu theo `rad` (và kiểm trị riêng nhỏ nhất / độ phẳng cục bộ) để lân cận phẳng luôn trả `NaN` nhất quán dưới mọi `SE(3)`.
3. **P1-3 (`ivn/reg_auto.py:1226-1230, 641-658` — `compute_shot352` chấp nhận trục đơn chưa khử dấu từ `_frame_from_tensor` ở nhánh suy biến `deg01`/`deg12`):** `_frame_from_tensor` trả `resolved=True, sym_k=None` khi `ok_2d=True` bất kể `e2_or=False` (`deg01`, `L642/649`) hay `e0_or=False` (`deg12`, `L651/658`), làm `compute_shot352` dùng trực tiếp dấu ngẫu nhiên của `eigh`.
   - *Repro (`12` xoay `SO(3)`):* `deg01` (phẳng bất đối xứng 2D `eig2==eig1, eig0==0`) → `12/12` hữu hạn, `vz` lật dấu ngẫu nhiên, **`max |Δ desc| = 0.3476`**; `deg12` (đối xứng `x↔-x`, `eig1==eig0`, bất đối xứng `y-z`) → `12/12` hữu hạn, `vx` lật dấu ngẫu nhiên, **`max |Δ desc| = 0.2537`**, `|Δ LRF| = 2.0`.

## 2. Ghi nhận `P2` (`3 P2` — nên vá cùng đợt)

- **P2-1 (`reg_auto.py:1069,1093,1105,1131,1475`; `reg_step.py:185,223,234`):** Đầu vào `10**400` làm rò `OverflowError` thô ở `compute_shot352`, `_scanbody_seed` (cũng ép `bool True→1.0` & `"2.0"→2.0` vượt cổng `bool`!) và `load_bite_preset`; `keypoint_indices=[[0],[1,2]]` rò `ValueError`; `faces` lỗi ném `RegistrationError` thay vì `AutoRegError`.
- **P2-2 (`ivn/reg_p2v.py:246-254`):** Tại `sp=0.8 mm`, `4.0*(1.5/0.8)+0.5 == 8.0` đúng ngưỡng nhảy nửa cửa sổ `gaussian_filter` (`7↔8` tap) gây lệch `SE(3)` **`1.81e-06`** (`> 1e-13`). Ngoài ra (tồn sẵn từ `V2-66`): mặt cầu dị hướng 3 trục `(0.2, 0.6, 1.2) mm, R=4..6 mm` vẫn lọt `0.088..0.146` (giảm từ `0.148..0.225` ở `V2-66`) do kẹp `sigma_vox` độc lập từng trục tạo làm mờ vật lý bất đẳng hướng.
- **P2-3 (`reg_panel.py:372-389`):** `_show_bite_preview._spawn` tạo `tf` trước `model_node_from_mesh_lps`; nếu tạo model lỗi sẽ rò node `tf` chưa đăng ký vào `_bite_preview_nodes`.

## 3. Hạng mục đạt kiểm định, Pytest, `PythonSlicer 3.9.10` & Cổng tĩnh

- **Đạt sạch:** (a) `_scanbody_seed` lọc sạch hàng `NaN` (cả nội tại lẫn precomputed, fail-closed `UNKNOWN` khi `<3` hữu hạn) và khôi phục pose scanbody `SE(3) 1000 mm` (`normal` & `inverted winding`) sai số **`0.000000 mm`** (`< 0.05 mm`); (b) `V2-57 R-1` (mảnh `28%` ~4/14 răng trên `real_lower`) vẫn **`UNKNOWN`**; (c) `V2-62` auto-reg vẫn **`ESTIMATED / draft_ai`** trên `real_lower` (`rms=0.355 mm, cov=0.710`) & `real_upper` (`rms=0.363 mm, cov=0.743`); (d) `bite_bsr_observed.json` khớp BSR trên đĩa (`R-09`/`R-12`/`R_B_verification`), `load_bite_preset` chặn thiếu/thừa/bool/NaN/Inf/trùng khóa; (e) `extract_mrml_mesh_lps` VTK thật roundtrip **`0.000e+00`** (`real_lower` `234k` đỉnh, `real_upper` `174k` đỉnh), `external_bite_scan_qc` đạt **`0.0000 mm`** ở cả `maxilla` & `mandible`, `RegistrationPanel` chạy sạch trên stub `qt` `PythonSlicer`, **`ReviewGraph` bất biến 100%**, chặn chọn lại preview, **`0` observer / `0` node rò** sau `dispose()`.
- **Pytest đích (`resource_guard`, `-q -n 1`, đủ 8 tệp):** `301 passed, 1 skipped, 0 failed in 141.42s`.
- **`PythonSlicer 3.9.10` (`real_lower`/`real_upper`):** `SHOT352 SE(3) 1000 mm err = 5.48e-14 / 6.98e-14`, `min_det = 1.000000`; `reg_p2v obs_ratio = 0.4697 / 0.4895` (`SE(3) diff <= 3.50e-15`).
- **Cổng tĩnh:** `AST_39_OK 5`; `check_portability.py` → `0 violations`; `check_windows_readiness.py` → `266 files, 0 findings`; `check_wp_gate.py --wp V2-70 --base main` → `OK`; `git diff --check` sạch.
- **Mức kiểm chứng:** synthetic + probe đối kháng độc lập (`.venv`) + `PythonSlicer 3.9.10` headless trên `real_lower`/`real_upper` (macOS, không GUI); chưa kiểm live Slicer GUI/Windows hay nghiệm thu lâm sàng.
