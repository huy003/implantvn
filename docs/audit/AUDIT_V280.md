VERDICT: FAIL

# AUDIT-V280 · Kiểm định đối kháng độc lập `V2-80` (`4d68d63..367bef1`)

**`0 P0 · 1 P1 · 2 P2 · 3 P3` — chặn merge cho tới khi đóng `P1-1` (khuyến nghị vá kèm `P2-1`, `P2-2`).** `Gemini 4 Neon Extra` kiểm độc lập trên worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V280` (`team/AUDIT-V280 @ 367bef1`); không sửa mã nguồn/test, không mở Slicer GUI, không merge/push; mọi lệnh Python/`PythonSlicer` bọc qua `resource_guard.py --kind python --wait`.

## 1. Phạm vi & tích hợp (PASS)
- `git diff 4d68d63..HEAD --stat`: đúng **7 tệp** (`bridge.py`, `guide_window.py`, `multi_implant.py`, `print_model.py`, `sinus.py`, `test_v2_80_wave11_cad_geometry_p2_hardening.py`, `V2-80_DONE.md`, `+2805/-309`); `0` chạm `tests/contracts/`, `0` chạm `slicer/`, `git grep -niI CephVN -- ivn/ slicer/ scripts/` → **`0`**.
- `git merge-tree --write-tree main HEAD` (`main @ 9db8ba1`): exit `0` (`d981e5479b39059bb5768ba640cfe94d23687521`), `0` xung đột. `ivn.__file__` ở cả `.venv` (Py `3.14.6`) và `PythonSlicer` (`3.9.10`) trỏ đúng `AUDIT-V280/ivn/__init__.py`.

## 2. Phát hiện đối kháng (Repro đã xác minh)
- **P1-1 (`ivn/sinus.py:2312` — lỗ hổng fail-open K11h mặc định trong `sinus_lift_dome`):** API mới `sinus_lift_dome` khai báo docstring *"above certified bone"* nhưng đặt mặc định **`require_certified_rbh: bool = False`** thay vì `True`.
  - **Repro:** Trên khối xoang đóng hợp lệ có `RBH = UNKNOWN` (ô hỗn hợp mào theo K11h, ví dụ chính phantom của `test_v2_80` hoặc bản phẳng `z∈[4,10]` tại `site=(0.25,0.25,4.0)`), gọi `sinus.sinus_lift_dome(bone_lm, air_lm, vol, site_lps=..., axis_lps=(0,0,1), elevation_height_mm=4.0, lift_radius_mm=3.5, error_budget_mm=0.5)` (tham số mặc định) **KHÔNG ném `SinusError`** mà trả `SinusLiftDomeResult(planned_volume_mm3=77.00, rbh_lower_bound_mm=None, rbh_status='UNKNOWN')`. (Truyền tường minh `require_certified_rbh=True` thì chặn đúng `SinusError`; `truncated_sinus` kể cả kênh khí hẹp S-2 & `real_upper` chặn `100%`.)
  - **Sửa:** Đổi mặc định sang `require_certified_rbh: bool = True` và bỏ `replace` giả lập `CERTIFIED` khi không cần thiết trong `test_v2_80`.
- **P2-1 (`ivn/sinus.py:2674-2677`):** Khi `rbh_result=None`, `sinus_readiness_metrics(..., dome_result=...)` gán thẳng `str(dome_result.rbh_status)`, `dome_result.rbh_lower_bound_mm`, `float(dome_result.rbh_display_mm)` mà không kiểm enum/hữu hạn: `replace(dome0, rbh_status='PATIENT_NguyenVanA_0912345678')` rò chuỗi tự do vào `as_dict()['rbh_status']`; `replace(dome0, rbh_lower_bound_mm=nan, rbh_display_mm=inf)` rò `nan/inf`. (Đường gọi chuẩn với `vol.series_uid='PATIENT_NguyenVanA_0912345678'` sạch **`0` rò PHI**.)
- **P2-2 (`ivn/guide_window.py:540`):** `_opening_profile` viết `if tolerance != 0 else 0.0` trước `_pos`, nên `tolerance=False` và `np.bool_(False)` lọt qua thành `tol=0.0` thay vì ném `GuideWindowError`.
- **P3 (3 mục):** (1) `guide_window.py:517-527`: tam giác chạm đúng `z=±(depth+_APERTURE_Z_EPS_MM)` phát sinh 1 tam giác diện tích `0` `(V0,V0,V0)`; (2) `multi_implant.py:868`: nhận lưới tự giao/trùng đỉnh chưa hàn (lưới STL kín chưa hàn có `is_closed=False`, bỏ qua kiểm winding; `bridge.py` chặn sạch); (3) `V2-80_DONE.md:8` ghi nhầm tên `apply_guide_windows` (thực tế: `_clip_aperture_z`, `_opening_profile`, `build_guide_with_windows`, `check_drill_stop`).

## 3. Kết quả 4 cụm hình học CAD (phần đạt chuẩn)
- **Cụm 1 (`multi_implant.py` & `bridge.py`):** `6` lưới xiên/xoay + hoán vị + `SE(3) 1000 mm` (`10` pose): `multi_implant` lệch `min_clearance_mm` **`0.0` (hoán vị) / `1.132e-13` mm (`SE(3)`)**; `bridge` lệch **`0.0` / `3.564e-14` mm** (đều `<= 1e-12`). Bao kín 2 chiều (implant trong lưới, lưới trong implant, sleeve trong lưới, tam giác khổng lồ xuyên tâm lệch `_BARY4` `7.16 mm`): bắt `0.0` va chạm `100%`. Tiêm lỗi ở vị trí cuối `5/6` (rỗng/`NaN`/`Inf`/`bool`/suy biến/non-manifold/đảo hướng/OOB): `18/18` `multi_implant` & `24/24` `bridge` fail-closed.
- **Cụm 2 (`guide_window.py`):** Biên `z=±(depth±{0,1e-15,1e-14,1e-12,1e-9})` × `10` pose `SE(3) 1000 mm`: đáy túi mù **`0/180` lật**, mép hở **`0/180` lật**, `straddler` `8` pose PASS, `check_drill_stop` chặn `NaN`/`bool`, `0` `RuntimeWarning`, `Euler` & `SI=0` giữ nguyên.
- **Cụm 3 (`print_model.py`):** `SE(3) 1000 mm` trên nắp phẳng (`8` pose) & vòm cong (`6` pose): `Euler=2`, `SI=0`, lệch `vol <= 6.821e-13` (`rel 8.27e-16`), `min_wall <= 8.327e-14`, `drain = 0.0` (`<= 1e-12`, không hồi quy `V2-53`); `9/9` biên hở/non-manifold/suy biến/tự giao fail-closed.
- **Cụm 4 (`sinus.py` + `PythonSlicer 3.9.10` ca mẫu):** `SE(3) 1000 mm` (`6` pose): `rbh_diff=1.78e-15`, `dome_rel=0.0`, `0` `RuntimeWarning`, `0` rò PHI từ `series_uid`. `PythonSlicer 3.9.10`: `real_lower` (`SINUS_ABSENT`, `bone_vox=4545112`) & `real_upper` (`SINUS_FOV_TRUNCATED`, `bone_vox=2992577`, `sinus_vox=14387`, `faces=1`, `sinus_lift_dome` fail-closed `100%`).

## 4. Pytest đích & 4 cổng tĩnh (đều PASS)
- Pytest (`-q -n 1`, qua `resource_guard.py`): `test_v2_80` + `v2_52/56/42/69` + `test_multi_implant` + `test_guide_window` + `test_sinus*` → **`266 passed, 2 warnings in 391.25s`**; `test_v2_53` chọn lọc (`p1_min_wall|p3_deep|p3_near|p3r_cn`) → **`8 passed in 72.82s`**.
- Cổng tĩnh: `AST_39_OK 6` (`PythonSlicer 3.9.10`), `check_portability.py` (`0` vi phạm), `check_windows_readiness.py ivn slicer scripts` (`266` tệp, `0` phát hiện), `check_wp_gate.py --wp V2-80 --base main` (`OK`).
- **Mức kiểm chứng:** Synthetic + `2` ca `real_lower`/`real_upper` (macOS `.venv` & headless `PythonSlicer 3.9.10`); chưa kiểm Slicer GUI, máy trạm Windows thật hay lâm sàng.
