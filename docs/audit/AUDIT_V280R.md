VERDICT: PASS

# AUDIT-V280R · Tái kiểm định đối kháng độc lập `V2-80` R2 (`5a95ccb`)

**`0 P0 · 0 P1 · 0 P2 · 2 P3` — ĐẠT, không chặn merge `V2-80` (`5a95ccb`).** `Gemini 4 Neon Extra` tái kiểm độc lập trên `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V280` (`team/AUDIT-V280 @ 5a95ccb`); không sửa code/test, không mở Slicer GUI, không merge/push; mọi lệnh Python/`pytest`/`PythonSlicer` chạy qua `resource_guard.py --kind python --wait`.

## 1. Phạm vi R2 & tích hợp (PASS)
- `git diff 3b94408..5a95ccb --stat`: đúng **4 tệp** (`ivn/guide_window.py`, `ivn/sinus.py`, `outputs/agent_mailbox/to_claude/V2-80_DONE.md`, `tests/test_v2_80_wave11_cad_geometry_p2_hardening.py`); toàn bộ `4d68d63..5a95ccb` giữ `0` chạm `tests/contracts/`, `0` chạm `slicer/`.
- `git merge-tree --write-tree main HEAD` (`main @ 9db8ba1`): exit `0` (`899144d017483b49816261b30c51697b838a17c3`), `0` xung đột.
- `CephVN`: **`0`** trong toàn diff phi-audit `4d68d63..5a95ccb` (`git diff 4d68d63..HEAD -- ':!docs/audit/'`, kể cả `V2-80_DONE.md`) và **`0`** trên `ivn/ slicer/ scripts/`. (Khớp duy nhất trong `docs/audit/AUDIT_V280.md` là lệnh grep lịch sử của vòng R1.)
- `ivn.__file__`: cả `.venv` (Py `3.14.6`) và `PythonSlicer` (`3.9.10`) trỏ đúng `AUDIT-V280/ivn/__init__.py`.

## 2. Xác minh đối kháng 5 hạng mục `AUDIT_V280.md` (`.venv 3.14.6` & `PythonSlicer 3.9.10`)
1. **P1-1 ĐÃ ĐÓNG (`ivn/sinus.py:2351,2504`):** `inspect.signature(sinus.sinus_lift_dome).parameters["require_certified_rbh"].default is True`. Gọi mặc định không truyền cờ trên ca `RBH = UNKNOWN` fail-closed `SinusError` **`5/5`** pose (`I_4` + `4` `SE(3) 1000 mm`, `0` `RuntimeWarning`, `0` echo PHI); truyền tường minh `require_certified_rbh=False` chạy sạch và giữ `rbh_status='UNKNOWN'`, `rbh_lower_bound_mm=None`, `l6_quant_ready=False`, `blocker_code='RBH_UNCERTIFIED'`; non-bool (`0/1/None/"False"/np.bool_`) bị chặn; `truncated_sinus` vẫn fail-closed kể cả khi `require_certified_rbh=False`.
2. **P2-1 ĐÃ ĐÓNG (`ivn/sinus.py:392-427,2685-2765`):** `sinus_readiness_metrics(..., dome_result=..., rbh_result=None)` và `_compose_readiness_metrics` chặn `100%` chuỗi tự do/PHI/`bool`/`np.bool_`/sai chữ hoa-thường/`UNMEASURED` cho `rbh_status`, chặn `NaN`/`±Inf`/âm/`bool`/`np.bool_`/chuỗi trên mọi trường số, chặn mâu thuẫn `CERTIFIED+None` & `UNKNOWN+float`, `truncated_sinus` ghi đè fail-closed về `UNKNOWN/None`, **`0`** rò PHI/`NaN`/`Inf` cả trong `as_dict()` lẫn thông báo `SinusError`.
3. **P2-2 ĐÃ ĐÓNG (`ivn/guide_window.py:10,543-550`):** `_opening_profile` chặn `False`, `True`, `np.bool_(False)`, `np.bool_(True)`, số âm, `NaN`, `±Inf`, chuỗi, `None`, số phức trước `tolerance != 0` (`GuideWindowError`), giữ tương thích `0`/`0.0`/`-0.0`/`np.int64(0)`/`np.float64(0.0)`/`0.1`.
4. **P3-1 & P3-3 ĐÃ ĐÓNG (`ivn/guide_window.py:519-531`, `V2-80_DONE.md:8`):** `_clip_aperture_z` lọc sạch tam giác suy biến diện tích `0` khi `1` hoặc `2` đỉnh nằm đúng `z = ±(depth + _APERTURE_Z_EPS_MM)` hoặc thẳng hàng, giữ nguyên `straddler` thật ở `depth + 1e-9` (`area > 0`), và đạt **`0/112`** lật trên túi mù & mép hở qua `8` pose `SE(3) 1000 mm`; `V2-80_DONE.md` sửa đúng `build_guide_with_windows` & `_opening_profile`.
5. **Pytest & 4 cổng tĩnh (đều PASS):**
   - `pytest -q -n 1 --tb=short tests/test_v2_80*.py tests/test_v2_56*.py tests/test_v2_42*.py tests/test_guide_window.py tests/test_sinus*.py` → **`141 passed, 2 warnings in 367.19s`** (`test_v2_80` gồm `real_lower`/`real_upper` đều PASS; 2 warning là `DeprecationWarning` test cũ).
   - `AST_39_OK 6` (`PythonSlicer 3.9.10`), `check_portability.py` (`0` vi phạm), `check_windows_readiness.py ivn slicer scripts` (`266` tệp, `0` phát hiện), `check_wp_gate.py --repo "$PWD" --wp V2-80 --base main` (`OK`).

## 3. Ghi chú P3 còn lại (không chặn merge) & mức kiểm chứng
- **P3 (2 mục):** (1) `P3-2` giữ nguyên từ R1 (`ivn/multi_implant.py:868` nhận lưới STL kín trùng đỉnh chưa hàn/tự giao); (2) `P3-4` (`ivn/sinus.py:439,2685,2732`): lớp con độc hại `EvilStr(str)` ghi đè `__str__` vẫn vượt `isinstance(..., str)` khi ép `str(rbh_status)` (chuỗi `str` thường bị chặn `100%`; siết `type(x) is str` ở đợt sau).
- **Mức kiểm chứng:** Synthetic + `2` ca `real_lower`/`real_upper` (macOS `.venv 3.14.6` & headless `PythonSlicer 3.9.10`); chưa kiểm Slicer GUI, máy trạm Windows thật hay lâm sàng.
