# A4-03F DONE — Fix 2 hardening bugs in ivn/geom/geometry.py (Neon / inherit)
- Nhánh: `wp/A4-03F` (từ `main@5b9dcbb`) | Chỉ sửa: `ivn/geom/geometry.py` (+23/-6), `tests/hardening/test_planner_hardening.py` (-15), thêm file DONE này.
- `ivn/geom/geometry.py` (`clearance_to_structure`, L1011, L1049–L1050): xác thực `budget = _validate_non_negative_float(error_budget_mm, "error_budget_mm")` (chặn `bool`/`np.bool_`/`ndarray`/`str`/`None`/`NaN`/`Inf`/`<0` → `GeometryError`), dùng `budget` cho `error_budget_mm` và `value_after_budget_mm`.
- `ivn/geom/geometry.py` (`width_profile`, L1118–L1120, L1131, L1137–L1155, L1165): chặn điểm trục `c_ijk` ngoài FOV/không hữu hạn bằng `GeometryError` (đồng bộ `bone_wall_profile`), dùng `inb` theo `_FOV_INDEX_EPS`, và thêm `not bool(inb[lo - 1]) or not bool(inb[hi + 1])` để fail-closed khi xương chạm biên FOV.
- Gỡ đúng 2 decorator `@pytest.mark.xfail(strict=True)` trong `tests/hardening/test_planner_hardening.py`: `test_fov_boundary_bone_clipped_at_fov_edge_width_profile_fail_closed_bug` & `test_fuzz_clearance_to_structure_unvalidated_error_budget_bug` (giữ nguyên 4 xfail của `A5-06F` và 0 sửa thân test).
- Đáp án giải tích vs đo được (synthetic): R46 clearance `4.75 mm` (đạt ≤0.4 mm), ridge width `4.0→7.0 mm` (đạt ≤0.35 mm, khớp `bone_wall_profile` ≤1e-3 mm), khối biên FOV `i=0`/`i=19` & oblique flush-face fail-closed / đúng `12.0 mm` (±0.1 mm), mọi test `tests/geom/` trùng kết quả cũ.
- Geom + hardening: `PYTHONPATH=. .venv/bin/python -m pytest -v tests/hardening/test_planner_hardening.py tests/geom/` → `266 passed, 4 xfailed in 39.76s`.
- Real Py3.9: `PYTHONPATH=. .venv/bin/python scripts/test_py39.py -- -q tests/hardening/test_planner_hardening.py tests/geom/` (3.9.6 / numpy 1.26.4 / pydicom 2.4.4) → `266 passed, 4 xfailed in 175.30s (0:02:55)`.
- Portability & AST: `scripts/check_portability.py ivn/geom/geometry.py` → `OK: 0 portability violations found.`; Py3.9 `ast.parse(..., feature_version=(3, 9))` OK.
- Full pytest: `PYTHONPATH=. .venv/bin/python -m pytest -q` → `1614 passed, 11 xfailed in 1169.60s (0:19:29)`; `slicer/ImplantVN/tests` → `82 passed in 12.00s` (tổng 1696 passed, 0 failed).
- Mức kiểm chứng: `synthetic/unit + real Py3.9 on Mac` (chưa chạy Windows/ca thật) | Model: `Neon / inherit`.
TIẾP: Claude review từng dòng & merge wp/A4-03F.
