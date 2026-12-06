# A5-05H DONE — Hardening planner + adapter + decide (Neon / inherit)
- Nhánh: `wp/A5-05H` | Chỉ thêm: `tests/hardening/test_planner_hardening.py` (120 test / 47 hàm, 8 trục đối kháng), `outputs/agent_mailbox/to_claude/A5-05H_DONE.md` (0 sửa `ivn/`/`scripts/`/`slicer/`/`tests/contracts/`).
- Standalone: `pytest -v --durations=10 tests/hardening/test_planner_hardening.py` → `114 passed, 6 xfailed in 11.51s` (< 90s); portability: `0 violations`, Py3.9 AST OK.
- Real Py3.9: `scripts/test_py39.py -- -q tests/hardening/test_planner_hardening.py` (3.9.6 / numpy 1.26.4 / pydicom 2.4.4) → `114 passed, 6 xfailed in 51.59s`.
- Full pytest: `PYTHONPATH=. python -m pytest -q` → `1472 passed, 6 xfailed in 619.71s (0:10:19)` (0 regression).
- **6 lỗi `BUG:` phát hiện (đánh dấu `@pytest.mark.xfail(strict=True)`, không sửa `ivn/`):**
  1. `ivn/geom/geometry.py:width_profile` thiếu kiểm biên FOV `inb[lo-1]`/`inb[hi+1]` (khác `bone_wall_profile`) → adapter trả bề rộng cắt thay vì `None`.
  2. `ivn/geom/geometry.py:clearance_to_structure` không kiểm `error_budget_mm` → nhận `bool`/`np.bool_`/`NaN`/`Inf`/âm (âm làm phình effective clearance).
  3. `ivn/decision/adapter.py:_require_metric_names` không chặn trùng `metric_names` → im lặng bỏ trùng thay vì raise `AdapterError`.
  4. `ivn/decision/adapter.py:_estimate_unapproved_cost` bỏ sót giá trụ khi `items_by_catalog_ref` khác rỗng nhưng `catalog_ref` không khớp/`None` → trả tổng thiếu thay vì `None` (lệch planner).
  5. `ivn/planner.py:plan_with_diagnostics` nhận `target_bone` rỗng (all-False) ở GBR → trả `planned_graft_volume_mm3=0.0` thay vì `None`/`PlannerError` (lệch adapter).
  6. `ivn/planner.py` làm tròn `round(..., 6)` cho `prosthetic_angle_deg`/`platform_offset_mm` còn `adapter` giữ nguyên → lệch `decide()` tại góc biên (`17.0°`) và 1-ULP Py3.9.
- Mức kiểm chứng: `synthetic/unit + real Py3.9 on Mac` (chưa chạy Windows/ca thật) | Model: `Neon / inherit`.
TIẾP: Claude review & merge wp/A5-05H.
