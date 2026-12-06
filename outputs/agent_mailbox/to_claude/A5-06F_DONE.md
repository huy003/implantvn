# A5-06F_DONE — Vá 4 lỗi hardening adapter/planner + bỏ làm tròn R1
- **Nhánh:** `wp/A5-06F` (đã merge `main` @ `f403a24`; `Hydrogen / flash`).
- **File đã sửa:** `ivn/decision/adapter.py`, `ivn/planner.py`, `tests/hardening/test_planner_hardening.py`, `tests/test_planner.py`, `tests/contracts/test_de03_adapter.py`.
- **`adapter.py`:** `_require_metric_names` từ chối trùng -> `AdapterError`; `_estimate_unapproved_cost` trả `(None, None)` khi `items_by_catalog_ref` khác rỗng và `catalog_ref` là `None` hoặc không có trong map.
- **`planner.py`:** `target_bone` rỗng (all-False `LabelMap` / all-zero numeric) -> `None` + ghi `provenance["augmentation_scenarios"][key]` (`fail_closed_reason="target_bone_empty"`, `reason`); dtype lạ (`complex`/`object`/`void`) qua `planned_augmentation` -> `GeometryError`; bỏ `round(..., 6)` góc/offset, dùng `angle_deg` + `math.dist`.
- **Gỡ 4 xfail A5-06F (`tests/hardening/test_planner_hardening.py`):** `test_adapter_unmapped_catalog_ref_cost_fail_closed_bug`, `test_fuzz_adapter_duplicate_metric_names_fail_closed_bug`, `test_fuzz_planner_empty_target_bone_gbr_fail_closed_bug`, `test_equivalence_planner_round6_vs_adapter_unrounded_angle_breaks_decide_parity_bug`.
- **sửa contract theo A5-06F_ANSWER:** `tests/contracts/test_de03_adapter.py:854` -> `metric_names=tuple(dict.fromkeys(canal_metrics + width_metrics))`.
- **Test (`tests/test_planner.py`):** sửa `1557-1566`, `1591-1595` (`pytest.approx(..., abs=1e-6)`); thêm `test_empty_target_bone_fails_closed_with_provenance_reason` (`1759-1798`) và `test_non_numeric_target_bone_dtypes_raise_geometry_error` (`1801-1834`).
- **Portability & AST Py3.9:** `scripts/check_portability.py ivn/decision/adapter.py ivn/planner.py` -> `OK: 0 portability violations found.`; `ast.parse(..., feature_version=(3,9))` -> `AST_PY39_OK`.
- **Targeted (hardening+contracts+planner+equiv+e2e+demo):** `188 passed in 93.94s (0:01:33)`.
- **Real Python 3.9 (`scripts/test_py39.py`):** Python 3.9.6 + numpy 1.26.4 + pydicom 2.4.4 -> `176 passed in 227.20s (0:03:47)`.
- **Full `pytest -q`:** `1663 passed in 751.71s (0:12:31)` (`0 failed, 0 xfailed`).
- **Slicer tests (`pytest -q slicer/ImplantVN/tests`):** `82 passed in 6.61s`.
- **Mức kiểm chứng:** `synthetic/unit + real Py3.9 on Mac` (chưa chạy trên máy trạm Windows / ca thật).
TIẾP: Neon kiểm lại A5-06FR.
