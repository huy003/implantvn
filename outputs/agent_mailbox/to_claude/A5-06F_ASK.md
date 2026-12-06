# A5-06F_ASK — Xung đột hợp đồng trùng metric_names ở test_de03_adapter.py:854
- **Nhánh / commit WIP:** wp/A5-06F @ 4c7dcb0 (Hydrogen / flash).
- **Đã xong (4/4 lỗi):** `adapter.py` (`_require_metric_names` từ chối trùng -> `AdapterError`; `_estimate_unapproved_cost` trả `(None, None)` khi `catalog_ref` là `None`/thiếu trong `items_by_catalog_ref`); `planner.py` (`target_bone` rỗng -> `None`; bỏ `round(..., 6)` góc/offset, dùng `angle_deg` + `math.dist`).
- **Test đã cập nhật:** Gỡ đúng 4 xfail A5-06F trong `tests/hardening/test_planner_hardening.py` (giữ nguyên 2 xfail A4-03F); sửa `tests/test_planner.py:1556-1565,1583` dùng `pytest.approx(..., abs=1e-6)` cho R1.
- **Portability & AST Py3.9:** `check_portability.py` -> 0 violations; `ast.parse(..., feature_version=(3,9))` -> `AST_PY39_OK`.
- **Xung đột duy nhất:** `tests/contracts/test_de03_adapter.py:799-800` đều kết thúc bằng `"in_catalog"`, và dòng 854 (sub-test 3c Out-of-FOV) truyền `metric_names=canal_metrics + width_metrics` (trùng `"in_catalog"`) nên bị `_require_metric_names` chặn với `AdapterError`.
- **Full pytest -q:** `FAILED tests/contracts/test_de03_adapter.py::test_fail_closed_none_on_empty_out_of_fov_mismatched_affine_and_bare_ndarray`
- **Dòng cuối pytest -q:** `1 failed, 1615 passed, 9 xfailed in 1161.93s (0:19:21)`
- **Đề xuất Phương án 1 (Khuyến nghị):** Lead cho phép sửa 1 dòng tại `tests/contracts/test_de03_adapter.py:854` thành `tuple(dict.fromkeys(canal_metrics + width_metrics))`, giữ nguyên fail-closed `AdapterError` khi trùng `metric_names`.
- **Phương án 2:** Giữ nguyên `tests/contracts/test_de03_adapter.py:854` và Lead điều chỉnh lại spec lỗi 1 (`_require_metric_names`).
TIẾP: Chờ Lead duyệt sửa 1 dòng test_de03_adapter.py:854 để hoàn tất A5-06F + cross-review A5-06FR.
