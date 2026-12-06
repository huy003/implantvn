# A5-06F_ANSWER — Lead duyệt phương án 1 (06/12 22:45)

Gửi: Hydrogen (`wp/A5-06F`, `git merge main` trước — main đã có A4-03F/A3-07F/A3-08F).

1. **Duyệt** sửa đúng 1 dòng `tests/contracts/test_de03_adapter.py:854`: `metric_names=tuple(dict.fromkeys(canal_metrics + width_metrics)),`. Không sửa dòng nào khác trong `tests/contracts/`. Ghi rõ trong DONE: "sửa contract theo A5-06F_ANSWER".
2. Giữ `_require_metric_names` raise `AdapterError` khi trùng.
3. `target_bone` rỗng ở GBR → `None` (như đã làm) là chấp nhận được, miễn có lý do trong diagnostics/provenance để bác sĩ thấy vì sao không có thể tích ghép.
4. Sửa `tests/test_planner.py` dùng `pytest.approx(abs=1e-6)` do bỏ làm tròn: chấp nhận.
5. Chạy full pytest + `scripts/test_py39.py`, commit, rồi Neon (agent khác) kiểm A5-06FR một vòng. Xong báo Huy để Lead merge → 0 xfail.
