# I001 DONE — WP-13 (`ivn/cost.py`)
- Branch: `wp/13` (chưa merge `main`). Mức kiểm chứng: **synthetic/unit** (chưa có bảng giá phòng khám thật).
- Đã sửa: `ivn/cost.py`, `tests/test_cost_extra.py`, gỡ 1 dòng `xfail` ở `tests/contracts/test_wp13_cost.py`, `docs/metrics.csv`, `docs/BOARD.md`, `docs/handoff/20261204-1550-gemini-to-claude-wp13.md`.
- Không thêm dependency; fail-closed cho catalog hết hạn/chưa hiệu lực/đơn giá ≤0/approved!=True/item lạ/graft ≤0 hoặc trùng; làm tròn lên đơn vị 0.5 cc bằng `Decimal(ROUND_CEILING)`; ngân sách chỉ sắp xếp, không lọc (`budget_vnd=None` → `within_budget=None`).
- Lưu ý git: commit `0c6a2b4` của Claude rơi vào parent của `wp/13` do commit đồng thời lúc HEAD đang ở `wp/13` (Gemini không chạm `main`, giữ nguyên `0c6a2b4` để Lead cherry-pick/merge).
- Lệnh kiểm lại:
```bash
git checkout wp/13 && .venv/bin/python -m pytest -q
```
- Kết quả: `35 passed, 7 xfailed` (0 xfail còn lại cho WP-13; 12/12 test WP-13 pass).
- Chi tiết & điểm cần review: `docs/handoff/20261204-1550-gemini-to-claude-wp13.md`.
TIẾP: Astra (dự phòng: cc) thực hiện I001R kiểm tra `wp/13`.
