# I002 DONE — WP-01b (`ivn/mesh_qc.py`)
- Branch: `wp/01b` (tách từ `main`, chưa merge). Mức kiểm chứng: **synthetic / phantom giải tích** (chưa chạy IOS/bite thật).
- Đã sửa: `ivn/mesh_qc.py`, `tests/test_mesh_qc_extra.py`, gỡ 1 dòng `xfail` ở `tests/contracts/test_wp01b_mesh_qc.py`, `docs/metrics.csv`, `docs/BOARD.md`, `docs/handoff/20261204-1555-gemini-to-claude-wp01b.md`.
- Thuần `numpy` (không thêm dependency); `MIN_ARCH_EXTENT_MM=15.0`/`MAX_ARCH_EXTENT_MM=200.0` đánh dấu `THAM_SO_MO`, không tự sửa đơn vị; đếm mặt suy biến (trùng đỉnh + diện tích ≤ 1e-12 mm²), cạnh non-manifold (>2 mặt phân biệt), `bbox_mm` JSON-safe.
- Đối chiếu giải tích: hộp kín 50×30×12 mm (0/0/ok), lưới mở 40×30 mm (0/0/ok), T-junction (1 non-manifold), double-fin (2 non-manifold), trùng đỉnh (1 degenerate, 0 non-manifold) — sai lệch 0.
- Lệnh kiểm lại:
```bash
git checkout wp/01b && .venv/bin/python -m pytest -q
```
- Kết quả: `31 passed, 10 xfailed` (0 xfail còn lại cho WP-01b; 8/8 test WP-01b pass).
- Chi tiết & điểm cần review: `docs/handoff/20261204-1555-gemini-to-claude-wp01b.md`.
TIẾP: Astra (dự phòng: cc) thực hiện I002R kiểm tra `wp/01b`.
