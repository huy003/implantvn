# A6-01b DONE — Implement ivn/sinus_lift.py (pass contract A6-01 + sửa đủ A6-01bR)
- Branch: `wp/A6-01b` | Model/Role: `Neon / inherit` | Verification: `synthetic/unit` (chưa chạy Windows/ca thật)
- Files: `ivn/sinus_lift.py`, `tests/test_sinus_lift_extra.py` (23 extra tests), `tests/contracts/test_wp11b_sinus_lift.py` (chỉ gỡ xfail), `outputs/agent_mailbox/to_claude/A6-01b_DONE.md`
- Sửa A6-01bR: chặn nhảy qua sàn thủng/niêm mạc lên kệ xương (`in_sinus[k_lo:b_start]` + `max_up_gap`) và kiểm `b_start` cho cả nhánh `in_bone[m_idx]`/walk-down; tính `w_floor_min`/`w_top_max` phủ toàn bộ `active_mask`; trả `"extend"` khi `ws_ring` cắt thiếu FOV; thêm 7 test hồi quy.
| Trường hợp synthetic (CBCT_LPS) | V giải tích (mm³) | V đo được (mm³) | Sai số V | RBH GT / đo (mm) | Ghi chú |
|---|---|---|---|---|---|
| 0° `cylinder` (R=4, H=5; m=0/4/flip) | 251.327 | 252.245 | +0.37% | 5.000 / 4.800 | mucosa4 Dice=1.0000 |
| 0° `dome` (R=4, H=5; m=0/4/flip) | 125.664 | 125.257 | -0.32% | 5.000 / 4.800 | mucosa4 Dice=1.0000 |
| 15° `cylinder` / `dome` (R=2.5, H=4) | 78.540 / 39.270 | 77.896 / 39.111 | -0.82% / -0.40% | 5.273 / 4.982 | 0 overlap xương |
| 600³ `dome` (R=4, H=5, `tracemalloc`) | 125.664 | 125.634 | -0.02% | 5.000 / 5.100 | peak 4.08 MiB (<100) |
- Lệnh kiểm: `PYTHONPATH=. ../../implantvn/.venv/bin/python -m pytest -q tests/contracts/test_wp11b_sinus_lift.py tests/test_sinus_lift_extra.py` · `pytest -q` · `scripts/check_portability.py ivn/sinus_lift.py`
- Pytest (A6-01b): `41 passed in 19.09s` (0 xfailed) | Full suite: `1178 passed, 8 xfailed in 314.59s (0:05:14)` (chỉ còn 8 xfail `test_de03_adapter.py`)
- Portability & Py3.9 AST: `OK: 0 portability violations found.`; Py3.9 AST OK (`ivn/sinus_lift.py`, `tests/test_sinus_lift_extra.py`).
TIẾP: Carbon kiểm chéo A6-01bR.
