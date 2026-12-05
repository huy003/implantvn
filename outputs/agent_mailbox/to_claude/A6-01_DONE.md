# A6-01 DONE — Nâng xoang: contract + stub + phantom (đã sửa đủ A6-01R)
- Branch: `wp/A6-01` | Model/Role: `pro` / Carbon | Verification: `synthetic/contract-stub` (không ca thật)
- Files: `ivn/sinus_lift.py` (stub only), `tests/contracts/test_wp11b_sinus_lift.py` (2 passed, 16 xfailed strict), `outputs/agent_mailbox/to_claude/A6-01_DONE.md`
- Fixes (A6-01R): bỏ `NotImplementedError` khỏi non-xfail test; kiểm voxel vol vs `planned_volume_mm3` (±25%) + profile tâm/rìa (chặn cheater A/B); thêm Dice `>=0.90` + `z_max<=16.5` + mucosa overlap (chặn cheater C); thêm test trục nghiêng `15°`; thêm `error_budget_mm`/`rbh_after_budget_mm` vào `SinusLiftResult` & ghi chú không giao `graft_mask` với `sinus_cavity`
| Hình dạng & trục | Công thức giải tích (trên đáy xương) | GT (mm³) | Ghi chú |
|---|---|---|---|
| `cylinder` (0°, R=4.0, H=5.0) / (15°, R=2.5, H=4.0) | `pi * R^2 * H` | `251.327` / `78.540` | `±5%` tol; `h_ctr>=0.75H`, `h_rim>=0.75H` |
| `dome` (0°, R=4.0, H=5.0) / (15°, R=2.5, H=4.0) | `0.5 * pi * R^2 * H` | `125.664` / `39.270` | `±5%` tol; `h_ctr>=0.75H`, `h_rim<0.55H` |
- Portability & Py3.9 AST: `scripts/check_portability.py ivn/sinus_lift.py` -> `OK: 0 portability violations found.`; Py3.9 AST OK
- Test cmd: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A6-01 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest tests/contracts/test_wp11b_sinus_lift.py -q`
- Pytest (WP11b): `2 passed, 16 xfailed in 1.53s` | Full suite: `870 passed, 75 xfailed in 42.65s` (0 failed, 0 xpassed)
TIẾP: Neon kiểm lại A6-01R, sau đó Lead duyệt trước khi mở A6-01b
