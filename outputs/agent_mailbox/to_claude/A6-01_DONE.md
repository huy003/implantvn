# A6-01 DONE — Nâng xoang: contract + stub + phantom (F11)
- Branch: `wp/A6-01` | Model/Role: `pro` / Carbon | Verification: `synthetic/contract-stub` (không ca thật)
- Files: `ivn/sinus_lift.py` (stub only), `tests/contracts/test_wp11b_sinus_lift.py` (2 passed, 14 xfailed strict), `outputs/agent_mailbox/to_claude/A6-01_DONE.md`
- Contract: `CBCT_LPS` mm, zero `THAM_SO_MO` defaults, bony floor anchor (mucosa-invariant), ROI-cropped `CroppedMask` (`<100 MiB` @ `600³`), `not_a_biological_prediction=True`
| Hình dạng (R=4.0, H=5.0 mm) | Công thức giải tích (trên đáy xương) | GT (mm³) | Ghi chú |
|---|---|---|---|
| `cylinder` | `pi * R^2 * H` | `251.327` | `±5%` tol; `planned_volume_cm3 = mm3 / 1000` |
| `dome` (paraboloid) | `0.5 * pi * R^2 * H` (`h(r)=H*(1-r^2/R^2)`) | `125.664` | `±5%` tol; bất biến với `mucosa=4.0 mm` & orientation flip |
- Portability & Py3.9 AST: `scripts/check_portability.py ivn/sinus_lift.py` -> `OK: 0 portability violations found.`; Py3.9 AST OK
- Test cmd: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A6-01 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Pytest: `870 passed, 73 xfailed in 44.81s` (`test_wp11b_sinus_lift.py`: `2 passed, 14 xfailed`, 0 failed, 0 xpassed)
TIẾP: Neon kiểm chéo A6-01R, sau đó Lead duyệt trước khi mở A6-01b
