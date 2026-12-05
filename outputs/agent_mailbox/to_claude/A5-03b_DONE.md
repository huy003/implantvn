# A5-03b DONE — Implement `ivn/crown.py` (đã sửa đủ A5-03bR)
- Branch: `wp/A5-03b` | Model/Role: `inherit` / Neon XHigh | Mức kiểm chứng: **synthetic/analytic-unit** (chưa ca thật)
- Files: `ivn/crown.py`, `tests/test_crown_extra.py`, `tests/contracts/test_wp08_crown.py` (chỉ gỡ xfail), `outputs/agent_mailbox/to_claude/A5-03b_DONE.md`
- Fixes (A5-03bR): #1 SE(3)-invariant 1-Lipschitz + convex-triangle BnB + connectedness pruning thay lưới AABB; #2 adaptive contact area depth 12 + convex accept; #3 bỏ giới hạn cắt 50k cạnh (BnB phủ toàn bộ cạnh/mặt); #4 chặn `np.array(True)` 0-d bool

| Kịch bản giải tích / Probe A5-03bR (`CBCT_LPS`) | Giải tích | Đo được | Sai số | Ghi chú |
|---|---|---|---|---|
| Phantom occlusal/proximal/pyramid/skew-edge | `+1.50`/`0.00`/`-0.80`/`+0.50`/`-0.80`/`+1.50` | khớp 6 chữ số | `0.00e+00` | `pen=F/F/T/F/T/F`; `None` khi thiếu kế cận |
| 10× SE(3) off-center post / Right-tri prism | `-0.50000` / `-1.17157` mm | `-0.49999` / `-1.17156` mm | `<=1.8e-5` | Bất biến SE(3) trên 10/10 xoay ngẫu nhiên |
| L-prism (`-1.50`/`-1.7574`) / Wedge / Box-in-sphere | `-1.5000`/`-1.7574`/`-0.5924`/`-4.9522` | `-1.5000`/`-1.7574`/`-0.5924`/`-4.9522` | `<=4.1e-5` | Coplanar nested `-0.5000`; dense 512×512 OK |
| Contact area (`9×11@0.25`; `1×1@0.01`; `0.3×0.3@0`) | `103.00` / `1.0403` / `0.0900` mm² | `103.00` / `1.0403` / `0.0887` mm² | `<=1.3e-3` | `np.array(True)` -> `CrownError` |
- Portability/AST: `scripts/check_portability.py ivn/crown.py` -> `OK: 0 portability violations found.`; Py3.9 AST & NumPy 1.26+ OK
- Test cmd: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A5-03b && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Pytest: `946 passed in 61.02s (0:01:01)` (0 failed, 0 xfailed, 0 warnings; targeted `test_wp08_crown.py`+`test_crown_extra.py`: `87 passed in 9.01s`)
TIẾP: Carbon thực hiện kiểm lại A5-03bR trên wp/A5-03b, sau đó Lead review từng dòng
