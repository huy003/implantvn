# A5-03 DONE — Mão ảo + tiếp xúc tĩnh (phantom + contract WP-08)
- Branch: `wp/A5-03` | Model/Role: `pro` / Carbon | Mức kiểm chứng: **synthetic/contract-stub** (không ca thật)
- Files: `ivn/geom/phantom_crown.py`, `ivn/crown.py` (stub only), `tests/contracts/test_wp08_crown.py`

| Tham số phantom R46 (`CBCT_LPS` mm) | Giá trị giải tích | Ghi chú |
|---|---|---|
| Crown R46 bounds & center | `[-4.5,4.5]x[-5.5,5.5]x[-20,-12]`, `(0,0,-16)` | `9x11x8` mm; `axis=(0,0,-1)`; đỉnh nhai `(0,0,-12)` |
| Opposing R16 & occlusal gap | `z_opp = -12.0 + occlusal_gap_mm` | `+1.50` (hở), `0.00` (chạm), `-0.80` (xuyên `+0.80`) |
| Mesial R45 / Distal R47 | `y=-5.5-gap` / `y=+5.5+gap` | `proximal_gap_mm = 0.50` mm (STL/PLY/OBJ watertight) |

- Portability + Py3.9 AST: `scripts/check_portability.py ivn/geom/phantom_crown.py ivn/crown.py` -> `OK: 0 portability violations found.`; Py3.9 AST OK
- Test command: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A5-03 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Pytest result: `618 passed, 91 xfailed, 7 warnings in 10.74s` (`test_wp08_crown.py`: `8 passed, 36 xfailed`, 0 failed, 0 xpassed)
TIẾP: Neon kiểm chéo A5-03R, sau đó Lead duyệt trước khi mở A5-03b
