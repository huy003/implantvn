# A5-03 DONE — Mão ảo + tiếp xúc tĩnh (đã sửa đủ A5-03R)
- Branch: `wp/A5-03` | Model/Role: `pro` / Carbon | Mức kiểm chứng: **synthetic/contract-stub** (không ca thật)
- Files: `ivn/geom/phantom_crown.py`, `ivn/crown.py` (stub only), `tests/contracts/test_wp08_crown.py`
- Fixes (A5-03R): coarse opposing/adjacent (`nx=ny=nz=1`, v2v>2.0/0.85 mm), two-sided pyramid (`-0.80`) & skew edge-edge (`+1.50`), closed-deg/non-manifold/inverted + opposing/mesial/distal QC & `qc_reports`, `buccolingual_dir_lps` + vertical/20°-tilted extents, `contact_tolerance_mm` area (`<=103.0` mm2 = `99+4`), `0.0` witness, `site_fdi=True`, `spec=invalid`

| Tham số phantom R46 (`CBCT_LPS` mm) | Giá trị giải tích | Ghi chú |
|---|---|---|
| Crown R46 bounds & center | `[-4.5,4.5]x[-5.5,5.5]x[-20,-12]`, `(0,0,-16)` | `9x11x8` mm; `axis=(0,0,-1)`; đỉnh nhai `(0,0,-12)` |
| Opposing R16 & occlusal gap | `z_opp = -12.0 + occlusal_gap_mm` (`nx=1`) | `+1.50` / `0.00` / `-0.80` (`v2v > 2.0` mm) |
| Mesial R45 / Distal R47 | `y=-5.5-gap` / `y=+5.5+gap` (`nx=1`) | `proximal_gap_mm = 0.50` mm (`v2v > 0.85` mm) |

- Portability + Py3.9 AST: `scripts/check_portability.py ivn/geom/phantom_crown.py ivn/crown.py` -> `OK: 0 portability violations found.`; Py3.9 AST OK
- Test command: `cd /Users/dinhphuhuy/Desktop/implant/implantvn-wt/A5-03 && PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q`
- Pytest result: `619 passed, 114 xfailed, 7 warnings in 8.52s` (`test_wp08_crown.py`: `9 passed, 59 xfailed`, 0 failed, 0 xpassed)
TIẾP: Lead duyệt contract A5-03 trước khi mở A5-03b
