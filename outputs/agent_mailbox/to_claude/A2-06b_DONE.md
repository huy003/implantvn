# A2-06b DONE — Implement ivn/pano.py (F02 Arch Curve, CBCT CPR Panoramic, FDI Numbering)
- Branch: `wp/A2-06b` | Model: `Neon / inherit` | Verification: `synthetic/unit + real Py3.9 on Mac` (chưa Windows/ca thật)
- Files: `ivn/pano.py` (4 public APIs), `tests/test_pano_extra.py` (6 extra tests), `tests/contracts/test_wp02_pano.py` (chỉ gỡ xfail), `outputs/agent_mailbox/to_claude/A2-06b_DONE.md`
- Impl: iterative arc-length CubicSpline + 16-pt GL + analytical min-Y midline; CBCT_LPS trilinear slab MIP/mean via `vol.affine` & `ivn.geom.grid`; Z-shift-invariant Otsu jaw split + gap-aware FDI + unified 2D/3D fail-closed validation; mọi ngưỡng từ `PanoConfig`, `review_status="draft_ai"`
| Kiểm tra giải tích (`CBCT_LPS`) | Đáp án giải tích | Đo được (`ivn/pano.py`) | Sai số / ghi chú |
|---|---|---|---|
| Arch length (Horseshoe u13/nu9, Catenary, Circle, Spee3D) | `144.098 / 111.418 / 92.400 / 144.365` mm | `144.095 / 144.069 / 111.417 / 92.401 / 144.363` mm | `\|dL\|<=0.029` mm, `\|dMid\|<=0.0036` mm (tol 0.25/0.35) |
| Panoramic fiducials (4 điểm +/-buccal/lingual, MIP vs Mean/thin) | `(row, col)` giải tích | `max_err=0.2341` px (`0.0000..0.2341` px) | tol 1.25 px; R->L & S->I chirality đúng |
| Affine invariance (`flipped` / `rot90` / `oblique25°`) | `corr>=0.94`, `target=46`, 31 răng | `corr=0.99993 / 0.99708 / 0.98839`; `target=46` | exact FDI; `max_cent_err=0.0196..0.0989` mm |
| Missing R46/R16 (+ `no_wisdom`, single-arch, Z+35/-15, closed/overflow) | `target=46/16`, 0 dịch láng giềng, `wis=(18,28,38,48)` | exact FDI 100%; `miss_xy_err=0.0979/0.0976` mm | tol 2.5 mm; closed/overflow/midline fail closed |
- Pano tests: `PYTHONPATH=. .venv/bin/python -m pytest -v tests/contracts/test_wp02_pano.py tests/test_pano_extra.py` -> `34 passed in 84.89s` (28/28 contract + 6 extra, 0 xfailed, 0 failed)
- Main pytest: `PYTHONPATH=. .venv/bin/python -m pytest -q` -> `1263 passed, 36 xfailed in 435.67s (0:07:15)` (36 xfailed = bite A3-04 chưa merge; 0 failed)
- Real Py3.9 (`3.9.6`, `numpy 1.26.4`, `scipy 1.13.1`, `pydicom 2.4.4`): `scripts/test_py39.py` -> `1328 passed, 36 xfailed, 14 warnings in 1164.03s (0:19:24)` (0 failed, 0 error)
- Portability: `scripts/check_portability.py ivn/pano.py tests/test_pano_extra.py` -> `OK: 0 portability violations found.`
TIẾP: Carbon kiểm A2-06bR.
