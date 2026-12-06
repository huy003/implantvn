# A2-06b DONE — Implement ivn/pano.py + A2-06bR Fixes (Arch Curve, CBCT CPR Panoramic, FDI)
- Branch: `wp/A2-06b` | Model: `Neon / inherit` | Verification: `synthetic/unit + real Py3.9 on Mac` (chưa Windows/ca thật)
- Files: `ivn/pano.py` (4 APIs), `tests/test_pano_extra.py` (8 tests), `tests/contracts/test_wp02_pano.py` (chỉ gỡ xfail), `outputs/agent_mailbox/to_claude/A2-06b_DONE.md`
- A2-06bR fixes: (B1) 2-pass scale-normalized monotone DP template matching + gradient/width standalone fallback + slot-aware 2D pitch (pass `{q}5+{q}6` no `{q}8`, `{q}6+{q}7`/`{q}5..7+{q}8`, human-gradient `R46` & `41`); (B2) reject string/void ndarrays -> `PanoError`; (SF1) unimodal combined centered on arch -> `PanoError`; (SF2) reject bool/string affines -> `PanoError`
| Kiểm tra giải tích (`CBCT_LPS`) | Đáp án giải tích | Đo được (`ivn/pano.py`) | Sai số / ghi chú |
|---|---|---|---|
| Arch length (Horseshoe u13/nu9, Catenary, Circle, Spee3D) | `144.098 / 111.418 / 92.400 / 144.365` mm | `144.095 / 144.069 / 111.417 / 92.401 / 144.363` mm | `\|dL\|<=0.029` mm, `\|dMid\|<=0.0036` mm (tol 0.25/0.35) |
| Panoramic fiducials (4 điểm +/-buccal/lingual, MIP vs Mean/thin) | `(row, col)` giải tích | `max_err=0.2341` px (`0.0000..0.2341` px) | tol 1.25 px; R->L & S->I chirality đúng |
| Affine invariance (`flipped` / `rot90` / `oblique25°`) | `corr>=0.94`, `target=46`, 31 răng | `corr=0.99993 / 0.99708 / 0.98839`; `target=46` | exact FDI; `max_cent_err=0.0196..0.0989` mm |
| Missing R46/R16 + A2-06bR gradients (`{q}5+{q}6`, `{q}6+{q}7`, human `R46`/`41`) | exact FDI, 0 dịch láng giềng, 0 spurious overflow | exact FDI 100%; `miss_xy_err=0.0979/0.0976` mm | tol 2.5 mm; closed/overflow/midline/unimodal fail closed |
- Pano tests: `PYTHONPATH=. .venv/bin/python -m pytest -v tests/contracts/test_wp02_pano.py tests/test_pano_extra.py` -> `36 passed in 18.51s` (28/28 contract + 8 extra, 0 xfailed, 0 failed)
- Main pytest: `PYTHONPATH=. .venv/bin/python -m pytest -q` -> `1265 passed, 36 xfailed in 224.49s (0:03:44)` (36 xfailed = bite A3-04 chưa merge; 0 failed)
- Real Py3.9 (`3.9.6`, `numpy 1.26.4`, `scipy 1.13.1`, `pydicom 2.4.4`): `scripts/test_py39.py -- -v tests/contracts/test_wp02_pano.py tests/test_pano_extra.py` -> `36 passed in 88.26s` (0 failed, 0 error; full suite 1328 passed)
- Portability: `scripts/check_portability.py ivn/pano.py tests/test_pano_extra.py` -> `OK: 0 portability violations found.`
TIẾP: Carbon kiểm lại A2-06bR.
