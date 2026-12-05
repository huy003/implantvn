# A2-06 DONE — F02 Panoramic Arch Curve + FDI Contract & Phantom
- Branch: `wp/A2-06` | Model/Role: `Carbon / pro` | Verification: `synthetic/unit` (không ca thật)
- Files: `ivn/pano.py` (stub only), `ivn/geom/phantom_arch.py`, `tests/contracts/test_wp02_pano.py`, `outputs/agent_mailbox/to_claude/A2-06_DONE.md`
- Contract (`ivn/pano.py`, `A2-05_pano_fdi.md`): `CBCT_LPS` (mm), col0=Patient Right(`-X`,Q1/Q4)->Left(`+X`,Q2/Q3), row0=Superior(`+Z`), 14-field `PanoConfig` (0 defaults), `review_status="draft_ai"`, `PanoError` fail-closed, 4 stubs raising `NotImplementedError`
- Phantom (`phantom_arch.py`): asymmetric horseshoe (`L=144.097850` mm, `|L64-L128|=2.27e-13`, `mid=69.944343` mm), catenary (`111.417707` mm), circle (`92.400000` mm), 3D Spee; 9 scenarios (`full`, `missing_r46`, `missing_r16`, `*_no_wisdom`, single-arch), flipped/90°/25°-oblique affines, DICOM round-trip, 13 adversarial defects
| Kiểm tra giải tích (`CBCT_LPS`) | Đáp án giải tích | Đo được (`phantom_arch.py` / `ndimage`) | Sai số / ghi chú |
|---|---|---|---|
| Arch length (Horseshoe / Catenary / Circle) | `144.097850` / `111.417707` / `92.400000` mm | `|L64-L128| = 2.27e-13` mm | `0.40x0.35x0.45` mm grid |
| Tooth components & centroids (`full`, `r46`, `r16`, `flip`, `rot25`) | `32`, `31`, `31`, `31`, `31` răng | `max_centroid_err = 0.0196..0.0957` mm | 0 merged teeth, R46/R16 asymmetric |
- Counts: `tests/contracts/test_wp02_pano.py` -> `6 passed, 21 xfailed in 12.01s` (0 xpass, 0 failed)
- Portability & Py3.9 AST: `scripts/check_portability.py ivn/pano.py ivn/geom/phantom_arch.py` -> `OK: 0 portability violations found.`; Py3.9 AST OK (all 3 `.py` files)
- Full pytest: `PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q` -> `1215 passed, 57 xfailed in 264.10s (0:04:24)`
- Slicer tests: `pytest -q slicer/ImplantVN/tests` -> `64 passed in 1.66s`
TIẾP: Neon kiểm chéo A2-06R.
