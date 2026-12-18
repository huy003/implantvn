VERDICT: PASS
Audited Commit SHA: d45b35ae
P0: 0 | P1: 0 | P2: 0 | P3: 0

# AUDIT-V2113R3 · V2-113 R4 Cross-Ecosystem Delta Sign-Off (Carbon High)

All 4 `AUDIT_V2113R2` findings (`1 P1, 3 P2` on `68cc4b1d`) are closed on `team/V2-113` (`d45b35ae`, R4 fix `97ce11eb` + clean sync with `main` `1a0cc9da` including `#152` `phi_f06_guard` unification) across both `.venv 3.14.6` and headless `PythonSlicer 3.9.10` (`VTK 9.2.20230607`). Ready for Technical Lead merge review.

## 1. Git Hygiene & Static Gates
- `HEAD == team/V2-113 == d45b35ae6cb314d5ee767070c8ce86e8f42e4921`; live `main == 3ea6517feb3845d1b6a0d53ecdca37ebeeee765d` (`1a0cc9da..3ea6517f` is `#159 V2-141` with zero file overlap against `main...HEAD`).
- `0` edits in `tests/contracts/`; `git diff --check` and `git diff --check main...HEAD` clean (`0` errors); `git merge-tree --write-tree main HEAD` conflict-free (`257a277fd17145bb415b06f64d9df5c24ed7113c`).
- Worktree-local `ivn` import confirmed on both runtimes (`/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2113/ivn/__init__.py`).
- Python 3.9 AST parse passed across all `612` repo `.py` files (`AST_39_ALL_OK 612`); `check_portability.py ivn slicer scripts` -> `0 violations`; `check_windows_readiness.py ivn slicer scripts` -> `312 files, 0 findings`; `check_wp_gate.py --wp V2-113 --base main` -> `OK`.

## 2. Independent Replay of `AUDIT_V2113R2` Findings (Both Runtimes)
- **P1-1 CLOSED (`ivn/crown_axis.py:2288-2310`, `tests/test_v2_113_*.py:1306-1386`):**
  - Strict `1.0 mm` wall threshold in `ivn/crown_axis.py` is preserved intact.
  - Confirmed passing `(0.4 mm, 2.2 mm)` Ti-base angle-control fixture (`0°, 0.5°, 1°, 5°`, identity & `SE(3) 1000 mm` seeds `0..2`): `.venv` (`marching_tets`) `PASS` (`clr=4.509305 mm`, `wall=2.200011 mm`); `PythonSlicer` (`flying_edges`) `PASS` (`clr=4.596812 mm`, `wall=2.400000 mm`).
  - Coarse `(0.7 mm, 2.2 mm)` Ti-base: `.venv` (`marching_tets`) `PASS` (`clr=3.770376 mm`, `wall=1.536879 mm`); `PythonSlicer` (`flying_edges`) `FAIL` (`clr=3.809462 mm`, `wall=0.989949 mm == sqrt(2)*0.7 < 1.0`, `wall_thickness_ok=False`, `prosthetic_contact_and_channel_qc -> FAIL`).
  - `(0.4 mm, 1.25 mm)` Ti-base passes on both (`.venv`: `clr=4.378235, wall=2.193119`; `PythonSlicer`: `clr=4.346122, wall=2.000000`), and all 4 angulated `3°` lateral-window/Z-bent negative controls fail closed (`FAIL`, `lateral_wall_perforation=True`, `clr=0.800000 mm`).
- **P2-1 CLOSED (`ivn/bite.py:4287-4340`):**
  - Replaced 4-hop cap with cycle-free Pareto-dominance axial-span/cumulative-area traversal (`5%` per-patch cap, `20%` cumulative strip envelope across `>= 30%` axial overlap).
  - Replayed `_make_chamfered_stepped_collar_v_bevel_scanbody(asymmetry=0.75, kink_deg=45.0, chamfer_width_mm=cw, fillet_segs=segs)` across `cw in {0.005, 0.010, 0.025, 0.050, 0.150}` × `segs in {1, 3, 5, 7, 11, 16, 32}` × `seeds in {None, 0, 1, 2}` (`140/140` per runtime) plus all `test_24` parameterizations (`segs in {1, 3, 5, 7, 8}`, `kink in {30°, 45°, 60°}`): `100%` return `FAIL` on both runtimes while single-flat controls pass.
- **P2-2 CLOSED (`ivn/crown_axis.py:518-523`):**
  - Added BVH inter-component triangle intersection rejection (`self_intersections(..., query=inward_faces, backend="bvh", check_patch=True, return_pairs=True)`) prior to single-vertex ray parity.
  - Replayed `make_cylinder(5,0,10,64)` + reversed-winding `make_box((3,3,1),(4.5,4.5,3))` in **both** vertex orders across identity & `SE(3) 1000 mm` seeds `0..5` (`14/14` per runtime): **all** raise `CrownAxisError("crown_mesh: intersecting shell components")`, while the strictly enclosed `0.8 mm` void still fails perforation QC (`FAIL`).
- **P2-3 CLOSED (`ivn/phi_f06_guard.py:298-301, 637-644`):**
  - `0x0010|0x0020`, `(0x0010|0x0020)`, `0X0010 | 0X0020`, `[0x0008|0x0050]`, `x.a.m_850`, `850-X.A.M`, `R46Xam850`, `SiteXam850`, `850x.a.m`, `độ_x.a.m`, and `xám: 850` all fail closed with **zero echo** across `validate_clean_identifier`, `validate_clean_nested_payload`, `ridge_and_anterior_loop_diagnostics`, and `verify_nav_fiducial_lever_arm_tre` on both runtimes.
  - `độ_nghiêng_30` (NFC & NFD), `exam_123`, `IMP-46`, and 64-hex SHA-256 boundary controls (`00100010` at prefix/middle/suffix) all pass cleanly (`phi_free=True`).

## 3. Merged `main` Regression Suites & Verification Tier
- **`.venv` Python `3.14.6` (`-n 1`, `IMPLANTVN_DEMO_BUNDLE_DIR` set):** `tests/test_v2_{113,134,108,122,171,169,105}_*.py` -> **`992 passed, 1 skipped in 139.01s`** (`0` failures; 1 VTK-only skip in `V2-122` verified below on `PythonSlicer`).
- **Headless `PythonSlicer 3.9.10` (`en_US.UTF-8`, `PYTHONUTF8=1`, `0` packages installed):**
  - Full `test_v2_113_*.py` (`113/113 passed`), `test_v2_122` VTK checks (`2/2 passed`), `test_v2_108` & `test_v2_134` real-bundle smokes (`3/3 passed`) -> **`118 passed, 0 skipped in 113.78s`**.
  - `scripts/slicer_prosthetic_print_check.py`: `real_lower` (`F=130902, Euler=2, components=1, hits=0`) `PASS`; `real_upper` (`F=133228, Euler=2, components=1, hits=0`) `PASS`.
  - `scripts/slicer_sinus_graft_check.py`: `real_lower` (`simulated BONE graft=12.998 mm3`; `demo pose graft=19.372 mm3, 2 UNKNOWN/BLOCKED`) `PASS`; `real_upper` (`demo pose graft=19.572 mm3, 2 UNKNOWN/BLOCKED`) `PASS`.
- **Verification tier:** Dual-runtime synthetic analytical/adversarial checks + headless `PythonSlicer 3.9.10` (`VTK 9.2`) backend verification on local `real_lower` & `real_upper` BlueSky demo bundles (`ESTIMATED` / `draft_ai`). No Slicer Qt GUI run, Windows workstation run, or clinical validation.
