VERDICT: PASS

# Independent Re-Audit — `AUDIT-V2115R` (`Carbon High` on `V2-115 R2`)
- **Audited commit SHA:** `8b3bfb6` | **Main base SHA:** `bcc5efe` (branch `team/AUDIT-V2115`, merge-base `c82dd61`)
- **Counts:** `P0: 0 | P1: 0 | P2: 1 | P3: 0` — **MERGE-READY** (`0 P0 · 0 P1`, all `5/5` `AUDIT-V2115` findings closed).

## Dual-Runtime Verification (`.venv 3.14.6` & Headless `PythonSlicer 3.9.10`)
- **Strict Imports & Suite:** Confirmed `ivn.__file__` & `ImplantVNLib.__file__` strictly inside `AUDIT-V2115` on both runtimes. `pytest -q -n 1 --tb=short -rs tests/test_v2_115_mucosa_guide_seating_and_flange_undercut_qc.py` -> **`76 passed, 0 failed, 0 skipped`** (`20.60s`; BOTH `real_lower` & `real_upper` PASS).
- **`[P1-1] CLOSED`:** Smooth upward fossa (`min(n·z)=0.7389`), `real_lower` (`V=9091, F=17741, ov_pairs=0`), and `real_upper` (`V=4473, F=8554, ov_pairs=0`) all report **`max_flange_undercut_depth_mm == 0.0` (`PASS`)** on both runtimes; `-1°` (`h=4`: `0.069820 mm`, `h=40`: `0.698203 mm`, `SE(3)` err `<=3.93e-14`), `-0.1°` (`0.069813 mm`), sloped (`1.500000 mm`), partial (`0.750000 mm`), mushroom (`2.500000 mm`), spike (`2.500000 mm`), bilateral-arch (`1.500000 mm`), & off-center deep flange (`0.750000 mm`) all **`FAIL`** cleanly.
- **`[P1-2] CLOSED`:** Adding disjoint `15x10` (`300`-face) vertical skirt at `x in [-60,-45]` preserves BOTH `2.500000 mm` cap spike (`FAIL`) and `0.750000 mm` asymmetric partial-depth flange undercut (`FAIL`) at origin & `SE(3) 1000 mm` on both runtimes.
- **`[P1-3] CLOSED`:** Exact-boundary flat (`0.20`/`600`/`hypot(30,20)`), exact peak (`comp=0.10, max_rel=0.20`), and exact undercut (`1.50`) all **`PASS`** at origin & **`20/20 SE(3) 1000 mm`** (both `ivn` & step diagnostics), while `1e-4` & `1e-6` violations on all 5 thresholds **`FAIL`**.
- **`[P1-4] CLOSED`:** Unwelded `36`-vertex STL-soup inverted buried guide box (`z in [-4.80, +0.20]`) & inverted support soup fail closed (`MESH_TOPOLOGY_INVALID` / `FAIL`) at origin & `SE(3) 1000 mm`; valid outward STL soups **`PASS`**.
- **`[P2-1] CLOSED` & Real Bundles (`PythonSlicer 3.9.10`):** `_extract_clean_real_ios_roi` yields `0` vertical self-overlap pairs on BOTH `real_lower` (`PASS, undercut=0.0, area=100.28 mm2, se3_drift=1.61e-10, 30.42s`) & `real_upper` (`PASS, undercut=0.0, area=97.79 mm2, se3_drift=1.04e-12, 13.77s`); `-0.35 mm` compression `FAIL` & `ReviewGraph` 100% immutable.

## Scope, Governance & Gates (ALL PASS)
- Exact 4 NEW deliverable files (`main...HEAD` + `docs/audit/AUDIT_V2115.md`), `0` edits to existing files / `tests/contracts/`, `0` duplicated `re.compile` regexes (`ivn.phi_f06_guard` reuse intact), `0 legacy ortho branding`.
- Clean `git merge-tree --write-tree main HEAD` (`d53aa670`), `AST_39_OK 3`, `check_portability.py` (`0`), `check_windows_readiness.py` (`0`/270), `check_wp_gate.py --repo "$PWD" --wp V2-115 --base main` (`OK`).

## Non-Blocking Residual Note (`P2`)
1. **`[P2-R1]` `ivn/mucosa_guide_qc.py:1715-1719` — Synthetic exact-`90°` flat horizontal overhang ledge (`nh_horiz <= 1e-6`) above strictly positive-draft flared stem (`n_z > +1e-6`):** Because `lat_local` filters to `(nh_horiz > 1e-6) & (n_z <= 1e-6)`, an idealized CAD-stepped `3.0 mm` horizontal shelf aligned within `0.00006°` of `insertion_axis` over a `+5°` flared stem reports `0.0 mm` (`PASS`). Any realistic/organic or slightly angled (`-1°`) cap underside or vertical/reentrant wall already reports exact `3.000000 mm` (`FAIL`); non-blocking for mucosa/bone clinical meshes.
