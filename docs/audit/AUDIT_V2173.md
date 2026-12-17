VERDICT: FAIL
Audited Commit SHA: ea0bf76e
Main Base SHA: 0ec9af4b
Finding Counts: P0: 3 | P1: 2 | P2: 1 | P3: 1

# AUDIT-V2173 · Independent Opposite-Model Adversarial Audit of `V2-173-P0-W16-QC-MOPS`

**Hold merge / return for hotfix.** All 7 baseline repros from `docs/audit/XA_VERIFY_MAIN_W16.md` (`P0-01`, `P0-02`, `P1-03`, `P0-03`, `P0-04`, `P1-06`, `P2-01`), `git merge-tree --write-tree main HEAD`, static gates, `255 passed` `.venv` pytest suite, and baseline `real_lower`/`real_upper` smoke probes pass across both runtimes. However, adversarial testing uncovered **3 `P0` blockers** (1 in `drill_key_qc.py` keyless-disk solid penetration, 2 in `mucosa_guide_qc.py` undercut swath culling & hourglass ledge omission) and **2 `P1` defects** (including a direct vertex-permutation regression in `mesh_io.py:1226` that falsely rejects **20/20** clean rotated STL-soup / split-normal-seam cubes at `(600, 0, 800)`, plus `SE(3)`-variant near-vertical false `PASS` in `crestal_depth_qc.py`), along with 1 `P2` performance regression and 1 `P3` cleanup item. All findings reproduce identically on both Python 3.14.6 (`.venv`) and headless `PythonSlicer` 3.9.10.

## Verification Summary & Runtime Matrix

- **Worktree:** `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2173` (`team/AUDIT-V2173` @ `ea0bf76eb7558bc1c7ef47d66c2fc339583d69a5`, `main` @ `0ec9af4bcec5743b552663f9aef3db1730059606`).
- **Runtimes verified:**
  - `.venv`: Python `3.14.6`, NumPy `2.5.5` (`ivn` & `ImplantVNLib` resolved strictly inside `AUDIT-V2173`).
  - Headless `PythonSlicer`: Python `3.9.10`, NumPy `1.26.4` (`ivn` & `ImplantVNLib` resolved strictly inside `AUDIT-V2173`).
- **Merge & Static Gates (all PASS):**
  - `git merge-tree --write-tree main HEAD` -> CLEAN (`e5b83f5ab8f3e1e4476e02723eab620f2747c061`)
  - `git diff --check main...HEAD` -> CLEAN (0 issues)
  - `scripts/check_portability.py ivn slicer scripts` -> `OK: 0 portability violations found.`
  - `scripts/check_windows_readiness.py ivn slicer scripts` -> `Windows readiness: 286 files, 0 findings (advisory)`
  - Python 3.9 AST parse on all 11 modified `.py` files -> `AST_39_OK 11`
- **Targeted Pytest (`.venv`, `-n 2`, `resource_guard.py`, `IMPLANTVN_DEMO_BUNDLE_DIR` set):**
  - `255 passed in 28.29s` (0 failed, 0 skipped across `test_v2_173`, `test_v2_116`, `test_v2_133`, `test_v2_112`, `test_v2_115`, `test_v2_135`, including `real_lower` & `real_upper`).
- **W16 Baseline Replays (Dual Runtime, 9/9 `SE(3) 1000 mm` poses):**
  - `P0-01` (`drill_key_qc.py` + `drill_key_step.py`): Baseline enclosed key `[-4,4]^2 x [8,12]` (`-1.0 mm FAIL`, clear head `+3.0 mm`), enclosed key+head `[-6,6]^2 x [8,45]`, shifted `+5 mm`, inverted/mixed/hollow/unwelded-soup/handpiece-only attacks PASS — **broken on keyless disk penetration (`P0-1`)**.
  - `P0-02` (`crestal_depth_qc.py` + `crestal_depth_step.py`): Baseline exact vertical quad `y=0` (`UNKNOWN`, `mean=None`, `cov=0.0`) & witnessed violation (`FAIL`, `mean=None`) PASS 9/9 — **broken on near-vertical `dy=1e-9`/`1e-8` tilt (`P1-2`)**.
  - `P1-03` (`crestal_depth_step.py`): Mixed `CASE-A`/`CASE-B` & NFKC fullwidth lookalike rejected with `CrestalDepthStepError` (`0` echo), separate display `case_tag` preserved — **CLOSED (0 findings)**.
  - `P0-03` (`drill_sequence_qc.py` + `drill_sequence_qc_step.py`): `0.5 mm` (`Ø3.8`) on `4 x 10 mm` plan returns `FAIL` (`target_depth_passed=False`, `final_diameter_mm=None`, `diag['passed']=False`), `10.0 mm PASS`, `10.01 mm FAIL`, countersink-only & shallow-final rejected, 14/14 malformed `min_target_depth_mm` (`NaN`/`Inf`/`bool`/`10**400`/`EvilFloat`) rejected — **CLOSED (0 P0/P1/P2 findings)**.
  - `P0-04` (`mucosa_guide_qc.py` + `mucosa_guide_step.py`): Baseline `1.6 mm` (`z=-4`) and `2.0 mm` (`z=-5`, 0 pose-7 flips) + 25-step flange PASS 9/9 — **broken on hugging-flange swath cull (`P0-2`), hourglass/exostosis ledge (`P0-3`), and real tooth-wall latency (`P2-1`)**.
  - `P1-06` (`mesh_ops.py`): Unit tet + fixed 2 mm cube (1 & 2 iters, 9/9 poses), open patch, inverted tet, `lam=0.75` collapse, and pinch-vertex tet+open all raise `MeshOpsError` — **CLOSED (0 findings)**.
  - `P2-01` (`mesh_io.py`): Two 2 mm cubes `0.00002 mm` apart accepted at origin (16 verts, closed manifold) and rejected at `(600, 0, 800)` — **direct vertex-permutation regression introduced on line 1226 (`P1-1`)**.
- **Real Clinical Demo Bundles (`real_lower` 582,090 faces & `real_upper` 347,801 faces on `.venv` 3.14.6 & `PythonSlicer` 3.9.10):**
  - `real_lower` ROI (`17,745` faces): `115_roi` `FAIL`, area `100.2731 mm²`, undercut `0.0` (`2.92s` 3.14 / `7.78s` 3.9); `116_roi` `open_surface_only`, key `0.6776`, hp `-1.7117`; `133_roi` `cov=1.0`, `mean=0.8037`, `case_id=REAL-REAL_LOWER`; `112_short` `FAIL`; full STL strict refused 4 degenerate triangles.
  - `real_upper` ROI (`9,427` faces): `115_roi` `PASS`, area `110.2460 mm²`, undercut `0.0` (`1.45s` 3.14 / `3.90s` 3.9); `116_roi` `open_surface_only`, key `3.0208`, hp `-1.3766`; `133_roi` `cov=0.5883`, `mean=1.3602`, `case_id=REAL-REAL_UPPER`; `112_short` `FAIL`; full STL strict `OK` at poses 0 & 1.

---

## P0 · Blockers

### P0-1 · Keyless drill-key disk (`drill_key_height_mm = 0.0` or `<= 2e-12`) penetrating a closed adjacent-tooth solid returns `PASS` and `drill_key_solid_overlap = False` (9/9 `SE(3) 1000 mm` poses)

- **Files:** `ivn/drill_key_qc.py:979-980,996-997,1431-1455` and `slicer/ImplantVN/ImplantVNLib/logic/drill_key_step.py:323-332,351-355`
- **Root Cause:** For a keyless sleeve top disk (`s_hi <= s_lo`), `_point_cylinder_sdf_single` / `_points_cylinder_sdf_batch` return Euclidean distance `>= 0.0` everywhere. Whenever a closed adjacent-tooth solid intersects or bisects the disk (or wholly contains the disk while touching a single rim point), the triangle-disk distance `best` is `0.0`. Line `1431` sets `solid_overlap = best < -1e-12` (`False`), line `1436` sets `deepest_inside = 0.0`, making `if best > deepest_inside + 1e-12:` (`1437`) **`False`**, and line `1446` (`if s_hi <= s_lo and abs(best) <= 1e-12: continue`) explicitly skips containment. Even if `p_center_rel` were checked when `best == 0.0`, a solid piercing only the outer disk (`[1, 5] x [-4, 4] x [8, 12]`) leaves `p_center_rel` outside while overlapping the disk interior. The same skip triggers for `0 < drill_key_height_mm <= 2e-12` (e.g. `1e-13`).
- **Observed Behavior (both Python 3.14.6 & PythonSlicer 3.9.10, 9/9 `SE(3) 1000 mm` poses):** Using V2-173's `test_02` fixture (`drill_key_height_mm=0.0`, `r=3.0`, `s_lo=s_hi=9.0`, `min_adjacent_tooth_clearance_mm=0.0`):
  - Wholly enclosed box `[-4, 4]^2 x [8, 12]` -> `FAIL`, `drill_key_solid_overlap=True`, `diag['passed']=False`.
  - Rim-tangent enclosed box `[-3, 5] x [-4, 4] x [8, 12]` (entire disk inside tooth, tangent at `(-3, 0, 9)`) -> **`PASS`**, `drill_key_solid_overlap=False`, `diag['passed']=True` (9/9 poses).
  - Bisecting box `[-2, 6] x [-4, 4] x [8, 12]` (5 mm of 6 mm disk — including center `(0,0,9)` 2 mm deep — buried inside tooth) -> **`PASS`**, `drill_key_solid_overlap=False`, `diag['passed']=True` (9/9 poses).
  - Piercing box `[1, 5] x [-4, 4] x [8, 12]` (right 2 mm of disk slices through solid tooth) -> **`PASS`**, `drill_key_solid_overlap=False`, `diag['passed']=True` (9/9 poses).
  - Even with `min_adjacent_tooth_clearance_mm = 0.5`, all three colliding tooth solids falsely report `drill_key_solid_overlap = False` and `any_drill_key_solid_overlap = False`.
- **Fix:** For `s_hi <= s_lo` (and thin slabs `s_hi - s_lo <= 2e-11`), detect solid overlap on every outward closed component by (a) testing `p_center_rel` containment whenever `p_center_rel` is not on the component boundary (`dist > 1e-12`), AND (b) slicing each closed component at plane `s = 0.5 * (s_lo + s_hi)` (or checking triangle intersections against the open disk `{s = s_lo, rho < radius - 1e-12}`) so any penetration of the disk interior sets `solid_overlap = True`.

### P0-2 · `mucosa_guide_qc.py` bounds overhanging support spike lookup by the guide AABB (`g_all_*`) instead of the support AABB, causing `SE(3)`-variant unsafe false `PASS` (`2.247 mm` vs true `4.000 mm`)

- **Files:** `ivn/mucosa_guide_qc.py:2028-2041`
- **Root Cause:** Lines `2028-2031` compute `swath_umin..swath_vmax` from `g_all_umin..g_all_vmax` (the **guide** AABB) and pass it directly to `ov_sup = sup_grid.query_aabb(...)` (`2036-2041`) to collect overhanging **support** vertices (`ov_spike_sh`). Whenever a guide flange hugs inside an undercut cavity (`g_all_umax = 9.5`, explicitly supported by `_evaluate_undercut_at_point` at line `1927`) while an overhanging tooth cusp extends further along `+u_out` (`x in [10, 12]`), `ov_sup` culls the protruding support triangles. Because `swath_*` uses the basis-aligned `(u, v)` AABB of `clipped`, rotating the anatomy in `SE(3)` expands `c_umax` across the cusp, making the verdict **flip from `PASS` at identity to `FAIL` at rotated poses**.
- **Observed Behavior (both Python 3.14.6 & PythonSlicer 3.9.10):** On a clean 2-manifold support surface (vertical wall `x=8`, `z in [-5,-1]`, shelf `x in [8,10]`, narrow cusp `x in [10,12]` peaking at `y=2.37`, true undercut **`4.000000 mm`**) with a zero-compression hugging open-intaglio guide (`x <= 9.5`, `y in [-4,4]`, `z_flange=-4.0`) and `max_flange_undercut_depth_mm=3.00`:
  - **Pose 0:** `status='PASS'`, `passed=True`, `mucosa_guide_seating_diagnostics(q)['passed']=True`, `max_flange_undercut_depth_mm = 2.246914 mm` (under-reported by `1.753 mm`!).
  - **Poses 1–8 (`SE(3) 1000 mm`):** `status='FAIL'`, `passed=False`, `max_flange_undercut_depth_mm = 4.000000 mm`.
- **Fix:** Compute an independent support-swath AABB bounded by the **support** mesh extents (`s_all_umin..s_all_vmax` along `+u_out`) for `ov_sup = sup_grid.query_aabb(...)`, reserving `g_all_*` solely for `near_g = guide_grid.query_aabb(...)`.

### P0-3 · `mucosa_guide_qc.py` returns `0.0 mm PASS` across 9/9 poses on a closed 2-manifold hourglass/exostosis ridge (`~2.0 mm` true overhang above a slightly flared lower wall)

- **Files:** `ivn/mucosa_guide_qc.py:1781-1788`
- **Root Cause:** `lat_local` restricts candidate undercut walls to `(nh_horiz > _NORMAL_AXIS_EPS) & (ns_local[:, 2] <= _NORMAL_AXIS_EPS)`. On a valid closed outward 2-manifold ridge/crown with a horizontal undercut step (`n = (0, 0, -1)`, so `nh_horiz == 0`) meeting a gently outward-flaring lower vestibular mucosa wall (`x = ±8.0` at `z = -1` to `±8.05` at `z = -5`, `0.7°` flare so `n_z = +0.0125 > 1e-6`), **both** the horizontal overhang underside and the recessed lower wall beneath it are skipped, returning `0.0` immediately at line `1788`.
- **Observed Behavior (both Python 3.14.6 & PythonSlicer 3.9.10, 9/9 `SE(3) 1000 mm` poses):** Closed outward 2-manifold hourglass ridge (`x = ±10.0` at `z in [-1, 0]`, step inward to `x = ±8.0` at `z = -1`, flaring to `±8.05` at `z = -5`) with saddle guide (`x = ±10.3..11.0`, `y in [-4, 4]`, `z = -4.0`) and `max_flange_undercut_depth_mm = 0.50` (true undercut `1.95–2.00 mm`, 4× limit) returns **`status='PASS'`, `passed=True`, `max_flange_undercut_depth_mm=0.0`, `diag['passed']=True`** in **9/9 poses**.
- **Fix:** Do not exclude recessed lower lateral walls (`nh_horiz > _NORMAL_AXIS_EPS` and `s_hmin < h_sup_max - eps_h`) solely on `n_z > _NORMAL_AXIS_EPS` when they lie beneath an overhanging crest (`has_local_cover` in `_evaluate_undercut_at_point` already guarantees single-valued positive-draft surfaces emit `0.0`!), or explicitly include downward-facing horizontal undercut step edges (`n_z < -_NORMAL_AXIS_EPS`).

---

## P1 · Geometry, Evidence & Regression Defects

### P1-1 · Direct V2-173 regression: `ivn/mesh_io.py:1226` indexes float32-sorted `v32_u` with float64-sorted `f64_w`, falsely rejecting valid strict STL exports

- **Files:** `ivn/mesh_io.py:1196-1201,1224-1226`
- **Root Cause:** Lines `1196` and `1200` compute `v64_u, inv64 = np.unique(v64_sub, axis=0, return_inverse=True)` and `v32_u, inv32 = np.unique(v32_sub, axis=0, return_inverse=True)` separately. Whenever two distinct vertices have `x_a < x_b` in float64, quantize to equal `x` in float32, and have `y_a > y_b` (or equal `x, y` and `z_a > z_b`), `v32_u` is **permuted relative to `v64_u`** even though `len(v32_u) == len(v64_u)` and zero topology merged. Line `1226` then calls `_check_closed_component_volumes(v64_u, v32_u.astype(np.float64), f64_w)` (replacing `main`'s index-aligned `v_u.astype(np.float32).astype(np.float64)`), indexing permuted `v32_u` with `f64_w` and scrambling the mesh into a self-intersecting / negative-volume solid.
- **Observed Behavior (both Python 3.14.6 & PythonSlicer 3.9.10):**
  - Clean 2 mm cube rotated by `1e-4 deg` at `(600, 0, 800)` (true `vol64 = +8.000000 mm³`, true aligned `vol32 = +8.000000 mm³`, 8 distinct float32 vertices, 0 degenerate/inverted triangles, 0 non-manifold edges):
    - `max |v64_u.astype(float32) - v32_u| = 2.000000 mm`, buggy permuted volume = **`-8.000000 mm³`**.
    - `_validate_and_quantize_stl_float32(..., strict=True)`, `write_mesh(..., strict=True)`, and `write_stl_binary(..., strict=True)` **falsely reject** with `MeshIOError: STL float32 quantization inverted or collapsed closed-mesh signed volume (use PLY/OBJ)`.
    - **20/20** clean small-angle (`5e-5°..1e-3°`) rotated 2 mm STL-soup cubes at `(600, 0, 800)` falsely rejected.
    - Clean closed cube with a single split-normal/UV-seam edge falsely rejected.
    - Clean **already-indexed** closed cube paired with a separate 4-face open patch falsely rejected.
- **Fix:** Change `ivn/mesh_io.py:1226` to `_check_closed_component_volumes(v64_u, v64_u.astype(np.float32).astype(np.float64), f64_w)`.

### P1-2 · `crestal_depth_qc.py` passes near-vertical walls with microscopic `1.6e-9` (`0.00000016%`) coverage and flips non-invariantly (`PASS` vs `UNKNOWN`) across `SE(3) 1000 mm` poses at `dy = 1e-9 mm`

- **Files:** `ivn/crestal_depth_qc.py:551,1279,1557` and `slicer/ImplantVN/ImplantVNLib/logic/crestal_depth_step.py:145`
- **Root Cause:** `NO_CRESTAL_SURFACE_COVERAGE` only triggers when `perimeter_coverage_fraction <= 0.0` (exact zero), while `_extract_triangle_circle_pieces` (`1279`) switches abruptly from vertical-wall classification (`cos_tilt <= 1e-9`, `cov = 0.0`) to non-vertical arc extraction (`cos_tilt > 1e-9`, `cov > 0.0`).
- **Observed Behavior (both Python 3.14.6 & PythonSlicer 3.9.10):**
  - Tilting the exact `P0-02` vertical wall `w` by `dy = 1e-9 mm`: **flips across 9/9 `SE(3) 1000 mm` poses** — `UNKNOWN` (`cov=0.0`, `mean=None`) at poses 0, 6, 7, 8 vs **`PASS`** (`cov=7.96e-11..1.59e-10`, `mean=1.24` or `1.00`) at poses 1–5 (with cross-runtime `cov` drift between 3.14.6 and 3.9.10).
  - Tilting by `dy = 1e-8 mm` (10 nm, `89.9999994°` vertical) or `dy = 1e-6 mm` (float32 noise level): returns **`status='PASS'`, `passed=True`, `mean=1.0`, `diag['passed']=True`** across 9/9 poses with `perimeter_coverage_fraction = 1.59e-9` (`0.00000016%` of 360°) or `1.59e-7` (`0.000016%`).
- **Fix:** Enforce a strictly `SE(3)`-invariant geometric non-degenerate arc-coverage floor (well above `1e-9` `cos_tilt` / 1000 mm float64 roundoff, e.g., treating numerically vanishing arc coverage below a geometric epsilon or explicit caller-supplied minimum coverage as insufficient coverage) consistently across core, `.validate()`, and `crestal_depth_step.py`.

---

## P2 · Performance & Reproducibility

### P2-1 · `mucosa_guide_qc.py` `3.7x–4.6x` slowdown (and `>90s` timeout on 8 mm unfiltered real IOS patch) due to $O(K^2)$ candidate deduplication and dense per-`(si, gi)` emission

- **Files:** `ivn/mucosa_guide_qc.py:2088-2203`
- **Root Cause:** Emitting up to `4 * m_ig + 1` points per `(si, gi)` overlap into `cand_pts` and deduplicating via an $O(K^2)$ linear scan (`2191-2197`) causes severe quadratic blow-up on real dental IOS patches that contain lateral/reentrant crown walls (masked in `test_v2_115::test_25` because `_extract_clean_real_ios_roi` filters out all faces with `n_z <= 0.25`, leaving `len(lat_local) == 0`).
- **Observed Behavior (`.venv` Python 3.14.6 on `real_lower`):**
  - `1.5 mm` radius patch (`1,147` faces, `79` lateral faces): `main = 0.517s` vs `HEAD = 2.403s` (**4.6× slower**).
  - `2.0 mm` radius patch (`2,073` faces, `287` lateral faces): `main = 3.435s` vs `HEAD = 12.740s` (**3.7× slower**).
  - `8.0 mm` radius unfiltered `real_lower` patch: timed out at `>90s` on both runtimes.
- **Fix:** Replace the $O(K^2)$ `dedup_cands` loop with spatial grid/dict hashing and prune redundant midpoint/inset candidates when already dominated by vertices or outside the bottom-height envelope of `p_ig`.

---

## P3 · Minor Hygiene

### P3-1 · Dead variable in `ivn/mucosa_guide_qc.py:1792` & short-depth reason code note in `ivn/drill_sequence_qc.py:765-768`

- `ivn/mucosa_guide_qc.py:1792`: `flange_guide_idx = np.flatnonzero(g_hmin < h_sup_max - eps_h)` is computed and never referenced after the P0-04 rewrite.
- `ivn/drill_sequence_qc.py:765-768`: Incomplete reach (`0.5 mm` on `10.0 mm` plan) reliably fails closed (`status='FAIL'`, `target_depth_reach_passed=False`, `target_depth_passed=False`, `final_diameter_mm=None`) with `failure_reasons=('FINAL_DIAMETER_OUT_OF_RANGE',)` because `OSTEOTOMY_SEQUENCE_ALLOWED_FAILURE_REASONS` is locked by `test_v2_112`; consider documenting or adding an explicit reach code if the schema contract is expanded in a future wave.

---

## Deterministic Standalone Repros (Dual-Runtime Verified)

Run from `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2173` with `PYTHONPATH=.:slicer/ImplantVN` using either `.venv/bin/python` (3.14.6) or `~/Applications/Slicer.app/Contents/bin/PythonSlicer` (3.9.10):

```python
import numpy as np
from scipy.spatial.transform import Rotation
from ivn.drill_key_qc import (
    GuidedHandpieceStackSpec, MouthOpeningClearanceThresholds,
    evaluate_guided_mouth_opening_and_key_qc,
)
from ImplantVNLib.logic.drill_key_step import guided_mouth_opening_and_key_diagnostics
from ivn.crestal_depth_qc import (
    CrestalDepthThresholds, CrestalPlatformSpec, evaluate_crestal_platform_depth_qc,
)
from ivn.mucosa_guide_qc import MucosaGuideSeatingThresholds, evaluate_mucosa_guide_seating_qc
from ivn.mesh_io import MeshIOError, _validate_and_quantize_stl_float32

BOX_F = np.array([
    [0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
    [2,3,7],[2,7,6],[0,4,7],[0,7,3],[1,2,6],[1,6,5],
], dtype=np.int64)
QUAD_F = np.array([[0,1,2],[0,2,3]], dtype=np.int64)

# P0-1: Keyless disk (k_h=0.0) bisecting closed tooth solid [-2,6]x[-4,4]x[8,12] -> PASS!
v_bisect = np.array([[a,b,z] for z in (8.,12.) for a,b in ((-2.,-4.),(6.,-4.),(6.,4.),(-2.,4.))])
spec_k0 = GuidedHandpieceStackSpec("R46",(0.,0.,0.),(0.,0.,-1.),9.,4.,0.,3.,20.,13.,5.,6.)
q_p01 = evaluate_guided_mouth_opening_and_key_qc(
    spec_k0, thresholds=MouthOpeningClearanceThresholds(48.,2.,0.,15.),
    adjacent_teeth_vertices_lps=v_bisect, adjacent_teeth_faces=BOX_F,
)
print("P0-1:", q_p01.status, q_p01.drill_key_solid_overlap, guided_mouth_opening_and_key_diagnostics([q_p01])["passed"])
# Expected: FAIL, True, False | Observed (9/9 poses): PASS, False, True

# P0-2: Hugging guide + protruding outer cusp (true=4.0 mm, thr=3.0 mm) -> Pose 0 PASS (2.247 mm), Poses 1-8 FAIL (4.000 mm)!
v_sup = np.array([
    [8,-20,-5],[8,20,-5],[8,20,-1],[8,-20,-1],
    [10,-20,-1],[10,2.1,-1],[10,2.6,-1],[10,20,-1],[12,2.37,-0.5],
    [10,-20,0],[10,2.1,0],[10,2.6,0],[10,20,0],[-10,-20,0],[-10,20,0],
], dtype=np.float64)
f_sup = np.array([
    [0,1,2],[0,2,3],[3,2,7],[3,7,6],[3,6,5],[3,5,4],
    [4,5,10],[4,10,9],[6,7,12],[6,12,11],[5,6,8],[6,11,8],[11,10,8],[10,5,8],
    [13,9,10],[13,10,11],[13,11,12],[13,12,14],
], dtype=np.int64)
vg = np.array([[-9.5,-4,.2],[9.5,-4,.2],[9.5,4,.2],[-9.5,4,.2],[9,-4,-4],[9,4,-4],[9,4,-1.2],[9,-4,-1.2]])
fg = np.array([[0,2,1],[0,3,2],[4,6,5],[4,7,6]], dtype=np.int64)
thr_mg = MucosaGuideSeatingThresholds(0.05,0.35,0.05,50.,3.0,5.)
R1 = Rotation.from_rotvec([0.19,-0.36,0.27]).as_matrix(); t1 = np.array([600.,0.,800.])
q_p02_0 = evaluate_mucosa_guide_seating_qc(vg, fg, v_sup, f_sup, (0.,0.,1.), thresholds=thr_mg)
q_p02_1 = evaluate_mucosa_guide_seating_qc(vg@R1.T+t1, fg, v_sup@R1.T+t1, f_sup, R1[:,2], thresholds=thr_mg)
print("P0-2:", (q_p02_0.status, round(q_p02_0.max_flange_undercut_depth_mm, 6)), (q_p02_1.status, round(q_p02_1.max_flange_undercut_depth_mm, 6)))
# Expected: ('FAIL', 4.0) both poses | Observed: ('PASS', 2.246914) at Pose 0 vs ('FAIL', 4.0) at Pose 1

# P0-3: Closed 2-manifold hourglass/exostosis ridge (true overhang ~2.0 mm, thr=0.5 mm) -> 0.0 mm PASS!
prof = [(-8.05,-5.),(8.05,-5.),(8.,-1.),(10.,-1.),(10.,0.),(-10.,0.),(-10.,-1.),(-8.,-1.)]
n = len(prof)
v_hg = np.array([[x,-20.,z] for x,z in prof] + [[x,20.,z] for x,z in prof])
cap = [(0,1,2),(0,2,7),(7,2,4),(7,4,5),(7,5,6),(2,3,4)]
f_hg = np.array(cap + [[k,n+(k+1)%n,(k+1)%n] for k in range(n)] + [[k,n+k,n+(k+1)%n] for k in range(n)] + [[n+a,n+c,n+b] for a,b,c in cap], dtype=np.int64)
gprof = [(-11.,-4.),(-10.3,-4.),(-10.3,.2),(10.3,.2),(10.3,-4.),(11.,-4.),(11.,2.),(-11.,2.)]
vg_s = np.array([[x,-4.,z] for x,z in gprof] + [[x,4.,z] for x,z in gprof])
gcap = [(0,1,2),(0,2,7),(2,3,6),(2,6,7),(3,4,5),(3,5,6)]
fg_s = np.array([[k,8+(k+1)%8,(k+1)%8] for k in range(8)] + [[k,8+k,8+(k+1)%8] for k in range(8)] + gcap + [[8+a,8+c,8+b] for a,b,c in gcap], dtype=np.int64)
q_p03 = evaluate_mucosa_guide_seating_qc(vg_s, fg_s, v_hg, f_hg, (0.,0.,1.), thresholds=MucosaGuideSeatingThresholds(0.05,0.35,0.05,50.,0.5,5.))
print("P0-3:", q_p03.status, q_p03.max_flange_undercut_depth_mm)
# Expected: FAIL, ~1.99 mm | Observed (9/9 poses): PASS, 0.0

# P1-1: Clean 2 mm cube rotated 1e-4 deg at (600,0,800) as STL soup -> falsely rejected by v32_u permutation!
bv = np.array([[a,b,z] for z in (0.,2.) for a,b in ((-1.,-1.),(1.,-1.),(1.,1.),(-1.,1.))])
vc = bv @ Rotation.from_euler("z", 1e-4, degrees=True).as_matrix().T + np.array([600.,0.,800.])
vsoup = vc[BOX_F.ravel()]; fsoup = np.arange(len(vsoup), dtype=np.int64).reshape(-1, 3)
try:
    _validate_and_quantize_stl_float32(vsoup, fsoup, strict=True)
    print("P1-1: ACCEPTED")
except MeshIOError as exc:
    print("P1-1 FALSELY REJECTED:", exc)

# P1-2: Near-vertical wall dy=1e-9 flips PASS/UNKNOWN across poses; dy=1e-8 passes with cov=1.59e-9!
w1e9 = np.array([[-10.,0.,.5],[10.,0.,.5],[10.,1e-9,1.5],[-10.,1e-9,1.5]])
thr_cd = CrestalDepthThresholds(0.,2.5,0.,1.5,2.5,1.8)
q_cd0 = evaluate_crestal_platform_depth_qc(CrestalPlatformSpec("R46",(0.,0.,0.),(0.,0.,-1.),2.), w1e9, QUAD_F, thresholds=thr_cd)
q_cd1 = evaluate_crestal_platform_depth_qc(CrestalPlatformSpec("R46",tuple(t1.tolist()),tuple((-R1[:,2]).tolist()),2.), w1e9@R1.T+t1, QUAD_F, thresholds=thr_cd)
print("P1-2:", (q_cd0.status, q_cd0.perimeter_coverage_fraction), (q_cd1.status, q_cd1.perimeter_coverage_fraction))
```
