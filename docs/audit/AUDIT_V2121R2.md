VERDICT: PASS
# AUDIT-V2121R2 — Independent Opposite-Model Final Geometry & Governance Re-Audit of `V2-121 R3` (`4044b26c`)

- **Audited Commit SHA:** `4044b26c` (`team/AUDIT-V2121`, `Carbon High`'s `V2-121 R3`)
- **Main Base SHA:** `0ec9af4b`
- **Finding Counts:** `P0: 0 | P1: 0 | P2: 0 | P3: 1`
- **Scope & Read-Only Policy:** Strictly read-only on all code/tests/scripts (`0` edits outside `docs/audit/AUDIT_V2121R2.md`, `0` temp scripts left, `0` commits/merges/pushes). Verified identically on both `.venv` Python `3.14.6` (`numpy 2.5.5`, `scipy`, `pytest -n 2`) and headless `~/Applications/Slicer.app/Contents/bin/PythonSlicer` `3.9.10` (`numpy 1.26.4`, VTK `flying_edges` + `vtk_band`), with `ivn.__file__` and `ImplantVNLib.__file__` strictly inside `AUDIT-V2121` and all Python/Slicer invocations wrapped via `resource_guard.py --kind python --wait --`.

## 1. Main Compatibility, Static Gates, Pytest & Real Bundles (ALL PASS)
- **Live `main` Merge Compatibility:** `git merge-tree --write-tree main HEAD` against `main @ 0ec9af4b` -> **CLEAN** (`f413444791f3225c427166d81435ef6078cdbd80`, `0` conflicts).
- **Static Gates (ALL PASS):**
  - `git diff --check main...HEAD` -> clean (`0` whitespace/conflict markers).
  - `scripts/check_portability.py ivn slicer scripts` -> `OK: 0 portability violations found.`
  - `scripts/check_windows_readiness.py ivn slicer scripts` -> `Windows readiness: 268 files, 0 findings (advisory)`.
  - Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))`) on all 7 touched `.py` files (`ivn/guide_body.py`, `ivn/guide_pipeline.py`, `ivn/guide_window.py`, `tests/test_v2_121_guide_assembly_window_and_stop_astra_hotfix.py`, `slicer/ImplantVN/tests/test_u1_u4_lifecycle.py`, `tests/test_audit_v220.py`, `tests/test_v2_20_window_inspection.py`) -> `AST_3_9_OK 7`.
  - Circular-import order check (`guide_body -> guide_window -> guide_pipeline` and `guide_window -> guide_body -> guide_pipeline`) -> `PASS` on both `.venv 3.14.6` and `PythonSlicer 3.9.10`.
- **Pytest (`.venv 3.14.6`, `-q -n 2`, `IMPLANTVN_DEMO_BUNDLE_DIR=.../outputs/demo_bundles`):**
  - `tests/test_v2_121_guide_assembly_window_and_stop_astra_hotfix.py` -> **`18 passed`** (`158.08s`).
  - Aligned legacy + window/drill-stop suites (`slicer/ImplantVN/tests/test_u1_u4_lifecycle.py`, `tests/test_audit_v220.py`, `tests/test_v2_20_window_inspection.py`, `tests/test_v2_42_window_insertion_drillstop.py`, `tests/test_guide_window.py`) -> **`94 passed, 2 warnings`** (`282.97s`, **`112 passed, 0 failed`** total).
- **Headless `PythonSlicer 3.9.10` Real Bundles (`bench_a11_21_guide_speed.prepare` + `run_guide_from_pose(spacing_mm=0.23, prepare_only=True)`):**
  - `real_lower`: `BLOCKED_FAIL_CLOSED` on thin wall (`2.5812 mm < 3.0 mm - cận 0.3988 mm`), matching baseline.
  - `real_upper`: `PREPARED` (`iso=flying_edges, sdf=vtk_band, comp=1, genus=1, min_t=2.6456 mm, shell_vox=34811, ro=True`); 4/4 governance attacks (`recheck_out` overwrite, in-place `body.checks` mutation in `recheck()`, forged `guide.review_status="approved"`, `label=float("nan")`) blocked with `0` files written; clean `export_guide_preview` succeeded (`tris=48316, stl_genus=1, si=0`, STL header `DRAFT PREVIEW 0.23 mm - DO NOT PRINT`, `preview_only=True`, `review_status="draft"`, `approval_implied=False`, `requires_doctor_confirmation=True`).

## 2. Verification of All 5 `AUDIT_V2121R.md` Findings (ALL CLOSED)
1. **`P1-1` CLOSED (`ivn/guide_window.py:784-972`, `check_drill_stop`):**
   - Replaced coarse `bincount`/`cell_caps` with exact fine 2D polar Z-buffer (`dr <= 0.01 mm`, `r_out*dtheta <= 0.02 mm`, `max_z` occlusion over upward faces `tri_nz > 1e-6`, exact polar pixel area `0.5*(r_{i+1}^2 - r_i^2)*dtheta`, `valid_pix = (nz_buf >= 0.707) & (|z_buf - shoulder| <= tol_z)`), plus symmetric per-wing (`>= 50%` half-nominal = `3.994 mm²`) and per-bin (`>= 25%` bin-nominal = `0.1664 mm²`) floors.
   - Adversarial replay (`.venv 3.14.6` & `PythonSlicer 3.9.10`):
     - 3-layer `0.042 mm` (`31.7%` XY), 8-layer `0.020 mm` (`18.4%` XY -> reported `2.937 mm²` vs exact `2.934 mm²`), and random-phase 10-layer `0.014 mm` (`12.8%` XY -> reported `2.072 mm²`) overhangs -> **ALL REJECTED**.
     - 3-layer full-collar stack -> `21.079432 mm² <= exact 21.079432 + 1e-9` (strictly `<= 100%` union XY).
     - Overhanging `59°`, `45.5°` (`nz=0.700`), and `80°` (`nz=0.170`) roofs occluding lower flat shelves -> **ALL REJECTED** (`0.445 / 0.369 mm²`).
     - `44.5°` corrugated accordion (`7` strips, `46.7%` nominal XY) -> **REJECTED** (`7.465 mm²`).
     - Asymmetric `99.1%`-dropped right wing + vertical-walled `0.02 mm` wire -> **REJECTED** (`trái=10.270 mm², phải=0.096 mm² < 3.994 mm²`); asymmetric partial wings on both left & right (`12/12` bins `>= 25%` bin floor, `2.053 mm² < 3.994 mm²`) and partial-bin wire (`16/24` bins, `8/12` per wing) -> **ALL REJECTED**.
     - Coarse-triangulated flat shoulder (`n_sectors = 16, 32, 64`) -> **PASS** at exact `21.079432 mm²` (`cov = 1.0000`) and `SE(3) ||t|| = 1000 mm` invariant (`d_area = 0.00e+00`). Branch-cut `np.mod(atan2(-1e-300, 2.0), tau)` verified non-zero (`tau`) on both NumPy `2.5.5` and `1.26.4`.
   - *Informational test note (non-finding):* `tests/test_v2_121_guide_assembly_window_and_stop_astra_hotfix.py:1049` omits `(2.60, 2.50)` on the right-wing wire profile (leaving a `26.3°` ramp alongside the `0.02 mm` wire); the test still validly fails closed, and the pure vertical-walled `0.02 mm` wire was independently re-verified above.
2. **`P2-1` & `P3-2` CLOSED (`ivn/guide_pipeline.py:112-121,179-402,1019-1126,1211-1218,1389-1461,1498-1537`):**
   - `export_guide_preview` allowlists `recheck_out <= {"jaw_orientation", "sleeve_model"}`, rejects non-`dict` / non-finite / recursive approval claims, locks `preview_only=True`, and re-validates `prepared.metadata` and `prepared.guide` after `recheck()`.
   - Adversarial replay: `recheck_out` disallowed keys & nested approval payloads, in-place side-effect mutations inside `recheck()` (`body.checks["min_thickness_mm"]`, `body.params["thickness_mm"]`, `guide.provenance["verification"]`, `metadata["min_thickness_mm"]`, `metadata["timings_s"]["build"]`), `17/17` recursive camelCase/hyphenated/nested payloads in `extra_metadata`, `extra_timings_s` (`NaN`/`approved`), direct `_export` recursive claims in `body.checks`/`body.params`/`guide.provenance`, forged `GuideWindowResult`/`GuideBodyResult` fields (`body.label`, `review_status`, `requires_doctor_confirmation`, `labels`, `provenance`, `seats`), tampered `prepared_digest`, `dict` subclasses (`_ChecksSubDict`), and `NaN`/blank `label`/`offset_source`/`started` -> **ALL REJECTED** with `GuidePipelineError` and `0` files written. `PreparedGuide._verify_submitted` 2-arg type annotation verified.
3. **`P2-2` CLOSED (`ivn/guide_body.py:1528-1626,1864-1897`):**
   - Per-window Kuhn marching-tets local-patch Mayer-Vietoris `Delta_euler` (`d_chi_ind` and `d_chi_seq`), unconditional float32 `topo_f32` validation in both housing and non-housing branches, and float64 + float32 `_verify_window_opening` on every non-housing window.
   - Adversarial replay (`.venv 3.14.6` & `PythonSlicer 3.9.10`): `[w_two_walls, notch_rim2]`, `[w_two_walls]`, `[SLOT_WIN, notch_rim2]`, `[notch_rim2, SLOT_WIN]`, `[SLOT_WIN, notch_edge]`, `[notch_edge, SLOT_WIN]`, `[SLOT_WIN, w_two_walls]`, `[SLOT_WIN, notch_rim2]` with `opening_radius_mm` (`final_opening=True/False`), and overlapping valid windows `[w_val1, w_val2_ov]` -> **ALL REJECTED** with `GuideBodyError`. Valid `[SLOT_WIN]` -> **PASS** (`genus=3, f32_genus=3, is_closed_manifold=True, n_components=1`, `iso=flying_edges` on Slicer).
4. **`P3-1` CLOSED (`ivn/guide_window.py:1061-1109`, `_obb_sat_separated`):**
   - Rejects `14/14` invalid `tol` values (`NaN`, `±Inf`, `-1e-12`, `-0.01`, `bool`, `np.bool_`, `np.float64("nan")`, `np.int64(-1)`, `str`, `bytes`, `None`, `complex`) with `GuideWindowError`.
   - Scale-aware `roundoff_guard = 1e-12 * coord_scale`: **`0/200`** false separations on exact-touching face-vertex rotated OBBs (`tol=0.0` & `tol=0.25`) and **`0/100`** on exact-touching skew edge-to-edge OBBs (cross-product axis) at `||t|| = 900–1000 mm` in `.venv 3.14.6` (and **`0/100`** in `PythonSlicer 3.9.10`), with `100%` separation at `+1e-5 mm`.

## 3. Open Findings (`P0: 0 | P1: 0 | P2: 0 | P3: 1`)

### P3-1 (Advisory / Non-Blocking) — `ivn/guide_pipeline.py:1076,1078,1100-1125` (`export_guide_preview`): `isinstance(prepared, PreparedGuide)` + Repeated `prepared.guide` Attribute Reads Allow Stateful-Subclass In-Memory Swap
- **Root Cause:** Line `1076` uses `if not isinstance(prepared, PreparedGuide):` instead of exact `type(prepared) is not PreparedGuide` (unlike lines `1078`, `1080`, `294`, `297`), and reads `prepared.guide` 8 separate times across lines `1078–1125` rather than binding `guide = prepared.guide` once.
- **Deterministic Repro (verified on `.venv 3.14.6`):** Subclassing `PreparedGuide` with a stateful `@property def guide(self)` that returns the genuine `prep.guide` on accesses `1–6` (passing `verify_submitted`) and returns `replace(prep.guide, body=replace(prep.guide.body, checks={**prep.guide.body.checks, "min_thickness_mm": 999.0}))` on accesses `7–8` (`_validate_draft_governance_metadata` + `_export`) causes `export_guide_preview` to return `res.guide.body.checks["min_thickness_mm"] == 999.0`.
- **Impact & Boundedness:** Strictly P3 (non-blocking). `_export` re-validates `_validate_draft_governance_metadata(draft, guide)` against the swapped object, so this **cannot** modify the exported STL mesh bytes (bound to `draft["mesh_sha256"]`), STL draft header, or `metadata.json` on disk, nor forge any approval/clinical-ready claim.
- **Recommended Follow-Up Fix (2 lines):** Enforce `if type(prepared) is not PreparedGuide:` at `ivn/guide_pipeline.py:1076` and bind `guide = prepared.guide` once into a local variable used across lines `1078–1125`.

## 4. Verdict
**`VERDICT: PASS`** (`P0: 0 | P1: 0 | P2: 0 | P3: 1`). All 5 `AUDIT_V2121R.md` findings (`P1-1`, `P2-1`, `P2-2`, `P3-1`, `P3-2`) are closed and dual-runtime verified on `.venv 3.14.6` and `PythonSlicer 3.9.10` (`real_lower`/`real_upper`), with a clean `git merge-tree` against `main @ 0ec9af4b`. Ready to merge `V2-121 R3` (`4044b26c`).
