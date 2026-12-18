# Cross-Module End-to-End Integration & Regression Audit (`XA-INTEGRATION-MAIN`)

**VERDICT: FAIL**
**Audited Commit SHA:** `83bbea4` (`main` including merges `#107`–`#119`: `V2-104`, `V2-109`, `V2-123`, `V2-115`, `V2-127`, `V2-124`, `V2-129`, `V2-126`, `V2-131`, `V2-125`, `V2-120`, `V2-103`, `V2-139`)
**Worktree / Branch:** `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/XA-INTEGRATION-MAIN` (`team/XA-INTEGRATION-MAIN`, 100% read-only audit; 0 code/test edits)
**Finding Counts:** `P0: 0 | P1: 3 | P2: 1 | P3: 0`

---

## 1. Contract & E2E Regression Suite Telemetry (`main @ 83bbea4`)
Executed via `resource_guard.py --kind python --wait` (`-q -n 1 --tb=short -p no:cacheprovider -rs`, `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`, asserting `ivn.__file__` & `ImplantVNLib.__file__` strictly inside `XA-INTEGRATION-MAIN`):
- **`tests/contracts/` (15 modules):** **`382 passed, 0 failed, 0 skipped`** in `207.41s` (4 expected `RuntimeWarning`s in `test_wp08_crown.py` testing degenerate-triangle mesh QC fail-closed paths).
- **`tests/e2e/` (4 modules):** **`15 passed, 0 failed, 0 skipped`** in `74.23s`.
- **Combined Baseline:** **`397 passed, 0 failed, 0 skipped`** — zero regressions in existing contracts or E2E flows.

---

## 2. Dual-Runtime Full-Chain Clinical Integration (`real_lower` & `real_upper`)
Executed identically on **`.venv` Python `3.14.6`** (`vtk=None`, NumPy fallback) AND **headless `PythonSlicer` `3.9.10`** (**VTK `9.2.20230607` active**, `ios_close_vtk=True`) via `ImplantVNLib.logic.real_sample.get_real_bundle(case_key)` (imports verified strictly inside `XA-INTEGRATION-MAIN`):

| Stage / Cross-Module Chain | `real_lower` (`.venv 3.14.6` / `Slicer 3.9.10 VTK`) | `real_upper` (`.venv 3.14.6` / `Slicer 3.9.10 VTK`) | Status |
| :--- | :--- | :--- | :--- |
| 1. `case_store` + `dicom_io` + `catalog` | `vol=(6,16,16)`, SHA-256 + HMAC verified, `cat_rev.diffs=0` | `vol=(6,16,16)`, SHA-256 + HMAC verified, `cat_rev.diffs=0` | PASS |
| 2. `reg_auto` + `reg_metrics` + `reg_stability` + `nav_export` | `27,457` real teeth pts, `SE(3) 1000 mm` `rms=0.00e+00`, `tre_drift=3.33e-16 / 2.22e-16`, `stable=True` | `20,725` real teeth pts, `SE(3) 1000 mm` `rms=0.00e+00`, `tre_drift=3.05e-16 / 2.50e-16`, `stable=True` | PASS |
| 3. `canal` (`centerline`, `continuity`, `clearance`) + `canal_step` | Real canal `n_ctrl=30, cert=True`; `SE(3) 1000 mm` drift `4.00e-14 / 1.23e-13`; VTK tube `1660` polys | Real canal `n_ctrl=17, cert=True`; `SE(3) 1000 mm` drift `3.15e-14 / 8.08e-14`; VTK tube `1660` polys | PASS |
| 4. `tooth_isolate` + `tooth_seg_step` | Real FDI 46 ROI `167.7 / 167.6 mm^3`, `self_int=0` (`marching_tets` / `flying_edges`) | Real FDI 16 ROI `180.4 / 180.1 mm^3`, `self_int=0` (genus-1 molar furcation `Euler=0` properly rejected fail-closed) | PASS |
| 5. `catalog_select` + `guide` + `guide_pipeline` + `plan_default` | `bsr=ivn=SYNTH-4.0x10.0`, watertight param mesh `144`f, drill `20.0 mm`, `gp_backend=numpy / vtk` | `bsr=ivn=SYNTH-4.0x10.0`, watertight param mesh `144`f, drill `20.0 mm`, `gp_backend=numpy / vtk` | PASS |
| 6. `crown` + `crown_tibase` + `bridge` | Crown `512`f, Ti-base `462.8 / 462.7 mm^3`, bridge `14,068 / 3,816`f (`self_int=0`, `2` connectors) | Crown `512`f, Ti-base `462.8 / 462.7 mm^3`, bridge `14,068 / 3,816`f (`self_int=0`, `2` connectors) | PASS |
| 7. `mucosa_guide_qc` + `occlusal_clearance_qc` + `guide_shrinkage_qc` + steps | All `PASS`, `phi_free=True`, `allow_nan=False`, **`ReviewGraph` 100% immutable** | All `PASS`, `phi_free=True`, `allow_nan=False`, **`ReviewGraph` 100% immutable** | PASS |

**Exonerated Cross-Module Checks (Zero False Positives):**
- `ToothSegStep.submit` vs `V2-131` `isolate_tooth` bool rejection: **CLEAN** (`ToothIsolationError` raised identically on both runtimes).
- `ivn.phi_f06_guard` vs `occlusal_clearance_qc` PHI/F06/Vietnamese parity: **CLEAN** (`clean_vi=True`, `compact_f06=False`, `zwsp_phi=False`, `dicom_tag=False` identical on both runtimes).

---

## 3. Confirmed Real Cross-Module Regressions (All Dual-Runtime Verified)

### `P1` — `XA-INT-01`: `ivn/decision/adapter.py:782-791` omits `V2-125` `P0-03` extended drill-tip canal-mask clearance (Planner vs Adapter `decide()` Parity Inversion)
- **Seam:** Merge `#116` (`V2-125`, `5ddaa39`) wired `drill_mask_canal_mm`, `drill_mask_canal_effective_mm`, `drill_mask_canal_collision`, and `drill_mask_canal_supplied=True` into `ivn/planner.py:1878-1924, 2150-2165` -> `ivn/safety_link.py:measure_safety`, closing Astra `P0-03`. `ivn/decision/adapter.py:782-791` (`build_candidate`, which shares `ivn/safety_link.py` for exact decision-boundary parity and backs `slicer/ImplantVN/ImplantVNLib/logic/implant_edit.py:770`) was never updated and never measures the extended drill solid against `masks["mandibular_canal"]` (and `adapter.py:606-608` does not even load `mandibular_canal` when only `clearance_drill_canal_*`/`collision_drill_canal` are requested).
- **Minimal Reproducer (identical on `.venv 3.14.6` & `PythonSlicer 3.9.10`):** `40^3` `0.5 mm` CBCT volume, implant `D=4.0, L=8.5` at `(10,10,17)` axis `(0,0,-1)` (`apex z=8.5`), `DrillKitSpec(drill_tip_length_mm=3.0)` (`drill tip z=5.5`), `mandibular_canal` mask with superior branch up to `z=6.5` (pierced by drill tip, `1.063 mm` clear of implant body), manual `CanalPath` at `z=1.0, r=0.5`, `error_budget_mm=0.2`, `decide()` constraint `>= 0.5 mm` and `collision_drill_canal == False`:
  - `planner.plan_candidates`: `body_clr=1.063`, `drill_clr=0.0`, **`collision_drill_canal=True`**, `clearance_canal_min_effective_mm=-0.2` -> `decide()` **`0 feasible (no_feasible=True)`**.
  - `decision.adapter.build_candidate`: `body_clr=1.063`, `drill_clr=2.000`, **`collision_drill_canal=False`**, `clearance_canal_min_effective_mm=+0.863` -> `decide()` **`1 feasible (no_feasible=False)`**.
- **Required Fix:** Evaluate the extended drill solid against `masks["mandibular_canal"]` (with analytic FOV check matching `planner.py:1880-1924`) inside `adapter.py` whenever `safety.canal.drill` and `mandibular_canal` mask are supplied, and pass all four `drill_mask_canal_*` arguments to `measure_safety(...)`.

### `P1` — `XA-INT-02`: `ivn/decision/adapter.py:591-655, 718` omits `V2-125` `P0-02` wider-apex (`apex_diameter_mm > diameter_mm`) envelope diameter
- **Seam:** Merge `#116` (`V2-125`, `5ddaa39`) updated `ivn/planner.py:814, 1812-1826, 2292` and `ivn/safety_link.py:235` to enclose flared implants (`apex_diameter_mm > diameter_mm`, permitted by `catalog.review_catalog(..., allow_wider_apex=True)`) with `max(diameter_mm, apex_diameter_mm)`. `ivn/decision/adapter.py:592-597` still constructs `Implant(..., diameter_mm=plan.diameter_mm)` even when `safety.catalog_review` supplies `apex_diameter_mm > plan.diameter_mm`, causing mask clearances (`canal`, `sinus`, `roots`, `width_deficit`, `sinus_lift`) to disagree with both `planner.py` AND `safety_link`'s own path clearance inside the same `Candidate`.
- **Minimal Reproducer (identical on `.venv 3.14.6` & `PythonSlicer 3.9.10`):** Flared implant `diameter_mm=3.5, apex_diameter_mm=6.0, length_mm=8.5` at `(10,10,16)` axis `(0,0,-1)`, lateral `mandibular_canal` mask at `x in [12.7, 14.5]` (`2.7 mm` from axis: coronal `r=1.75` clears, apical `r=3.0` collides), reviewed via `review_catalog(..., allow_wider_apex=True)`:
  - `planner.plan_candidates`: `clearance_canal_mm=0.0`, **`collision_canal=True`**, `clearance_canal_path_mm=-0.600`, `collision_canal_path=True`.
  - `decision.adapter.build_candidate`: `clearance_canal_mm=+0.312`, **`collision_canal=False`** (false safe mask result contradicting `planner.py` and its own `collision_canal_path=True`).
- **Required Fix:** Resolve `env_diameter_mm = max(plan.diameter_mm, reviewed_item.apex_diameter_mm)` from `safety.catalog_review` (when present) before constructing `Implant` and measuring mask clearances, width deficit, and sinus protrusion in `adapter.py` (also align `adapter._implant_in_fov` with `planner._cylinder_in_fov_analytic` in the same patch).

### `P1` — `XA-INT-03`: `ivn/guide.py:1366-1385` (`evaluate_fixation_pin_clearances`) bypasses `V2-120` uncertified `CanalPath` mask-coverage gate
- **Seam:** Merge `#117` (`V2-120`, `516efee`, merged after `V2-104`) added `ivn/canal.py:635` (`_require_certified_mask_coverage`) to fail closed whenever a `CanalPath` carries `provenance["mask_coverage_certified"] != True`. Because `CanalPath.bounded_polyline(conservative=True)` does not invoke `_require_certified_mask_coverage` and `ivn/guide.py:1366-1385` (`_validate_canal_runtime`) calls `item.bounded_polyline(conservative=True)` directly, surgical guide fixation-pin canal clearance accepts uncertified canal paths that implant planning rejects.
- **Minimal Reproducer (identical on `.venv 3.14.6` & `PythonSlicer 3.9.10`):** `uncert = CanalPath([[0,0,0],[10,0,0],[20,0,0]], 1.5, source="from_mask", provenance={"mask_coverage_certified": False})`:
  - `ivn.canal.implant_canal_clearance_mm(uncert, ...)` -> **raises `GeometryError`** (fail closed).
  - `ivn.guide.evaluate_fixation_pin_clearances([pin], canal_polylines=[uncert], min_pin_to_implant_mm=2, min_pin_to_pin_mm=3, min_pin_to_canal_mm=2, min_pin_to_sleeve_mm=2)` -> **silently returns `overall_status='PASS'`, `passed=True`, `min_canal_clearance_mm=8.270 mm`**.
- **Required Fix:** Enforce `_require_certified_mask_coverage(item, error_cls=GuideError)` in `ivn/guide.py:_validate_canal_runtime` (and/or inside `CanalPath.bounded_polyline(..., conservative=True)` so all downstream safety consumers fail closed uniformly).

### `P2` — `XA-INT-04`: `ivn/case_store.py:1251-1260` (`load_case_plan`) lacks `V2-139` duplicate-key / non-finite JSON rejection on `plan/plan.json`
- **Seam:** Merge `#119` (`V2-139`, `83bbea4`) hardened `ivn/catalog.py:_read_json` (`object_pairs_hook=_unique_keys`, `parse_constant=_reject_non_finite_constant`) to reject duplicate keys and `NaN`/`Infinity` in catalog JSON files. `ivn/case_store.py:1257` (`load_case_plan`), which feeds `plan/plan.json` directly into `ivn.catalog.review_catalog`, still parses via bare `json.loads(...)`.
- **Minimal Reproducer (identical on `.venv 3.14.6` & `PythonSlicer 3.9.10`):** Writing duplicate `"catalog_version"` (`"TAMPERED-V0"` then `"V1"`) and duplicate `"diameter_mm"` (`9.9` then `4.0`) into `plan/plan.json`:
  - `ivn.catalog.load_catalog_metadata` on duplicate-key JSON -> **raises `CatalogError`**.
  - `ivn.case_store.load_case_plan(case_dir, cat)` -> **silently accepts (`len(review.differences) == 0`)**.
- **Required Fix:** Use strict JSON parsing (`object_pairs_hook` rejecting duplicate keys + `parse_constant` rejecting `NaN`/`Infinity`) in `ivn/case_store.py:load_case_plan` (and `consent_and_rights.json` / `raw/manifest.json`).
