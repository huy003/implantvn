# Adversarial Core P0 Audit — `V2-168-P0-PLANNER-CATALOG`

- **VERDICT: FAIL**
- **Auditor:** Independent Opposite-Model Adversarial Core P0 Auditor (`Neon Extra`)
- **Branch / Worktree:** `team/AUDIT-V2168` (`/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2168`)
- **Audited Commit SHA: 05d58af** (`Carbon High` — `V2-168-P0-PLANNER-CATALOG`)
- **Main Base SHA: 983516e**
- **Finding Counts: P0: 2 | P1: 4 | P2: 3 | P3: 4**
- **Verification Level:** Synthetic / adversarial deterministic Python probes + targeted `pytest` (`164 passed` with in-memory `pydicom` stub in sandboxed Python `3.14`), static portability/Windows/Python 3.9 AST checks. (Not yet clinically validated; Lead to run `.venv` + `PythonSlicer 3.9.10` + `real_lower`/`real_upper` after fixes.)

---

## Executive Summary

`V2-168-P0-PLANNER-CATALOG` (`05d58af`) closes the synthetic test repros for `Astra P0-01` (Probe S), `P1-06`, `P1-07`, `P1-13`, `P2-18`, `P2-20`, `P2-21`, and `P2-22`, and passes all 164 targeted tests (`test_v2_168`, `test_v2_125`, `test_v2_139`, `test_catalog`) plus portability, Windows readiness, and Python 3.9 AST gates.

However, ruthless adversarial testing uncovered **2 critical P0 clinical-safety regressions/gaps** in the wider coronal collar (`Astra P0-04`) implementation and **4 P1 fail-closed / security gaps** across `_resolve_reviewed_catalog_items`, frustum sampling bounds, nested `units`, and `scan_catalog_phi`:

1. **`AUDIT-P0-01` (P0 — Missed Collar Collision & `+1.63–1.78 mm` False-Safe Clearance on Clinical `0.2 mm` CBCTs):** On any realistic `0.2 mm` CBCT (`160³`, default `MeasurementConfig`), `BatchClearanceEvaluator.measure(c_imp, ..., surface_pts=c_pts)` exceeds batch/lazy voxel caps and falls back to `clearance_to_structure(c_imp, ...)`, which **silently discards `c_pts`** and evaluates only the narrow body cylinder `c_imp` (`Ø4` instead of `Ø8`). A canal voxel physically intersecting the `Ø8` collar rim (`gap = 0.05 mm < half-voxel 0.10 mm`, true `order=0` surface-hit collision) reports `clearance_canal_mm = 1.634, collision_canal = False` and is **presented as SAFE by `ivn.decision.decide`**.
2. **`AUDIT-P0-02` (P0 — `SafetyLinkConfig` `CanalPath` & `PairSafetyConfig` Completely Ignore Wider Coronal Collar):** `plan_with_diagnostics` calls `measure_safety(plan, ...)` with nominal `plan.diameter_mm = 4.0` without propagating `platform_diameter_mm`/`collar_height_mm`. A `CanalPath` running `0.5 mm` **inside** the `Ø8` collar (`M(13.0, 5.5)`) and a neighboring implant **overlapping** the `Ø8` collar by `1.0 mm` report `collision_canal_path = False`, `clearance_canal_path_mm = 0.750`, `pair_overlap = False`, `pair_min_surface_distance_mm = 1.0`, `pair_violation_count = 0`, and are **presented as SAFE by `ivn.decision.decide`**.
3. **`AUDIT-P1-01` (P1 — Collar Frustum Slant-Step Violates K7 Conservative Lower-Bound Proof):** `_collar_frustum_surface_points` steps rings by vertical `collar_height_mm` instead of slant length `hypot(hc, rp - rb)` while subtracting the vertical-cylinder sampling bound of `c_imp`. Even at default `surface_step_mm = 0.1`, a voxel intersecting a flared collar (`perp_dist = 0.0062 mm`) reports `clearance_canal_mm = 0.116 > 0.0, collision_canal = False`.
4. **`AUDIT-P1-02` (P1 — Unvalidated Review Geometry in `_resolve_reviewed_catalog_items`):** Raw `float(...)` casts accept `ReviewedImplant("r", 3.0, True, 10.0)` as `1.0`, accept `NaN`/negative/`> length_mm` reviewed collar/platform values, and accept wider reviewed `platform_diameter_mm = 8.0` with omitted `collar_height_mm` (silently skipping collar collision checks).
5. **`AUDIT-P1-03` (P1 — Nested `units="cm"` Inside Sleeve `lip` Unlocks `READY_FOR_L6`):** `cat["components"][0]["lip"]["units"] = "cm"` passes `validate_commercial_catalog_bundle` with `status="READY_FOR_L6"`, `clinic_unlock_allowed=True`.
6. **`AUDIT-P1-04` (P1 — `scan_catalog_phi` Bypasses Unlock `READY_FOR_L6`):** `0010,0010=QA`, `[0010,0010]=QA`, `D.O.B.=1990`, `D.O.B.: 1990`, `M.R.N.=9911`, and `Me`/`Mc` combining marks (`\u20dd`) inside user paths/phones/emails (`"/U\u20ddsers/alice/case"`, `"09\u20dd12345678"`, `"alice\u20dd@clinic.vn"`) all bypass `scan_catalog_phi` and unlock `READY_FOR_L6`.

---

## Gate & Regression Suite Verification

| Check | Command / Scope | Result |
|---|---|---|
| Targeted Pytest (4 suites, in-memory `pydicom` stub) | `tests/test_v2_168_astra_p0_planner_catalog_hotfix.py`, `tests/test_v2_125_planner_p0_apex_drill_safety_astra_hotfix.py`, `tests/test_v2_139_catalog_l6_and_select_p0_astra_hotfix.py`, `tests/test_catalog.py` | **164 passed, 0 failed** (`3.13s`) |
| Static Portability | `python3 scripts/check_portability.py ivn slicer scripts` | **PASS** (`0 portability violations found`) |
| Windows Readiness | `python3 scripts/check_windows_readiness.py ivn slicer scripts` | **PASS** (`276 files, 0 findings (advisory)`) |
| Python 3.9 AST Parse | `ast.parse(..., feature_version=(3, 9))` on `ivn/planner.py`, `ivn/catalog.py`, `ivn/catalog_select.py`, `ivn/plan_default.py`, `tests/test_v2_125_...py`, `tests/test_v2_168_...py` | **PASS** (`6/6 PY39 AST OK`) |

---

## Astra `XA-VERIFY-FIXES` (`83bbea4`) Closure Matrix

| Astra ID | Area | Checklist Verdict | Notes / Remaining Audit Findings |
|---|---|---|---|
| **P0-01** | `ivn/planner.py` (`_resolve_reviewed_catalog_items`, Probe S) | **PARTIAL (P1)** | Probe S (`mode="review"`, Ø3→6, `M(12.5,14.5)`) + `SE(3) 1000 mm` + conflicting item/review apex PASS; however `_resolve_reviewed_catalog_items` lacks validation on reviewed `apex`/`platform`/`collar` (`AUDIT-P1-02`). |
| **P0-04** | `ivn/planner.py`, `ivn/catalog.py`, `ivn/catalog_select.py` (Probe L collar) | **FAIL (2 P0 · 1 P1 · 1 P2)** | Small-volume synthetic Probe L passes, but `BatchClearanceEvaluator` fallback discards collar `c_pts` on `0.2 mm` CBCTs (`AUDIT-P0-01`), `SafetyLinkConfig` (`CanalPath` & `Pairs`) ignores wider collar (`AUDIT-P0-02`), frustum slant-step violates K7 conservative lower bound (`AUDIT-P1-01`), and truncated sinus drops witnessed body collision (`AUDIT-P2-02`). |
| **P1-06** | `ivn/planner.py` (`MappingProxyType` frame) | **PASS (minor P2)** | `MappingProxyType({"frame": "RAS"})` rejected with `PlannerError`, `CBCT_LPS` accepted; unhashable `{"frame": ["RAS"]}` leaks raw `TypeError` (`AUDIT-P2-03`). |
| **P1-07** | `ivn/planner.py`, `ivn/plan_default.py`, `ivn/catalog.py`, `ivn/catalog_select.py` (`component="pin"`) | **PASS** | `pin`, `PIN`, `sleeve`, `abutment`, `"implant "`, `123`, `False` rejected across all entry points (including `plan_default` with `planned_size=None` and `(4, 10)`). |
| **P1-08** | `ivn/catalog.py` (nested `units="cm"`) | **FAIL (P1)** | 6 targeted spots + flat steps + combined `drill_kit` reject `units="cm"`, but `components[0]["lip"]["units"] = "cm"` unlocks `READY_FOR_L6` (`AUDIT-P1-03`). |
| **P1-12** | `ivn/catalog.py` (`scan_catalog_phi`) | **FAIL (P1)** | `(0010,0010)=QA`, `00100010`, `0010:0010`, `D.O.B=1990`, `P\u20ddatientName=QA` caught with zero echo & Vietnamese `"Hàm dưới: răng 46"` clean; but `0010,0010=QA`, `D.O.B.=1990`, `M.R.N.=9911`, and `\u20dd` in paths/phones/emails unlock `READY_FOR_L6` (`AUDIT-P1-04`). |
| **P1-13** | `ivn/catalog.py:87-97`, `tests/test_v2_125:201` | **PASS** | Public `CatalogItem` still rejects `apex_diameter_mm > diameter_mm`; `test_v2_125` passes. |
| **P2-15** | `ivn/planner.py` (`_cylinder_fov_gap_mm`) | **PARTIAL (P2)** | Flush tangency (`0°/20°/37°/73°`, including `SE(3) 1000 mm`) & tilted `-1.9e-8` exact; however `radius_mm=True` / `np.bool_(True)` silently accepted as `1.0` (`AUDIT-P2-01`). |
| **P2-18** | `ivn/plan_default.py` (`_validate_planned_size_pair`) | **PASS (minor P2)** | Rejects `True`/`np.bool_`/`"3"`/`NaN`/`Inf`/`<=0`/`complex` with `PlanningPresetError`; `(10**400, 10.0)` leaks raw `OverflowError` (`AUDIT-P2-03`). |
| **P2-20** | `ivn/catalog_select.py` (`_validate_pose_lps`) | **PASS** | Rejects `diag(1.00004)`, `diag(1.000004)`, `diag(1.0000006)`, `det=-1` reflections, `1e-5` shear, and bottom-row perturbation. |
| **P2-21** | `ivn/catalog.py`, `ivn/catalog_select.py` (`apical_diameter_mm` alias + collar load) | **PASS (minor P3)** | `load_catalog` -> `ParametricImplantSpec.from_entry(it).radius_at_depth(0.5) == 3.5` and `apical_diameter_mm=3.0` roundtrip cleanly; minor tolerance mismatch at `1e-10` (`AUDIT-P3-01`). |
| **P2-22** | `ivn/catalog_select.py` (`select_catalog_refs` ref strip/dedup) | **PASS** | Rejects `"A"` vs `" A "` and NBSP duplicates across both `bsr_euclid` and `ivn_maxscore`; returns stripped ref. |

---

## Detailed Findings

### P0 Findings (Release-Blocking Clinical Safety)

#### `AUDIT-P0-01` — Wider Coronal Collar Frustum Surface (`c_pts`) Silently Dropped on `BatchClearanceEvaluator` Fallback on Realistic `0.2 mm` CBCTs

- **Severity:** `P0`
- **Locations:**
  - `ivn/planner.py:1770-1795` (`_eval_clearance_optional`)
  - `ivn/planner.py:2117-2124` (`c_imp = Implant(entry_lps=p, apex_lps=c_end, diameter_mm=body_env_diam, ...)`)
  - Interacting with `ivn/geom/batch.py:278-354` (`BatchClearanceEvaluator.measure` fallback to `clearance_to_structure(imp, ...)`)
- **Root Cause:**
  To measure clearance from a wider coronal collar frustum (`platform_diameter_mm=8.0 > body_env_diam=4.0`), `planner.py:2117-2123` constructs a dummy `Implant` (`c_imp`) using **`diameter_mm = body_env_diam` (`4.0 mm`)** and passes precomputed frustum surface points `surface_pts=c_pts, ijk_pts=c_ijk` into `BatchClearanceEvaluator.measure(c_imp, ...)`.
  On small synthetic volumes (`41³`, `0.5 mm`), the batch EDT cache `_sub_edt` fits under `_MAX_BATCH_EDT_VOXELS` (`2,000,000`), so `_try_eval_cached_edt` evaluates `c_pts`.
  However, on a **clinical-resolution `0.2 mm` CBCT** (`160³ = 4.1M` voxels — smaller than `real_lower` `450×550×550` and `real_upper` `262×394×394`) with **default `MeasurementConfig` (`roi_padding_mm=15.0`)**:
  1. The batch ROI exceeds `2,000,000` voxels (`_sub_edt is None`).
  2. The lazy local crop around the `Ø8` collar (`40×40×10` voxels) padded by `_LAZY_BATCH_MARGIN_MM=8.0` (`1.33M > 600k`) and `_EDT_INITIAL_MARGIN_MM=6.0` (`724k > 600k`) ALSO exceeds `_LAZY_BATCH_EDT_VOXELS` (`600,000`).
  3. Execution falls through to `ivn/geom/batch.py:348`: `clearance_to_structure(c_imp, ...)`, which **completely ignores `surface_pts=c_pts` / `ijk_pts=c_ijk`** and re-samples `implant_surface_points(c_imp)` at the **narrow `Ø4.0 mm` cylinder**!
  Because `_collar_frustum_contains_mask` (`ivn/planner.py:1689-1728`) only tests whether voxel *centers* satisfy `radial <= r_at_t`, any structure voxel whose center sits outside `r_at_t` — including a voxel **physically intersecting the `Ø8` collar rim (`order=0` surface hit)** or sitting `0.2–1.0 mm` outside the collar — is completely missed.
- **Deterministic Repro:**
  ```python
  import numpy as np
  from ivn.catalog import CatalogItem
  from ivn.decision import Constraint
  from ivn.geom.dicom_io import Volume
  from ivn.geom.grid import LabelMap
  from ivn.planner import (
      AnatomyMasks, CatalogMetadata, MeasurementConfig, PlannerConfig, PlannerInput,
      ProstheticTarget, SearchGridConfig, plan_with_diagnostics,
  )
  from tests import test_v2_125_planner_p0_apex_drill_safety_astra_hotfix as p125

  vol = Volume(np.zeros((160, 160, 160), dtype=np.int16), np.diag([0.2, 0.2, 0.2, 1.0]),
               (0.2, 0.2, 0.2), "FINE_HIT", {"frame": "CBCT_LPS"})
  bone = LabelMap(np.ones(vol.data.shape, dtype=bool), vol.affine)
  canal = np.zeros(vol.data.shape, dtype=bool)
  canal[50, 80, 100] = True  # center (20.00, 16.00, 10.00), cell x in [19.90, 20.10]
  it = CatalogItem("M", "X", "COL1", 4.0, 10.0, "standard", "P",
                   apex_diameter_mm=3.0, platform_diameter_mm=8.0, collar_height_mm=2.0)
  # Platform at x=15.95 -> Ø8 collar rim reaches x=19.95, intersecting canal voxel cell [19.90, 20.10] by 0.05 mm!
  inp = PlannerInput(
      case_ref="FINE_HIT", volume=vol,
      masks=AnatomyMasks(bone=bone, mandibular_canal=LabelMap(canal, vol.affine)),
      prosthetic=ProstheticTarget(46, (15.95, 16.0, 10.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
      catalog=(it,), catalog_meta=CatalogMetadata("T", "1", p125.REVIEWER, "synth"),
      config=PlannerConfig(SearchGridConfig((0.0,), (0.0,), (0.0,), (0.0,), (), 4),
                           MeasurementConfig("1", p125.REVIEWER, 1.0, 0.0)),
  )
  cand = plan_with_diagnostics(inp).candidates[0]
  dec = p125._decide_single(
      cand,
      [Constraint("c", "clearance_canal_mm", ">=", 1.5, source="f"),
       Constraint("f", "collision_canal", "==", False, source="f")],
      "clearance_canal_mm",
  )
  ```
- **Observed:**
  - Surface-hit collision (`x_rim=19.95` vs voxel `[19.90, 20.10]`, true `clearance=0.0, collision=True`): **`clearance_canal_mm = 1.634`, `collision_canal = False`**, `dec.presented == ['COL1__p0000__none']`, `dec.rejected == {}`!
  - Near-collar (`x=20.2` vs `x_rim=20.0`, true gap `0.2 mm`, true conservative bound `0.0 mm`): **`clearance_canal_mm = 1.784`, `collision_canal = False`** (`+1.784 mm` optimistic error).
  - Collar gap `1.0 mm` (`x=21.0` vs `x_rim=20.0`): **`clearance_canal_mm = 2.584`, `collision_canal = False`** (measured from `Ø4` body at `x=18.0`, off by `+2.0 mm`).
- **Required Fix:**
  Never pass a narrow `c_imp` relying on `BatchClearanceEvaluator` cache hits. Either (a) evaluate collar surface points `c_pts`/`c_ijk` directly through `_edt_distances_at_points` + `_sample_mask_order0_hit` + `_collar_frustum_contains_mask` (using exact frustum sampling bound, see `AUDIT-P1-01`) in a dedicated frustum clearance path independent of `clearance_to_structure(c_imp)` fallback, or (b) add an explicit `surface_pts`/`ijk_pts`/`sampling_bound_mm` / frustum-aware path in `BatchClearanceEvaluator`/`clearance_to_structure` so the fallback ALWAYS evaluates the exact frustum surface and interior.

---

#### `AUDIT-P0-02` — `SafetyLinkConfig` (`CanalPath` & `PairSafetyConfig`) Completely Ignores Wider Coronal Collar (`platform_diameter_mm` / `collar_height_mm`)

- **Severity:** `P0`
- **Locations:**
  - `ivn/planner.py:2402-2411` (`plan = ImplantPlan(..., diameter_mm=item.diameter_mm, ...)`)
  - `ivn/planner.py:2448-2464` (`measure_safety(...)` passes `apex_diameter_mm` only, never `platform_diameter_mm` / `collar_height_mm`)
  - `ivn/safety_link.py:230-237` (`_implant_of`), `ivn/safety_link.py:358`, `ivn/safety_link.py:448-455` (`ImplantSolid.from_plan`)
- **Root Cause:**
  While `planner.py:2462` forwards `apex_diameter_mm=item.apex_diameter_mm` to `measure_safety` (matching `test_v2_125:250-262`), it omits `platform_diameter_mm` and `collar_height_mm`. Consequently, inside `measure_safety`:
  1. `clearance_canal_path_mm` / `collision_canal_path` / `clearance_canal_min_effective_mm` build `_implant_of(plan, eff_apex_d)` using only `max(plan.diameter_mm, eff_apex_d) = 4.0 mm`, ignoring an `8.0 mm` coronal collar.
  2. `pair_min_surface_distance_mm` / `pair_overlap` / `pair_violation_count` build `ImplantSolid.from_plan(plan, ..., apex_diameter_mm=eff_apex_d)` using `platform_diameter_mm = plan.diameter_mm = 4.0 mm`, ignoring an `8.0 mm` coronal collar.
- **Deterministic Repro:**
  ```python
  from ivn.canal import CanalPath
  from ivn.catalog import CatalogItem
  from ivn.decision import Constraint
  from ivn.multi_implant import ImplantSolid
  from ivn.planner import plan_with_diagnostics
  from ivn.safety_link import CanalSafetyConfig, PairSafetyConfig, SafetyLinkConfig
  from tests import test_v2_125_planner_p0_apex_drill_safety_astra_hotfix as p125

  vol = p125._make_volume()
  it = CatalogItem("M", "X", "COL1", 4.0, 10.0, "standard", "P",
                   apex_diameter_mm=3.0, platform_diameter_mm=8.0, collar_height_mm=2.0)
  # CanalPath at (13.0, y, 5.5) sits 0.5 mm INSIDE the Ø8 collar (collar radius=3.5 at depth 0.5)!
  path_hit = CanalPath([[13.0, 5.0, 5.5], [13.0, 15.0, 5.5]], 0.25)
  # Neighbour at x=15.0 (Ø4, spans x in [13.0, 17.0]) OVERLAPS the Ø8 collar (x in [6.0, 14.0]) by 1.0 mm!
  neighbour = ImplantSolid.cylinder("n_collar", (15.0, 10.0, 5.0), (0.0, 0.0, 1.0), 10.0, 4.0)
  safety = SafetyLinkConfig(
      canal=CanalSafetyConfig(path_hit, None),
      pairs=PairSafetyConfig((neighbour,), min_surface_distance_mm=0.5, max_axis_angle_deg=15.0),
  )
  cand = plan_with_diagnostics(p125._make_p(vol=vol, catalog=(it,), mandibular_canal=None, safety=safety)).candidates[0]
  dec = p125._decide_single(
      cand,
      [
          Constraint("c1", "clearance_canal_path_mm", ">=", 0.5, source="f"),
          Constraint("c1e", "clearance_canal_path_effective_mm", ">=", 0.5, source="f"),
          Constraint("c2", "collision_canal_path", "==", False, source="f"),
          Constraint("c3", "clearance_canal_min_effective_mm", ">=", 0.5, source="f"),
          Constraint("c4", "pair_min_surface_distance_mm", ">=", 0.5, source="f"),
          Constraint("c5", "pair_overlap", "==", False, source="f"),
          Constraint("c6", "pair_violation_count", "==", 0, source="f"),
      ],
      "clearance_canal_path_mm",
  )
  ```
- **Observed:**
  - `clearance_canal_path_mm = 0.750`, `collision_canal_path = False`, `clearance_canal_min_effective_mm = 0.750` (expected `0.0, True, <= 0.0`)
  - `pair_min_surface_distance_mm = 1.0`, `pair_overlap = False`, `pair_violation_count = 0` (expected `0.0, True, >= 1`)
  - `dec.presented == ['COL1__p0000__none']`, `dec.rejected == {}` — **penetrating & overlapping collar implant presented as SAFE!**
- **Required Fix:**
  Forward `platform_diameter_mm` and `collar_height_mm` into `measure_safety` and evaluate both the body frustum/envelope AND the coronal collar frustum (exact `ImplantSolid` frustum for `pairs`, plus collar segment/envelope for `CanalPath`), taking the minimum clearance and logical OR of collisions/overlaps.

---

### P1 Findings (Fail-Closed / Conservative Bound / PHI & Unit Guard Bypasses)

#### `AUDIT-P1-01` — Collar Frustum Slant-Step Under-Bounding Violates K7 Conservative Lower-Bound Proof (Even at Default `surface_step_mm=0.1`)

- **Severity:** `P1`
- **Locations:**
  - `ivn/planner.py:1664-1686` (`_collar_frustum_surface_points`, line 1681: `int(collar_height_mm / step_mm) + 1`)
  - `ivn/planner.py:2117-2123`, `ivn/geom/batch.py:222` (`conservative_clearance_bound_mm(c_imp, ...)`)
- **Root Cause:**
  `_collar_frustum_surface_points` determines axial ring count from pure vertical height `collar_height_mm / step_mm` instead of frustum sidewall slant length `math.hypot(collar_height_mm, platform_radius_mm - body_radius_mm)`. Meanwhile, `BatchClearanceEvaluator` subtracts `conservative_clearance_bound_mm(c_imp, ...)` calculated from vertical cylinder `c_imp` (`diameter_mm = body_env_diam`, `length_mm = collar_height_mm`), under-accounting for sidewall spacing by `0.135–0.913 mm` even at default `step_mm = 0.1` (`D=4, P=8, hc=0.5` -> true slant half-step `0.2062 mm` vs assumed `0.0709 mm`; `hc=0.15` -> `1.0028 mm` vs `0.0903 mm`).
- **Deterministic Repro (100% default `surface_step_mm=0.1`):**
  - `vol = Volume(np.zeros((110, 110, 110), np.int16), np.diag([0.1, 0.1, 0.1, 1.0]), (0.1, 0.1, 0.1), "SLANT_DEF", {"frame": "CBCT_LPS"})`
  - `CatalogItem("M", "X", "D01", 2.0, 5.0, "standard", "P", platform_diameter_mm=10.0, collar_height_mm=0.5)` at `(5.05, 5.0, 2.05)`
  - Canal voxel `(k=24, j=50, i=73)` at `(7.30, 5.00, 2.40)` -> depth `t = 0.35`, radial `r = 2.25` vs frustum `r_at_t = 2.20` -> perpendicular center-to-frustum distance `= 0.05 / sqrt(65) = 0.0062 mm` (voxel box `[2.20, 2.30] × [0.30, 0.40]` **physically intersects the frustum**!).
- **Observed:** `clearance_canal_mm = 0.116`, `collision_canal = False` (violates K7 conservative lower-bound proof `reported <= true_distance = 0.0`!). Same violation occurs at `step_mm=0.5, sp=0.25, hc=1.0`: `true=0.0606 mm` intersecting voxel -> `reported = 0.092, collision = False`.
- **Required Fix:**
  Compute `slant_len = math.hypot(collar_height_mm, platform_radius_mm - body_radius_mm)` and use `n_z = max(2, int(math.ceil(slant_len / step_mm)) + 1)` in `_collar_frustum_surface_points`, AND compute the exact frustum sampling bound from `max(0.5 * hypot(slant_step, max_arc), 0.5 * hypot(top_rad_step, max_arc))` using `max(rp, rb)`.

---

#### `AUDIT-P1-02` — `_resolve_reviewed_catalog_items` Lacks Validation on Reviewed `apex_diameter_mm`, `platform_diameter_mm`, and `collar_height_mm`

- **Severity:** `P1`
- **Locations:**
  - `ivn/planner.py:1203-1238` (`_resolve_reviewed_catalog_items`)
  - `ivn/catalog.py:407-417` (`ReviewedImplant` has no `__post_init__`)
- **Root Cause:**
  `_resolve_reviewed_catalog_items` converts `rev_item.apex_diameter_mm`, `platform_diameter_mm`, and `collar_height_mm` with raw `float(...)` without rejecting `bool`/`str`/`NaN`/`Inf`/`<= 0`/`>= length_mm`, and without re-enforcing the invariant `collar_height_mm > 0` when `platform_diameter_mm != diameter_mm` or `collar + dome < length_mm`.
- **Deterministic Repros:**
  1. `ReviewedImplant("r", 3.0, True, 10.0)` with Probe S (`it_review` omitting apex, `M(12.5, 14.5)`): silently coerced `True -> 1.0`, returning **`clearance_canal_mm = 0.39, collision_canal = False`** instead of failing closed! (`"6.0"` string is also silently coerced.)
  2. Duck-typed review item with `platform_diameter_mm=8.0, collar_height_mm=None` (or `collar_height_mm=float("nan")` or `-2.0`) on Probe L (`M(13.0, 5.5)`): `has_wider_collar` evaluates to `False`, silently skipping the collar check and returning **`collision_canal = False, clearance_canal_mm = 0.394`**!
  3. Duck-typed review item with `collar_height_mm=15.0` (`> length_mm=10.0`), `platform_diameter_mm=float("nan")`, `platform_diameter_mm=-8.0`, or `platform_diameter_mm=True` / `collar_height_mm=True`: all silently accepted instead of raising `SafetyLinkError`/`PlannerError`.
- **Required Fix:**
  Validate all reviewed fields (`rev_apex`, `rev_plat`, `rev_collar`) strictly via `_require_finite_float` (wrapping into `SafetyLinkError`), validate `0 <= eff_collar < it.length_mm`, `eff_collar + it.apical_dome_height_mm < it.length_mm`, and reject `eff_plat != it.diameter_mm` when `eff_collar == 0.0`. Also add `__post_init__` validation to `ReviewedImplant` in `ivn/catalog.py`.

---

#### `AUDIT-P1-03` — Nested `units="cm"` Inside Documented Sleeve `lip` Sub-Object Still Unlocks `READY_FOR_L6`

- **Severity:** `P1`
- **Locations:**
  - `ivn/catalog.py:2058-2092` (`_validate_commercial_dicts`, sleeve `lip` validation)
  - `ivn/catalog.py:1118-1121` (`commercial_catalog_TEMPLATE.json` documents `components[*].lip` with `diameter_mm` and `height_mm`)
- **Root Cause:**
  `V2-168` added 6 manual `if "units" in ...` checks (`items`, `components`, `handpiece`, `drill_stop`, `drill_protocol`, `steps`), but omitted `components[*].lip` (and arbitrary nested sub-dicts).
- **Deterministic Repro:**
  ```python
  cat, kit = t139._valid_commercial_bundle()
  cat["components"][0]["lip"]["units"] = "cm"
  rep = t139._run_bundle(tmp_path, cat, kit, tag="lip_units")
  ```
- **Observed:** `rep["status"] == "READY_FOR_L6"`, `rep["clinic_unlock_allowed"] is True`, `rep["errors"] == []`.
- **Required Fix:**
  Add a recursive `_scan_nested_units(obj, target=...)` walker in `_validate_commercial_dicts` (analogous to `scan_catalog_phi` and `scan_placeholder_markers`) rejecting ANY `"units"` key anywhere in `catalog` or `kit` whose value is not exact `"mm"` (and checking `load_catalog` metadata if desired).

---

#### `AUDIT-P1-04` — `scan_catalog_phi` Misses Comma-Separated/Bracketed DICOM Tags, Trailing-Dot `D.O.B.`/`M.R.N.`, and `Me`/`Mc` Combining Marks in Paths/Phones/Emails (Unlocking `READY_FOR_L6`)

- **Severity:** `P1`
- **Locations:**
  - `ivn/catalog.py:716` (`_PHI_PATIENT_MARKER_RE`: missing trailing `\.?` on dotted abbreviations)
  - `ivn/catalog.py:722-730` (`_PHI_DICOM_HEX_TAG_RE`: missing bare/bracketed comma-separated `0010,0010`)
  - `ivn/catalog.py:783-786, 834-870` (`_normalize_phi_text` strips only `Cf`, NOT `Mc`/`Me`, while `_PHI_USER_PATH_RE`, `_PHI_EMAIL_RE`, `_PHI_PHONE_*`, `_PHI_ID_*` only scan `cleaned`, not `folded`)
- **Root Cause:**
  1. `_PHI_DICOM_HEX_TAG_RE` matches `(0010,0010)`, `0010:0010`, and `00100010`, but not `0010,0010=QA` or `[0010,0010]=QA`.
  2. `_PHI_PATIENT_MARKER_RE` has `d[._-]?o[._-]?b` and `m[._-]?r[._-]?n` with no optional trailing dot, missing standard `D.O.B.=1990`, `D.O.B.: 1990`, and `M.R.N.=9911`.
  3. `_normalize_phi_text` leaves Unicode combining enclosing/spacing marks (`Me`/`Mc`, e.g., `\u20dd` — the exact `Astra P1-12` bypass character!) intact in `cleaned`, so paths/phones/emails with `\u20dd` evade detection. Per `ivn/phi_f06_guard.py:98-100`, Vietnamese uses strictly `Mn` combining marks (never `Mc`/`Me`), so stripping `("Cf", "Mc", "Me")` in `_normalize_phi_text` causes zero Vietnamese false positives.
- **Deterministic Repro (verified end-to-end through `validate_commercial_catalog_bundle`):**
  Every payload below placed in `cat["source_note"]` returns `scan_catalog_phi(...) == []` AND unlocks `validate_commercial_catalog_bundle` with **`status="READY_FOR_L6"`, `clinic_unlock_allowed=True`, `phi_detected=False`**:
  - `"0010,0010=QA"` (and `"[0010,0010]=QA"`)
  - `"D.O.B.=1990"` (and `"D.O.B.: 1990"`)
  - `"M.R.N.=9911"`
  - `"/U\u20ddsers/alice/case"`
  - `"09\u20dd12345678"`
  - `"alice\u20dd@clinic.vn"`
- **Required Fix:**
  1. Strip `("Cf", "Mc", "Me")` in `_normalize_phi_text` (also hardening `scan_placeholder_markers` against `\u20dd` obfuscation).
  2. Allow optional trailing `\.?` on dotted abbreviations in `_PHI_PATIENT_MARKER_RE` (`d[._-]?o[._-]?b\.?`, `m[._-]?r[._-]?n\.?`, `b[._-]?n\.?`, etc.).
  3. Extend `_PHI_DICOM_HEX_TAG_RE` to match bare/bracketed comma-separated `(?<![0-9a-fA-F])<group>\s*[,:]\s*[0-9a-fA-F]{4}(?![0-9a-fA-F])`.

---

### P2 Findings (Moderate — Type Safety / Fail-Closed Edge Cases)

#### `AUDIT-P2-01` — `_cylinder_fov_gap_mm` / `_cylinder_in_fov_analytic` Silently Accept `radius_mm=True` / `np.bool_(True)`

- **Severity:** `P2`
- **Location:** `ivn/planner.py:1455` (`_cylinder_fov_gap_mm`)
- **Root Cause:** `not math.isfinite(radius_mm) or radius_mm <= 0.0` does not guard `isinstance(radius_mm, (bool, np.bool_))` (or non-real types), so `True` is silently treated as `1.0 mm`.
- **Repro:**
  `_cylinder_fov_gap_mm((5.0, 5.0, 2.0), (5.0, 5.0, 12.0), True, (20, 20, 20), np.eye(4))` returns `2.0` (`_cylinder_in_fov_analytic` returns `True`); same for `np.bool_(True)`.
- **Fix:** Check `if isinstance(radius_mm, (bool, np.bool_)) or not isinstance(radius_mm, (int, float, np.number)): return -math.inf` (and guard boolean `entry_lps`/`apex_lps` elements).

#### `AUDIT-P2-02` — `_eval_clearance_optional` with `_TruncatedSinusMask` + Wider Collar Erases Already-Witnessed Body Collision

- **Severity:** `P2`
- **Location:** `ivn/planner.py:1755-1795` (`_eval_clearance_optional`)
- **Root Cause:** When `maxillary_sinus` touches the FOV boundary (`_TruncatedSinusMask`) and the implant body `imp` witnesses a true collision (`col=True, val=0.0`), line 1773 still invokes `evaluator.measure(c_imp, ...)`. Because `c_imp` does not overlap the sinus, `_structure_inside_implant` raises `GeometryError("truncated_sinus")`, which line 1780 catches and returns `(None, None, None, None)` — discarding the already-witnessed body collision `collision_sinus=True`! Conversely, when a truncated sinus collides only with the collar (not the body), line 1763 returns `(None, None, None, None)` before checking the collar. (Fail-closed `None`, so P2 rather than P0/P1.)
- **Repro:** `sinus_trunc[0, 0, 0] = True; sinus_trunc[20, 20, 20] = True` (inside `Ø4` body, outside `Ø8` collar) with Probe L `CatalogItem` -> `clearance_sinus_mm = None, collision_sinus = None` instead of `0.0, True`.
- **Fix:** Short-circuit when `col is True` (already `0.0, True`), and on `GeometryError` from `imp` still test collar collision via `_collar_frustum_contains_mask` + surface order-0 hit before returning `None`.

#### `AUDIT-P2-03` — Raw `OverflowError` / `TypeError` Leaks Past Domain Exception Boundaries in Newly Added Validators

- **Severity:** `P2`
- **Locations:**
  1. `ivn/catalog.py:104, 111` (`CatalogItem.__post_init__`): `collar_height_mm=10**400` and `apical_dome_height_mm=10**400` raise raw `OverflowError` instead of `CatalogError`.
  2. `ivn/plan_default.py:257` (`_validate_planned_size_pair`): `plan_default(..., planned_size=(10**400, 10.0))` raises raw `OverflowError` instead of `PlanningPresetError`.
  3. `ivn/planner.py:881` (`_validate_volume`): `MappingProxyType({"frame": ["RAS"]})` raises raw `TypeError: cannot use 'list' as a set element` instead of `PlannerError`.
- **Fix:** Catch `OverflowError` on `float(...)` (or compare `abs(val) > float_info.max`) in `CatalogItem` & `_validate_planned_size_pair`, and check `not isinstance(vframe, str) or vframe not in _VALID_VOLUME_FRAMES` in `_validate_volume`.

---

### P3 Findings (Low — Consistency & Hygiene)

1. **`AUDIT-P3-01` (`ivn/catalog.py:117, 122`, `ivn/planner.py:1136` vs `ivn/catalog_select.py:463-467`):** `CatalogItem` and `planner._extract_catalog_items` use `math.isclose(plat, d, rel_tol=1e-9, abs_tol=1e-9)` when `collar_height_mm == 0.0` (accepting `plat = 4.0 + 1e-10`) and omit the float64 sub-ULP check `collar < length - dome < length` (accepting `apical_dome_height_mm = 1e-20`), whereas `ParametricImplantSpec.from_entry` subsequently rejects both with `CatalogSelectError`. Align exact checks across `CatalogItem`, `validate_commercial_catalog_bundle`, `planner`, and `ParametricImplantSpec`.
2. **`AUDIT-P3-02` (`ivn/planner.py:1448`):** `_cylinder_fov_gap_mm` docstring still mentions `r * sqrt(max(0, ||g_m||^2 - (g_m . axis)^2))` while the code uses `r * ||g_m x u||`.
3. **`AUDIT-P3-03` (`ivn/planner.py:2597`):** `_site_clearances` (multi-implant path) still uses the old `np.sqrt(np.maximum(0., 1 - cosines**2))` formula instead of delegating to `_cylinder_fov_gap_mm`.
4. **`AUDIT-P3-04` (`ivn/plan_default.py:184-190`):** `planned_size_for_fdi` uses bare `float(rec["diameter_mm"]), float(rec["length_mm"])` without calling `_validate_planned_size_pair`.

---

## Final Verdict

**VERDICT: FAIL** (`P0: 2 | P1: 4 | P2: 3 | P3: 4`). Do **not** merge `05d58af` to `main` until `AUDIT-P0-01`, `AUDIT-P0-02`, and `AUDIT-P1-01..P1-04` are resolved and re-audited (plus `AUDIT-P2-01..P2-03` recommended in the same pass), followed by Lead verification in `.venv` + `PythonSlicer 3.9.10` + `real_lower`/`real_upper`.
