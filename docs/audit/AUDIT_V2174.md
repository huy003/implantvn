VERDICT: FAIL
Audited Commit SHA: dede4b31
Main Base SHA: fea68df1
Finding Counts: P0: 1 | P1: 1 | P2: 2 | P3: 2

# AUDIT_V2174 — Independent Opposite-Model Adversarial Audit of `V2-174-P0-W16-PLANNER-SLICER`

**Hold merge / require targeted remediation.** Six of the nine Wave-16 findings (`P0-05`, `P0-06` review comparison, `P0-08`, `P1-01`, `P1-04`, `P1-05`) are cleanly closed across 9/9 `SE(3) 1000 mm` poses on both runtimes, all static/portability/Windows/AST gates and `380` pytest cases pass, and `git merge-tree --write-tree main HEAD` is clean (`100704434a2be34e00f956eb3b95e32822aeda05`). However, **1 P0** (`P0-07` end-to-end replay reversal still live on `dede4b31 + main @ fea68df1` plus fragile undeclared `object.__setattr__` binding on `ImplantPlan` and `ReviewedImplant.matches` accepting bare plans) and **1 P1** (4 distinct bypass classes unlocking `READY_FOR_L6` / `clinic_unlock_allowed=True` on `P1-02` commercial catalog PHI & F06 validation) fail on both runtimes, along with **2 P2** `SE(3)` precision-boundary defects and **2 P3** defensive-hardening items.

---

## 1. Environment, Merge Compatibility & Verification Gates

- **Audited worktree:** `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2174` (`team/AUDIT-V2174`, HEAD `dede4b31`, parent `8998f54c`).
- **Live `main` compatibility (`fea68df1`):** `git merge-tree --write-tree main HEAD` exited `0` (clean tree `100704434a2be34e00f956eb3b95e32822aeda05`). `git diff --stat 8998f54c..main` across `ivn/decision/adapter.py`, `ivn/safety_link.py`, `ivn/geom/geometry.py`, and all 7 modified files is empty (`V2-164` is not present on `main @ fea68df1`).
- **Dual runtimes verified (both resolved `ivn.__file__` and `ImplantVNLib.__file__` inside audited worktree):**
  - `.venv/bin/python`: Python `3.14.6`, NumPy `2.5.5`.
  - `~/Applications/Slicer.app/Contents/bin/PythonSlicer`: Python `3.9.10`, NumPy `1.26.4`.
- **Pytest (via `resource_guard.py --kind python --wait --` with `IMPLANTVN_DEMO_BUNDLE_DIR=.../outputs/demo_bundles`):**
  - Core 4 suites (`test_v2_174`, `test_planner_equivalence`, `test_v2_168`, `test_v2_154`): **`143 passed`** (`39.55s`).
  - Extended 7 regression suites (`test_v2_139`, `test_v2_81`, `test_catalog`, `test_catalog_select_bsr`, `test_planner`, `test_ios_close_step`, `test_slicer_shell`): **`237 passed`** (`20.82s`).
- **Static & compatibility gates:**
  - `scripts/check_portability.py ivn slicer scripts`: `OK: 0 portability violations found.`
  - `scripts/check_windows_readiness.py ivn slicer scripts`: `Windows readiness: 286 files, 0 findings (advisory)`
  - `git diff --check 8998f54c..HEAD`: clean (`0` issues).
  - Python `3.9` AST parse (`feature_version=(3, 9)`): `PY39_AST_OK 8` (all 7 modified production `.py` files + `test_v2_174`).
- **Real BlueSky demo bundles (`real_lower` & `real_upper`) — matched identically on Python 3.14.6 and headless PythonSlicer 3.9.10:**
  - `real_lower` (`450x550x550`, 5 masks): affine round-trip error `0.00e+00`, FDI poses 0–3 `[47, 47, 47, 47]`, extreme voxel `8 mm` collar `(True, 0.0)` vs `4 mm` body `(False, 1.533)`, bound plan `(8.0, 2.0, 3.0, 0.0)`.
  - `real_upper` (`262x394x394`, 5 masks): affine round-trip error `0.00e+00`, FDI poses 0–3 `[25, 25, 25, 25]`, extreme voxel `8 mm` collar `(True, 0.0)` vs `4 mm` body `(False, 1.273)`, bound plan `(8.0, 2.0, 3.0, 0.0)`.

---

## 2. Wave-16 Closure Matrix (`XA_VERIFY_MAIN_W16.md`)

| W16 ID | Area | Status | Dual-Runtime Result (Py 3.14.6 & PythonSlicer 3.9.10) |
|---|---|---|---|
| `P0-05` | `planner.py`, `catalog_select.py` | **CLOSED** | Straight/equal (`Ø4`), omitted, narrower (`Ø3`), wider (`Ø8`) collars & apical dome segments catch `Ø4` neighbor at `3.9 mm` depth `2` (`pair_overlap=True`, `distance=0.0`, `presented=0`) across 9/9 `SE(3) 1000 mm` poses. |
| `P0-06` | `catalog.py`, `catalog_select.py`, `planner.py` | **CLOSED*** | `8 mm -> 4 mm` mutation, missing collar/platform/dome, and alias conflicts fail `require_match()` with `CatalogDifference`; `ReviewedImplant` & `from_entry` preserve `r(0)=4.0` across 9/9 poses. (*`ReviewedImplant.matches(bare_plan)` gap tracked under `P0-1`.) |
| `P0-07` | `planner.py` + `adapter.py`/`safety_link.py` | **OPEN (`P0-1`)** | `Candidate.plan` receives dynamic attrs, but `build_candidate` replay STILL reverses rejection (`presented=1` vs `0`) in 9/9 poses on `dede4b31 + main @ fea68df1`; dynamic `object.__setattr__` attrs are dropped by `dataclasses.replace` / `to_dict()`. |
| `P0-08` | `ios_close_step.py` | **CLOSED** | Content SHA-256 + context/params fingerprint + output revalidation rebuilds with `0.0 mm` drift across 9/9 `1000 mm` poses, `1e-6 mm` in-place vertex mutation, modified `IOSCloseParams`, and fails closed (`None`) on duplicate mesh names. |
| `P1-01` | `real_fdi.py` | **CLOSED** | Symmetric `31 <-> 41` and asymmetric midline-straddling gaps return `ok=False, ambiguous=True, suggested_fdi=None` across `0°/65°/225° + 1000 mm` and 9/9 poses (explicit & auto axes); unilateral central/molar & real bundles (`47`/`25`) stay invariant. |
| `P1-02` | `catalog.py` | **OPEN (`P1-1`)** | Verbatim W16 strings (`PatientID TEST`, `AccessionNumber TEST`, `Bone density 850 HU`, `Misch D2`), tampered `_README`, and clean templates pass, **but 4 adversarial bypass classes unlock `READY_FOR_L6` (`clinic_unlock_allowed=True`)**. |
| `P1-04` | `mrml_bridge.py` | **CLOSED** | Sheared grids (`H[0,1]=0.5, 0.01, 0.002`) raise `MRMLBridgeError(FrameError, GeometryError)` across 9/9 poses in both IJK directions; anisotropic orthogonal `(0.18, 0.32, 0.50)` round-trips cleanly (`< 1e-12`). |
| `P1-05` | `real_segmentation.py` | **CLOSED** | Duplicate keys (top-level, nested, escaped Unicode `\u005f`) and `1e999/-1e999/NaN/Infinity` across `seg_meta.json`, `meta.json`, `manifest.json` raise `RealSampleError`; `allow_nan=False` verified. (Minor `sha256: null` type check tracked as `P3-2`.) |
| `P2-02` | `planner.py` | **PARTIAL (`P2-1`, `P2-2`)** | Verbatim W16 `4 mm` fixture returns `0.394 mm`, `presented=1` across 9/9 poses and `test_planner_equivalence.py` passes (`13/13`), **but plain-cylinder ULP-multiple lengths (`11.2 / 0.2`, `9.2 / 0.2`) and `z=0` FOV-flush collars still drift across poses**. |

---

## 3. Detailed Findings

### P0-1 · `P0-07` Canal Rejection Reversal Remains Live Against `main @ fea68df1`, and Dynamic `ImplantPlan` Binding Breaks on `replace()` / `to_dict()` / Equality

- **Severity:** `P0`
- **Locations:**
  - `ivn/planner.py:1289-1354, 3088-3094, 3131-3163` (`_make_bound_implant_plan`, `plan_with_diagnostics`)
  - `ivn/catalog.py:559-581` (`ReviewedImplant.matches`)
  - `ivn/decision/model.py:213-293` (`ImplantPlan` declared dataclass fields & `to_dict`/`from_dict`)
  - `ivn/decision/adapter.py:592-625, 737, 763, 783-791` (`build_candidate`, `replace(plan, ...)`)
  - `ivn/safety_link.py:230-237, 356-370` (`_implant_of`, `measure_safety`)
  - `tests/test_v2_174_xa_main_w16_p0_planner_catalog_slicer_hotfix.py:863-866, 924-937` (`if v2_164_merged:` skips replay assertion)
- **Root Cause & Impact:**
  1. **End-to-end `P0-07` still open on `dede4b31 + main @ fea68df1`:** `V2-174` did not modify `ivn/decision/adapter.py` or `ivn/safety_link.py` (anticipating a separate `V2-164` branch that is NOT on live `main @ fea68df1`), and `test_v2_174` skips the `build_candidate` assertion whenever `v2_164_merged` is `False`. Replaying the verbatim `XA_VERIFY_MAIN_W16` `P0-07` scenario on `dede4b31` (or merged onto `fea68df1`) still turns two witnessed canal hits into positive clearances and **`presented=1` in 9/9 poses** on both Python 3.14.6 and PythonSlicer 3.9.10:
     - `plan_with_diagnostics`: `(True, 0.0, True, -1.2086187348518989, -1.2086187348518989, -1.2086187348518989)`, `presented=0`.
     - `build_candidate("replay", c.plan, ...)`: `(False, 0.496, False, 0.7499999999989919, 0.7499999999989919, 0.496)`, **`presented=1`** (9/9 poses).
  2. **Fragile dynamic binding inside `V2-174` itself:** `_make_bound_implant_plan` (`ivn/planner.py:1343-1353`) attaches `platform_diameter_mm`, `collar_height_mm`, `apex_diameter_mm`, `apical_diameter_mm`, `apical_dome_height_mm`, and `implant_spec` via `object.__setattr__` onto an `ImplantPlan` dataclass that does not declare those fields. Consequently:
     - `dataclasses.replace(c.plan, graft_volume_mm3=...)` — called unconditionally by `ivn/decision/adapter.py:737, 763` on every non-`"none"` graft candidate — **silently strips all 6 bound profile attributes**.
     - `ImplantPlan.from_dict(c.plan.to_dict())` **silently drops all 6 bound profile attributes**.
     - `c_8mm.plan == bare_4mm_plan` and `hash(c_8mm.plan) == hash(bare_4mm_plan)` both evaluate to **`True`** (identity collision between an 8 mm flared collar and a 4 mm cylinder).
  3. **`ReviewedImplant.matches` accepts incomplete geometry:** `ivn/catalog.py:578-580` only checks `if has_attr and ...`, so `rev8.implants[0].matches(bare_4mm_plan)` returns **`True`** even when `rev8` specifies an 8 mm flared collar (`platform_diameter_mm=8.0, collar_height_mm=2.0`) and `bare_4mm_plan` omits collar attributes.
- **Deterministic Repro (both Python 3.14.6 & PythonSlicer 3.9.10):**
  ```python
  import dataclasses, numpy as np
  from ivn.canal import CanalPath
  from ivn.catalog import CatalogItem, review_catalog
  from ivn.decision import Constraint, DecisionConfig, Objective, decide
  from ivn.decision.adapter import AdapterMeasurementConfig, build_candidate
  from ivn.decision.model import ImplantPlan
  from ivn.geom.dicom_io import Volume
  from ivn.geom.grid import LabelMap
  from ivn.planner import (AnatomyMasks, CatalogMetadata, MeasurementConfig, PlannerConfig,
                           PlannerInput, ProstheticTarget, SearchGridConfig, plan_with_diagnostics)
  from ivn.safety_link import CanalSafetyConfig, SafetyLinkConfig

  aff = np.diag([0.25, 0.25, 0.25, 1.0])
  vol = Volume(np.zeros((101, 101, 101), np.float32), aff, (0.25, 0.25, 0.25), "1.2.3", {})
  bone = np.zeros(vol.data.shape, bool); bone[:, :, 12:69] = True
  canal = np.zeros(vol.data.shape, bool); canal[22, 20:61, 52] = True
  lm = LabelMap(canal, aff)
  base = dict(units="mm", catalog_version="1")
  common = dict(component="implant", diameter_mm=4.0, apex_diameter_mm=3.0, length_mm=10.0, collar_height_mm=2.0)
  rev8 = review_catalog(dict(base, schema_version=11, components=[dict(common, catalog_ref="R", platform_diameter_mm=8.0)]),
                        dict(base, items=[dict(common, ref="R", platform_diameter_mm=8.0)]))
  path = CanalPath([(13.0, 5.0, 5.5), (13.0, 15.0, 5.5)], 0.25)
  s = SafetyLinkConfig(canal=CanalSafetyConfig(path, None), catalog_review=rev8)
  it8 = CatalogItem("M", "X", "R", 4.0, 10.0, "standard", "P", apex_diameter_mm=3.0, platform_diameter_mm=8.0, collar_height_mm=2.0)
  p = PlannerInput("c", vol, AnatomyMasks(bone=LabelMap(bone, aff), mandibular_canal=lm),
                   ProstheticTarget(46, (10, 10, 5), (0, 0, 1), (1, 0, 0)), (it8,),
                   CatalogMetadata("C", "1", "SYNTHETIC-REVIEWER-1", "s"),
                   PlannerConfig(SearchGridConfig((0,), (0,), (0,), (0,), (0,), 2),
                                 MeasurementConfig("1", "SYNTHETIC-REVIEWER-1", 1.0, 0.0, surface_step_mm=0.25), safety=s))
  c = plan_with_diagnostics(p).candidates[0]
  keys = ("collision_canal", "clearance_canal_mm", "collision_canal_path",
          "clearance_canal_path_mm", "clearance_canal_path_effective_mm", "clearance_canal_min_effective_mm")
  ca = build_candidate("replay", c.plan, vol, {"mandibular_canal": lm}, metric_names=keys,
                       config=AdapterMeasurementConfig(0.0, 1.0, (1, 0, 0), (0, 5, 10)), safety=s)
  assert c.metrics["collision_canal"] is True and c.metrics["collision_canal_path"] is True
  assert ca.metrics["collision_canal"] is False and ca.metrics["collision_canal_path"] is False  # REVERSAL!
  assert getattr(dataclasses.replace(c.plan, graft_type="gbr", graft_volume_mm3=10.0), "platform_diameter_mm", None) is None
  assert getattr(ImplantPlan.from_dict(c.plan.to_dict()), "platform_diameter_mm", None) is None
  bare = ImplantPlan("standard", 4.0, 10.0, (10.0, 10.0, 5.0), (0.0, 0.0, 1.0), "none", None, "R")
  assert c.plan == bare and hash(c.plan) == hash(bare) and rev8.implants[0].matches(bare) is True
  ```
- **Remediation:** Declare optional profile fields (`platform_diameter_mm`, `collar_height_mm`, `apex_diameter_mm`, `apical_dome_height_mm`) directly on `ImplantPlan` (including `to_dict`/`from_dict` and equality/hash), land the collar-aware replay evaluation in `ivn/decision/adapter.py` and `ivn/safety_link.py` (removing the `if v2_164_merged:` skip in `test_v2_174`), and fail closed when a `ReviewedImplant` with nonzero collar/non-default platform is replayed with a plan lacking those dimensions.

---

### P1-1 · Commercial Catalog PHI & F06 Gate (`P1-02`) Bypassed by Latin Small Caps, Non-Latin Homoglyphs, Disclaimer-Prefix Stripping, and >12-Digit IDs

- **Severity:** `P1`
- **Locations:** `ivn/catalog.py:960, 1066-1072, 1123-1234, 1264-1360` (`_PHI_ID_RUN_RE`, `_fold_phi_text`, `_PHI_NEG_DISCLAIMER_RE`, `_phi_code_for_text`, `_f06_code_for_text`, `scan_catalog_phi`, `scan_catalog_f06`)
- **Root Cause & Impact:**
  Although `validate_commercial_catalog_bundle` blocks the 4 literal `XA_VERIFY_MAIN_W16` strings, **four distinct bypass classes** unlock **`status="READY_FOR_L6"`, `phi_detected=False`, `clinic_unlock_allowed=True`** on both Python 3.14.6 and PythonSlicer 3.9.10:
  1. **Latin Small Caps (PHI & F06):** Neither `_CONFUSABLE_MAP` nor NFKC folds Latin Small Capitals (`U+1D00..U+1D2B`, `U+A731`, etc.). Putting `"ᴘᴀᴛɪᴇɴᴛɪᴅ TEST"` (`\u1d18\u1d00\u1d1b\u026a\u1d07\u0274\u1d1b\u026a\u1d05 TEST`), `"ᴍɪꜱᴄʜ ᴅ2"` (`\u1d0d\u026a\ua731\u1d04\u029c \u1d052`), or `"ʙᴏɴᴇ ᴅᴇɴꜱɪᴛʏ 850 ʜᴜ"` in `source_note` (or JSON keys) passes with `READY_FOR_L6` and `clinic_unlock_allowed=True`.
  2. **Non-Latin script homoglyphs outside `_CONFUSABLE_MAP`:** `ivn/catalog.py` imports partial regexes from `ivn.phi_f06_guard` but omits `_has_non_latin_script_letter` defense-in-depth (`ivn/phi_f06_guard.py:345-350, 490-492`). Greek Lunate Sigma (`"A\u03f2\u03f2essionNumber TEST"`), Cyrillic `П` (`"\u041fatientID TEST"`), and Cherokee lookalikes (`"\u13e2atientID TEST"`, `"\u13b7isch \u13a02"`, `"850 \u13bbU"`) all unlock `READY_FOR_L6` / `clinic_unlock_allowed=True` while canonical `validate_clean_identifier` rejects every one as `FORBIDDEN_UNICODE_CATEGORY`.
  3. **`_PHI_NEG_DISCLAIMER_RE` global prefix stripping (`ivn/catalog.py:1123-1129, 1174-1182`):** `_PHI_NEG_DISCLAIMER_RE.sub(" ", folded)` strips phrases like `no patient data`, `no patient phi`, and `zero patient info` anywhere in any string, while `_PHI_PATIENT_MARKER_RE` (`ivn/catalog.py:989`) only matches `patient(?:name|id|code)` before `[:=]`. Thus `"no patient data: Nguyen Van A"`, `"no patient phi=SECRET_VAL"`, and `"zero patient info: 123456"` all unlock `READY_FOR_L6` / `clinic_unlock_allowed=True` (all rejected as `PHI_MARKER_DETECTED` by `validate_clean_identifier`).
  4. **Upper-bounded digit run (`ivn/catalog.py:960`):** `_PHI_ID_RUN_RE` matches `\d{9,12}(?!\d)` instead of `phi_f06_guard`'s uncapped `\d{9,}`. Non-timestamp 14-digit and 16-digit numeric identifiers (`"Ref 12345678901234"`, `"Card 4111222233334444"`) unlock `READY_FOR_L6` / `clinic_unlock_allowed=True` (rejected as `LONG_DIGIT_RUN_DETECTED` by `validate_clean_identifier`).
- **Deterministic Repro (both Python 3.14.6 & PythonSlicer 3.9.10):**
  ```python
  import json
  from pathlib import Path
  from unittest.mock import patch
  from ivn.catalog import validate_commercial_catalog_bundle
  from tests.test_v2_174_xa_main_w16_p0_planner_catalog_slicer_hotfix import _valid_commercial_bundle

  bypasses = [
      "\u1d18\u1d00\u1d1b\u026a\u1d07\u0274\u1d1b\u026a\u1d05 TEST",
      "\u1d0d\u026a\ua731\u1d04\u029c \u1d052",
      "A\u03f2\u03f2essionNumber TEST",
      "\u041fatientID TEST",
      "\u13e2atientID TEST",
      "\u13b7isch \u13a02",
      "850 \u13bbU",
      "no patient data: Nguyen Van A",
      "no patient phi=SECRET_VAL",
      "zero patient info: 123456",
      "Ref 12345678901234",
      "Card 4111222233334444",
  ]
  for val in bypasses:
      cat, kit = _valid_commercial_bundle()
      cat["source_note"] = val
      with patch.object(Path, "is_file", return_value=True), patch.object(
          Path, "read_text", side_effect=[json.dumps(cat, ensure_ascii=False), json.dumps(kit, ensure_ascii=False)]
      ):
          rep = validate_commercial_catalog_bundle("c.json", "k.json")
      assert rep["status"] == "READY_FOR_L6" and rep["clinic_unlock_allowed"] is True, (val, rep)
  ```
- **Remediation:** Add full Latin Small Capital / modifier-letter folding to `_fold_phi_text` (and `ivn/phi_f06_guard.py`), reject non-Latin script letters via `_has_non_latin_script_letter` in commercial catalog scanning, restrict disclaimer allowlisting strictly so `[:=]` value assignments after `patient data/info/phi` are never stripped, and remove the 12-digit upper cap on `_PHI_ID_RUN_RE` (preserving compact 10/12/14-digit timestamp detection only for valid calendar timestamps).

---

### P2-1 · `SE(3)` Clearance/Decision Drift Persists on Plain Cylinders at Float64 ULP-Multiple Lengths (`L=11.2, 9.2`, `step=0.2`) and on Replay

- **Severity:** `P2`
- **Locations:** `ivn/planner.py:1943-2010, 2731-2760`; `ivn/geom/geometry.py:794-839`
- **Root Cause & Impact:**
  1. `grid_needs_se3_stabilization` (`ivn/planner.py:2731-2734`) enables `stabilize_exact_multiples` only when `r_vox != I` or `max(|vol_origin|) > 100.0`. For a plain cylindrical `CatalogItem("M", "X", "R", 4.0, 11.2, "standard", "P")` (`11.2 / 0.2 = 55.99999999999999`), Pose 0 runs with `stabilize_exact_multiples=False` (`clearance_canal_mm = 0.438 mm`) while Poses 1..8 run with `stabilize_exact_multiples=True` (`0.440 mm`), flipping a `>= 0.439 mm` decision under rigid motion.
  2. Even among Poses 1..8 (`L=9.2, step=0.2`, `9.2 / 0.2 = 45.99999999999999`), `_stabilized_apex_lps` bumps `||apex - entry||` up to `>= 9.2`, crossing the `int(imp.length_mm / step)` discontinuity inside `implant_surface_sampling_bound_mm` (`ivn/geom/geometry.py:835`), causing clearance to flip between `0.438 mm` and `0.440 mm` across rotated `1000 mm` poses on both runtimes.
  3. On the W16 `P2-02` fixture, `build_candidate` replay (`ivn/geom/geometry.py:794-813`) still varies across poses (`{0.496, 0.497}`).
- **Deterministic Repro (both Python 3.14.6 & PythonSlicer 3.9.10):**
  Plain `CatalogItem("M", "X", "R", 4.0, 11.2, "standard", "P")` at `[10, 10, 5]`, single canal voxel at `[13, 10, 5]`, `surface_step_mm=0.2` across the 9 canonical W16 poses gives `pose0 = 0.438` vs `poses1..8 = {0.440}`; with `L=9.2, step=0.2`, `pose0 = 0.438` vs `poses1..8 = {0.438, 0.440}`.
- **Remediation:** Apply invariant ULP-stabilized count computation consistently at all poses (without toggling on `r_vox != I` / `vol_origin > 100.0`), and synchronize `implant_surface_sampling_bound_mm` with the exact `n_z` used for sampling (and anchor `ivn/geom/geometry.py` for replay parity).

---

### P2-2 · Wider-Collar FOV Boundary Tolerance Mismatch Collapses Clearance to `None` Across 8/8 Rotated/Translated `1000 mm` Poses

- **Severity:** `P2`
- **Locations:** `ivn/planner.py:2062-2087, 2200-2207, 2796-2809` (`_collar_frustum_surface_points`, `_eval_collar_frustum_clearance`, `plan_with_diagnostics`)
- **Root Cause & Impact:**
  `_collar_frustum_surface_points` computes collar points in world LPS (losing ~10 bits at `(600, 0, 800)` translation), and `plan_with_diagnostics` (`planner.py:2806`) accepts `c_ijk >= -1e-12` as `in_fov=True`. However, `_eval_collar_frustum_clearance` (`planner.py:2205`) enforces strict `if np.any(c_ijk < 0.0) or np.any(c_ijk > shape - 1.0): raise GeometryError(...)` without clipping `[-1e-12, 0.0)`. Placing a valid `6 mm` wider-collar implant flush at the coronal FOV plane `z_local = 0.0` yields `clearance_canal_mm = 3.398, collision_canal = False` at Pose 0, and `(None, None)` across **all 8** transformed `1000 mm` poses (`1..8`) on both runtimes (body-only similarly drops to `(None, None)` at Pose 8 due to strict `< 0.0` in `BatchClearanceEvaluator`).
- **Deterministic Repro (both Python 3.14.6 & PythonSlicer 3.9.10):**
  `CatalogItem("M", "X", "R-WIDE", 4.0, 10.0, "standard", "P", apex_diameter_mm=3.0, platform_diameter_mm=6.0, collar_height_mm=2.0)` placed at local `[10, 10, 0.0]` with canal voxel at `[16, 10, 5]` across the 9 canonical W16 poses returns `[(0, 3.398, False), (1, None, None), ..., (8, None, None)]`.
- **Remediation:** Compute `_collar_frustum_surface_points` in translation-free voxel-local coordinates (`e_vox = r_vox.T @ (e - vol_origin)`), and clip `[-1e-12, shape - 1 + 1e-12]` to `[0.0, shape - 1.0]` inside `_eval_collar_frustum_clearance` (and `BatchClearanceEvaluator`) after verifying the `1e-12` FOV guard.

---

### P3-1 · `_resolve_reviewed_catalog_items` Silently Zeroes Straight Collar When Duck-Typed Review Exposes `collar_height_mm=None`

- **Severity:** `P3`
- **Locations:** `ivn/planner.py:1413-1419`
- **Details:** If a custom/duck-typed review entry exposes `collar_height_mm=None` (`has_rev_collar=True, rev_collar_f=None`) while the `CatalogItem` explicitly declares `collar_height_mm=2.0, platform_diameter_mm=4.0`, line 1415 sets `eff_collar = 0.0` without raising `SafetyLinkError`. Mitigated for real `ReviewedImplant` instances (which normalize `None -> 0.0` in `__post_init__`), so impact is limited to non-standard review mocks/subclasses. Fix by raising `SafetyLinkError` whenever `rev_collar_f is None and (it.collar_specified or eff_collar > 0.0)`.

---

### P3-2 · Uncaught `AttributeError`/`KeyError` on Malformed Non-Dict `manifest["sha256"]` or `meta["info"]` in `real_segmentation.py`

- **Severity:** `P3`
- **Locations:** `slicer/ImplantVN/ImplantVNLib/logic/real_segmentation.py:275, 456`
- **Details:** After `_loads_strict_json` validates strict JSON syntax/keys/finiteness, `_identity` (`hashes = man["sha256"]`) and `load_segmentation` (`dims = ...["info"]["dims_kji"]`) assume `"sha256"` and `"info"` are present dicts. Passing `"sha256": null` in `manifest.json` raises `AttributeError: 'NoneType' object has no attribute 'get'` instead of `RealSampleError`. Fix by explicitly checking `isinstance(hashes, dict)` and `isinstance(info_block, dict)` and raising `RealSampleError`.
