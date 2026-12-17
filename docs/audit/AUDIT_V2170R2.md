VERDICT: PASS

Audited Commit SHA: 110dc7fc

Main Base SHA: 0ec9af4b

Finding Counts: P0: 0 | P1: 0 | P2: 4 | P3: 2

# AUDIT-V2170R2 · Independent Opposite-Model Core P0 Re-Audit (`V2-170 R3`)

Approve `V2-170 R3` (`team/AUDIT-V2170 @ 110dc7fc`, merge-clean against live `main @ 0ec9af4b`). All **13/13** findings from `AUDIT_V2170R.md` (`5 P0 · 2 P1 · 6 P2`) and all **12/12** Round-1 checks are closed and verified deterministically on both `.venv` Python `3.14.6` (`NumPy 2.5.5`, `pydicom 3.0.2`) and headless `PythonSlicer 3.9.10` (`NumPy 1.26.4`, `pydicom 2.4.4`). Zero `P0` and zero `P1` issues remain; 4 non-blocking `P2` hardening items and 2 `P3` polish items are recorded below for optional follow-up.

## Closure Matrix · `AUDIT_V2170R.md` Replay (13 / 13 Closed)

All reproducers below were executed on both Python `3.14.6` and headless `PythonSlicer 3.9.10` with fresh inputs (`CBCT_LPS` mm, `KJI` masks, synthetic thresholds).

| Finding | Status | Verified Behavior (Python 3.14.6 & PythonSlicer 3.9.10) | Key Code Locations |
|---|---|---|---|
| `P0-1` | **CLOSED** | Exact primitive-only snapshotting (`type(v) is ...` / exact NumPy real scalar allowlist excluding `np.timedelta64` and `np.datetime64`) rejects `Nested(dict).__deepcopy__`, `Reading(float).__float__`, `SubInt`, `SubNpFloat64`, `SubNpInt64`, `HostileScalar`, `Decimal`, `Fraction`, `bool`/`np.bool_`, and temporal dtypes across `decide()`, `filter_feasible()`, `check()`, `violations()`, `Constraint`, `ImplantPlan`, and K10 keys with **0** custom dunder invocations. | `ivn/decision/model.py:26-73,320-339,407-471`, `ivn/decision/constraints.py:31-91` |
| `P0-2` | **CLOSED** | Live SHA-256 content fingerprinting (`_mask_sha256_digest` via zero-copy `memoryview(plain).cast("B")` on C-contiguous arrays and slab hashing on strided/F-order arrays) immediately invalidates precomputed and warm lazy EDT caches, `_is_empty`, and `_TruncatedSinusMask` on in-place edits (`m.data[15,16,16] = True`, `fill(False)`, refill, sinus FOV toggle ON/OFF/ON, raw bool arrays + mutable list `mask_affine`, read-only C-contiguous masks). `400^3` peak `tracemalloc`: **38.10 MiB** (precomputed `125^3` ROI) and **9.54–9.55 MiB** (lazy full-volume & F-order), well under the K7 **61.04 MiB** (`64,000,000` B) ceiling. | `ivn/geom/batch.py:64-76,241-248,278-324,330-382` |
| `P0-3` | **CLOSED** | `BatchClearanceEvaluator.measure()` regenerates canonical `implant_surface_points(imp, step_mm=step)` and `_lps_to_index_affine(live_vol_aff, expected_pts)`, rejecting stale, shifted, permuted, subset, or wrong-step `surface_pts`/`ijk_pts` with `GeometryError` across `pre`, `lazy`, and `fallback` and evaluating on canonical coordinates. `surface_containment_ratio()` verifies `ijk_pts` via `_match_canonical_surface_ijk` (4,488 valid `(diameter, length, step, affine)` + oblique combos passed with 0 false rejections; all mismatched/shifted/masked arrays rejected). | `ivn/geom/batch.py:93-162,514-531,643-647` |
| `P0-4` | **CLOSED** | `_is_uncertified_display_metric()` and `_validate_metric_identifier()` block `M.replace("uncertified", "uncertif1ed")`, `"rbh_dispIay_mm"`, `"un\u02b0certified"`, all 14 extended Unicode confusable/combining/modifier/fullwidth/ligature variants, and single-char ASCII lookalikes (`0/o`, `1/i/l/I`, `3/e`, `4/a`, `5/s`, `7/t`, `8/b`, `2/z`) in both `Constraint` and `Objective` while keeping canonical certified metrics unblocked. | `ivn/decision/model.py:139-301,366-384` |
| `P0-5` | **CLOSED** | `_validate_candidate_metric_key()` enforces strict ASCII `[A-Za-z][A-Za-z0-9_]*` and `_is_noncanonical_reserved_lookalike()` rejects ZWSP (`\u200b`), uppercase/mixed-case, Cyrillic/Greek/combining marks, underscore perturbations, single-char ASCII spoofs, and 1-edit typos of all 11 K10 safety keys (and all 23 canonical adapter keys) at construction and on post-construction mutation in `decide()`, `filter_feasible()`, and `to_dict()`, while preserving canonical K10 `DecisionError` enforcement and passive canonical display metadata `M`. | `ivn/decision/model.py:151-194,303-313,387-400`, `ivn/decision/engine.py:89-104` |
| `P1-1` | **CLOSED** | `width_deficit()` snapshots each yielded row immediately (`[(0, 5), (1, 0)]` and 5-row mixed `axis_in_bone` generator verified), rejects `dict` subclasses, `str` subclass keys, non-bool `axis_in_bone`, `Reading`, `timedelta64`, and huge ints with `GeometryError`. | `ivn/geom/geometry.py:2141-2184` |
| `P1-2` | **CLOSED** | `clearance_to_structure()` accepts `surface_step_mm` and `BatchClearanceEvaluator.measure()` forwards `step` to fallback; bit-identical results confirmed across `pre`, `lazy`, `fallback`, and reference for `step=0.5` (`0.970` mm), `step=0.05` (`1.243` mm), and 4 steps on rotated anisotropic grids. | `ivn/geom/batch.py:485-623`, `ivn/geom/geometry.py:1293-1393` |
| `P2-1` | **CLOSED** | Object `ndarray` and other non-primitive values in `Candidate.metrics` are neutralized to `_UNCOPYABLE_METRIC_VALUE` (no shared mutable nested state after generator yield); plain nested dicts/lists remain deeply isolated. | `ivn/decision/model.py:407-471` |
| `P2-2` | **CLOSED** | `_InvalidMetricSentinel` preserves singleton identity across `__copy__`/`__deepcopy__`; `_json_safe_value()` cleanly serializes rejected `np.str_`, `np.ndarray`, and cyclic structures to JSON `null` across repeated `to_dict()` calls. | `ivn/decision/model.py:78-93,569-593,721-725` |
| `P2-3` | **CLOSED** | `validate_voxel_affine()` validates sequence rows without ragged NumPy conversion errors, raising `GeometryError`; `_lps_to_index_affine`/`_index_to_lps_affine` use the validated `float64` affine across `Batch` (`pre`/`lazy`/`fallback`), `clearance_to_structure`, `surface_containment_ratio`, `width_profile`, `bone_wall_profile`, `axial_height_to_structure`, `rasterize_occupancy`, and `planned_augmentation` even when `vol.affine` is `object` dtype. | `ivn/geom/grid.py:87-207`, `ivn/geom/geometry.py:44-56,824-844` |
| `P2-4` | **CLOSED** | `_validate_cropped_meta()` enforces `_MAX_CROPPED_AXIS_DIM = 65_536` and `_MAX_CROPPED_TOTAL_VOXELS = 1_000_000_000`, raising `GeometryError` at construction for `CroppedMask` and `CroppedOccupancy` with unrepresentable dimensions (`10**400`, `2**60`, `70_000`). | `ivn/geom/geometry.py:39-40,155-181` |
| `P2-5` | **CLOSED** | `_validate_real_points_3d()` enforces `arr.dtype.kind in ("f", "i", "u")` before `np.isfinite`, rejecting complex, object, string, bool, timedelta, and `MaskedArray` sample/index arrays with `GeometryError` and zero `ComplexWarning`. | `ivn/geom/batch.py:60,79-90` |
| `P2-6` | **CLOSED** | `write_multiframe_ct()` explicitly converts `arr` to little-endian `<i2`/`<u2` before `.tobytes()`. Verified exact pixel round-trip for `>i2` (including `-32768..32767`), `>u2` (`0..65535`), `<i2`, and reversed non-contiguous views via both `pydicom.dcmread` and `ivn.geom.dicom_io.load_series`. | `ivn/geom/dicom_write.py:195-196` |

## Residual Non-Blocking Findings (`P0: 0 | P1: 0 | P2: 4 | P3: 2`)

### P2-1 · Missing `np.isfinite(ijk)` guard in `BatchClearanceEvaluator.measure()` and `surface_containment_ratio()` (inherited on `main`)
- **Location:** `ivn/geom/batch.py:535-538,650-656` (contrast `ivn/geom/geometry.py:1356`).
- **Detail:** `clearance_to_structure` checks `if not np.all(np.isfinite(ijk)) or np.any(ijk < 0) or np.any(ijk > shape - 1):`, while `batch.py` omits `not np.all(np.isfinite(ijk))`. For a finite affine with an astronomical origin (`1e308` mm) that overflows `inv_aff[:3, 3]` to `-inf`, `ijk[:, :2]` becomes `NaN`, bypassing `< 0` and `> shape - 1`: `BatchClearanceEvaluator.measure()` leaks raw `ValueError: cannot convert float NaN to integer` (all 3 modes), and `surface_containment_ratio()` silently clips `NaN` to voxel index `0` and returns `1.0` with `RuntimeWarning`. (Unreachable on realistic CBCT coordinates.)
- **Repro (both runtimes):**
  ```python
  import numpy as np
  from ivn.geom.batch import BatchClearanceEvaluator, surface_containment_ratio
  from ivn.geom.dicom_io import Volume
  from ivn.geom.geometry import Implant, clearance_to_structure
  from ivn.geom.grid import LabelMap

  aff = np.diag([0.3, 0.3, 0.3, 1.0]); aff[0, 3] = aff[1, 3] = 1e308
  v = Volume(np.zeros((32, 32, 32), np.float32), aff, (0.3, 0.3, 0.3), "SYN")
  a = np.zeros((32, 32, 32), bool); a[20, 5:27, 5:27] = True
  lm, bone = LabelMap(a, aff), LabelMap(np.ones((32, 32, 32), bool), aff)
  imp = Implant((1e308, 1e308, 1.8), (1e308, 1e308, 4.2), 1.2)
  # clearance_to_structure raises GeometryError; below leaks ValueError / returns 1.0:
  BatchClearanceEvaluator(lm, v, ((0,0,0),(32,32,32)), structure_name="canal").measure(imp, error_budget_mm=0.0)
  surface_containment_ratio(bone, v, imp)  # -> 1.0
  ```

### P2-2 · Unbounded node traversal on shared DAGs in `_snapshot_metric_value_inner()`
- **Location:** `ivn/decision/model.py:428-452`.
- **Detail:** `seen.discard(vid)` stops true cycles and enforces `_MAX_METRIC_NESTING_DEPTH = 32`, but lacks a total node-visit budget (`max_nodes`). A 30-level shared list DAG (31 objects) triggers `2**30` visits; depth 18 (`262,144` visits) takes `0.30s` on Python 3.14.6 and `0.73s` on PythonSlicer 3.9.10. Adding a cumulative `max_nodes` counter (as in `ivn/phi_f06_guard.py:546`) prevents exponential CPU amplification.
- **Repro:** `dag = [1]; [dag := [dag, dag] for _ in range(18)]; Candidate("DAG", P, {"gap": 3, "cost": 1, "meta": dag})`.

### P2-3 · Subclasses of `Constraint` / `Objective` / `DecisionConfig` bypassing `__post_init__` accepted via `isinstance`
- **Location:** `ivn/decision/model.py:875,882`, `ivn/decision/constraints.py:43,97,107`, `ivn/decision/engine.py:60`.
- **Detail:** Rule containers and `decide()` check `isinstance(x, Constraint|Objective|DecisionConfig)` rather than exact runtime types (`type(x) is ...`, cf. `ivn/phi_f06_guard.py:627`). A caller who defines `class ForgedConstraint(Constraint): def __post_init__(self): pass` (or analogous subclasses of `Objective`/`DecisionConfig`) can skip K11h / `approved_by` validation. Requires deliberate subclass forgery of internal domain classes rather than untrusted data payloads.
- **Repro (both runtimes):**
  ```python
  class ForgedConstraint(Constraint):
      def __post_init__(self): pass
  M = "residual_bone_height_display_uncertified_mm"
  cfg = DecisionConfig("v", "SYNTHETIC-REVIEWER-1", [ForgedConstraint("FC", M, ">=", 2.0, "syn")], [Objective("cost", "min")])
  decide([Candidate("U", P, {M: 7.0, "cost": 1.0})], cfg).presented  # -> ['U']
  ```

### P2-4 · ASCII digraph lookalikes (`rn` for `m`, `cl` for `d`) on K10 safety keys
- **Location:** `ivn/decision/model.py:208-218,303-313`.
- **Detail:** `_ASCII_LOOKALIKE_MAP` is single-character only and `_is_noncanonical_reserved_lookalike()` checks edit distance `<= 1` against `_OPTIONAL_SAFETY_SKELETONS`. Distance-2 ASCII digraph spoofs such as `"clearance_drill_canal_effective_rnm"` or `"pair_min_surface_distance_rnm"` (and multi-digraph `"rbh_clispiay_rnm"`) pass ingestion. As with all arbitrary ASCII respellings, exploitation requires a renamed non-canonical key not emitted by standard producers; folding `rn->m`, `vv->w`, `cl->d` in `_normalize_metric_branch` would close this defensively.
- **Repro (both runtimes):** `Candidate("U", P, {"gap": 3, "cost": 1, "clearance_drill_canal_effective_rnm": 0.1})` is accepted.

### P3-1 · `LabelMap.from_volume()` calls `vol.affine.copy()` before validation (inherited on `main`)
- **Location:** `ivn/geom/grid.py:286-293`.
- **Detail:** If `vol.affine` is replaced with a tuple-of-tuples (which `validate_voxel_affine` accepts), `LabelMap.from_volume(arr, vol)` leaks `AttributeError: 'tuple' object has no attribute 'copy'`. Passing `vol.affine` directly into `cls(data, vol.affine)` already validates and allocates an immutable `float64` copy.

### P3-2 · Arbitrary-precision integer metadata `>= 4301` digits breaks `json.dumps(Candidate.to_dict())` on Python 3.11+ (inherited on `main`)
- **Location:** `ivn/decision/model.py:574`.
- **Detail:** `_json_safe_value()` passes exact `int` values through untouched; `Candidate("U", P, {"gap": 3.0, "cost": 1.0, "extra": 10**5000}).to_dict()` fails `json.dumps(...)` on Python 3.14.6 with `ValueError: Exceeds the limit (4300 digits) for integer string conversion` (succeeds on Python 3.9.10).

## Verification Record (Dual-Runtime, Main Compatibility & Static Gates)

- **Main Merge Compatibility (`0ec9af4b` vs `110dc7fc`):** `git merge-tree --write-tree main HEAD` succeeded cleanly (`bef8702c27122600b60223b8b138842a05a2cf55`, 0 conflicts).
- **Requested Pytest Suite (`.venv` Python 3.14.6, `resource_guard.py --kind python --wait --`):**
  `tests/test_v2_170_xa_core_geo6_p0_decision_geom_hotfix.py`, `tests/contracts/test_de01_decision_engine.py`, `tests/contracts/test_de01b_hardening.py`, `tests/contracts/test_de03_adapter.py` -> **122 passed in 3.99s** (`0 failed`).
- **Broader Regression Suite (`.venv` Python 3.14.6):**
  `tests/contracts/test_de02_knowledge_base.py`, `tests/contracts/test_de02b_hardening.py`, `tests/test_safety_link.py`, `tests/test_decision_hardening.py`, `tests/geom`, `tests/test_k11h_closing.py`, `tests/test_planner.py`, `tests/test_planner_equivalence.py`, `tests/hardening/test_planner_hardening.py` -> **501 passed** (`0 failed` in V2-170 scope; 1 unrelated pre-existing `ivn/catalog.py:91` failure in `test_v2_125_planner_p0_apex_drill_safety_astra_hotfix.py`).
- **Dual-Runtime Real Sample Bundles (`IMPLANTVN_DEMO_BUNDLE_DIR`, `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`):**
  Both `.venv` Python `3.14.6` and headless `PythonSlicer 3.9.10` loaded `real_lower` (`(450, 550, 550)`, spacing `(0.2, 0.2, 0.2)`, `sp_diff=0.0`, `rt_err=2.84e-14`, local ROI occupancy `528.00`) and `real_upper` (`(262, 394, 394)`, spacing `(0.35, 0.35, 0.35)`, `sp_diff=0.0`, `rt_err=2.84e-14`, local ROI occupancy `90.00`), verified doubled-spacing `GeometryError` rejection, and confirmed Round-1 isotropic/anisotropic/rotated geometry numerical parity (`1.202`, `4.882`, `2.262` mm).
- **Static & Hygiene Gates:**
  - `scripts/check_portability.py ivn slicer scripts`: `OK: 0 portability violations found.`
  - `scripts/check_windows_readiness.py ivn slicer scripts`: `Windows readiness: 276 files, 0 findings (advisory)`
  - `scripts/check_wp_gate.py --wp V2-170-P0-DECISION-GEOM --base main`: `OK`
  - `git diff --check` (worktree, `main...HEAD`, `main HEAD`): clean (`0` issues)
  - Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))`): `8/8` touched Python files clean on both `3.14.6` and `PythonSlicer 3.9.10`.
- **Limits:** Technical verification on macOS `.venv 3.14.6` and headless `PythonSlicer 3.9.10`; no Slicer GUI, Windows workstation, or clinical validation run.
