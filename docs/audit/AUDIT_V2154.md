VERDICT: FAIL
Audited Commit SHA: `e657ceb` (`team/AUDIT-V2154` auditing `Carbon High`'s `V2-154` @ `e657ceb`)
Main Base SHA: `983516e`
Finding Counts: `P0: 1 | P1: 3 | P2: 6 | P3: 3`
Auditor: Independent Opposite-Model Adversarial Triple-P0 Auditor (`Neon Extra` on `gultra2`)

## Executive Verdict
- **FAIL (`P0: 1`, `P1: 3`):** `V2-154` (`e657ceb`) closes many `XA-SLICER-LOGIC2` bugs cleanly (`pano_step` world-position/status/local-fallback checks, `ios_close_step` zero-path error sanitization, `mrml_bridge` `ijk_*` & `model_node_from_mesh_lps` guards, `real_segmentation` `allow_nan=False`, `mesh_io_step` nullable roundtrip diffs & reserved Windows stems with extensions, `canal_step` non-dict JSON/LinAlgError/uniform radii, and `sinus_step` uncertified-RBH downgrade to `UNKNOWN`), **but retains 1 genuine clinical wrong-side `P0` regression in `real_fdi.py` and 3 blocking `P1` fail-closed bypasses in `ios_close_step.py` and `tooth_seg_step.py`.**
- **Merge gate recommendation:** **BLOCK merge** until `P0-1`, `P1-1`, `P1-2`, and `P1-3` are fixed and re-audited (including `PythonSlicer 3.9.10` + `real_lower`/`real_upper` verification by Lead).

## Verification Summary (Sandbox Pure-Python Runtime)
- **Runtime:** System `python3` (`3.14` / `NumPy 2.5.1` / `SciPy 1.18.1`), strictly inside `cwd` (read-only on all code/tests/scripts/outputs; no `git`, `PythonSlicer`, or external `real_lower`/`real_upper` demo bundles available in sandbox).
- **Static & Portability Gates (all PASS):**
  - Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))`) on all 10 Python files (9 modified bridge modules + `test_v2_154`): **`AST_39_OK 10`**.
  - `python3 scripts/check_portability.py ivn slicer scripts`: **`OK: 0 portability violations found.`**
  - `python3 scripts/check_windows_readiness.py ivn slicer scripts`: **`Windows readiness: 274 files, 0 findings (advisory)`**.
- **Regression Suites:**
  - Note: `ImplantVNLib/logic/__init__.py` imports `.layers` -> `ivn.geom.dicom_io` -> `pydicom` at import time; system `python3` in the sandbox lacks `pydicom`. Running with a minimal in-memory `pydicom` import stub (zero repo edits; no DICOM I/O executed):
    - `tests/test_v2_154_slicer_geometry_and_mrml_bridges_p0_hotfix.py`: **`35 passed, 1 skipped`** (skip: `test_p0_4_real_fdi_real_bundles_yaw_invariance` requiring `IMPLANTVN_DEMO_BUNDLE_DIR`).
    - Combined `test_v2_154` + 17 existing bridge suites (`test_v2_32`, `test_ios_close_step`, `test_real_sample`, `test_slicer_shell`, `test_demo_scene`, `test_canal_step`, `test_v2_35`, `test_sinus_step`, `test_v2_34`, `test_v2_30`, `test_v2_46`, `test_v2_51`, `test_v2_56`, `test_v2_96`, `test_v2_99`, `test_v2_100`, `test_v2_101`): **`792 passed, 11 skipped, 0 failed`**. (`slicer/ImplantVN/tests/test_pano_step.py` requires real `pydicom.dataset` to construct synthetic DICOM phantoms.)
  - **Verification level:** Synthetic + headless adversarial probes only. Lead must run `PythonSlicer 3.9.10` + `real_lower`/`real_upper` + full `.venv` `pytest` after hotfix.

---

## Blocking Findings (`P0: 1`, `P1: 3`)

### `P0-1` (`slicer/ImplantVN/ImplantVNLib/logic/real_fdi.py:93-116`, `183-244`) — Silent ~90° Arch-Frame Rotation Causing Contralateral Wrong-Side (`Q4 -> Q3`) Flip at `yaw = 0°` & Multi-Gap Ambiguity Suppression
- **Impact (Clinical Wrong-Site Risk):** `_resolve_arch_frame()` infers the anterior axis `e_ant` from the voxel-volume-weighted unit radial mean `m_vec = rhat.mean(axis=0)` snapped to PCA eigenvectors `v0`/`v1`, **without** verifying that `-e_ant` (`|theta| > 135°`) corresponds to the open posterior throat of the horseshoe or that `+e_ant` (`theta ≈ 0°`) is occupied.
  - Because human molars have greater buccolingual thickness and crown/root height than incisors, removing a single right molar (Q4) shifts voxel mass toward the intact left side. `m_hat` tilts onto the left-right PCA eigenvector (`+x`), snapping `e_ant` by ~90° to `[+0.998, +0.061, +0.004]` (Patient Left) and `e_left` to `[0, +1, 0]` (Posterior).
  - The real Q4 right gap falls outside `|theta| < 135°` and is discarded, while the **25–28 mm open posterior throat between distal left and right molars** falls inside `|theta| < 135°` on the rotated positive (`side="left"`) branch and is silently emitted as a **single unambiguous missing tooth on the CONTRALATERAL LEFT SIDE (`ok=True, ambiguous=False, suggested_fdi=35/36`)** — even at **unrotated `yaw = 0°` standard `CBCT_LPS`**!
  - Even on a **100% uniform-thickness** arch (`boost = 1.0`, `[-135°, +135°]`) with **2 competing gaps** (`(-30°, +30°)` anterior + `(-85°, -65°)` right Q4), `_resolve_arch_frame` snaps `e_ant = [1.0, 0.0, 0.0]`, clips the anterior gap into `|theta| >= 135°`, and silently emits `ok=True, ambiguous=False, suggested_fdi=45` instead of failing closed (`ambiguous=True, suggested_fdi=None`).
- **Minimal Repro A (15-line elliptical mandible, `1.5x` molar thickness, single right Q4 gap at `yaw = 0°`):**
  ```python
  import math, numpy as np
  from ImplantVNLib.logic import real_fdi

  m = np.zeros((40, 120, 120), dtype=bool)
  for deg in np.arange(-105.0, 105.0, 0.15):
      if -85.0 <= deg <= -63.0:
          continue  # ONLY right Q4 missing molar (x < 0)
      t = np.deg2rad(deg)
      boost = 1.5 if abs(deg) > 50.0 else 1.0
      z_hi = 10 + int(round(6 * boost))
      for dr in np.arange(-4.0 * boost, 4.0 * boost, 0.5):
          i = int(round(60.0 + (32.0 + dr) * math.sin(t)))
          j = int(round(100.0 - (44.0 + dr) * math.cos(t)))
          m[10:z_hi, j, i] = True
  aff = np.diag([0.5, 0.5, 0.5, 1.0])

  r_auto = real_fdi.suggest_edentulous_site(m, aff, "lower")
  r_ctrl = real_fdi.suggest_edentulous_site(m, aff, "lower", anterior_axis_lps=(0.0, -1.0, 0.0))
  # Observed:
  # r_ctrl -> ok=True, ambiguous=False, suggested_fdi=45 (Q4 right), width_mm=9.0
  # r_auto -> ok=True, ambiguous=False, suggested_fdi=35 (Q3 LEFT!!),
  #           e_ant=[0.9981, 0.0609, 0.0039], gaps=[{'side': 'left', 'width_mm': 25.0, ...}]
  ```
- **Minimal Repro B (Discrete 14-tooth Wheeler mandible `47..41, 31..37` on circular arch `r = 22 mm`, missing ONLY `FDI 46`, `yaw = 0°`):**
  - `suggest_edentulous_site(m46, diag(0.5, 0.5, 0.5, 1.0), "lower")` returns `ok=True, ambiguous=False, suggested_fdi=36` (exact contralateral flip `46 -> 36`, `e_ant=[0.9785, 0.2059, 0.0153]`, hallucinating the `27.8 mm` posterior throat as `36`).
- **Required Fix:** Determine `-e_ant` geometrically from the **largest empty angular sector** (posterior throat void in `[0, 2π)` around the occlusal-plane arch center, invariant to voxel volume/thickness asymmetry), require that the largest angular void substantially exceeds the 2nd largest void and exceeds a clear posterior-opening angle (else return `None` / `ambiguous=True`), and verify that `|theta| > 135°` is actually the open posterior throat rather than occupied teeth.

---

### `P1-1` (`slicer/ImplantVN/ImplantVNLib/logic/ios_close_step.py:73-90`) — `is_open()` Fails Open (`False` / `NOT_NEEDED`) on Inverted Closed Manifolds (`signed_volume < 0`) and Mixed-Orientation Multi-Shell Closed Meshes
- **Impact:** Line 87 checks `abs(float(rep.signed_volume)) <= 1e-9` instead of requiring strictly positive volume (`float(rep.signed_volume) <= 1e-9`) and positive per-component signed volume, contradicting its own docstring (`line 50`: *"False for valid closed positive-volume manifolds"*).
  - An inverted closed manifold (`vol = -166.67 mm³`) returns `is_open() == False`, `close_bundle_meshes()` marks `status="NOT_NEEDED"`, and `cad_mesh_for()` returns the raw inverted mesh (not `None`), crashing `ivn.mesh_offset.validate_closed_mesh` (`MeshOffsetError: thể tích có dấu <= 0`).
  - A two-shell closed mesh with one outward shell (`+1333.33 mm³`) and one inverted shell (`-166.67 mm³`, net `+1166.67 mm³`) also returns `is_open() == False` / `NOT_NEEDED` / non-`None` `cad_mesh_for()`, and even slips past downstream `ivn.mesh_offset.validate_closed_mesh` with an inverted component.
- **Repro:**
  ```python
  import numpy as np
  from types import SimpleNamespace
  from ImplantVNLib.logic import ios_close_step
  from ImplantVNLib.logic.demo_case import MeshData
  from ivn.mesh_offset import validate_closed_mesh

  v = np.array([[0.,0.,0.], [10.,0.,0.], [0.,10.,0.], [0.,0.,10.]])
  f_inv = np.array([[1,2,0], [3,1,0], [3,2,1], [3,0,2]], dtype=np.int64)
  assert ios_close_step.is_open(v, f_inv) is False  # BYPASS: vol = -166.667 < 0
  b = SimpleNamespace(meshes=[MeshData("inv", v, f_inv)], meta={}, cad_meshes={})
  assert ios_close_step.close_bundle_meshes(b)["inv"]["status"] == "NOT_NEEDED"
  cad = ios_close_step.cad_mesh_for(b, "inv")  # returns raw inverted mesh; validate_closed_mesh raises MeshOffsetError
  ```
- **Required Fix:** Reject `float(rep.signed_volume) <= 1e-9` (drop `abs()`) and reject any closed mesh containing any component with `component_signed_volume <= 0` (matching `ivn.mesh_qc` orientation gating).

---

### `P1-2` (`slicer/ImplantVN/ImplantVNLib/logic/ios_close_step.py:73-80`) — `is_open()` Fails Open (`True`) on Unwelded STL-Soup Broken Topology & 100% Zero-Area Degenerate Meshes
- **Impact:**
  1. `is_open()` passes raw `(v, f)` directly to `mesh_topology_report(v, f)` **without** exact vertex welding (whereas `ivn.ios_close.close_open_scan` welds via `_weld_exact` at `ivn/ios_close.py:1030`). Consequently, an **unwelded STL triangle soup** of a 3-face non-manifold T-junction or 2-face zero-volume double sheet has `n_nonmanifold_edges == 0` and `n_boundary_edges > 0`, so `is_open()` returns **`True`** instead of raising `IOSCloseError` (and misclassifies an unwelded STL-soup closed tetrahedron as `is_open() == True`).
  2. Line 79 (`if rep.n_boundary_edges > 0: return True`) returns before checking `rep.surface_area <= 0` / zero-area faces, so a single 100% zero-area collinear triangle (`V=[[0,0,0],[1,0,0],[2,0,0]], F=[[0,1,2]]`) returns `is_open() == True` instead of raising `IOSCloseError`.
  - *(Partial mitigation: `close_bundle_meshes` / `cad_mesh_for` still end in `UNKNOWN` / `None` on unwelded T-junction and double sheet because `close_open_scan` welds internally; however `is_open()` itself is a public fail-closed gate that violates `P0-3`.)*
- **Repro:**
  ```python
  import numpy as np
  from ImplantVNLib.logic import ios_close_step

  v_tj = np.array([[0.,0.,0.], [10.,0.,0.], [0.,10.,0.], [0.,0.,10.], [5.,5.,-5.]])
  f_tj = np.array([[0,1,2], [1,0,3], [0,1,4]], dtype=np.int64)
  v_soup = v_tj[f_tj].reshape(-1, 3)
  f_soup = np.arange(len(v_soup), dtype=np.int64).reshape(-1, 3)
  assert ios_close_step.is_open(v_soup, f_soup) is True  # BYPASS: should raise IOSCloseError

  v_col = np.array([[0.,0.,0.], [1.,0.,0.], [2.,0.,0.]])
  assert ios_close_step.is_open(v_col, np.array([[0,1,2]], dtype=np.int64)) is True  # BYPASS: area == 0
  ```
- **Required Fix:** Check both raw and exact-welded (`_weld_exact`) topology in `is_open()` (fail closed on welded non-manifold/inconsistent/zero-volume-closed topology or `surface_area <= 0`, and never return `False`/`NOT_NEEDED` for an unwelded soup whose raw connectivity is disconnected).

---

### `P1-3` (`slicer/ImplantVN/ImplantVNLib/logic/tooth_seg_step.py:29-36`) — `_finite_vec3()` Bypasses Bool Guard on Mixed Python `[bool, float/int, ...]` Sequences in `tooth_measurements()`
- **Impact:** Unlike the other 5 modules patched in `V2-154` (which check `_has_bool_elements(value)` *before* `np.asarray`), `_finite_vec3` runs `raw = np.asarray(value)` first (`line 32`). For any mixed Python list/tuple containing `bool` alongside `float` or `int` (e.g., `[True, 0.0, 1.0]`, `[False, 0, 1]`, `(True, 0.0, 1.0)`), NumPy upcasts `raw.dtype` to `float64` or `int64`, bypassing both `raw.dtype == bool` and `raw.dtype == object` and silently serializing `[1.0, 0.0, 1.0]` in `tooth_measurements()`.
- **Repro:**
  ```python
  from dataclasses import replace
  from ImplantVNLib.logic import tooth_seg_step
  # Using valid ToothIsolation `base`:
  d = tooth_seg_step.tooth_measurements(replace(base, axis_lps=[True, 0.0, 1.0]))
  assert d["axis_lps"] == [1.0, 0.0, 1.0]  # BYPASS: should raise ToothIsolationError
  ```
- **Required Fix:** Add recursive `_has_bool_elements(value)` check in `_finite_vec3` **before** calling `np.asarray(value)`.

---

## Non-Blocking Findings (`P2: 6`, `P3: 3`)

- **`P2-1` (`slicer/ImplantVN/ImplantVNLib/logic/pano_step.py:295-302`, `322-333`):**
  1. When `GetNthControlPointPositionStatus` is callable but the node lacks a `PositionDefined` attribute (`pos_defined is None`), lines 327–333 only reject `st == 0` (and `pos_undefined`/`pos_preview` if present), accepting `1` (`PositionPreview`), `3` (`PositionMissing`), `4` (`PositionInvalid`), `None`, and `"undefined"`.
  2. Lines 295–302 catch `ImportError: pass`, silently skipping parent-transform validation when `slicer` is not importable in headless/mock environments (with `slicer`/`vtk` present, nonlinear and mirrored `det=-1` parent transforms are properly rejected).
- **`P2-2` (`slicer/ImplantVN/ImplantVNLib/logic/ios_close_step.py:93-101`):** Direct `close_mesh_data(MeshData("mb", [[True, 0.0, 0.0], ...], f_tet), params=p0)` (with `min_component_faces=0`) lacks `_has_bool_elements()` before calling `ios_close.close_open_scan`, allowing mixed Python `bool` vertices to upcast to `float64` (`ok=True, status="ESTIMATED"`).
- **`P2-3` (`slicer/ImplantVN/ImplantVNLib/logic/mrml_bridge.py:90-114`):** `transform_ras_to_lps`, `transform_lps_to_ras`, `points_ras_to_lps`, and `points_lps_to_ras` delegate directly to `ivn.frames` without `_has_bool_elements`, silently accepting `np.eye(4, dtype=bool)` and `[[True, False, True]]`. (`ijk_ras_to_ijk_lps`, `ijk_lps_to_ijk_ras`, and `model_node_from_mesh_lps` all properly reject bools.)
- **`P2-4` (`slicer/ImplantVN/ImplantVNLib/logic/mesh_io_step.py:138-161`):** `validate_single_segment_stem()` blocks reserved device names with extensions (`CON.v1`, `NUL.backup`, `COM1.2`, `lpt9.tar.gz`, `CON .v1`) and trailing dots/spaces (`guide.`, `guide `), but accepts Windows-illegal characters `* ? < > | "` and ASCII control chars `\x01..\x1f` (`\n`, `\t`), allowing `MeshIOStep.compare_formats(..., stem="guide*1")` to succeed on macOS and fail with `WinError 123` on Windows.
- **`P2-5` (`slicer/ImplantVN/ImplantVNLib/logic/canal_step.py:31-50`):** Direct `_check_fov(pts, affine_lps, extent)` wraps singular `LinAlgError` into `CanalStepError`, but accepts mirrored (`det < 0`, e.g. `diag(-0.5, 0.5, 0.5, 1.0)` with `pts=[[-1, 2, 3]]`), `bool` (`np.eye(4, dtype=bool)`), and invalid-bottom-row (`diag(1, 1, 1, 2)`) affines (mitigated in `SlicerCanalScene` by `_check_reference` -> `assert_affine_matches`).
- **`P2-6` (`slicer/ImplantVN/ImplantVNLib/logic/sinus_step.py:522-530`):** `point_node_to_lps()` reads hardcoded index `0` without checking `GetNumberOfControlPoints() == 1` or `GetNthControlPointPositionStatus(0) == PositionDefined` (on a 2-point node where index 0 is undefined and index 1 is defined, it silently returns stale `(0.0, 0.0, 0.0)`), and calls `mrml_bridge.points_ras_to_lps([ras])` before `_vec3()`, coercing `[True, False, 1.0]` to `(-1.0, -0.0, 1.0)`.
- **`P3-1` (`slicer/ImplantVN/ImplantVNLib/logic/mesh_io_step.py:757-762`):** Public `mesh_to_mrml_model_node()` casts `vertices_lps`/`faces` via `np.ascontiguousarray(..., dtype=...)` without rejecting `bool` inputs or `float` face truncation (`0.9 -> 0`).
- **`P3-2` (`slicer/ImplantVN/ImplantVNLib/logic/real_segmentation.py:386, 393`):** `load_segmentation()` uses default `json.loads()` without rejecting `NaN`/`Infinity` via `parse_constant` (while `save_segmentation()` strictly enforces `allow_nan=False` and rolls back cleanly).
- **`P3-3` (`slicer/ImplantVN/ImplantVNLib/logic/canal_step.py:139-159`, `mrml_bridge.py:260-262`):** `tube_polydata_ras()` imports `vtk` before validating uniform positive `radii_mm`; `model_node_from_mesh_lps()` converts `color_rgb`/`opacity` outside `try/except`, raising raw `ValueError`/`TypeError` instead of `FrameError` on non-numeric inputs.

---

## Checklist Matrix (Per-Item Disposition)

| Item | Module(s) | Status | Notes |
|---|---|---|---|
| `P0-2` | `pano_step.py` | **PASS (minor `P2-1`)** | Undefined/Preview/count-mismatch/False/0/None-untouched/NaN/Inf/bool coords & local-under-parent fallback all raise `PanoStepError`; nonlinear & mirrored parent blocked when `slicer` present. |
| `P0-3` | `ios_close_step.py` | **FAIL (`P1-1`, `P1-2`, `P2-2`)** | Empty, welded T-junction, welded double sheet, pinch closed, OOB, bool/float faces, NaN/Inf blocked; fails open on inverted/mixed closed shells (`P1-1`) and unwelded STL-soup broken topology / 0-area triangle (`P1-2`). |
| `P2-2` | `ios_close_step.py` | **PASS** | `_sanitize_close_error` returns fixed Vietnamese reasons with 0 host path / PHI echo. |
| `P0-4` | `real_fdi.py` | **FAIL (`P0-1`)** | Affine guards, 16x SE(3) uniform horseshoe, 3D tilt, closed rings PASS; realistic molar-vs-incisor mandible causes silent `Q4 -> Q3` wrong-side flip at `yaw = 0°` and 2-gap ambiguity suppression (`P0-1`). |
| `P1-2` | `mrml_bridge.py` | **PASS (minor `P2-3`, `P3-3`)** | `ijk_ras_to_ijk_lps`, `ijk_lps_to_ijk_ras`, `model_node_from_mesh_lps` reject singular/mirrored/bool/nested-bool/float-faces. |
| `P1-3` | `real_segmentation.py`, `mesh_io_step.py`, `tooth_seg_step.py` | **FAIL (`P1-3`, minor `P3-2`)** | `save_segmentation` & `compare_roundtrip` strict JSON PASS; `tooth_seg_step._finite_vec3` misses mixed `[True, 0.0, 1.0]` (`P1-3`). |
| `P1-8` | `mesh_io_step.py` | **PASS (minor `P2-4`)** | All checklist reserved stems with extensions & trailing dots/spaces rejected; Windows illegal chars `* ? < > \| "` still pass (`P2-4`). |
| `P1-7`, `P2-3` | `canal_step.py` | **PASS (minor `P2-5`, `P3-3`)** | Non-dict JSON -> `CanalStepError`, singular affine -> `GEOMETRY_ERRORS`, uniform radii enforced. |
| `P2-1`, `P1-6` | `sinus_step.py` | **PASS (minor `P2-6`)** | Uncertified RBH (`UNKNOWN`/`UNAVAILABLE`/`UNCERTIFIED`/`ESTIMATED`) never emits `PASS` (`overall_status="UNKNOWN"`, `rbh_certified=False`, `FAIL` preserved); `_vec3`/`_positive`/`with_ridge_probe`/`run_sinus_step` reject bools. |
