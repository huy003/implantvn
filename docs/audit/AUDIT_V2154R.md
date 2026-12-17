VERDICT: PASS
Audited Commit SHA: `0b5c3429` (`team/AUDIT-V2154` re-auditing `Carbon High`'s `V2-154 R2` @ `0b5c3429`)
Main Base SHA: `9bbd2f86`
Finding Counts: `P0: 0 | P1: 0 | P2: 0 | P3: 3`
Auditor: Independent Opposite-Model Adversarial Re-Auditor (`Neon Extra` on `gultra2`)

## Executive Verdict
- **PASS (`P0: 0`, `P1: 0`, `P2: 0`, `P3: 3`):** `V2-154 R2` (`0b5c3429`) completely closes every blocking (`P0-1`, `P1-1..P1-3`) and non-blocking (`P2-1..P2-6`, `P3-1..P3-3`) finding from `docs/audit/AUDIT_V2154.md` without introducing regressions across the 9 Slicer geometry & MRML bridge modules.
- **Merge gate recommendation:** **APPROVE merge** (`P0 == 0`, `P1 == 0`). Three minor non-blocking `P3` edge-case polish items are recorded below for optional follow-up.

## Verification Summary
- **Sandbox Pure-Python Runtime (`python3` 3.14 / NumPy / SciPy; strictly read-only on code, no `git`, no `PythonSlicer`, no external demo bundles):**
  - **Static & Portability Gates (all PASS):**
    - Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))`) on all 10 Python files (9 modified bridge modules + `tests/test_v2_154_slicer_geometry_and_mrml_bridges_p0_hotfix.py`): **`AST_39_OK 10`**.
    - `python3 scripts/check_portability.py ivn slicer scripts`: **`OK: 0 portability violations found.`**
    - `python3 scripts/check_windows_readiness.py ivn slicer scripts`: **`Windows readiness: 274 files, 0 findings (advisory)`**.
    - Zero inline LPS/RAS `* -1` coordinate flips outside `ivn.frames` across all 9 modules.
  - **Regression Suites (with minimal in-memory `pydicom` stub, `-p no:cacheprovider`, zero repo edits):**
    - Targeted 3 suites (`test_v2_154`, `test_ios_close_step`, `test_pano_step`): **`75 passed, 1 skipped, 0 failed`** (skip: `test_p0_4_real_fdi_real_bundles_yaw_invariance` requiring external `IMPLANTVN_DEMO_BUNDLE_DIR`).
    - All 19 Slicer bridge suites combined (`test_v2_154`, `test_pano_step`, `test_ios_close_step`, `test_real_sample`, `test_slicer_shell`, `test_demo_scene`, `test_canal_step`, `test_sinus_step`, `test_v2_30`, `test_v2_32`, `test_v2_34`, `test_v2_35`, `test_v2_46`, `test_v2_51`, `test_v2_56`, `test_v2_96`, `test_v2_99`, `test_v2_100`, `test_v2_101`): **`828 passed, 11 skipped, 0 failed`**.
- **Verification Level Distinction:**
  - *This re-audit (sandbox):* Synthetic + headless adversarial probes (`828 passed, 11 skipped, 0 failed`).
  - *Lead verification (outside sandbox at `0b5c3429`, per handoff):* `.venv 3.14.6` (`140 passed, 0 failed`) + headless `PythonSlicer 3.9.10` on `real_lower` (Q4) and `real_upper` (Q2) at all yaws + `1000 mm` shift, plus Repro B exact `FDI 46`.
  - *Clinical acceptance:* Not yet clinically validated on workstation by clinician (remains `ESTIMATED` / `draft_ai`).

---

## Closure Verification of `AUDIT_V2154.md` Findings

| Prior ID | Module(s) & Lines | Status | Adversarial Replay Evidence (`0b5c3429`) |
|---|---|---|---|
| `P0-1` | `real_fdi.py:57-335` | **CLOSED** | Repro A (`1.5x`-molar elliptical mandible) stays Q4 `side="right"` matching explicit `anterior_axis_lps=(0,-1,0)` across `0°/45°/60°/135°/180°/270°` + `1000 mm`. Repro B (14-tooth Wheeler missing `46`) returns exact `FDI 46` across 24 yaws (`0°..345°`) + `1000 mm` with `99th`-pct trimmed convex-hull centroid `SE(3)` error `<= 2.6e-13 mm` (origin) and `<= 2.9e-15` (axes). All 20 bounded teeth (`42..46, 32..36, 12..16, 22..26`) match exact FDI across all 6 yaws. Realistic U-shaped 14/16-tooth bilateral arches (1.0x/1.5x/2.0x molar boost): `0/36` wrong-side flips (`34/36` exact FDI, `2/36` at extreme 2.0x fail closed `ambiguous=True`). Anterior+Q4, same-side 2-gap, opposite-side 2-gap, near-equal voids (`post_80 + ant_50..90 + Q4_20`), closed rings (`0°..49°`), continuous unilateral arcs (`8/8`), and realistic U-shaped (`60/60`) & elliptical (`rx=24..28, ry=28..32`) unilateral quadrants all fail closed (`ok=False, ambiguous=True, suggested_fdi=None`). Throat speckles (`12/40/80` vox) and far blobs up to `1.59%` preserve `46`; 3D pitch/roll tilts up to `55°` (and `70°` with rotated `superior_axis_lps`) preserve `46`. *(Geometric note: a tight circular `r=22 mm` single-quadrant `138°` arc missing `43`/`44` is congruent in 2D to a narrow `140°` bilateral circular arch when `anterior_axis_lps=None` — inherent limit of yaw-invariant anonymous mask geometry, not a wrong-side regression.)* |
| `P1-1` | `ios_close_step.py:84-175` | **CLOSED** | Inverted tetrahedron (`vol = -166.67 mm³`), mixed-orientation 2-shell (`+1333.33` + `-166.67`, net `+1166.67`), both-inverted 2-shell, open patch + inverted closed shell, nested `(+, -)` cavity shell, and flat zero-volume closed tetrahedron all raise `IOSCloseError` in `is_open()`, mark `status="UNKNOWN"` in `close_bundle_meshes()`, and return `None` from `cad_mesh_for()`. Disjoint outward 2-shell (`+1333.33` + `+166.67`) remains valid closed (`is_open() is False`). |
| `P1-2` | `ios_close_step.py:49-82, 119-175` | **CLOSED** | Exact- and jitter-welded (`<= 1e-9 * max(1, scale)`) checks reject unwelded STL-soup 3-face T-junctions, 2-face zero-volume double sheets (opposite & identical winding), unwelded closed tetrahedra (positive & inverted), slit closed tetrahedra, welded & unwelded vertex-only bowtie pinch shells, welded & unwelded inconsistent-winding open sheets, 0-area collinear triangles, and closed tet + index-degenerate face with `IOSCloseError` / `UNKNOWN` / `None`. Valid unwelded open 2-tri mesh returns `is_open() is True`. |
| `P1-3` | `tooth_seg_step.py:29-70` | **CLOSED** | `_finite_vec3()` runs recursive `_has_bool_elements()` before `np.asarray`, rejecting `[True, 0.0, 1.0]`, `[False, 0, 1]`, `(0.0, True, 1.0)`, `np.bool_`, `deque([True, 0.0, 1.0])`, object arrays, generators, and complex inputs with `ToothIsolationError`. |
| `P2-1` | `pano_step.py:295-339`, `mrml_bridge.py:107-208` | **CLOSED** | `extract_markups_control_points_lps()` rejects status `0, 1, 3, 4, 2.0, None, "undefined", True, False` when `PositionDefined` attr is absent (requiring integer `2`), and validates parent transforms headlessly via `_FallbackVTKMatrix4x4`, rejecting nonlinear, mirrored, scaled, sheared, NaN, bool-element, bad-bottom-row, and return-`0` parents with `PanoStepError`. |
| `P2-2` | `ios_close_step.py:178-194` | **CLOSED** | `close_mesh_data()` rejects mixed Python `bool` vertices, complex arrays, and float faces, returning `{"ok": False, "status": "UNKNOWN", "error": ...}` with 0 host path / PHI echo. |
| `P2-3` | `mrml_bridge.py:41-52, 90-104, 139-165` | **CLOSED** | `transform_ras_to_lps`, `transform_lps_to_ras`, `points_ras_to_lps`, and `points_lps_to_ras` reject `bool` arrays, mixed `[True, 0.0, ...]`, complex, non-finite, and malformed shapes with `FrameError`, while preserving 1D `(3,)` and empty `(0, 3)` numeric arrays. |
| `P2-4` | `mesh_io_step.py:86, 166-188` | **CLOSED** | `validate_single_segment_stem()` blocks `* ? < > | " : / \`, ASCII control chars `\x00..\x1f` and `\x7f`, Windows reserved device stems with extensions (`CON.v1`, `CON .v1`, `NUL.backup`, `COM1.2`, `COM¹.stl`), and trailing dots/spaces (`guide.`, `guide `). |
| `P2-5` | `canal_step.py:31-63` | **CLOSED** | `_check_fov()` enforces `_has_bool_elements`, `np.iscomplexobj`, `validate_voxel_affine`, finite non-inverted extent bounds, and wraps `LinAlgError`/`GeometryError` into `CanalStepError` (blocking mirrored, singular, bool, and bad-bottom-row affines). |
| `P2-6` | `sinus_step.py:522-575` | **CLOSED** | `point_node_to_lps()` enforces `n_def == 1`, `n_tot == 1`, no parent transform, strict `PositionDefined`, non-False/non-0/non-None `GetNthControlPointPositionWorld` return, and `_vec3` pre-conversion bool/NaN validation (blocking 2-point first-undefined, preview status, and `[True, False, 1.0]`). |
| `P3-1` | `mesh_io_step.py:769-805` | **CLOSED** | `mesh_to_mrml_model_node()` rejects bool/complex `vertices_lps`/`faces`/`color`/`opacity` and float faces (`0.9 -> 0`) with `MeshIOStepError` prior to lazy VTK/Slicer import. |
| `P3-2` | `real_segmentation.py:225-236, 243, 257, 321, 399, 405, 420` | **CLOSED** | All `json.loads` calls route through `_loads_strict_json` with `parse_constant=_reject_json_constant`, raising `RealSampleError` on `NaN`/`Infinity`/`-Infinity` in `seg_meta.json`, `meta.json`, and `manifest.json`. |
| `P3-3` | `canal_step.py:149-160`, `mrml_bridge.py:335-348` | **CLOSED** | `tube_polydata_ras()` validates uniform positive finite non-bool `radii_mm` before `import vtk`; `model_node_from_mesh_lps()` wraps invalid/bool/non-numeric `color_rgb` and `opacity` into `FrameError`. |

---

## Non-Blocking Residual Findings (`P3: 3`)

### `P3-1` (`slicer/ImplantVN/ImplantVNLib/logic/real_fdi.py:254-282`; doc note `outputs/agent_mailbox/to_claude/V2-154_DONE.md:7`) — Near-Origin Radial Filter Not Mirrored in Gap-Binning Polyline
- **Detail:** `_resolve_arch_frame()` excludes stray voxels near the arch center via `keep = rn >= 0.35 * med_r` (`real_fdi.py:142`), whereas `suggest_edentulous_site()` bins all voxels with `abs(theta) < 135°` (`real_fdi.py:258`) without filtering `rn >= 0.35 * med_r`. A 50-voxel stray speckle near the arch center on Repro B (14-tooth Wheeler missing `46`) pulls the adjacent bin centroid inward, inflating `width_mm` from `12.4 mm` to `21.2 mm` and shifting `suggested_fdi` from `46` to `47` (same quadrant Q4, within the documented ±1 tooth tolerance; 0 false positives observed across 49 angle sweeps on an intact arch). Separately, `V2-154_DONE.md:7` states `50°..200°` whereas `real_fdi.py:171` uses `50°..250°`.
- **Repro:**
  ```python
  from tests.test_v2_154_slicer_geometry_and_mrml_bridges_p0_hotfix import _build_wheeler_14tooth_mandible_missing_46
  from ImplantVNLib.logic import real_fdi
  m, aff = _build_wheeler_14tooth_mandible_missing_46()
  m[12:17, 76:81, 69:71] = True  # 50 stray voxels near arch origin
  res = real_fdi.suggest_edentulous_site(m, aff, "lower")
  assert res["suggested_fdi"] == 47 and res["gaps"][2]["width_mm"] == 21.2  # shifted 46 -> 47
  ```

### `P3-2` (`slicer/ImplantVN/ImplantVNLib/logic/ios_close_step.py:145`) — `_weld_coincident_vertices()` Outside `try/except` Overflows to Raw `ValueError` on `>= 1e155` Coordinates
- **Detail:** Line 145 invokes `_weld_coincident_vertices(v, f)` immediately before the `try/except` block (`lines 146-150`). On pathological extreme finite coordinates (`>= 1e155 mm`), `scipy.spatial.cKDTree.query_pairs` raises raw `ValueError` (float64 squared-distance overflow) instead of `IOSCloseError`, bypassing `close_bundle_meshes()`/`cad_mesh_for()`'s `except IOSCloseError` handlers.
- **Repro:**
  ```python
  import numpy as np
  from ImplantVNLib.logic import ios_close_step
  v = np.array([[0.,0.,0.], [10.,0.,0.], [0.,10.,0.], [0.,0.,10.]]) * 1e160
  f = np.array([[0,2,1], [0,1,3], [1,2,3], [2,0,3]], dtype=np.int64)
  ios_close_step.is_open(v, f)  # raises raw ValueError instead of IOSCloseError
  ```

### `P3-3` (`slicer/ImplantVN/ImplantVNLib/logic/mesh_io_step.py:959-964`) — `MeshIOStep.inspect_mesh()` Lacks Pre-Coercion `_has_bool_elements()` Guard
- **Detail:** While `mesh_to_mrml_model_node()` (`lines 780-783`) checks `_has_bool_elements()` before `np.asarray`, `MeshIOStep.inspect_mesh()` calls `np.asarray(vertices_lps)` / `np.asarray(faces)` first, allowing mixed Python lists like `[[True, 0.0, 0.0], ...]` or `[[False, 2, 1], ...]` to upcast to `float64`/`int64` before checking `raw_v.dtype == bool` / `raw_f.dtype == bool`.
- **Repro:**
  ```python
  import numpy as np
  from ImplantVNLib.logic import mesh_io_step
  v = np.array([[0.,0.,0.], [10.,0.,0.], [0.,10.,0.], [0.,0.,10.]])
  f_mix = [[False, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]
  r = mesh_io_step.MeshIOStep().inspect_mesh(v, f_mix, check_self_intersections=False)
  assert r.qc["ok"] is True  # mixed bool face coerced to 0 instead of raising MeshIOStepError
  ```
