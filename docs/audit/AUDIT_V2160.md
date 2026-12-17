VERDICT: FAIL
Audited Commit SHA: ae3fc62f
Main Base SHA: 98bf9230
Finding Counts: P0: 1 | P1: 1 | P2: 4 | P3: 2
Auditor: Independent Opposite-Model Pre-Freeze Backlog Auditor (`team/AUDIT-V2160`, auditing `V2-160` Frenum Relief, Mental Emergence & Palatal Vibrating-Line Extension QC against live `main @ 98bf9230`)

## Executive Verdict
- **P0/P1 Gate NOT Cleared (`VERDICT: FAIL`):** `V2-160` (`ae3fc62f`) is cleanly scoped (4 new files, clean `git merge-tree` against live `main @ 98bf9230`, `44 passed` in `.venv`, `0` portability/Windows/WP-gate/AST-3.9 violations, strong zero-echo PHI/F06/monkeypatch hardening, exact `SE(3) 1000 mm` invariance on non-convex U-arch notched guides and box fixtures, and clean `ReviewGraph` immutability on both `.venv 3.14.6` and `PythonSlicer 3.9.10`). However, independent adversarial probing uncovered **1 P0** and **1 P1** live-reproducible blockers (verified identically on both `.venv Python 3.14.6` and headless `PythonSlicer 3.9.10`):
  1. **`P0-1` (`ivn/frenum_palatal_extension_qc.py`):** Catastrophic floating-point cancellation in `_point_to_triangles_dist_sq` on valid sliver triangles passing `_DEGEN_SIN_TOL = 1e-12`, compounded by `_polyline_to_closed_mesh_distance` skipping triangle-edge distance checks when `seg_len_sq == 0.0` (single-point / zero-length landmarks, explicitly supported by `AnatomicalReliefPolylineSpec` and `test_02(e)`). On a valid closed, manifold, positively oriented, self-intersection-free guide mesh (`mesh_topology_valid=True`), a `mental_nerve_emergence` landmark located **`1e-7 mm`–`8e-7 mm`** from the mesh surface falsely returns **`0.749559 mm`–`5.996472 mm` clearance (`status="PASS", passed=True`)** in both core QC and `frenum_palatal_extension_diagnostics` (and up to **`+359.87 mm`** overestimate at `L = 1000 mm`, `10 µm` true gap).
  2. **`P1-1` (`ivn/frenum_palatal_extension_qc.py`, `slicer/ImplantVN/ImplantVNLib/logic/frenum_palatal_extension_step.py`):** Three self-verification / independent cross-verification bypasses accepted by **both** `FrenumPalatalExtensionQC.validate()` and `frenum_palatal_extension_diagnostics()`:
     - Forged `PASS` with internal contradiction (`per_structure[0].impinged == True` yet `status="PASS", passed=True, failure_reasons=()`, plus symmetric `impinged=False` yet `FRENUM_IMPINGEMENT_VIOLATION`) via the `1e-9` `math.isclose` slack on `min_frenum_margin_mm`.
     - Forged `clearance_margin_mm = 0.0` hiding macroscopic true clearance deficits (`9e-9 mm` at `req=10` up to **`0.9 mm`** at `req=1e9`) via scale-inflated `abs_tol = 1e-9 * max(1, |meas|, |req|)`.
     - Scale-breaking `+ 1e-9` additive floor on the homogeneous 3D isoperimetric bound $36\pi V^2 \le A^3$, accepting a **`30.8x`** sphere-maximum violation (`area=1e-4, vol=2.9e-6`) as `PASS`.

---

## Blocking Findings (`P0`: 1, `P1`: 1)

### `P0-1` — `ivn/frenum_palatal_extension_qc.py`: Sliver-triangle catastrophic cancellation in `_point_to_triangles_dist_sq` + skipped edge fallback on zero-length segments produces false-`PASS` clearance overestimates (`+0.75 mm` to `+6.00 mm` when true distance is `< 1 nm`)
- **Locations:**
  - `ivn/frenum_palatal_extension_qc.py:1231-1281` (`_point_to_triangles_dist_sq`: raw Ericson `va/vb/vc = d1*d4 - d3*d2` cancellation without simplex/edge-bound fallback)
  - `ivn/frenum_palatal_extension_qc.py:1403-1409` (`_polyline_to_closed_mesh_distance`: skips `_segment_to_segments_dist_sq` against triangle edges whenever `seg_len_sq == 0.0`)
- **Root Cause:**
  - On any valid non-degenerate sliver triangle passing `_DEGEN_SIN_TOL = 1e-12` (e.g., `sin(theta) ~ 2e-12`), `d1 * d4` and `d3 * d2` are $O(L^4/4)$ while true `vc` is $O(L^3 \sin\theta \, |y|)$, wiping out all float64 mantissa bits when $|y| \lesssim 10^{-16} L / \sin\theta$.
  - When rounding flips `vc` (and `va, vb`) to `>= 0` for a point `p` strictly outside edge `AB`, all six Voronoi vertex/edge masks (`m_a`, `m_b`, `m_c`, `m_ab`, `m_ac`, `m_bc`) evaluate `False`, and `closest` remains at the face barycentric formula `a + ab * (vb / (va+vb+vc)) + ac * (vc / (va+vb+vc))` computed from pure roundoff noise (`~1e-13 / 3e-13`), placing `closest` millimeters away along the triangle.
  - Because `_polyline_to_closed_mesh_distance` (`:1404`) guards the 3 edge checks behind `if seg_len_sq > 0.0:`, single-point landmarks encoded as zero-length polylines `((x, y, z), (x, y, z))` (supported by `AnatomicalReliefPolylineSpec` and explicitly tested in `test_02(e)`) have no edge fallback to catch the corrupted face distance.
- **Deterministic Repro (verified identically on `.venv Python 3.14.6` AND `PythonSlicer 3.9.10`):**
  ```python
  import numpy as np
  from ivn.frenum_palatal_extension_qc import (
      AnatomicalReliefPolylineSpec, FrenumPalatalThresholds, evaluate_frenum_palatal_extension_qc
  )
  from ImplantVNLib.logic.frenum_palatal_extension_step import frenum_palatal_extension_diagnostics

  rng = np.random.default_rng(100)
  for trial in range(180):
      Q, Rm = np.linalg.qr(rng.standard_normal((3, 3)))
      R = Q * np.sign(np.diag(Rm))
      if np.linalg.det(R) < 0:
          R[:, 0] *= -1
      if trial == 179:
          R179 = R

  h = 4e-11
  vt = np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [10.1234567, h, 0.0], [10.6789123, 0.5*h, h]])
  ft = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)
  c = vt.mean(axis=0)
  if np.einsum("ij,ij->i", vt[ft[:,0]]-c, np.cross(vt[ft[:,1]]-c, vt[ft[:,2]]-c)).sum() < 0:
      ft = ft[:, [0, 2, 1]]

  t = np.array([600.0, -500.0, 624.5])
  for sc, req in [(1.0, 0.5), (4.0, 2.5), (8.0, 3.0)]:
      vt_r = (vt * sc) @ R179.T + (t * sc)
      p_r = R179 @ (np.array([5.0, -1e-7, 0.0]) * sc) + (t * sc)
      rel = [AnatomicalReliefPolylineSpec("MNT-L", "mental_nerve_emergence", (tuple(p_r), tuple(p_r)), req)]
      thr = FrenumPalatalThresholds(0.0, req, 0.0, 1.5, 12.0)
      qc = evaluate_frenum_palatal_extension_qc(
          vt_r, ft, relief_structures=rel, vibrating_line=None,
          flange_edge_thickness_mm=2.0, flange_extension_depth_mm=5.0, thresholds=thr,
      )
      diag = frenum_palatal_extension_diagnostics([qc])
      # sc=1.0 (L=20mm):  true_dist=1.0e-7 mm, req=0.5 mm -> reported=0.749559 mm, status=PASS, diag=PASS
      # sc=4.0 (L=80mm):  true_dist=4.0e-7 mm, req=2.5 mm -> reported=2.998236 mm, status=PASS, diag=PASS
      # sc=8.0 (L=160mm): true_dist=8.0e-7 mm, req=3.0 mm -> reported=5.996472 mm, status=PASS, diag=PASS
      assert qc.mesh_topology_valid is True and qc.status == "PASS" and diag["status"] == "PASS"
  ```
  - Direct unit probe on `_point_to_triangles_dist_sq` alone (`a=(0,0,0), b=(10,0,0), c=(5.1234567, 2e-11, 0), p=(2.5, -1e-8, 0)`): **11/200** random `SO(3)` rotations corrupt distance up to **`4.248971 mm`** (true `1e-8 mm`); at `L=1000 mm, sin=2e-12, y=-0.01 mm` (`10 µm`), `_point_to_triangles_dist_sq` returns **`359.866536 mm`**.
- **Required Fix:**
  - In `_point_to_triangles_dist_sq`: always compute the exact squared distance to all 3 triangle edges (`ab`, `bc`, `ca` via clamped dot projections onto `[0, 1]`), and only combine with the interior plane projection when `safe_face & (va > 0) & (vb > 0) & (vc > 0) & (v_f >= 0) & (w_f >= 0) & (v_f + w_f <= 1.0)` via `np.minimum(face_dist_sq, edge_min_sq)`. This mathematically eliminates both sliver cancellation overestimates and infeasible underestimates for zero-length and non-zero-length segments alike.

### `P1-1` — `ivn/frenum_palatal_extension_qc.py` & `frenum_palatal_extension_step.py`: Self-verification & Slicer cross-verification bypasses (forged `impinged=True` yet `status="PASS"`, forged `0.9 mm` clearance deficit -> `PASS`, and `30.8x` 3D isoperimetric bypass)
- **Locations:**
  - `ivn/frenum_palatal_extension_qc.py:679-681` (`_validate_measurement_raw`: wide `1e-9 * max(1, |meas|, |req|)` margin tolerance)
  - `ivn/frenum_palatal_extension_qc.py:721-724, 922-929, 957-974` (`_expected_failure_reasons_and_status` & `FrenumPalatalExtensionQC.validate`: checks `min_frenum_margin_mm` with `1e-9` slack instead of `frenum_impinged` from `per_structure`)
  - `ivn/frenum_palatal_extension_qc.py:871-874` (`rhs_iso = area**3 * (1 + 1e-6) + 1e-9` additive floor)
  - `slicer/ImplantVN/ImplantVNLib/logic/frenum_palatal_extension_step.py:198-201, 411-414, 461-463, 504-521, 569-589` (identical mirrors in `_recompute_expected` and `_verify_and_serialize_case_qc`)
- **Deterministic Repros (verified on both `.venv 3.14.6` and `PythonSlicer 3.9.10`):**
  1. **Forged `PASS` contradicting `per_structure[0].impinged == True`:**
     ```python
     # Given valid qc_base with thresholds.min_frenum_clearance_margin_mm == 0.0:
     m_imp = ReliefClearanceMeasurement("FRN-1", "labial_frenum", 2.0, 2.0 - 1.5e-9, -1.5e-9, True)
     object.__setattr__(qc_forge, "per_structure", (m_imp,))
     object.__setattr__(qc_forge, "min_frenum_clearance_mm", 2.0 - 1.5e-9)
     object.__setattr__(qc_forge, "min_frenum_margin_mm", -0.6e-9)  # |(-0.6e-9)-(-1.5e-9)| = 0.9e-9 <= 1e-9!
     object.__setattr__(qc_forge, "status", "PASS")
     object.__setattr__(qc_forge, "passed", True)
     object.__setattr__(qc_forge, "failure_reasons", ())
     FrenumPalatalExtensionQC.validate(qc_forge)          # PASSES!
     d = frenum_palatal_extension_diagnostics([qc_forge]) # status="PASS", passed=True, per_structure[0]["impinged"]=True!
     ```
     Reverse contradiction (`impinged=False` with `margin=-0.5e-9` and forged `min_frenum_margin_mm=-1.4e-9` -> `status="FAIL", failure_reasons=("FRENUM_IMPINGEMENT_VIOLATION",)`) also passes both validators.
  2. **Macroscopic forged `clearance_margin_mm = 0.0` hiding up to `0.9 mm` deficit:**
     With `req=10.0, meas=10.0 - 9e-9` (or `req=1e6, meas=1e6 - 9e-4`, or `req=1e9, meas=1e9 - 0.9`) and forged `clearance_margin_mm=0.0, impinged=False`, both `FrenumPalatalExtensionQC.validate()` and `frenum_palatal_extension_diagnostics()` return `status="PASS"` because `abs_tol = 1e-9 * max(1, |meas|, |req|)` reaches `1.0 mm` while frenum impingement only checks `clearance_margin_mm` against `_boundary_tol(0.0) = 1e-9`.
  3. **3D Isoperimetric `30.8x` violation accepted as `PASS`:**
     Setting `guide_surface_area_mm2 = 1e-4` and `guide_volume_mm3 = 2.9e-6` (sphere theoretical max is $A^{3/2} / (6\sqrt{\pi}) = 9.40\times 10^{-8}\,\text{mm}^3$) passes `36*pi*V^2 <= A^3*(1+1e-6) + 1e-9` (`9.51e-10 <= 1.000001e-9`) in both core and Slicer step (`status="PASS"`).
- **Required Fix:**
  - Derive `frenum_impinged = any(exp_imp for frenum)` directly from `per_structure` (mirroring `mental_impinged`) and require exact equality (or `<= 16 * ulp`) for `min_frenum_clearance_mm == min(frenum_dists)`, `min_frenum_margin_mm == min(frenum_margins)`, and `clearance_margin_mm` vs `meas - req` (`abs_tol = 1e-12 * max(1.0, abs(meas), abs(req))`, and compute impingement from `meas - req` directly or ensure `_boundary_tol` is consistent).
  - Remove the unconditional `+ 1e-9` additive term in the homogeneous 3D isoperimetric check: use `lhs_iso <= area * area * area * (1.0 + 1e-6)` (or scale-safe `math.log` / normalized check when `area` is extreme).

---

## Non-Blocking Findings (`P2`: 4, `P3`: 2)

- **`P2-1` (`ivn/frenum_palatal_extension_qc.py:1165-1190`, nested concentric outward closed shells & vertex-to-face-interior kissing accepted as `mesh_topology_valid=True`):**
  - Two nested outward boxes (`[-10, 10]^3` and `[-5, 5]^3`) have zero surface intersections and positive per-component volume, so `_validate_and_weld_closed_guide_mesh` returns `mesh_topology_valid=True, status="PASS"` with double-counted `guide_volume_mm3 = 4600.0` (outer `4000` + inner `600`). An outward tetrahedron whose apex `(5, 5, 10)` kisses the interior of the top face `z=10` of box `[0, 10]^3` also passes as `mesh_topology_valid=True`.
  - *Recommended fix:* When `n_comp > 1`, evaluate `_generalized_winding_number` for one representative vertex of each component against the union of all other components; reject (`MESH_TOPOLOGY_INVALID`) if any winding `> 0.5`.
- **`P2-2` (`slicer/ImplantVN/ImplantVNLib/logic/frenum_palatal_extension_step.py:73-74, 646, 725-732`, `max_nodes=10_000` payload limit rejects legal batches well below `_MAX_CASES=256` / `_MAX_RELIEF_STRUCTURES=512`):**
  - Repro: Calling `frenum_palatal_extension_diagnostics` with `150` valid cases (`<= 256`) having `6` relief structures each (`<= 512`) raises `FrenumPalatalExtensionStepError: payload: MAX_NODES_EXCEEDED` because `_VALIDATE_CLEAN_PAYLOAD` uses `ivn.phi_f06_guard`'s default `max_nodes=10_000`.
  - *Recommended fix:* Pass a bounded `max_nodes` sized to the validated case/structure budget (or enforce a total-structure cap consistent with `max_nodes`).
- **`P2-3` (`ivn/frenum_palatal_extension_qc.py:101-102, 868-869, 949-955, 1486-1584`, domain mismatch between `_MAX_ABS_COORD_MM = 1e9` and `_MAX_ABS_THRESHOLD = 1e9` on derived metrics):**
  - Repros: A valid closed box of side `1500 mm` (`<= 1e9`) raises `FrenumPalatalExtensionQCError: guide_volume_mm3: NUMERIC_OUT_OF_RANGE` (`vol=3.375e9`), and a valid polyline at `(8e8, 8e8, 0)` vs `[0, 10]^3` raises `per_structure.measured_clearance_mm: NUMERIC_OUT_OF_RANGE` (`dist=1.13e9`). (Dental guides are ~`100 mm`, so low clinical impact, but input coordinate bounds and derived metric bounds are inconsistent.)
- **`P2-4` (`ivn/frenum_palatal_extension_qc.py:139-149, 480, 976-985, 1451` & `frenum_palatal_extension_step.py:99-109, 725-732`, `allow_dicom_geometry_keys` asymmetry between `_guard_identifier` and `_VALIDATE_CLEAN_PAYLOAD`):**
  - `_guard_identifier` delegates to `validate_clean_identifier` (`allow_dicom_geometry_keys=True`), whereas `_VALIDATE_CLEAN_PAYLOAD` sets `allow_dicom_geometry_keys=False`.
  - Repro: `AnatomicalReliefPolylineSpec("image_position_patient_mm", ...)` is accepted at construction and on open meshes (`mesh_topology_valid=False` -> `per_structure=()`), then rejected only on closed meshes inside `FrenumPalatalExtensionQC.validate()` (`payload[val#3][0]: PHI_MARKER_DETECTED`). Similarly, `case_id="image_position_patient_mm"` runs the entire mesh/BVH pipeline before failing in `FrenumPalatalExtensionQC.validate()`.
- **`P3-1` (`ivn/frenum_palatal_extension_qc.py:341-402, 409-457`, `np.ma.MaskedArray` container parity):**
  - `_coerce_vec3` and `_coerce_polyline_points` reject all `MaskedArray`s (`type(raw) is np.ndarray`), whereas `_coerce_vertices` and `_coerce_faces` fall through to the generic iterable loop and accept unmasked `np.ma.MaskedArray` (masked elements still fail closed via `MaskedConstant`). Rejecting `isinstance(raw, np.ma.MaskedArray)` aligns all array coercers.
- **`P3-2` (`ivn/frenum_palatal_extension_qc.py:652-655, 866` & `frenum_palatal_extension_step.py:397, 720-721`, minor defense-in-depth hardening):**
  - `validate()` and `_verify_and_serialize_case_qc()` accept odd `n_guide_faces` (e.g., forged `n_guide_faces=5`) with `mesh_topology_valid=True` despite `3F = 2E` requiring even `F` for every closed triangulated manifold.
  - `ReliefClearanceMeasurement.__post_init__` preserves `-0.0` on direct construction (`math.copysign(1.0, -0.0) == -1.0`).
  - `frenum_palatal_extension_diagnostics` aliases the same mutable list object for `payload["failure_reasons"]` and `payload["blocking_reasons"]` (`is` True).

---

## Verified PASS Checks & Dual-Runtime Tool Gate Evidence

| Check | Result | Evidence |
|---|---|---|
| `git merge-tree --write-tree main HEAD` (`98bf9230` vs `ae3fc62f`) | **PASS** | Clean merge tree `42cc122a87e60976b301b72c140c24ba966466fe` (`0` conflicts; 4 new files only). |
| `git diff --check HEAD~1..HEAD && git diff --check` | **PASS** | Clean (`0` whitespace/conflict markers). |
| `scripts/check_portability.py ivn slicer scripts` | **PASS** | `OK: 0 portability violations found.` |
| `scripts/check_windows_readiness.py ivn slicer scripts` | **PASS** | `Windows readiness: 276 files, 0 findings (advisory)`. |
| `scripts/check_wp_gate.py --wp V2-160 --base main` | **PASS** | `OK: WP V2-160 passed anti-shortcut & anti-overfit gate.` |
| Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))`) & `symtable` scan | **PASS** | `AST_39_OK` on all 3 new `.py` files; `0` undefined globals across all 3 files. |
| `.venv` pytest (`resource_guard.py --kind python --wait -- ... -q -n 2`, `IMPLANTVN_DEMO_BUNDLE_DIR=...`) | **PASS** | **`44 passed in 7.65s`** (`0` skipped, `0` failed; includes `real_lower` and `real_upper`). |
| Headless `PythonSlicer 3.9.10` (`real_lower` `291880v/582090f` & `real_upper` `174239v/347801f` + key probes) | **PASS (runtime) / REPROS CONFIRMED** | Both real bundles run cleanly (`open=MESH_TOPOLOGY_INVALID`, closed arch box `PASS`, `ReviewGraph` immutable, `allow_nan=False` JSON); `P0-1` (`5.996472 mm PASS` on `8e-7 mm` gap) and `P1-1` (`impinged=True` yet `PASS`) reproduced identically on `PythonSlicer 3.9.10`. |
| Non-convex U-shaped full-arch guide with frenum notch + `8x SE(3) 1000 mm` + 100-pt buried/edge-piercing polylines | **PASS** | Notch clearance `3.0 mm`, palatal concavity `4.0 mm`, 100-pt buried/edge-touch `0.0 mm FAIL`, `SE(3) 1000 mm` max drift `6.395e-14 mm`; vertex-only, edge-mid, diagonal-corner, coplanar-face, and `-5e8..+5e8` extreme piercing segments all exact. |
| Scaled normal `1e308` / `1e-323` subnormal safety, zero-echo PHI/DICOM/F06 sweep, `bool`/`NaN`/`Inf`/`10**400`/`uint64`/object-array coercion | **PASS** | `1e-323` and `1e308` unit normals exact (`norm=1.0`); `0` PHI/F06 echo leaks across all scalar/vector/dataclass/array error paths; `0` hardcoded clinical thresholds; `ESTIMATED`/`draft_ai`/`requires_doctor_confirmation=True`/`research_only=True`/`phi_free=True` enforced and `ReviewGraph` 100% immutable. |
