VERDICT: FAIL

# Independent Opposite-Model Adversarial Core P0 Audit — `AUDIT-V2172` (`V2-172-P0-REG-ANISO-FUZZ`)
- **Audited Commit SHA:** `47b79651`
- **Main Base SHA:** `f3cdd988`
- **Auditor:** Independent Opposite-Model Adversarial Core P0 Auditor (`Neon Extra` on `gultra2`) — strictly read-only on code/tests (`0` edits to `ivn/`, `slicer/`, `tests/`, `scripts/`, `outputs/`)
- **Finding Counts:** `P0: 1 | P1: 1 | P2: 2 | P3: 2`

---

## 1. Static Gates & Baseline Test Verification (In-Worktree `AUDIT-V2172`)
- **Import provenance verified:** `ivn.__file__` -> `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2172/ivn/__init__.py`; `ImplantVNLib.__file__` -> `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2172/slicer/ImplantVN/ImplantVNLib/__init__.py`.
- **Static Gates (ALL PASS):**
  - Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))`): `PY39_AST_OK` on all 5 Python files (`ivn/reg.py`, `ivn/reg_auto.py`, `ivn/occlusal_clearance_qc.py`, `ivn/mesh_selfint.py`, `tests/test_v2_172_fuzz_p0_reg_aniso_scale_and_occlusal_hotfix.py`).
  - `python3 scripts/check_portability.py ivn slicer scripts`: `OK: 0 portability violations found.`
  - `python3 scripts/check_windows_readiness.py ivn slicer scripts`: `Windows readiness: 278 files, 0 findings (advisory)`
- **Pytest (sandbox `Python 3.14.6` with in-memory `pydicom` stub):** `test_v2_172`, `test_v2_124`, `test_v2_109`, `test_v2_126`, and non-DICOM-write tests in `test_wp07_reg` -> `121 passed, 1 skipped` (4 `test_wp07_reg` DICOM-write tests require full `pydicom.dcmwrite`, already verified `271 passed, 0 failed` by Lead on `.venv 3.14.6` + headless `PythonSlicer 3.9.10` + `check_wp_gate`).

---

## 2. Blocking Findings (`P0: 1 | P1: 1` — Merge Blocked)

### `P0-1` — Schur Cascade Stage 1 (`s6`) -> Stage 2/3 (`s3`) Fallback Silently Drops Out-of-Plane Shear (`s02`, `s12`), Certifying `15%–30%` Sheared Thin Chiral Arches (`1.8–3.6 mm` Implant Apex Error) as `PASS` / `ESTIMATED`
- **Locations:**
  - `ivn/reg.py:2039-2059` (pre-check only tests 3-axis diagonal `as3_0`, not 6-DoF `as6`)
  - `ivn/reg.py:2230-2251` (`_solve_anisotropic_scales_core` Stage 1 `s6` -> Stage 2 `s3` 10-DoF -> Stage 3 `s3` 9-DoF cascade)
  - Shared caller paths: `ivn/reg.py:2286-2295, 2995-3016` (`register_ios_to_cbct`) and `ivn/reg_auto.py:1961-1970, 2156-2212` (`propose_ios_to_cbct`)
- **Root Cause:**
  1. Stage 1 (`_run_stage("s6", v_basis, True)`) solves all 6 symmetric stretch/shear DoF `(s00, s11, s22, s01, s02, s12)` projected orthogonal to the 7-DoF rigid+offset nuisance subspace. Its minimum Schur singular value scales quadratically with `(Z_height / XY_span)` because `s02`/`s12` couple tightly to pitch/roll (`rot_y`/`rot_x`). Whenever `sv_s[-1] < _ANISO_SCHUR_S6_MIN_OBS (0.025)` or `cond > _ANISO_SCHUR_MAX_COND (60.0)` — which occurs on realistic thin chiral arches such as an adult-width `66.7 x 50.0 x 3.0 mm` arch (`std_z = 1.06 mm`, `s6 sv_min = 0.0236 < 0.025`), a `50.0 x 35.4 x 2.2 mm` arch, a `24.5 x 35.4 x 2.0 mm` single quadrant (`s6 sv_min = 0.0184`), or a `50.0 x 42.0 x 1.0 mm` chiral 14-crown arch (`s6 sv_min = 0.0148`) — Stage 1 returns `None`.
  2. `_solve_anisotropic_scales_core` then falls back to Stage 2 (`s3`, 10-DoF) and Stage 3 (`s3`, 9-DoF), which **only** parameterize the 3 diagonal stretches `(s00, s11, s22)` in `v_basis` (0°) and `v_basis_45` (**XY-only** 45° rotation around Z at `ivn/reg.py:2236-2238`).
  3. Neither `v_basis` nor `v_basis_45` has **any** projection onto out-of-plane shear (`s02`, `s12`): `diag(R_xy^T E_shear_xz R_xy) = (0, 0, 0)` identically. Because the crown band is thin in Z (`|z| <= 1.1..1.5 mm`), a `+15%..+30%` XZ or YZ shear (`M = I + k e_x e_z^T` or `I + k e_y e_z^T`, true principal stretch deviation `7.8%..16.1%`, inducing **`1.8–3.6 mm` lateral apex error on a `12 mm` implant**), or a `+15% / -13%` `det(S)=1` oblique XZ-45° stretch (`sym_xz45_1.15` on `crown_1.0`), causes only `0.09–0.30 mm` crown-band RMS (well below `max_trust_rms_mm = 0.35 / 0.50 mm` and `max_surface_rms_mm = 0.50 mm`) and near-zero cusp Z residual.
  4. Stage 2 (`s3`) therefore converges cleanly to `(1.0000, 1.0000, 1.0001)` and falsely certifies `anisotropic_scale_observable = True` / `scale_observable = True` with `scale_deviation = 0.00008..0.0046 <= 0.05` — allowing severely sheared scans to **PASS** both `register_ios_to_cbct` and `propose_ios_to_cbct`.
- **Observed Bypass Matrix (`max_scale_deviation = 0.05`):**
  - **Asymmetric chiral `66.7 x 50.0 x 3.0 mm` arch** (`std_z = 1.06 mm`, `s6 sv_min = 0.0236`; unit control passes cleanly):
    - `shear_xz = 0.15` (`true_dev = 7.78%`, `1.8 mm` apex error): `reg.py` **`gate.passed=True`**, `failed=()`, `est=1.00005`, `rms=0.1593`, `tre=0.1757`; `reg_auto` **`status=ESTIMATED`**, `reasons=()`, `dev=0.00370`.
    - `shear_xz = 0.20` (`true_dev = 10.50%`, `2.4 mm` apex error): `reg.py` **`gate.passed=True`**, `failed=()`, `est=1.00008`, `aniso=[0.999997, 1.000081]`, `rms=0.2124`, `tre=0.2342`; `reg_auto` **`status=ESTIMATED`**, `reasons=()`, `dev=0.00457`, `rms=0.2294`.
    - `shear_yz = 0.15` (`true_dev = 7.78%`): `reg.py` **`gate.passed=True`**, `est=1.00006`; `reg_auto` **`status=ESTIMATED`**, `dev=0.00210`.
    - `shear_yz = 0.20` (`true_dev = 10.50%`, `2.4 mm` apex error): `reg.py` **`gate.passed=True`**, `est=1.00012`, `rms=0.2125`, `tre=0.2352`; `reg_auto` **`status=ESTIMATED`**, `dev=0.00249`.
  - **`50.0 x 35.4 x 2.2 mm` tubular arch:** `shear_xz = 0.12..0.25` and `shear_yz = 0.15..0.25` (`true_dev = 6.2%..13.3%`, up to `3.0 mm` apex error) ALL pass `register_ios_to_cbct` (`gate.passed=True`, `est=0.9989..1.0066`) AND `propose_ios_to_cbct` (`status=ESTIMATED`, `dev=0.0021..0.0043`).
  - **`50.0 x 42.0 x 1.0 mm` chiral 14-crown arch** (`s6 sv_min = 0.0148`): `shear_xz = 0.12..0.30`, `shear_yz = 0.15..0.30`, AND pure symmetric `det(S)=1` oblique stretches `sym_xz45_1.10`, `sym_xz45_1.15` (`+15%/-13%`, `true_dev = 15.0%`), and `sym_yz45_1.12` ALL pass both `register_ios_to_cbct` (`gate.passed=True`, `est=0.9815`, `rms=0.3011`) and `reg_auto` (`scale_observable=True`, `dev=0.0189`).
- **Deterministic Repro:**
  ```python
  import numpy as np
  from ivn import reg, reg_auto
  from tests.test_v2_172_fuzz_p0_reg_aniso_scale_and_occlusal_hotfix import (
      _make_high_cond13_tubular_arch, _auto_configs,
  )
  v_t, f_t, _ = _make_high_cond13_tubular_arch()
  vt = v_t.copy()
  vt[:, 0] *= 65.0 / 50.0; vt[:, 1] *= 50.0 / 35.4; vt[:, 2] *= 3.0 / 4.8
  vt[:, 0] *= np.where((vt[:, 0] > 10.0) & (vt[:, 1] > 0.0), 1.0 + 0.06 * ((vt[:, 0] - 10.0) / 25.0), 1.0)
  nt = reg._compute_vertex_normals(vt, f_t)
  nt /= np.maximum(np.linalg.norm(nt, axis=1, keepdims=True), 1e-12)
  M = np.array([[1.0, 0.0, 0.20], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])  # 20% XZ shear -> 10.5% stretch, 2.4 mm apex error
  cg = vt.mean(0); src = cg + (vt - cg) @ M.T
  lm_i = np.linspace(10, len(vt) - 11, 6, dtype=int)
  ev_i = np.linspace(55, len(vt) - 56, 4, dtype=int)
  cfg, gates, stab = _auto_configs(max_scale_deviation=0.05)
  res = reg.register_ios_to_cbct(
      src, f_t, (vt, f_t),
      fit_landmarks_ios=src[lm_i], fit_landmarks_cbct=vt[lm_i],
      eval_landmarks_ios=src[ev_i], eval_landmarks_cbct=vt[ev_i],
      reference_tooth_count=14, config=gates,
  )
  prop = reg_auto.propose_ios_to_cbct(src, f_t, vt, nt, config=cfg, gates=gates, stability=stab)
  assert res.gate.passed is True and res.gate.failed_gates == ()      # BYPASS: est=1.000081, rms=0.2124, tre=0.2342
  assert prop.status == "ESTIMATED" and prop.reasons == ()           # BYPASS: dev=0.004569, rms=0.2294
  ```
- **Recommended Fix:** Do **not** let diagonal-only Stage 2/3 (`s3`) certify distortion-free scale when Stage 1 (`s6`) fails due to unobservable out-of-plane shear (`s02`, `s12`). Note that on `torus_4.8` (`cond13=107`) and `tquad_4.8` (`cond13=181`), Schur-projected Stage 1 (`s6`) already succeeds directly (`sv_min = 0.0914 / 0.0532 >> 0.025`, `cond = 10.9 / 20.2 << 60.0`) without needing Stage 2/3. If a 12-DoF (`s6` without offset, guarded by `sv_obs6_7`) fallback is kept, preserve all 6 symmetric stretch/shear DoF and **fail closed (`None`)** whenever full 6-DoF symmetric stretch/shear cannot be certified.

---

### `P1-1` — Live-Broken Contract Mismatch: `slicer/ImplantVN/ImplantVNLib/logic/occlusal_clearance_step.py:525-537` Rejects `22%–100%` of Valid `SE(3) 1000 mm` Exact-Boundary `PASS` Instances from `ivn/occlusal_clearance_qc.py`
- **Locations:**
  - `ivn/occlusal_clearance_qc.py:64-68, 845-854, 1591-1599` (applies `_boundary_tol(thr) = 1e-9 * max(1.0, abs(thr))` when evaluating `PASS`/`FAIL`, leaving raw float64 `min_vertical_space_mm` / `opposing_plane_tilt_deg` un-clamped).
  - `slicer/ImplantVN/ImplantVNLib/logic/occlusal_clearance_step.py:525-537` (independent algebraic cross-check still compares strictly against `0.0`, `min_req`, `max_req`, `max_tilt_req` with zero ULP tolerance, raising `OcclusalClearanceStepError: qc_results[0]: independent algebraic cross-check failed`).
- **Observed Failure Rates (50 random `SE(3) 1000 mm` trials per exact boundary, seed `20261217`):**
  - `h == 6.0 mm` (`min_restorative_space_mm = 6.0`): `evaluate_inter_arch_restorative_space_qc` `0/50` flips -> `inter_arch_restorative_space_diagnostics([qc])` **crashes `38/50` (`76%`)** (e.g. `min_v = 5.999999999999979`).
  - `h == 15.0 mm` (`max_restorative_space_mm = 15.0`): `0/50` flips -> Slicer step **crashes `11/50` (`22%`)** (e.g. `min_v = 15.000000000000023`).
  - `tilt == 15.0 deg` (`max_opposing_plane_tilt_deg = 15.0`): `0/50` flips -> Slicer step **crashes `22/50` (`44%`)** (e.g. `tilt_v = 15.000000000000117`).
  - `h == 0.0 mm` (`min_restorative_space_mm = 0.0`): `0/50` flips -> Slicer step **crashes `50/50` (`100%`)** (e.g. `min_v = -6.123721333088224e-15`).
  - `h == probe_max_height_mm = 25.0 mm`: `0/50` flips -> Slicer step **crashes `14/50` (`28%`)** (e.g. `min_v = 25.000000000000007`).
- **Deterministic Repro:**
  ```python
  import numpy as np
  from scipy.spatial.transform import Rotation
  from ivn.occlusal_clearance_qc import RestorativeSpaceSiteSpec, evaluate_inter_arch_restorative_space_qc
  from ImplantVNLib.logic.occlusal_clearance_step import inter_arch_restorative_space_diagnostics

  rot = Rotation.from_euler("xyz", [23.0, -41.0, 79.0], degrees=True).as_matrix()
  t_sh = np.array([600.0, -480.0, 640.0])  # ||t|| == 1000.0 mm
  v6 = np.array([[-10., -10., 6.], [10., -10., 6.], [10., 10., 6.], [-10., 10., 6.]])
  f6 = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int64)
  spec = RestorativeSpaceSiteSpec(
      site_id="IMP-46", platform_lps=tuple(float(x) for x in t_sh),
      occlusal_axis_lps=tuple(float(x) for x in (rot @ np.array([0., 0., 1.]))),
      prosthetic_cylinder_radius_mm=4.0, min_restorative_space_mm=6.0,
      max_restorative_space_mm=15.0, max_opposing_plane_tilt_deg=15.0, probe_max_height_mm=25.0,
  )
  qc = evaluate_inter_arch_restorative_space_qc((rot @ v6.T).T + t_sh, f6, spec)
  assert qc.status == "PASS" and qc.passed is True  # min_vertical_space_mm == 5.999999999999994
  inter_arch_restorative_space_diagnostics([qc], case_tag="AUDIT")
  # Raises OcclusalClearanceStepError: qc_results[0]: independent algebraic cross-check failed
  ```
- **Recommended Fix:** Sync `_BOUNDARY_REL_TOL = 1e-9` and `_boundary_tol(thr) = _BOUNDARY_REL_TOL * max(1.0, abs(thr))` into `slicer/ImplantVN/ImplantVNLib/logic/occlusal_clearance_step.py:525-537` (computed locally to preserve monkeypatch-proof independence) and assert `inter_arch_restorative_space_diagnostics([qc])` succeeds on all `SE(3) 1000 mm` boundary tests in `tests/test_v2_172_fuzz_p0_reg_aniso_scale_and_occlusal_hotfix.py`.

---

## 3. Non-Blocking Findings (`P2: 2 | P3: 2`)

### `P2-1` — `_validate_supplied_pose` (`ivn/reg.py:303-318`) Leaks Uncaught `ValueError` on Ragged Lists and Silently Accepts Lists Containing `np.ma.MaskedArray` Rows
- **Location:** `ivn/reg.py:303-318` (specifically line 303 and line 312).
- **Details:**
  1. Line 312 `raw = np.asarray(value)` is outside `try/except`. Passing a ragged list `[[1., 0., 0., 0.], [0., 1.], [0., 0., 1., 0.], [0., 0., 0., 1.]]` leaks an uncaught `ValueError: setting an array element with a sequence` instead of raising `RegistrationError` (whereas `reg_metrics.surface_distance_stats` catches and converts it to `SurfaceMetricsError`).
  2. Line 303 only calls `np.ma.isMaskedArray(value)` at the top level. Passing `[np.ma.array([1., 0., 0., 0.], mask=[False, False, False, True]), [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]]` silently unmasks the row and returns `np.eye(4)` (same gap exists in `ivn/reg_p2v.py:95`).
- **Deterministic Repro:**
  ```python
  import numpy as np
  from ivn import reg
  reg._validate_supplied_pose([[1., 0., 0., 0.], [0., 1.], [0., 0., 1., 0.], [0., 0., 0., 1.]], "T")  # uncaught ValueError
  reg._validate_supplied_pose([np.ma.array([1., 0., 0., 0.], mask=[False, False, False, True]), [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]], "T")  # returns eye(4)
  ```
- **Recommended Fix:** Wrap line 312 `np.asarray(value)` in `try ... except (TypeError, ValueError, OverflowError) as exc: raise RegistrationError(...) from exc`, and recursively reject any nested `np.ma.isMaskedArray` element.

### `P2-2` — `TriangleBVH.intersections` (`ivn/mesh_selfint.py:156, 171-196`) Emits `RuntimeWarning` on Slab Overflow and Crashes (`divide by zero` + `ValueError`) on Valid Finite Hits at `|d| ~ 1e-154`
- **Location:** `ivn/mesh_selfint.py:156` (`slab`) and `ivn/mesh_selfint.py:171-196` (`intersections`).
- **Details:**
  1. Line 156 `(lo[k] - o[k]) / d[k], (hi[k] - o[k]) / d[k]` is outside `np.errstate(over="ignore", invalid="ignore")`. A valid finite ray hit (`v = unit * 1e100`, `o = [0.2e100, 0.2e100, -1e100]`, `d = [1e-250, 0.0, 1e100]`, exact `t = 1.0`) emits 2x `RuntimeWarning: overflow encountered in scalar divide`.
  2. Line 182 `bound = 64 * np.finfo(float).eps * (extent * d[z]) ** 2` has no `+ tiny64` subnormal floor, lines 183–194 do not flag `denom == 0.0` (or subnormal `denom`), and line 171 omits `divide="ignore"`. On the standard unit triangle `[(0,0,0), (1,0,0), (0,1,0)]` with `o = [0.2, 0.2, -1.0]`, `d = [0.0, 0.0, 1e-154]` (exact finite hit `t = 1e154`), `det ~ 1e-308 > bound ~ 1.4e-322` so `uncertain` stays `False`, yet `denom = det * d[z]` underflows to `0.0`, causing line 196 to emit `RuntimeWarning: divide by zero encountered in divide` and line 203 to raise `ValueError("tham số giao không hữu hạn")` (`92/400` failures in a `1e-154..1e-158` sweep).
- **Deterministic Repro:**
  ```python
  import warnings, numpy as np
  from ivn import mesh_selfint
  v_u = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], dtype=np.float64)
  f_u = np.array([[0, 1, 2]], dtype=np.int64)
  with warnings.catch_warnings(record=True) as w1:
      warnings.simplefilter("always")
      mesh_selfint.TriangleBVH(v_u * 1e100, f_u).intersections(
          np.array([0.2e100, 0.2e100, -1e100]), np.array([1e-250, 0., 1e100]), mode="ray"
      )  # exact hit t=1.0, emits 2x RuntimeWarning: overflow encountered in scalar divide
  with warnings.catch_warnings(record=True) as w2:
      warnings.simplefilter("always")
      mesh_selfint.TriangleBVH(v_u, f_u).intersections(
          np.array([0.2, 0.2, -1.0]), np.array([0., 0., 1e-154]), mode="ray"
      )  # exact hit t=1e154, emits RuntimeWarning: divide by zero & raises ValueError
  ```
- **Recommended Fix:** Guard `slab()` with `np.errstate(over="ignore", invalid="ignore")`, add `+ 16.0 * np.finfo(float).tiny` to `bound`, add `divide="ignore"` at line 171, and mark `(np.abs(denom) <= 16.0 * np.finfo(float).tiny) | ~np.isfinite(t)` as `uncertain` so `_exact_hit` resolves finite hits cleanly.

### `P3-1` — Broadphase `probe_h` Margin Tightness (`ivn/occlusal_clearance_qc.py:1479`) and Extreme-Threshold Tolerance Scaling (`ivn/occlusal_clearance_qc.py:67-68`)
- **Location:** `ivn/occlusal_clearance_qc.py:67-68, 1479` (vs `836, 1502`).
- **Details:** Line 1479 uses `np.min(h_tri, axis=1) <= probe_h + _EPS_GEOM` (`1e-12`), tighter than `1e-9` at lines 836 & 1502 and `_boundary_tol(25.0) = 2.5e-8`; at `1e5 mm` shift with `h == probe_h == 25.0`, `1/50` trials drop the triangle at broadphase (`0/50` at `SE(3) 1000 mm`). Also `_boundary_tol(5e5) = 5e-4 mm` allows `5e5 + 1e-4` to pass near `_MAX_RADIUS_MM = 1e6` (non-clinical scale).

### `P3-2` — Non-Deterministic Tie-Break on Equal Reciprocal Stretches (`s` vs `1/s`) Under `SE(3) 1000 mm`
- **Location:** `ivn/reg.py:3008` and `ivn/reg_auto.py:2201`.
- **Details:** For exact `det(S)=1` stretches (e.g. `diag(1.08, 1/1.08, 1.0)`), `scale_deviation` is `SE(3) 1000 mm` invariant (`drift <= 3.78e-15`), while `worst_aniso = max(aniso_scales, key=lambda s: max(s, 1.0 / s) - 1.0)` flips `estimated_scale` between `1.08` and `0.925926` (`0.154` jump) on ULP ties. Gate outcome is unaffected; breaking ties deterministically (e.g. `(round(dev, 12), s)`) makes `estimated_scale` strictly `SE(3)`-invariant too.

---

## 4. Verified Passing Checks (Preserve During Remediation)
1. **`P0-1` Mechanism A (Thin-Axis Z-Stretch, Normal Offset & Gingiva):** On `50x42x4.8 mm` and `50x42x3.2 mm` chiral crown arches, `±12%/±15%/±20%` X/Y/Z stretches, `±0.20 mm` normal-offset + `1.12x` Z-stretch, and 60%-gingiva-skirt IOS + `1.15x`/`0.87x` Z-stretch are all accurately rejected, while `1.00x`, `1.002x`, `±0.20 mm` normal offset controls, and 60%-gingiva `1.00x` control all PASS.
2. **`P0-1` Mechanism B (When Stage 1 `s6` Succeeds & Unobservable Shapes):** Across `115/115` stretch/shear attacks on `crown_4.8`, `crown_3.2`, `torus_4.8` (`cond13=107`), `tquad_4.8` (`cond13=181`), and `cquad_4.8`, `0` bypasses occurred. Pure spheres (analytic, dense mesh, coarse mesh), hemispheres, open cylinders, cones, planes (`0.0 mm` and `0.1 mm`), cubes, and analytic-normal square capped cylinders (`n . p == 10`) ALL fail closed (`aniso_scales = None`, `scale_observable = False`), never falling back silently to isotropic scale. `SE(3) 1000 mm` drift on `crown_unit`, `crown_z1.15`, and `torus_det1_xy1.08` is `<= 2.39e-14` (`0/20` observability flips).
3. **`P2-19` Pose Ingress Parity:** `27/29` adversarial poses (`diag(1+1e-6,1,1,1)`, `diag(1+4e-6,1-4e-6,1,1)`, `diag(1+3.5e-10,1-3.5e-10,1+3.5e-10,1)`, shear `1e-6`/`1e-9`, bottom-row `1+1e-6`/`1+1e-15`/`[1e-15,0,0,1]`, reflection `det=-1`, `bool`, `np.bool_`, object arrays, top-level `MaskedArray`, `NaN`/`Inf`/`10**400`/`1e200`, non-4x4, string, dict, generator, complex) raise `RegistrationError` in exact parity with `SurfaceMetricsError`.
4. **`P1-1` (`ivn/occlusal_clearance_qc.py` standalone):** `0/50` `SE(3) 1000 mm` boundary flips at `h==6.0`, `h==15.0`, `tilt==15.0`, `h==0.0`, `tilt==0.0` (2-tri & 128-tri flat plane), and `h==25.0`; `30/30` fail-closed at `6.0-1e-6`, `15.0+1e-6`, `15.0+1e-6 deg`, `-1e-6`, and `6.0-1e-8`.
5. **`P3-1` (`ivn/mesh_selfint.py` narrow-phase & `self_intersections`):** `_tri_tri` and `_coplanar_overlap` achieved **`0` `RuntimeWarning`s and `0/4100` exact `Fraction` oracle mismatches** across `1e-320..1e-100`, `1e100..1e308`, and mixed `1e-250/1e250` regimes; `self_intersections` (`numpy` and `bvh` backends) emitted `0` warnings across `1e-250..1e250`.
