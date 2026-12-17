VERDICT: PASS

Audited Commit SHA: 04567420
Main Base SHA: 92d3d06d
Finding Counts: P0: 0 | P1: 0 | P2: 0 | P3: 2

---

# Independent Opposite-Model Adversarial Core P0 Sign-Off Audit — `AUDIT-V2172R`

- **Audited Worktree:** `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2172`
- **Audited Commit (`HEAD`):** `0456742079a7424f7408ab5ec58bf27063f4bd8d` (`04567420`)
- **Current `main` Tip:** `92d3d06daa5e922f10f578b91b4b95f74cd48970` (`92d3d06d`; `merge-base`: `983516eae0ecf03eb6f3f03b5d975eb0661772ad`)
- **Prior Baseline Audit:** `docs/audit/AUDIT_V2172.md` (`FAIL` @ `47b79651` — `P0: 1 | P1: 1 | P2: 2 | P3: 2`)
- **Auditor Scope Discipline:** Strictly read-only on production code, unit tests, and `tests/contracts/` (`0` edits outside `docs/audit/AUDIT_V2172R.md`; no git writes).

---

## 1. Git Integrity, Contract Immutability & Static Gates

| Check | Exact Command | Exact Output / Result |
|---|---|---|
| `HEAD` & `main` SHAs | `GIT_CONFIG_GLOBAL=/dev/null git rev-parse HEAD main` | `0456742079a7424f7408ab5ec58bf27063f4bd8d` / `92d3d06daa5e922f10f578b91b4b95f74cd48970` |
| `tests/contracts/` diff | `GIT_CONFIG_GLOBAL=/dev/null git diff --stat main...HEAD -- tests/contracts/` | *(empty, exit 0 — 0 contract edits)* |
| Clean merge-tree | `GIT_CONFIG_GLOBAL=/dev/null git merge-tree --write-tree main HEAD` | `90caebc3554737a1f4db652e26015f582988600f` *(exit 0, 0 conflicts)* |
| Whitespace / diff check | `GIT_CONFIG_GLOBAL=/dev/null git diff --check main...HEAD` | *(empty, exit 0)* |
| Portability gate | `/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_portability.py ivn slicer scripts` | `OK: 0 portability violations found.` |
| Windows readiness | `/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_windows_readiness.py ivn slicer scripts` | `Windows readiness: 278 files, 0 findings (advisory)` |
| WP anti-shortcut gate | `GIT_CONFIG_GLOBAL=/dev/null /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python scripts/check_wp_gate.py --wp V2-172-P0-REG-ANISO-FUZZ --base main` | `OK: WP V2-172-P0-REG-ANISO-FUZZ passed anti-shortcut & anti-overfit gate.` |
| Python 3.9 AST gate | `ast.parse(..., feature_version=(3, 9))` across `ivn/reg.py`, `ivn/reg_auto.py`, `ivn/occlusal_clearance_qc.py`, `ivn/mesh_selfint.py`, `slicer/.../occlusal_clearance_step.py`, `tests/test_v2_172_*.py` | `PY39_AST_OK 6` |

> **Resource Guard Sandbox Note:** Invoking `resource_guard.py` CLI directly inside the macOS terminal sandbox raises `PermissionError: [Errno 1] Operation not permitted: 'top'` on SUID `/usr/bin/top`. Host health was verified directly (`loadavg = (4.92, 5.57, 5.43)`, `vm.swapusage used = 2404.69M / 4096.00M`, `memory_pressure free = 57%`), and all test/probe runs acquired `resource_guard.acquire_pool_slot("ivn_py_slot", n_slots=3)` or `resource_guard.acquire_slot(SLICER_LOCK_PATH)` with `resource_guard.THREAD_CAP_ENV` (`OPENBLAS/OMP/MKL/VECLIB/NUMEXPR/VTK/ITK` threads = `1`).

---

## 2. Structural Closure Verification of All Prior `AUDIT_V2172` Findings (`6/6` Closed)

1. **`P0-1` (Out-of-plane XZ/YZ shear fallback in `_solve_anisotropic_scales_core`) — CLOSED:**
   - Diagonal-only Stage 2/3 (`s3` + XY-45°) is completely removed from `ivn/reg.py:2085-2285` (shared by `ivn/reg.py:3033` and `ivn/reg_auto.py:1961`).
   - Pre-check `sv_obs6_7` enforces full 6-DoF symmetric stretch+shear `(s00, s11, s22, s01, s02, s12)` observability orthogonal to the 7-DoF `[rot_3, trans_3, normal_offset_1]` subspace (`_ANISO_SCHUR_S6_MIN_OBS = 0.012`, `_ANISO_SCHUR_MAX_COND = 80.0`). Both Stage 1 (`13-DoF`) and Stage 2 (`12-DoF`) solve all 6 symmetric stretch/shear DoFs and fail closed (`None` -> `scale_deviation` gate failure / `STATUS_UNKNOWN`) whenever 6-DoF stretch/shear is unobservable.
   - All prior bypasses (`66.7x50x3.0 mm`, `50x35.4x2.2 mm`, `24.5x35.4x2.0 mm`, `50x42x1.0 mm` under `+12%..+25%` XZ/YZ shear and `det(S)=1` oblique `sym_xz45_1.10/1.15` & `sym_yz45_1.12`) are deterministically rejected in both `register_ios_to_cbct` and `propose_ios_to_cbct`, while `1.00x`/`1.002x` controls pass and ultra-thin `50x42x0.60..0.75 mm` sheets fail closed (`anisotropic_scale_observable = False`).
2. **`P1-1` (`occlusal_clearance_step.py` vs `occlusal_clearance_qc.py` ULP boundary mismatch) — CLOSED:**
   - `slicer/ImplantVN/ImplantVNLib/logic/occlusal_clearance_step.py:32-37, 526-540` now computes `_boundary_tol(thr) = min(1e-9 * max(1.0, abs(thr)), 5e-7)` locally (preserving monkeypatch-proof independence from `ivn.occlusal_clearance_qc`), achieving `250/250` (`50` random `SE(3) 1000 mm` poses x `5` exact boundaries `h == 6.0, 15.0, 0.0, 25.0 mm`, `tilt == 15.0 deg`) `PASS` parity while rejecting `thr ± 1e-6` (`100%` fail-closed).
3. **`P2-1` (`_validate_supplied_pose` ragged list `ValueError` leak & nested `MaskedArray` unmasking) — CLOSED:**
   - `_reject_bool_or_masked_pose_tree` and `try/except`-guarded `np.asarray` (`ivn/reg.py:306-346`) recursively reject ragged sequences, nested `MaskedArray` rows/elements, `np.ma.masked`, object-array booleans/masks, and cyclic lists with `RegistrationError`.
4. **`P2-2` (`TriangleBVH.intersections` slab overflow warning & subnormal `denom` crash) — CLOSED:**
   - `slab()` (`ivn/mesh_selfint.py:176-200`) is wrapped in `np.errstate(over="ignore", invalid="ignore", divide="ignore")` with `0.5 * lo - 0.5 * o` overflow rescaling and `dk == 0.0` subnormal guard; narrow-phase (`ivn/mesh_selfint.py:210-249`) adds `sub_floor = 16.0 * tiny64` to `bound` and `denom`/`num` filters, routing non-finite/uncertain hits to exact `Fraction` `_exact_hit` (`0` `RuntimeWarning`s across `1e-320..1e308`).
5. **`P3-1` (Broadphase `probe_h` pad & extreme-threshold tolerance cap) — CLOSED:**
   - `ivn/occlusal_clearance_qc.py:66-70, 1476-1484` caps `_boundary_tol` at `_BOUNDARY_MAX_TOL = 5e-7` (`5e5 + 1e-6` and `5e5 + 1e-4` fail closed) and widens broadphase `probe_h` padding to `max(1e-6, 4.0 * probe_tol)` (`50/50` `SE(3) 1e5 mm` parity).
6. **`P3-2` (Reciprocal `det(S)=1` tie-break under `SE(3) 1000 mm`) — CLOSED:**
   - `_worst_anisotropic_scale` (`ivn/reg.py:2016-2026`, shared by `reg.py:3047` and `reg_auto.py:2201`) breaks reciprocal `s` vs `1/s` ties within `_ANISO_RECIPROCAL_TIE_TOL = 1e-11` via `max(tied)`, holding `estimated_scale == 1.08` invariant across `20/20` random `SE(3) 1000 mm` poses.

---

## 3. Pytest & Cross-Runtime Adversarial Verification Evidence

### 3.1 Expanded Pytest Verification (`Python 3.14.6`, `408 passed, 1 skipped, 0 failed`)
*(Non-matching prompt globs `tests/test_reg.py` and `tests/test_v2_139_occlusal_clearance_qc.py` were expanded to their actual repo suites below.)*

- **Batch 1 (11 core, contract, occlusal, mesh-QC, Slicer step, and adversarial hardening suites):**
  - Command: `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles PYTHONPATH="/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2172:/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2172/slicer/ImplantVN" /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/pytest -q tests/test_v2_172_fuzz_p0_reg_aniso_scale_and_occlusal_hotfix.py tests/contracts/test_wp07_reg.py tests/contracts/test_wp07b_reg_robustness.py tests/test_reg_auto.py tests/test_reg_extra.py tests/test_v2_124_reg_p0_frame_and_scale_astra_hotfix.py tests/test_v2_109_dual_arch_occlusal_and_restorative_space_qc.py tests/test_v2_126_mesh_selfint_ios_close_offset_astra_hotfix.py tests/contracts/test_wp01b_mesh_qc.py slicer/ImplantVN/tests/test_reg_step.py tests/hardening/test_reg_bite_hardening.py`
  - Result: **`357 passed, 1 skipped in 365.13s`** (`0 failed`).
- **Batch 2 (Remaining 4 registration suites):**
  - Command: `/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/pytest -q tests/test_reg_crown.py tests/test_reg_init_triplet.py tests/test_reg_init_triplet_bsr.py tests/test_reg_stability.py`
  - Result: **`51 passed in 21.91s`** (`0 failed`).

### 3.2 Fresh Adversarial Clinical-Safety Probes (`Python 3.14.6` & Headless `PythonSlicer 3.9.10` + VTK C++)
Executed identical adversarial probe suite under both `/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python` (`3.14.6`, `numpy 2.5.5`) and `/Users/dinhphuhuy/Applications/Slicer.app/Contents/bin/PythonSlicer` (`3.9.10`, `numpy 1.26.4`, `vtk_available=True`), confirming `ivn.__file__` -> `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2172/ivn/__init__.py`:

- **A1 — Prior `P0-1` + asymmetric lower-triangular ZX & combined 3D shears (`66.7x50x3.0 mm`):** `4/4` rejected in both `register_ios_to_cbct` and `propose_ios_to_cbct`.
- **A2 — Thinness-cliff sweep around `_ANISO_SCHUR_S6_MIN_OBS = 0.012` (`z_extent = 0.60, 0.75, 0.82, 0.88, 0.94, 1.00, 1.30, 2.00 mm` x 5 attacks including arbitrary non-45° 3D Euler `[19°, 37°, -63°]` & `[-51°, 28°, 14°]` `det(S)=1` stretches and `±13%` XZ/YZ shears):** `40/40` rejected in both `reg` and `reg_auto` (`0` cliff bypasses).
- **A3 — Constant normal offset (`±0.18 mm`) + Z-stretch (`1.12x`/`0.89x`) & XZ shear (`0.15`):** `6/6` attacks rejected; pure `±0.18 mm` offset `1.00x` controls PASS.
- **A4 — Open-rim gingival skirt attack targeting `_ANISO_TAN_LIMIT_MIN_MM = 0.45` (bottom 32% CBCT rim cropped vs full-skirt IOS):** `1.00x` skirted control PASSES; `4/4` distorted skirted scans (`z_1.09`, `z_1.15`, `z_0.88`, `shear_xz_0.15`) rejected (`0` rim-snapping bypasses).
- **A5 — End-to-end 3D DICOM CBCT `Volume` attacks targeting `_VOLUME_CROWN_MIN_GRAD_FRAC = 0.45` (both full-arch and 4-tooth `[0..3]` DICOM volumes):** 4-tooth DICOM `1.00x` control PASSES tight `max_scale_deviation = 0.005`; `9/9` distorted CBCT volume registrations (`z_1.12`, `z_0.89`, `det1_xy_1.08`, `shear_xz_0.15`, plus gantry-sheared `Volume.affine`) fail closed.
- **A6 & A7 — Discretized/noisy spheres (`sigma = 0.01 mm`) & non-linear quadratic cross-arch flare (`0.6..2.4 mm`):** Both spheres return `None` (`fail-closed`); `0` false passes (`TRE > 0.50 mm`) under `SYNTH_REG_CONFIG` (`max_scale_deviation = 0.02`).
- **B & D — Occlusal `SE(3) 1000 mm` parity (`250/250` PASS, mixed multi-site fail-closed) & BVH `5e-324 + 1e308` + `["numpy", "bvh", "vtk"]` parity:** `0` `RuntimeWarning`s, `100%` cross-backend parity including native VTK C++ `vtkStaticCellLocator` in `PythonSlicer`.
- **E — Mandatory Real BlueSky Clinical Bundles (`real_lower`, `real_upper` in headless `PythonSlicer 3.9.10`):**
  - `real_lower`: valid control `ESTIMATED` (`rms_mm = 0.3547`, `iso = 1.00049`, `aniso = [0.98177, 1.04745]`, `dev = 0.04745`, rigid `SE(3)` `tol=1e-9` OK); `+20%` XZ shear & `+14%` Z-stretch attacks on the real clinical IOS mesh **REJECTED**.
  - `real_upper`: valid control `ESTIMATED` (`rms_mm = 0.3633`, `iso = 1.00532`, `aniso = [0.98932, 1.00966]`, `dev = 0.01080`, rigid `SE(3)` `tol=1e-9` OK); `+20%` XZ shear & `+14%` Z-stretch attacks on the real clinical IOS mesh **REJECTED**.

---

## 4. Non-Blocking Observations (`P3: 2`)

### `P3-1` — `_reject_bool_or_masked_pose_tree` (`ivn/reg.py:319-323`) Raises `NotImplementedError` Instead of `RegistrationError` on 2D `memoryview` Inputs
- **Location:** `ivn/reg.py:319-323` (`isinstance(value, Sequence)` branch).
- **Evidence:** `collections.abc.Sequence` includes `memoryview`. Calling `reg._validate_supplied_pose(memoryview(np.eye(4, dtype=bool)), "T")` enters `for item in value:` and raises CPython's `NotImplementedError: multi-dimensional sub-views are not implemented` rather than `RegistrationError`. Still fails closed (never accepts an invalid pose). Excluding `memoryview` from the `Sequence` branch makes exception typing uniform.

### `P3-2` — Unused Constant `_ANISO_SCHUR_S3_MIN_OBS` (`ivn/reg.py:218`)
- **Location:** `ivn/reg.py:218`.
- **Details:** `_ANISO_SCHUR_S3_MIN_OBS = 0.020` is unreferenced dead code after removing the diagonal `s3` fallback stages in `04567420`.
