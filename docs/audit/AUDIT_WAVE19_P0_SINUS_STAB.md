# Independent Delta Cross-Audit — Wave19 P0 Sinus Window & Stability SE(3)

- **Auditor:** Google Gemini 4 (independent cross-vendor delta audit)
- **Audited Branch:** `team/WAVE19-P0-SINUS-STAB`
- **Base Ref:** `main @ e754939a`
- **Audited Commit SHA:** `2692611f` (`2692611f41250c74b1d13502859e8d068c269611`)
- **VERDICT: PASS**
- **Severity Summary:** `P0: 0 | P1: 0 | P2: 0 | P3: 0`

---

## 1. Diff & Scope Integrity (`main..2692611f`)

- **Files changed (5 files, +497 / -35):**
  1. `ivn/lateral_sinus_window_qc.py` (+50 / -7)
  2. `ivn/primary_stability_loading_qc.py` (+36 / -12)
  3. `slicer/ImplantVN/ImplantVNLib/logic/lateral_sinus_window_step.py` (+31 / -9)
  4. `tests/test_v2_155_primary_stability_and_immediate_loading_qc.py` (+4 / -1)
  5. `tests/test_wave19_p0_sinus_window_and_stability_se3.py` (+382, new)
- **`tests/contracts/` edits:** `0` (verified via `git diff --name-only main..2692611f`).
- **Clinical / F06 / PHI / ReviewGraph tamper-proof gates:** `0` weakened.
  - `lateral_sinus_window_step.py` mirrors the exact extruded osteotomy prism solver (`_GEOMETRY_CONTEXT.prec = 50`, `_BISECT_ITERS = 96`, `wall_thickness_mm` passed for both PSAA vessels and all obstacles) and adds `n_intraosseous_psaa_vessels` to diagnostics.
  - `primary_stability_loading_step.py` binds `_has_support_area` directly from `ivn.primary_stability_loading_qc`, keeping QC and step verification strictly synchronized.
  - `is_intraosseous` on `PsaaVesselCanalSpec` never relaxes collision checks.
- **`test_v2_155` `coords2` update (Coordinator-approved Option A):**
  - Previous row `((-18, 0, 0), (-8, 0, 1), (8, 0, 1), (18, 0, 0))` is a 3D non-collinear trapezoid (exact perpendicular height `1.0 mm` from the `(-18, 0, 0) -> (18, 0, 0)` baseline) that only failed under the broken LPS X/Y projection.
  - Replaced with `tuple((x, 0, x / 18.0) for x in (-18, -8, 8, 18))`, which is strictly 3D-collinear (`perp = 0.0 mm`) with non-zero S-I tilt. Collinearity rejection is preserved and strengthened to be frame-independent.

---

## 2. Adversarial Geometry & Mathematical Probes (`.venv` Python 3.14.6)

Verified `ivn.__file__` resolved directly to the audited worktree (`/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-WAVE19-P0-SINUS-STAB/ivn/__init__.py`).

### P0-1: Lateral Sinus Window Convex Prism (`ivn/lateral_sinus_window_qc.py` & `lateral_sinus_window_step.py`)
- **Convex analysis verification:** The prism $K = R \times [-W, 0]$ is the Cartesian product of two closed convex sets; Euclidean projection separates into 2D rounded-rectangle projection and 1D depth clamping $w = z - \mathrm{clamp}(z, -W, 0)$. The half-derivative $g'(t) = (p(t) - \Pi_K(p(t))) \cdot d$ is continuous across $z = 0$, $z = -W$, and $\partial R$, and monotonically non-decreasing on $[0, 1]$, guaranteeing global optimality of sign bisection.
- **Derivative continuity & monotonicity check** (oblique 3D segment crossing both $z = 0$ and $z = -W$ while grazing the rounded corner):
  - `min_diff = 4.806e-11 >= 0`, `jump_z0 = 1.961e-10`, `jump_zw = 1.961e-10` (at $\Delta t = 2 \times 10^{-12}$) -> **PASS**.
- **Special adversarial segments (18 cases):** oblique corner grazing at $z = -W/2$ (dist `0.25` and tangent `0.0`), entering/exiting top & bottom faces, bottom/top edges, parallel-to-edge & parallel-to-z-axis segments, zero-length points (inside, on top/bottom faces, below corner), `1e-9 mm` tiny segment, bottom-corner grazing:
  - `max_err = 4.718e-16` vs analytic / golden-section oracle, exact endpoint-order invariance, and exact float identity (`qc_seg_dist == step_seg_dist`) -> **PASS**.
- **Edge geometries (60 random segments):** sharp rectangle (`corner_r=0`), stadium (`corner_r=half_h`), circular disk, and legacy planar patch (`wall=0`): all within `< 1e-10` of dense+golden oracle, exact QC/step equality -> **PASS**.
- **Random oblique 3D segments (60 cases):** `max_err = 2.665e-15`, exact QC/step equality -> **PASS**.
- **Intraosseous & subperiosteal PSAA sweep (120 evaluations):** depths `{0.0, 0.5, 1.5, 2.0, 3.0, 4.0} mm` inside `4.0 mm` wall × diameters `{1.2, 2.5} mm` × `is_intraosseous ∈ {True, False}` × 5 `SE(3)` `1000 mm` poses:
  - 120/120 `FAIL`, exact `min_psaa_clearance_mm = -diam/2`, `PSAA_VESSEL_CLEARANCE_VIOLATION` always emitted, `LARGE_PSAA_HEMORRHAGE_RISK` emitted iff `diam > 2.0`, `n_intraosseous_psaa_vessels` exact, full QC/step parity -> **PASS**.
- **Safe medial PSAA beyond inner cortex** (`z = -7.0`, `wall = 4.0`, `diam = 1.0`, random `SO(3)` + `1000 mm`): `clearance = 2.500000 mm`, `PASS` in QC & step -> **PASS**.
- **Obstacles inside prism depth (12 evaluations):** `underwood_septum`, `adjacent_tooth_root`, `infraorbital_foramen` at depths `{0.0, 1.5, 2.0, 4.0} mm` under `1000 mm` `SE(3)` poses: 12/12 `FAIL` with exact kind-specific failure reasons and QC/step parity -> **PASS**.
- **Invalid wall thickness:** `lateral_wall_thickness_mm = -1.0` rejected fail-closed (`LateralSinusWindowError: lateral_wall_thickness_mm: OUT_OF_DOMAIN`) -> **PASS**.

### P1-1: Full-Arch Support Degeneracy (`ivn/primary_stability_loading_qc.py` & `primary_stability_loading_step.py`)
- **Permutation invariance:** all 24 permutations of 4-implant valid arch (`True`), standard collinear line (`False`), and tilted collinear line `(x, 0, x/18)` (`False`) -> **PASS**.
- **Scale & overflow safety:** scales `{1e-4, 1.0, 1e6, 1e150, 1e200}` under random `SO(3)` (arch `True`, collinear `False`, zero overflow) -> **PASS**.
- **SE(3) 1000 mm invariance on valid All-on-4 arch (53 poses):** `Rx(90°)`, `Ry(90°)`, `Rx(89.99999999°)` + 50 random `SO(3)` poses at `1000 mm` translation -> 53/53 `PASS` in both `evaluate_primary_stability_loading_qc` and `primary_stability_loading_diagnostics` -> **PASS**.
- **3D-collinear rejection (90 evaluations):** standard line, S-I tilted line `(x, 0, x/18)`, and unevenly spaced line × 30 random `SO(3)` + `1000 mm` poses -> 90/90 `FAIL` with `('DEGENERATE_FULL_ARCH_SUPPORT',)` in both QC and step diagnostics -> **PASS**.
- **Near-collinear boundary:** perpendicular offset `0.5e-6 mm -> False`, `2.0e-6 mm -> True` around `_MIN_COINCIDENT_MM = 1e-6` -> **PASS**.

---

## 3. Dual-Runtime & Static Gates

| Gate | Command / Runtime | Result |
|---|---|---|
| `.venv` pytest (Py 3.14.6) | `pytest -q -n 2 tests/test_wave19_p0_sinus_window_and_stability_se3.py tests/test_v2_162*.py tests/test_v2_155*.py` | **394 passed in 25.31s** |
| Headless `PythonSlicer` (Py 3.9.10) | `PythonSlicer -m pytest -q -o addopts="" tests/test_wave19_p0_sinus_window_and_stability_se3.py tests/test_v2_162*.py tests/test_v2_155*.py` | **394 passed in 85.99s** |
| Python 3.9 AST | `ast.parse(..., feature_version=(3, 9))` on all 5 modified `.py` files | **OK (5/5 files)** |
| Portability check | `scripts/check_portability.py` | **OK: 0 portability violations found.** |
| Windows readiness | `scripts/check_windows_readiness.py` | **Windows readiness: 342 files, 0 findings (advisory)** |
| Diff hygiene | `git diff --check main..2692611f` | **OK (0 issues)** |

---

## 4. Verification Tier Disclaimer

- **Verification level achieved:** **Synthetic & headless dual-runtime verification only** (`.venv` Python 3.14.6 + headless `PythonSlicer` 3.9.10 on macOS + analytical/brute-force geometry oracles).
- **NOT verified by this audit:** interactive 3D Slicer GUI execution, Windows workstation execution, real patient CBCT cases (`real_lower` / `real_upper` clinical inspection), or clinician clinical validation/sign-off.
