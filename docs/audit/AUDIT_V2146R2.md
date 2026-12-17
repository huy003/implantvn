VERDICT: FAIL
Audited Commit SHA: 215a63f2
Main Base SHA: f3cdd988
Finding Counts: P0: 0 | P1: 1 | P2: 1 | P3: 0
Auditor: Independent Opposite-Ecosystem Adversarial Re-Auditor (`Neon Extra` on `gultra2`) — `AUDIT-V2146R2` on `V2-146 R3`

## 1. Prior `AUDIT-V2146R` Closure & Verified Passing Checks
- **Prior `P1-1R` CLOSED (`T_TAN_8`, `T_H15`, `T_SMAX`):**
  - `T_TAN_8` (`8.0°`, Repro A, `min_c = -0.659264 mm`): identity returns **`status=FAIL`, `ov=1.000000000000`** in both `evaluate_metal_artifact_qc` and `metal_artifact_diagnostics`; `64x SE(3) 1000 mm` (`seed=7001..7064`) returns **`0/64` flips**, `min_ov=1.000000000000`.
  - `T_H15` (`15.0°`, Repro B, `y=50 mm, L=2 mm`, `min_c = -0.002679 mm`): identity returns **`status=FAIL`, `ov=1.000000000000`** in both runtimes; `64x SE(3) 1000 mm` (`seed=3301..3364`, covering prior flip window) returns **`0/64` flips**, `min_ov=1.000000000000`.
  - `T_SMAX` (`k = 1e-12..1e-4`): exact `ov = 1 - sqrt(44)/10 = 0.336675041929` (`FAIL`, `0/64` flips across `64x SE(3) 1000 mm` for all `k = 1e-10..1e-4`, `id_err = 1.65e-7 .. 1.83e-13`; `k <= 1e-11` has `|g_end| < _OVERLAP_PENETRATION_EPS (1e-10)` as designed).
  - Small-`g_mag` (`r=0.5, h=0.5`) exact tangency (`8°/15°/44.5°`, `64x SE(3) 1000 mm`) stays in `[0.999949, 1.000000]` with `0` flips.
- **Pytest, Static Gates & Randomized Parity PASS (imports verified strictly inside `AUDIT-V2146`):**
  - `PYTHONPATH=".:slicer/ImplantVN" python3 -m pytest -q -k "not real_lower" tests/test_v2_146_cbct_metal_artifact_scatter_qc.py` → **`60 passed, 2 deselected`** (`1.45s`; Lead verified `62 passed` on `.venv 3.14.6` + headless `PythonSlicer 3.9.10` `real_lower`/`real_upper` + `check_wp_gate` at `215a63f2`).
  - `python3 scripts/check_portability.py ivn slicer scripts` → **`OK: 0 portability violations found.`**
  - `python3 scripts/check_windows_readiness.py ivn slicer scripts` → **`Windows readiness: 276 files, 0 findings (advisory)`**.
  - Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))`): **`AST_39_OK 3`** on `ivn/metal_artifact_qc.py`, `slicer/ImplantVN/ImplantVNLib/logic/metal_artifact_step.py`, and `tests/test_v2_146_cbct_metal_artifact_scatter_qc.py`.
  - High-angle gate: `44.999°` accepted with core==Slicer parity; `45.0°`, `45.0001°`, `60.0°`, `89.9°`, `-0.001°` fail closed (`MetalArtifactError`).
  - `2,000` randomized 3D trials (`0°..44.99°`, `t in {0, 10, 1000} mm`): **`0` core-vs-Slicer parity mismatches**, **`0` brute-force oracle anomalies** (`4,001` samples).

## 2. Blocking Finding (`1 P1`)
- **`P1-1R2` (`ivn/metal_artifact_qc.py:1087-1146,1174-1185` & `slicer/ImplantVN/ImplantVNLib/logic/metal_artifact_step.py:340-388,406-417`) — Unverified squared-quadratic `valid_roots` poison root selection near the CBCT cone generatrix, collapsing overlap by up to `48.2%`, emitting false `PASS`, and breaking `SE(3)` invariance:**
  - **Root cause:** Although `V2-146 R3` added `_concave_peak` / `_cpeak` (which already partitions each smooth concave piece `[t0, t1]` into guaranteed monotone sign-changing brackets `[t0, s_pk]` and `[s_pk, t1]` for `_bisect_root` / `_bisect`), lines `1175,1181` (`407,413`) still **prefer** the squared-quadratic solver's `valid_roots` (`next((r for r in valid_roots if t0 < r < s_pk), None)` / `next((r for r in valid_roots if s_pk < r < t1), None)`) over `_bisect_root`, **without checking whether `rt` actually converged to a root of `eval_g(rt) == 0`**:
    1. When a near-coplanar target corridor runs near a CBCT cone-beam generatrix (`|alpha| ≈ k * ||vp||`, e.g., a corridor aligned near the `8°`/`15°`/`30°`/`44°` cone flare angle), all three squared-quadratic coefficients (`c2 = alpha^2 - k^2*a`, `c1 = alpha*gamma - k^2*b`, `c0 = gamma^2 - k^2*c`) suffer 10–15 digits of catastrophic cancellation.
    2. Under `SE(3) 1000 mm` — or even **zero-translation pure gantry tilt (`t = 0`, coordinates `<= 63 mm`)** — `cand_roots` produces severely corrupted roots (off by `0.23 .. 0.48` in `s`) that still fall inside `(s_pk, t1)` or `(t0, s_pk)`.
    3. The capped 2-step Newton polish (`for _ in range(2):` at `metal_artifact_qc.py:1127-1145`, `metal_artifact_step.py:373-387`) cannot converge from `0.40+` away on the nonlinear `1/rho(s)` curve (or halts on `|gp| <= 1e-12`), yet `valid_roots.append(rt)` accepts the unconverged `rt` unconditionally (`eval_g(rt) != 0`), bypassing `_bisect_root`.
    4. **Not a float64 conditioning limit of `eval_g`:** 60-digit exact `decimal.Decimal` arithmetic and direct float64 `_bisect_root` on `[t0, s_pk]` / `[s_pk, t1]` both stay tightly accurate (`<= 4.5e-4` drift across `64x SE(3) 1000 mm`, **`0/64` flips**).
  - **Repro A — Clinical `8.0°` default CBCT cone (`T_RAY_8`), `48.2%` overlap collapse → false `PASS` in BOTH core & Slicer:**
    - `k = tan(radians(8.0))`, `r = 2.0`, `h = 3.0`, `y = 0.0003`, `x_near = 2.5`, `x_far = 52.5`, `dx = -50.0`, `s_tan = 0.05`, `x_t = 50.0`, `alpha = k * x_t * dx / hypot(x_t, y)`, `z_base = h + k * (hypot(x_t, y) - r) - s_tan * alpha`, `g1_0 = (z_base + alpha) - h - k * (hypot(x_near, y) - r)`, `delta = 0.01 * abs(g1_0)`.
    - `src = MetalSourceSpec("M8", (0, 0, 0), 2.0, 3.0)`, `ax = CbctScanAxisSpec((0, 0, 0), (0, 0, 1), 8.0)`, `tgt = ArtifactTargetCorridorSpec("T_RAY_8", "guide_seating_zone", (x_far, y, z_base + delta), (x_near, y, z_base + delta + alpha), 0.0)`, `thr = MetalArtifactThresholds(0.0, 0.0, 0.25, 0, 50.0)`.
    - Identity: `status = FAIL`, `ov = 0.605908`, `min_c = -2.260e-9`. Pure `_bisect_root` across `64x SE(3) 1000 mm` (`seed=92001..92064`): **`[0.605690, 0.606143]` (`0/64` flips)**.
    - **Actual `V2-146 R3` at `SE(3) 1000 mm` (`seed = 92041`):** BOTH `evaluate_metal_artifact_qc` AND `metal_artifact_diagnostics` return **`status = PASS`, `ov = 0.124354`, `reasons = ()`** (`err = 0.481554`, returned `r_r = 0.875646` where `eval_g(r_r) = -4.717e-10 != 0`; `64x` range `[0.1244, 0.7855]`).
  - **Repro B — Clinical `15.0°` CBCT cone (`T_RAY_15`), 60-digit exact verified, `42.7%` collapse → false `PASS`:**
    - Same construction with `theta = 15.0°`, `y = 0.0003`, `x_near = 2.5`, `x_far = 52.5`, `s_tan = 0.1`, `frac = 0.01`, `thr = MetalArtifactThresholds(0.0, 0.0, 0.25, 0, 50.0)`.
    - 60-digit `decimal.Decimal` ground truth at `SE(3) 1000 mm` (`seed = 91032`): `ov = 0.580373` (`r_r = 0.419627`, `g0 = +4.077e-11`, `g_pk = +4.331e-11`, `g1 = -4.285e-9` → **`FAIL`**). Pure `_bisect_root` across `64x SE(3) 1000 mm`: **`[0.580261, 0.580571]` (`0/64` flips)**.
    - **Actual `V2-146 R3` at `seed = 91032`:** BOTH `evaluate_metal_artifact_qc` AND `metal_artifact_diagnostics` return **`status = PASS`, `ov = 0.153205`, `reasons = ()`** (`err = 0.427168`, returned `r_r = 0.846795` where `eval_g(r_r) = -6.901e-10 != 0`; `64x` range `[0.1532, 0.8827]`).
  - **Repro C — Zero-translation tilted CBCT gantry (`t = (0, 0, 0)`, coordinates `<= 63 mm`, strictly monotone `s_tan = 0.0` at `8.0°`):**
    - `theta = 8.0°`, `y = 0.0004`, `x_near = 3.0`, `x_far = 63.0`, `s_tan = 0.0`, `frac = 0.02`. Exact `ov = 0.521759` (pure `_bisect_root` across `128` pure rotations: `[0.521725, 0.521797]`).
    - **Actual `V2-146 R3` at `seed = 587` (`t = 0`):** drops to **`ov = 0.289892`** (`err = 0.231867`).
  - **Fix (apply identically in BOTH `ivn/metal_artifact_qc.py` and `slicer/ImplantVN/ImplantVNLib/logic/metal_artifact_step.py`):**
    - Delete the squared-quadratic `cand_roots` / `valid_roots` / 2-step Newton block (`metal_artifact_qc.py:1088-1146`, `metal_artifact_step.py:340-388`), keeping only `c2 = alpha * alpha - (slope_k * slope_k) * a_coef` for the optional `_concave_peak` seed hint. Once `g_pk > peak_tol`, compute `r_l = _bisect_root(eval_g, t0, s_pk, g0)` and `r_r = _bisect_root(eval_g, s_pk, t1, g_pk)` directly on the guaranteed monotone brackets (full `1e-15` float64 precision, zero cancellation, zero spurious roots, ~55 fewer lines per file; verified to pass `T_SMAX` `k=1e-10..1e-4`, `T_TAN_8`, `T_H15`, `T_RAY_8`, `T_RAY_15`, and `T_MONO_8` with `0/64` flips).
    - Add regression tests covering **Repro A** (`T_RAY_8`, `8.0°`, `seed=92001..92064`), **Repro B** (`T_RAY_15`, `15.0°`, `seed=91001..91064`), and **Repro C** (`T_MONO_8`, `8.0°`, zero-translation tilted gantry `seed=501..628`) in both core and `metal_artifact_diagnostics`.

## 3. Non-Blocking Finding (`1 P2 · 0 P3`)
- **`P2-1R2` (`ivn/metal_artifact_qc.py:1170-1185` & `slicer/ImplantVN/ImplantVNLib/logic/metal_artifact_step.py:403-417`) — Discontinuous overlap cliff across `g_pk == peak_tol` when one endpoint lies in `(-_OVERLAP_PENETRATION_EPS, 0)`:**
  - Once line `1055` (`318`) has already established `min(g0, g1) < -_OVERLAP_PENETRATION_EPS`, `if g_pk <= peak_tol:` includes the full piece `(t0, t1)`, whereas for `g_pk > peak_tol`, lines `1174,1180` (`406,412`) re-gate each endpoint with `if g0 < -_OVERLAP_PENETRATION_EPS:` / `if g1 < -_OVERLAP_PENETRATION_EPS:`.
  - **Repro:** `theta = 8.0°`, `r = 0.5`, `h = 2.0`, `x_far = 50.0`, `x_near = 0.51`, `s_tan = 0.7`, `y` solved for `g0 = -5.00e-11` (`g1 = -9.00e-10`, `peak_tol = 5.091e-13`). Even with pure `_bisect_root`, shifting `delta` from `0.9 * peak_tol` to `1.1 * peak_tol` drops overlap discontinuously from **`1.000000` → `0.261596`** (`0.738` cliff) because `[t0, r_l]` (length `0.656`) is dropped.
  - **Fix:** Change lines `1174,1180` (`406,412`) to `if g0 < 0.0:` and `if g1 < 0.0:` (since `g_pk > peak_tol > 0.0`, every negative endpoint forms a valid sign-changing bracket `[t0, s_pk]` / `[s_pk, t1]`, restoring smooth continuity `1.000000 → 0.917716` across `peak_tol`).
