VERDICT: FAIL
Audited Commit SHA: fdf7c202
Main Base SHA: f3cdd988
Finding Counts: P0: 1 | P1: 2 | P2: 3 | P3: 1

# Independent Adversarial Clinical Audit — V2-167 (`AUDIT-V2167`)

- **Scope:** `ivn/guide_bridge_strength_qc.py`, `slicer/ImplantVN/ImplantVNLib/logic/guide_bridge_strength_step.py`, `tests/test_v2_167_guide_bridge_strength_and_cantilever_wing_qc.py`, `outputs/agent_mailbox/to_claude/V2-167_DONE.md`
- **Auditor:** Independent Adversarial Clinical Auditor (`Neon Extra`)
- **Audit Environment:** Workspace sandbox (`Python 3.14.6`, `SciPy 1.18.1`, `NumPy`, in-memory `pydicom` stub for `ImplantVNLib.logic` import; external `.git` / `PythonSlicer` / demo bundles excluded by sandbox)

---

## Executive Verdict

**`VERDICT: FAIL`** (`P0: 1 | P1: 2 | P2: 3 | P3: 1`) — **Merge BLOCKED.**

While V2-167's Euler-Bernoulli cantilever beam formulas, input type hardening (`bool`/`np.bool_`/`10**400`/`NaN`/`Inf`/`EvilTuple`/`EvilStr`), NFC/NFD/NFKC duplicate rejection, zero-echo PHI/DICOM/F06/homoglyph integration (including Vietnamese `"Hàm dưới: răng 46"` PASS), zero hardcoded clinical defaults, zero legacy ortho branding, and static gates (`check_portability.py`, `check_windows_readiness.py`, Python 3.9 AST) are strong, **independent adversarial testing uncovered 1 blocking P0 and 2 blocking P1 defects**:

1. **`P0-1` (Core + Step 3D Solver Corruption):** `_sup_pt_b` / `_sup_b` amplifies 1-ULP axial rounding error into a phantom support point up to **`r_b` (`3.0–3.5 mm` clinical, `172.6 mm` extreme) strictly outside Cylinder B** whenever the separating normal is parallel to Cylinder B's axis (every end-cap-to-rim or end-cap-to-barrel pair). On normal clinical sleeves (`r = 3.5 mm`, `h = 6.0 mm`, true wall clearance = `2.000 mm` PASS), this produces **false `0.000 mm` housing overlaps (`housings_overlapping=True`)**, **`25%–29%` `PASS`↔`FAIL` flips under `SE(3) + 1000 mm`**, up to **`2.00 mm` `SE(3)` drift** (`2×10¹¹×` over `< 1e-11`), and **`0.41–2.79 mm` `A↔B` asymmetry** (swapping `SITE-45`/`SITE-46` flips verdicts). Duplicated identically in `guide_bridge_strength_step.py:_sup_b`.
2. **`P1-1` (Near-Parallel Unsafe False `PASS` & `SE(3)` Flips):** `_compute_pair_clearance_raw` and `_indep_pair_clearance` compute `s_int = sqrt(1 - c_int^2)` instead of normalizing the already-computed `sin_al = ||u_a × u_b_al||`, causing catastrophic cancellation for angles `1e-5..1e-12 rad`. On normal clinical sleeves (`r = 3.0 mm`, `h = 6.0 mm`, `1e-8 rad`) with true wall = `1.199999980 mm` (`2e-8 mm` strictly below `1.200 mm`, `16×` past `_BOUNDARY_REL_TOL = 1.2e-9 mm` → MUST `FAIL`), BOTH core and step wrapper report **`1.200000010 mm` (UNSAFE FALSE `PASS`)** and flip **`17/32 PASS` vs `15/32 FAIL`** across `SE(3) + 1000 mm` (`drift = 6.32e-8 mm`; `3.94e-7 mm` at `1e-12 rad`; `1.05e-5 mm` at `h = 1000 mm`).
3. **`P1-2` (`to_dict()` Forged-`PASS` / Governance Bypass & Unbound `math.*` in Core):** Under `GuideBridgeStrengthQC.validate = lambda self: None`, `forged_qc.to_dict()` succeeds and emits a forged JSON dict with `status="PASS"`, `passed=True`, `review_mode="approved"`, `mechanical_test_verified=True`, and `requires_doctor_confirmation=False`. Additionally, `ivn/guide_bridge_strength_qc.py` leaves `math.*` and `numpy.*` unbound, enabling `math.sin` false-`PASS`, `math.isfinite` `NaN` axis injection, and `step.py:1006` rejection of valid `qc` instances when `math.*` is patched.

---

## Static Gates & Baseline Verification

| Gate / Check | Result | Evidence |
|---|---|---|
| `pytest -q -k "not real_lower and not real_upper"` (pydicom stub) | **PASS** | `14 passed, 2 deselected` (`test_v2_167_guide_bridge_strength_and_cantilever_wing_qc.py`) |
| `python3 scripts/check_portability.py ivn slicer scripts` | **PASS** | `OK: 0 portability violations found.` |
| `python3 scripts/check_windows_readiness.py ivn slicer scripts` | **PASS** | `Windows readiness: 276 files, 0 findings (advisory)` |
| Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))`) | **PASS** | Clean on all 3 Python files (`qc.py`, `step.py`, `test_v2_167*.py`) |
| Legacy ortho branding scan | **PASS** | `0` legacy ortho branding hits (`ortho` matches strictly mathematical `orthonormal`/`orthogonal` in comments/docstrings) |
| Zero hardcoded clinical/resin defaults | **PASS** | Verified via `inspect.signature`: zero default moduli/strengths/thresholds across all 4 input specs and `evaluate_guide_bridge_strength_qc` |
| Zero duplicated PHI/F06 regexes | **PASS** | `0` `re.compile` calls; canonical imports from `ivn.phi_f06_guard` |
| PHI / DICOM / F06 / Homoglyph zero-echo + Vietnamese | **PASS** | All Cyrillic/Greek/BiDi/ZWSP/email/phone/SSN/path/digit-run/F06 payloads rejected with zero echo; `"Hàm dưới: răng 46"` PASS in all fields & JSON |
| `1e200`/`1e-320`/`NaN`/`Inf`/`bool`/`np.bool_`/`10**400`/`EvilTuple`/`EvilStr` | **PASS** | 100% rejected fail-closed across all numeric/container/ID slots; `1e200`/`1e-320` axes normalized cleanly; NFC/NFD/NFKC dupes rejected |
| Euler-Bernoulli beam mechanics & extreme scaling | **PASS** | Exact agreement (`< 1e-13`) on `I`, `Z`, `delta`, `theta`, `err_apex = hypot(delta, max_reach*sin(min(theta, pi/2)))`, `stress_ratio`; extreme overflow/underflow fails closed |

---

## Findings

### `P0-1` — `_sup_pt_b` / `_sup_b` 1-ULP Axial Rounding Blowup Corrupts 3D Bridge Wall Clearance by up to `2.79 mm` (Clinical) / `172.6 mm` (Extreme), Breaking `SE(3)` Invariance, Symmetry & Generating False `0.0 mm` Overlaps

- **Locations:**
  - `ivn/guide_bridge_strength_qc.py:336-357` (`_sup_pt_b`, specifically lines `348-357`)
  - `slicer/ImplantVN/ImplantVNLib/logic/guide_bridge_strength_step.py:245-264` (`_sup_b`, specifically lines `257-264`)
- **Root Cause:**
  `_sup_pt_b` computes the radial projection of direction `(nx, ny, nz)` orthogonal to Cylinder B's axis `u_b = (c, s, 0)` by subtracting `wx = nx - dot * c; wy = ny - dot * s; wz = nz` and normalizing `sc = r_b / rho` whenever `rho > 0.0`.
  Whenever the separating normal `n` is parallel to `u_b` — which occurs on **every end-cap-to-rim or end-cap-to-barrel pair** — `c^2 + s^2` differs from `1.0` by ~1 ULP (`~1e-16`), leaving an **axial** rounding residual `w ~ ±1e-16 * u_b` with `rho > 0`. Dividing by `rho` amplifies 1-ULP noise into a vector of length `r_b` along `u_b`, returning a **phantom point strictly outside Cylinder B** (`|t_B|` up to `h_b + r_b`, e.g., `tb = -4.912 mm` when `h_b = 2.676 mm`, or `tb = 312.337 mm` when `h_b = 0.060 mm`). This poisons the dual lower bound `lb`, prevents SPG primal-dual convergence, and injects an infeasible point into Stage 2 GJK (`qc.py:573-591`), slashing the computed clearance by up to `r_b` — down to false `0.0 mm` overlap (`housings_overlapping=True`). Because `guide_bridge_strength_step.py:_sup_b` duplicates the exact formula, the step wrapper's "independent" recomputation silently validates the corrupted value.
- **Clinical & Safety Impact:**
  - Normal clinical tilted sleeves (`r = 3.0–3.5 mm`, `h = 6.0 mm`, true wall clearance = `1.800–2.000 mm` PASS) drop to `0.000–1.591 mm` depending on rigid `SE(3) + 1000 mm` pose or `SITE-45`/`SITE-46` lexicographic ordering.
  - Causes **`25/100` to `29/100` `PASS`↔`FAIL` flips** and **false `housings_overlapping=True` (`0.000 mm`)** on disjoint `2.000 mm` clinical bridges.
  - Across 411 randomized 3D skew/coplanar/extreme-aspect pairs cross-checked against SciPy SLSQP, symmetry error `|d(A, B) - d(B, A)|` reaches **`172.59 mm`** (`skew3d_2_282`: true = `262.130 mm`, `d_ab = 89.538 mm`). Even across 100 unconstrained random 3D clinical pairs (`r = 3.0 mm`, `h = 5.0 mm`), 2% fail by `0.93–1.68 mm`.
- **Deterministic Repro:**
  ```python
  import math, numpy as np
  from ivn.guide_bridge_strength_qc import (
      GuideResinMechanicsSpec, GuideSleeveHousingSpec, GuideBridgeStrengthThresholds,
      compute_cylinder_pair_wall_clearance_mm, evaluate_guide_bridge_strength_qc,
  )

  # 1. Clinical asymmetry on base pose (r=3.0, h=6.0, 30 deg, exact analytic clearance = 2.000000 mm)
  ang = math.radians(30.0); c, s = math.cos(ang), math.sin(ang)
  ha = GuideSleeveHousingSpec("SITE-45", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 3.0, 6.0, 16.0)
  hb = GuideSleeveHousingSpec("SITE-46", (3.0 + 5.0*s, 0.0, 3.0 + 5.0*c), (s, 0.0, c), 3.0, 6.0, 16.0)
  print(compute_cylinder_pair_wall_clearance_mm(ha, hb))  # 1.591311 (ERROR -0.408689 mm!)
  print(compute_cylinder_pair_wall_clearance_mm(hb, ha))  # 2.000000 (EXACT)

  # 2. Clinical SE(3) +1000 mm status flips & false 0.000 mm overlap (r=3.5, h=6.0, 70 deg, exact = 2.000000 mm PASS)
  ang70 = math.radians(70.0); c7, s7 = math.cos(ang70), math.sin(ang70)
  ca, ua = np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
  cb, ub = np.array([3.5 + 5.0*s7, 0.0, 3.0 + 5.0*c7]), np.array([s7, 0.0, c7])
  resin = GuideResinMechanicsSpec("SG-CLEAR-2500", 2500.0, 80.0)
  thr = GuideBridgeStrengthThresholds(1.2, 12.0, 0.25, 0.50, 0.35, 3)
  rng = np.random.default_rng(1)
  fails = ovs = 0; min_d = 999.0
  for k in range(100):
      Q, R = np.linalg.qr(rng.standard_normal((3, 3)))
      Q = Q @ np.diag(np.sign(np.diag(R)))
      if np.linalg.det(Q) < 0: Q[:, 0] = -Q[:, 0]
      T = rng.uniform(-1000.0, 1000.0, 3)
      h1 = GuideSleeveHousingSpec("SITE-45", tuple(map(float, Q @ ca + T)), tuple(map(float, Q @ ua)), 3.5, 6.0, 16.0)
      h2 = GuideSleeveHousingSpec("SITE-46", tuple(map(float, Q @ cb + T)), tuple(map(float, Q @ ub)), 3.5, 6.0, 16.0)
      qc = evaluate_guide_bridge_strength_qc(resin, [h1, h2], [], thresholds=thr, case_id=f"P{k}")
      min_d = min(min_d, qc.min_inter_sleeve_bridge_wall_mm)
      fails += (qc.status == "FAIL"); ovs += qc.per_pair[0].housings_overlapping
  # Observed: min_d=0.000000, fails=25/100, ovs=1/100 (SE(3) drift = 2.000000 mm!)
  ```
- **Verified Fix:** Compute Cylinder B's radial component directly in its orthonormal radial basis `v_b = (-s, c, 0)`, `e3 = (0, 0, 1)` (`wv = -nx * s + ny * c; wz = nz; rho = hypot(wv, wz)`), with relative zero-guard `rho > 1e-14 * hypot(nx, ny, nz)`, returning `(dx + t*c - (wv*sc)*s, dy + t*s + (wv*sc)*c, dz + wz*sc)` in BOTH `qc.py:_sup_pt_b` and `step.py:_sup_b` (and identically in `_proj_cyl_b` / `_proj_b`). In-memory ablation verified error drops from `2.000 mm` to **`5.20e-14 mm`** (`0/50` flips) and 500-case max symmetry error drops from `172.6 mm` to **`2.53e-12 mm`**.

---

### `P1-1` — Near-Parallel `s_int = sqrt(1 - c_int^2)` Catastrophic Cancellation Causes Unsafe False `PASS` and `SE(3)` Status Flips

- **Locations:**
  - `ivn/guide_bridge_strength_qc.py:686-695` (`_compute_pair_clearance_raw`)
  - `slicer/ImplantVN/ImplantVNLib/logic/guide_bridge_strength_step.py:569-576` (`_indep_pair_clearance`)
- **Root Cause:**
  Both functions already compute the cancellation-free cross-product sine `sin_al = ||u_a × u_b_al||` (`qc.py:650-651`, `step.py:534-535`), but then discard it and recompute `s_int = sqrt(max(0.0, 1.0 - c_int * c_int))`. For small angles `ang ∈ [1e-12, 1e-4] rad`, `cos_al = dot(u_a, u_b_al)` loses up to all 53 mantissa bits in `1 - c_int^2`:
  - At `ang = 1e-8 rad`, `cos(1e-8) = 1.0 - 5e-17` rounds to `1.0` in float64 → `s_int = 0.0`, forcing the parallel branch even though `sin_al = 1e-8 > _PARALLEL_SIN_TOL`, **overestimating clearance** by `+h * sin(ang)` (`+3.0e-8 mm` at clinical `h = 6 mm`, `+5.0e-6 mm` at `h = 1000 mm`).
  - Under `SE(3)` rotations, 1–4 ULP jitter in `dot(R u_a, R u_b)` makes `sqrt(1 - c_int^2)` jump discontinuously between `0.0` and `~2.1e-8 .. 1.3e-7` (up to `100,000×` larger than the true `1e-12 rad` angle!), violating `< 1e-11` `SE(3)` invariance by `6,322×` (`h = 6 mm`) to `1,054,000×` (`h = 1000 mm`).
- **Deterministic Repro:**
  ```python
  import math, numpy as np
  from ivn.guide_bridge_strength_qc import (
      GuideResinMechanicsSpec, GuideSleeveHousingSpec, GuideBridgeStrengthThresholds,
      evaluate_guide_bridge_strength_qc,
  )
  from ImplantVNLib.logic.guide_bridge_strength_step import guide_bridge_strength_diagnostics

  resin = GuideResinMechanicsSpec("SG-CLEAR-2500", 2500.0, 80.0)
  thr = GuideBridgeStrengthThresholds(1.2, 12.0, 0.25, 0.50, 0.35, 3)
  ang = 1e-8; r = 3.0; h_full = 6.0; h = 3.0
  true_wall = 1.2 - 2e-8  # 16x below threshold tolerance (1.2 - 1.2e-9) -> MUST FAIL!
  x_b = 2.0 * r + h * math.sin(ang) + true_wall
  ca, ua = np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
  cb, ub = np.array([x_b, 0.0, 0.0]), np.array([math.sin(ang), 0.0, math.cos(ang)])
  ha = GuideSleeveHousingSpec("SITE-45", tuple(ca), tuple(ua), r, h_full, 16.0)
  hb = GuideSleeveHousingSpec("SITE-46", tuple(cb), tuple(ub), r, h_full, 16.0)
  qc0 = evaluate_guide_bridge_strength_qc(resin, [ha, hb], [], thresholds=thr, case_id="NP")
  diag0 = guide_bridge_strength_diagnostics([qc0])
  # Observed: qc0.min_inter_sleeve_bridge_wall_mm = 1.200000010000, qc0.status = "PASS", diag0["status"] = "PASS" (UNSAFE FALSE PASS!)

  # Across 32 SE(3) +1000 mm poses (rng seed 42):
  # Observed: min=1.199999946780, max=1.200000010000, drift=6.322e-08 mm, PASS=17/32, FAIL=15/32
  # At ang=1e-12, h=6.0 mm: SE(3) drift = 3.943e-07 mm; at ang=1e-8, h=1000.0 mm: SE(3) drift = 1.054e-05 mm!
  ```
- **Verified Fix:** Replace `s_int = sqrt(max(0.0, 1.0 - c_int * c_int))` in both files with `norm_cs = hypot(cos_al, sin_al); c_int = cos_al / norm_cs; s_int = sin_al / norm_cs` (verified `0.00e+00` error across `1e-1 .. 1e-12 rad`).

---

### `P1-2` — `GuideBridgeStrengthQC.to_dict()` Forged-`PASS` & Governance Bypass Under `.validate()` Monkeypatch, Plus Unbound `math.*`/`numpy.*` in Core

- **Locations:**
  - `ivn/guide_bridge_strength_qc.py:35, 39, 1126, 1300-1302`
  - `slicer/ImplantVN/ImplantVNLib/logic/guide_bridge_strength_step.py:1006`
- **Root Cause & Impact:**
  1. **`to_dict()` bypass (`qc.py:1302`):** `GuideBridgeStrengthQC.to_dict()` calls `GuideBridgeStrengthQC.validate(self)` via the mutable class attribute rather than a private module-bound `_validate_qc_impl(self)`. Under the exact `GuideBridgeStrengthQC.validate = lambda self: None` monkeypatch tested by V2-167 (`test_v2_167:649`), `forged.to_dict()` **succeeds** and returns a forged JSON dict asserting `status="PASS"`, `passed=True`, `review_mode="approved"`, `mechanical_test_verified=True`, and `requires_doctor_confirmation=False` (violating Law 7 / governance invariants).
  2. **Unbound `math.*`/`numpy.*` in core (`qc.py:35, 39`):** Unlike `guide_bridge_strength_step.py:57-68`, `ivn/guide_bridge_strength_qc.py` references `_math_mod.sin`, `_math_mod.hypot`, `_math_mod.isfinite`, `np.dot`, etc. through module attributes. Patching `math.sin = lambda x: 0.0` flips an `INDUCED_APICAL_DEVIATION_EXCEEDED` `FAIL` (`apex = 0.5743 mm > 0.50 mm`) to a **false `PASS` (`apex = 0.1455 mm`)** in `evaluate_guide_bridge_strength_qc`; patching `math.isfinite = lambda x: True` allows `NaN` inside `GuideSleeveHousingSpec.axis_lps`; and because `guide_bridge_strength_step.py:1006` invokes `_QC_CLS.validate(qc_obj)`, patching `math.hypot` or `math.sin` causes `guide_bridge_strength_diagnostics([valid_qc])` to fail closed (`CLASS_VALIDATE_FAILED`) even on valid pre-computed `qc` reports.
- **Deterministic Repro:**
  ```python
  import math
  from ivn.guide_bridge_strength_qc import (
      GuideResinMechanicsSpec, GuideSleeveHousingSpec, DistalCantileverWingSpec,
      GuideBridgeStrengthThresholds, GuideBridgeStrengthQC, evaluate_guide_bridge_strength_qc,
  )

  resin = GuideResinMechanicsSpec("SG-CLEAR-2500", 2500.0, 80.0)
  thr = GuideBridgeStrengthThresholds(1.2, 12.0, 0.25, 0.50, 0.35, 3)
  h_fail = (
      GuideSleeveHousingSpec("S45", (0,0,0), (0,0,1), 3.0, 5.0, 16.0),
      GuideSleeveHousingSpec("S46", (6.5,0,0), (0,0,1), 3.0, 5.0, 16.0),
  )
  qc_fail = evaluate_guide_bridge_strength_qc(resin, h_fail, [], thresholds=thr)

  # (a) Forged PASS + review_mode="approved" via to_dict() when validate is monkeypatched:
  orig_val = GuideBridgeStrengthQC.validate
  try:
      GuideBridgeStrengthQC.validate = lambda self: None
      forged = object.__new__(GuideBridgeStrengthQC)
      forged.__dict__.update(qc_fail.__dict__)
      forged.__dict__.update(status="PASS", passed=True, failure_reasons=(),
                             review_mode="approved", mechanical_test_verified=True,
                             requires_doctor_confirmation=False)
      out = forged.to_dict()
      assert out["status"] == "PASS" and out["review_mode"] == "approved" and out["mechanical_test_verified"] is True
  finally:
      GuideBridgeStrengthQC.validate = orig_val

  # (b) math.sin monkeypatch flips core FAIL -> PASS:
  h_r = (GuideSleeveHousingSpec("S46", (0,0,0), (0,0,1), 3.0, 5.0, 28.0),)
  w_ap = (DistalCantileverWingSpec("W1", (0,0,0), (11.0,0,0), 10.0, 2.8, 15.0, 3, False),)
  assert evaluate_guide_bridge_strength_qc(resin, h_r, w_ap, thresholds=thr).status == "FAIL"
  orig_sin = math.sin
  try:
      math.sin = lambda x: 0.0
      assert evaluate_guide_bridge_strength_qc(resin, h_r, w_ap, thresholds=thr).status == "PASS"
  finally:
      math.sin = orig_sin
  ```
- **Fix:** Bind private module-load references for `_ISFINITE`, `_HYPOT`, `_SQRT`, `_SIN`, `_ATAN2`, `_DEGREES`, `_PI`, `_NP_ARRAY`, `_NP_DOT`, `_NP_CROSS`, and a private `_validate_qc_impl(self)` in `ivn/guide_bridge_strength_qc.py` called by `__post_init__`, `validate`, and `to_dict`.

---

### `P2-1` — `_cp_tetra` / `_cp_tet` Returns False Origin Containment (`None -> 0.0`) on Coplanar 4-Point Simplices Through the Origin

- **Locations:**
  - `ivn/guide_bridge_strength_qc.py:411-433` (line `422`)
  - `slicer/ImplantVN/ImplantVNLib/logic/guide_bridge_strength_step.py:310-331` (line `321`)
- **Root Cause:**
  Line `422` (`321` in step) tests `if s_opp * s_o < 0.0 or (s_opp == 0.0 and s_o != 0.0): inside = False`. When all 4 vertices are coplanar in a plane passing through the origin (such as `z = 0` for coplanar cylinders), `s_opp == 0.0` AND `s_o == 0.0` on all 4 faces, so `inside` remains `True` and `_cp_tetra` returns `None` — causing GJK to immediately return `0.0` (false overlap) even when all 4 points are far from the origin.
- **Deterministic Repro:**
  ```python
  import numpy as np
  from ivn.guide_bridge_strength_qc import _cp_tetra
  pts = [np.array([5.,0.,0.]), np.array([6.,1.,0.]), np.array([6.,-1.,0.]), np.array([7.,0.,0.])]
  assert _cp_tetra(pts)[0] is None  # True distance to origin is 5.0 mm, yet returns None (origin inside)!
  ```
- **Fix:** Treat degenerate faces (`abs(s_opp) <= 1e-24`) as non-enclosing (`inside = False`) and evaluate `_cp_triangle` across all 4 faces (returning the closest point, or `None` only if closest point norm is `0`).

---

### `P2-2` — `_MAX_HOUSINGS = 256` / `_MAX_CASES = 256` Contradicts `validate_clean_nested_payload(..., max_nodes=10_000)`

- **Locations:**
  - `ivn/guide_bridge_strength_qc.py:93, 1375`
  - `slicer/ImplantVN/ImplantVNLib/logic/guide_bridge_strength_step.py:94, 96, 1262`
- **Root Cause & Impact:**
  `evaluate_guide_bridge_strength_qc` allows up to `_MAX_HOUSINGS = 256` (producing `32,640` pairs × `8` dict/value nodes = `>260,000` nodes), and `guide_bridge_strength_diagnostics` allows `_MAX_CASES = 256`. However, both call `_VALIDATE_CLEAN_PAYLOAD(payload, ...)` with default `max_nodes = 10_000`. Consequently:
  - At `n_housings = 51` (`1,275` pairs, well inside `_MAX_HOUSINGS = 256`), `evaluate_guide_bridge_strength_qc` succeeds, then BOTH `qc.to_dict()` and `guide_bridge_strength_diagnostics([qc])` deterministically fail with `payload: MAX_NODES_EXCEEDED`.
  - At `n_cases = 200` (inside `_MAX_CASES = 256`, 2 housings + 1 wing each), `guide_bridge_strength_diagnostics(qcs)` fails with `payload: MAX_NODES_EXCEEDED`.
- **Fix:** Align `_MAX_HOUSINGS` (e.g., `32` for single-guide arch anatomy → ≤496 pairs) and `_MAX_CASES` with `max_nodes`, or pass a tightly bounded explicit `max_nodes` derived from the declared caps.

---

### `P2-3` — `_inspect_review_graph_readonly` Invokes Descriptors via `object.__getattribute__(review_graph, "a")`

- **Location:** `slicer/ImplantVN/ImplantVNLib/logic/guide_bridge_strength_step.py:774-792` (lines `781-782`)
- **Root Cause & Impact:**
  `object.__getattribute__(review_graph, "a")` invokes class-level data descriptors (`@property`) on `ReviewGraph`. If a `@property` is shadowed onto `ReviewGraph.a` (the exact attack class already mitigated for `GuideBridgeStrengthQC`), inspecting `review_graph` executes arbitrary getter code that can mutate `review_graph.log` while the returned payload still reports `{"attached": True, "mutated": False, ...}`.
- **Deterministic Repro:**
  Attaching `ReviewGraph.a = property(evil_get_a)` that appends to `self.log` and returns `{}` yields `mutated_flag=True`, `len(rg.log)=2`, while `guide_bridge_strength_diagnostics` returns `review_graph={"attached": True, "mutated": False, "n_artifacts": 0, "n_log_entries": 2}`.
- **Fix:** Check `ReviewGraph.__mro__` for descriptor shadowing on `("a", "log", "__dict__")` and read strictly from `object.__getattribute__(review_graph, "__dict__")`.

---

### `P3-1` — Unscaled `max(1.0, abs(threshold))` Floor in `_boundary_tol` and `_float_matches`

- **Locations:**
  - `ivn/guide_bridge_strength_qc.py:276-282`
  - `slicer/ImplantVN/ImplantVNLib/logic/guide_bridge_strength_step.py:189-195`
- **Impact:**
  - `_boundary_tol(thr) = 1e-9 * max(1.0, abs(thr))` imposes a fixed `1e-9` absolute floor for `thr < 1.0`. At valid small threshold `min_inter_sleeve_bridge_wall_mm = 1e-10 mm`, a non-overlapping clearance of `5e-13 mm` (`200×` below threshold) passes (`PASS`).
  - `_float_matches` uses a fixed `1e-11` absolute floor, allowing a forged `tip_deflection_mm = 9e-12` to pass re-verification when the true value is `4e-17` (`2.2×10⁵×` relative shift, though `status`/`passed` cannot flip).
- **Fix:** Scale tolerances proportionally for sub-unit thresholds/metrics (e.g., `1e-9 * abs(thr)` for dimensionless/tiny metrics, or enforce a realistic positive lower bound on thresholds).
