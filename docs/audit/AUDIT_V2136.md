VERDICT: FAIL

# Independent Adversarial Audit — `AUDIT-V2136` (`V2-136`) · Neon Extra

- **Audited Commit SHA:** `34eaf1b` (branch `team/AUDIT-V2136`)
- **Main Base SHA:** `0cb110f`
- **Finding Counts:** `P0: 0 | P1: 3 | P2: 3 | P3: 3`
- **Scope Verified:** Read-only code audit on `ivn/zygomatic_anchorage_qc.py` (2464 lines), `slicer/ImplantVN/ImplantVNLib/logic/zygomatic_anchorage_step.py` (915 lines), `tests/test_v2_136_zygomatic_and_pterygoid_anchorage_qc.py` (1344 lines), and `outputs/agent_mailbox/to_claude/V2-136_DONE.md`. Zero edits to `ivn/`, `slicer/`, `tests/`, `scripts/`, or `outputs/`.
- **Verification Level:** Headless synthetic & adversarial torture suite on workspace `python3` (Python 3.14) inside CLI sandbox (external `PythonSlicer 3.9.10`, `real_lower`/`real_upper` demo bundles, and `git` unavailable inside sandbox; Lead runs `PythonSlicer 3.9.10` + `real_lower`/`real_upper` + `git` checks post-audit). No Slicer GUI, Windows workstation, or clinical validation.

---

## 1. Static Gates, Pytest & Verified Clean Controls (PASS)

- **Pytest:** `PYTHONPATH=".:slicer/ImplantVN" python3 -m pytest -q tests/test_v2_136*.py` -> `47 passed, 2 skipped` (`test_15` skipped in sandbox without `IMPLANTVN_DEMO_BUNDLE_DIR`).
- **Static Gates:**
  - `ast.parse(..., feature_version=(3, 9))` -> `AST 3.9 OK` on all 3 Python files (`ivn/zygomatic_anchorage_qc.py`, `zygomatic_anchorage_step.py`, `test_v2_136_zygomatic_and_pterygoid_anchorage_qc.py`).
  - `python3 scripts/check_portability.py ivn slicer scripts` -> `OK: 0 portability violations found.`
  - `python3 scripts/check_windows_readiness.py ivn slicer scripts` -> `Windows readiness: 272 files, 0 findings (advisory)`.
  - Legacy ortho branding scan across all 4 V2-136 files -> `0` hits; zero `import re` (canonical `ivn.phi_f06_guard` bound at import time).
- **Verified Adversarial Controls (PASS):**
  - Zero hardcoded clinical defaults on `ZygomaticAnchorageThresholds` (all 6 thresholds mandatory); `evidence_tier="ESTIMATED"`, `review_mode="draft_ai"`, `requires_doctor_confirmation=True`, `phi_free=True`, `not_for_clinical_use=True`, `allow_nan=False` JSON enforced.
  - Continuous 3D bone engagement on oblique tapered 45° slab (`got=17.825734671805` vs exact `17.825734671805`, `err=3.55e-15`), L-shaped stepped bone (`axis=18.0`, `apical=8.0`, 20× `SE(3) 1000 mm` max drift `6.04e-14`), 500 random/cap-parallel/slant-parallel frustum-to-triangle distance checks (`0` true regressions), 10× vertex/face/cyclic-winding/implant/ridge-polyline permutation trials (`max_diff=7.11e-15`), 32-implant max stress (`n_pairs=496` PASS through core + wrapper).
  - Topology fail-closed: coplanar overlapping orbital sheet, open + inverted closed orbital component, closed bone + stray open triangle, cracked STL soup (`1e-6 mm` gap), non-manifold edge, folded self-intersecting soup all cleanly rejected (`MESH_TOPOLOGY_INVALID`); `5e5 mm` unwelded STL soup welds cleanly (`eng=18.0`).
  - `1e200` / `1e-200` / `1e-320` axis vectors, `EvilArray`, `EvilDict`, forged `PASS`, `EvilStr` keys on all 5 dataclasses and `ReviewGraph.__dict__`, `ReviewGraph` subclass & `ReviewGraph.a` `@property`, full `validate()` + `ivn.phi_f06_guard` monkeypatch resistance, `ReviewGraph` immutability, zero-echo PHI/DICOM/F06/homoglyph/path/digit-run rejection (18 additional payloads across `site_id`/`case_id`/`case_tag`/`ridge_crest_reference_lps` dict keys -> `0` bypasses, `0` echo/`__cause__` leaks), and clean Vietnamese (`"Hàm dưới: răng 46"`, NFD equivalent, `"Hàm trên: răng 16 - gò má phải"`, `"Vùng gò má (phải): trụ 13"`, `"Máng hướng dẫn: vị trí 26"`) all PASS.

---

## 2. Blocking Findings (`3 P1` — Must Fix Before Merge)

### `[P1-1]` `ivn/zygomatic_anchorage_qc.py:1299, 1453, 1472-1488, 1498-1509, 1723-1736` — Near-Horizontal Edge `1/dt` Slope Blow-Up + Discriminant Clamping Causes Catastrophic `0.0 mm` False Collisions & Breaks `SE(3) 1000 mm` Invariance (`28/30` on V2-136's Own `_quad_zygoma_scene()`)
- **Mechanism:** `_triangle_frustum_axial_penetration_intervals` skips a slab only when `s_hi - s_lo <= 1e-14` (`L1481`). For any triangle with a horizontal or near-horizontal edge whose axial span `dt = t_B - t_A` falls in `(1e-14, ~1e-5]`—which happens automatically on ordinary vertical/axis-aligned box faces under `SE(3) 1000 mm` rotation (`dt ~ 1e-13 > 1e-14`), and at identity on any slightly tilted orbital-floor triangle (`dt ~ 1e-6..1e-10`)—`_edge_slope` (`L1472-1474`) divides `O(10..100 mm)` lateral edge span by `dt`, producing `b1 ~ O(1e7..1e15)` and quadratic coefficient `qa1 ~ O(1e14..1e30)` (`L1498`). Inside `_solve_quadratic_le_zero` (`L1297-1300`), `disc = qb1^2 - 4*qa1*qc1` loses precision and is clamped to `0.0` by `disc >= -1e-13 * scale * scale`, emitting a spurious zero-width hit `[(t_fake, t_fake)]`. In `_frustum_mesh_clearance` (`L1725-1736`), `include_point_contacts=True` triggers `if hits: return 0.0, True`, collapsing `5–55 mm` true clearances straight to **`0.0 mm` collision `FAIL`**.
- **Exact Repros:**
  1. **V2-136's own `_quad_zygoma_scene()` (`tests/test_v2_136_zygomatic_and_pterygoid_anchorage_qc.py:269-305`):**
     - Identity: `status="PASS"`, `min_neurovascular_clearance_mm=15.972743`, `min_orbital_floor_clearance_mm=5.5`, `min_apical_bone_engagement_mm=16.0`.
     - Under `_random_se3(seed + 100, t_norm=1000.0)` for `seed=1..30`: **28/30 (93.3%) seeds FAIL** with `status="FAIL"`, `failure_reasons=('NEUROVASCULAR_CORRIDOR_VIOLATION',)`, `min_neurovascular_clearance_mm=0.0` (e.g., `seed=1, 2, 3, 5, 6`).
  2. **Closed box neurovascular hazard (`x in [7, 57], y in [-30, 30], z in [10, 20]`, implant `p0=(0,0,0), u=(0,0,1), L=35, D=4.0`, bone `[-15,15]^2 x [20,36]`):**
     - Expected: `min_neurovascular_clearance_mm = 5.0`, `collision = False`, `status = "PASS"`.
     - Actual: Identity `5.0 PASS`; under `_random_se3(seed + 900, t_norm=1000.0)` (`seed=1..50`), **43/50 (86%) seeds FAIL** with `0.0 mm` collision (`seed=1` Face 6 `z=[10,10,20]`, located `55 mm` away at `x=57`, returns spurious hit `[(10.000000000000016, 10.000000000000016)]`).
  3. **Identity slightly tilted orbital-floor triangle (`[(2+gap, -20, 10), (2+gap, 20, 10+dt), (32+gap, 0, 10+2*dt)]`, `gap in {0.5, 2.0, 5.0, 10.0, 20.0}`):**
     - Expected: `min_orbital_floor_clearance_mm == gap`, `orbital_floor_collision == False`.
     - Actual: For `dt in {1e-7, 1e-8, 1e-9, 1e-10}` (all 5 gaps up to **`20.0 mm`**) and `dt = 1e-6` (`gap in {0.5, 2.0}`), returns **`0.0 mm`, `orbital_floor_collision = True`, `status = "FAIL"`**.
- **Fix:** Reparameterize each slab over dimensionless `s in [0, 1]` (`t(s) = t1 + s * dt_slab`, `p(s) = p1_0 + s * (p1_end - p1_0)`, `r(s) = r_start + s * (k_rad * dt_slab)`) so edge slopes never divide by `dt_slab`; and for `include_point_contacts=True`, do not clamp negative `disc` to `0.0` (or confirm any candidate hit against `_exact_frustum_triangle_distance <= _CONTACT_TOL_MM`).

### `[P1-2]` `ivn/zygomatic_anchorage_qc.py:1249-1266, 1844-1872, 1960-2018` & `slicer/ImplantVN/ImplantVNLib/logic/zygomatic_anchorage_step.py:195-206, 273-292, 351-399` — GJK Support Non-Orthogonality, Degenerate-Tetrahedron False Collision & Uncertified Alt-Proj Return Cause End-to-End `FALSE-PASS` (`+0.039 mm`), `5.0 mm -> 0.0 mm` False Collision, and Permutation Asymmetry
- **Mechanism (duplicated identically in BOTH core `ivn` and Slicer `step` mirror):**
  1. `_frustum_support_local` (`ivn:1259-1266`) and `_frustum_support_mirror` (`step:199-206`) compute `dp = d - dot(d, u) * u; q = dp / npp` with cutoff `npp <= 1e-14 * dn` and **no re-orthogonalization** against `u`. Whenever GJK's query direction `d` approaches `±u` (`npp ~ 1e-14..1e-11`, which happens routinely at **any** inter-implant angle `5°..75°` in cap-to-rim or cap-to-cap configurations), `O(eps)` roundoff along `u` is amplified by `1/npp`, pushing `q` out of the cap plane by up to `~0.02` and shifting support points `r0*q` / `c1 + r1*q` up to `~0.04 mm` outside or inside the true frustum.
  2. `_cp_tetra_origin` (`ivn:1844-1872`) / `_cp_tet_mirror` (`step:273-292`) has no volume/degeneracy guard: perturbed support points create an exponentially flattening 4-simplex (`vol6 -> 2e-16`), where face normal orientation fails, `outside_any` stays `False`, and `(None, [0,1,2,3])` triggers an immediate **`(0.0, True)` collision** even at `5.0 mm` separation.
  3. On GJK stall (`ivn:1993-2010`, `step:380-394`), alternating projection restarts from a single simplex vertex (`p1_list[0], p2_list[0]`, often `2.0 mm` apart instead of the barycentric closest pair), uses the corrupted support point to compute an invalid `lb > dist > exact`, exits early on `dist - lb <= 1e-13`, and returns **`dist`** instead of `min(best_dist, dist)`—discarding an already-found exact `best_dist` and returning a gross overestimate (`FALSE-PASS`).
- **Exact Repros (reproduced in BOTH `evaluate_zygomatic_anchorage_qc` and `zygomatic_anchorage_diagnostics`):**
  1. **End-to-end `FALSE-PASS` (`3/50` seeds):** Two `L=45, D=4.0` implants at `5°`: `p1=(0,0,0), u1=(0,0,1)`, `p2=(-2*cos 5°, 0, 45.02 + 2*sin 5°), u2=(sin 5°, 0, cos 5°)` (exact clearance `0.020000 mm`), `min_inter_zygomatic_clearance_mm = 0.030` (`bone=[-100,100]^2 x [10,100]`).
     - Expected: `FAIL` (`INTER_ZYGOMATIC_COLLISION`) with `0.020000 mm` on all poses.
     - Actual: Identity `FAIL (0.020000)`; under `_random_se3(seed + 1500, t_norm=1000.0)` (`seed=1..50`), **`seed=12` (`0.058894 mm`), `seed=36` (`0.034800 mm`), `seed=49` (`0.043744 mm`)** return **`status="PASS"`** in BOTH core and Slicer diagnostics! At `seed=33`, `alt-proj pit=197` produces `npp1=1.572e-14`, `lb=0.046357 > dist=0.043082 > exact=0.020000` (while `best_dist=0.020000`) and returns `0.043082 mm`.
  2. **End-to-end `5.0 mm -> 0.0 mm` `FALSE-COLLISION` & severe `SE(3) 1000 mm` drift:** Same `5°` geometry (`D=4.2`) with exact clearance **`5.000 mm`** (`p2=(-2.1*cos 5°, 0, 50.0 + 2.1*sin 5°)`, `thr=3.0 mm`):
     - Expected: `PASS (5.000000 mm, collision=False)` within `< 1e-11` across all `SE(3)` poses.
     - Actual: Identity `PASS (5.0)`; under `_random_se3(2690, t_norm=1000.0)` (`seed=190 + 2500`), GJK `it=18` hits degenerate tetrahedron (`prev_nv=4.999735`, `vol6=2.108e-16`) and returns **`FAIL (0.0 mm, collision=True, INTER_ZYGOMATIC_COLLISION)`** in BOTH core and step wrapper! Across 200 seeds (`+2500`), `err > 1e-4 mm` occurs in **`86/200` (`exact=3.5`), `100/200` (`exact=5.0`), `83/200` (`exact=10.0`, max `0.036 mm`)**; at `exact=2.995` (`_random_se3(2065)`), collapses to **`0.0 mm` collision**; at `45°` (`p2=(-1.5, 0, 47.0), D=4.0`, exact `0.585786 mm`, `thr=0.580786 mm`), **`5/50` seeds FALSE-FAIL** (e.g., `seed=17`: `0.570979 mm`, drift `0.0148 mm`, `> 10^9x` above `1e-11`).
  3. **Permutation asymmetry & false non-collision on overlapping nearly-parallel cylinders:** `p1=(0,0,0), u1=(0,0,1), L=100, r=2.0` vs `p2=(4.0 - 1e-4 + 100*sin(1e-5), 0, 0), u2=(-sin(1e-5), 0, cos(1e-5)), L=100, r=2.0` (verified overlap at `(1.99995, 0, 99.9999)`: `sd_F1=-5.0e-5`, `sd_F2=-5.0e-5`).
     - Expected: `(0.0, True)` in both orders.
     - Actual: `_frustum_pair_distance(A, B)` returns `(1.558520e-10, False)`, whereas `(B, A)` returns `(0.0, True)` (same for `ang=1e-6, pen=1e-5`: `(1.111420e-09, False)` vs `(0.0, True)`).
- **Fix:** (1) Re-orthogonalize `dp = dp - dot(dp, u) * u` (twice) in both `_frustum_support_local` and `_frustum_support_mirror` and treat `npp <= 1e-12 * dn` as exact cap-center support; (2) In `_cp_tetra_origin` / `_cp_tet_mirror`, guard degenerate tetrahedra (`abs(vol6) <= 1e-12 * max_edge^3`) by projecting onto the 4 triangle faces instead of returning `None`; (3) Track barycentric closest points `(p1_v, p2_v)` in GJK to seed alternating projection, accelerate slow convergence (e.g. Anderson/secant or projected gradient on the 2-frustum convex quadratic), and return `min(best_dist, dist)` only when `lb <= dist + 1e-12` and `dist - lb <= tol`.

### `[P1-3]` `ivn/zygomatic_anchorage_qc.py:164-165, 461, 650, 2187, 2192, 2301` & `slicer/ImplantVN/ImplantVNLib/logic/zygomatic_anchorage_step.py:93-94, 535` — `NFKC`-Equivalent Duplicate `site_id`s Bypass Uniqueness Validation
- **Mechanism:** `_norm_site_key` normalizes only with `unicodedata.normalize("NFC", site_id)`. Because `ivn.phi_f06_guard.validate_clean_identifier` permits fullwidth Latin letters, superscript/subscript/fullwidth digits, Latin ligatures, and Roman numerals, two `NFKC`-identical `site_id`s evade duplicate detection across `evaluate_zygomatic_anchorage_qc`, `ZygomaticAnchorageQC.validate`, `ZygomaticPairMeasurement`, `_parse_ridge_crest_reference`, and `zygomatic_anchorage_diagnostics`.
- **Exact Repro:** All 7 `NFKC`-equivalent pairs (`("ZYG_1", "ZYG_\u00b9")`, `("ZYG_2", "ZYG_\u00b2")`, `("ZYG_1", "\uff3a\uff39\uff27_1")`, `("ZYG_1", "ZYG_\uff11")`, `("fi_1", "\ufb01_1")`, `("ZYG_I", "ZYG_\u2160")`, `("ZYG_1", "ZYG_\u2081")`) pass BOTH `evaluate_zygomatic_anchorage_qc` (`status="PASS"`) AND `zygomatic_anchorage_diagnostics` (`status="PASS"`). Likewise, `ZygomaticPairMeasurement("ZYG_1", "\uff3a\uff39\uff27_1", 5.0, False)` succeeds instead of raising `DUPLICATE_PAIR_SITE_ID`.
- **Fix:** Change `_norm_site_key` in both modules to `unicodedata.normalize("NFKC", site_id)` (which subsumes `NFC`/`NFD` and also catches `NFKC` compatibility duplicates).

---

## 3. Non-Blocking Findings (`3 P2`, `3 P3`)

### `[P2-1]` `ivn/zygomatic_anchorage_qc.py:1303-1308` — Catastrophic Cancellation in `_solve_quadratic_le_zero` Corrupts Tapered-Implant Bone Engagement by `3.9e-4 mm` (Exceeding `1e-4 mm` Boundary Margin)
- **Mechanism:** `r1 = (-b - sd) * inv2a; r2 = (-b + sd) * inv2a` cancels significant digits whenever `4*a*c << b^2` while `abs(a) > 1e-15 * scale` (e.g., bone triangle edge slope matching tapered implant `|k_rad|`).
- **Exact Repros:**
  - Direct: `_solve_quadratic_le_zero(1.1e-15, 1.0, -0.02, 0.0, 10.0)` returns `[(0.0, 0.0)]` (expected `[(0.0, 0.02)]`); `(-1.1e-15, -1.0, 0.02, 0.0, 10.0)` returns `[(0.0, 10.0)]` (expected `[(0.02, 10.0)]`); `(1.1e-13, 100.0, -1.0, 0.0, 10.0)` returns `[(0.0, 0.0)]` (expected `[(0.0, 0.01)]`).
  - Closed V-notched bone prism (`z in [10, 45]`, notch ridge at `(0, 2.0 + m*(z-10), z)` with `m = 1/90 + eps_s`) around standard tapered zygomatic implant (`L=45, D=4.4->3.4`): exact `apical_bone_engagement_mm = 31.000000 mm`; computed **`30.999610 mm`** (`err = -3.904e-4 mm`) at `eps_s = +1e-13` and **`31.000244 mm`** (`err = +2.439e-4 mm` overestimate, turning `thr=31.0001 mm` `FAIL` into `PASS`) at `eps_s = -1e-13`.
- **Fix:** Use the stable Citardauq root formula: `q = -0.5 * (b + math.copysign(sd, b))`, `r1 = q / a`, `r2 = c / q` when `b != 0.0`.

### `[P2-2]` `ivn/zygomatic_anchorage_qc.py:1167-1171, 1191-1199, 1234-1235, 1435` & `slicer/ImplantVN/ImplantVNLib/logic/zygomatic_anchorage_step.py:224-225` — Uncaught `ZeroDivisionError` on Valid Subnormal / `1e-200` `drill_tip_overextend_mm` or `length_mm`
- **Mechanism:** `ZygomaticImplantSpec` accepts any finite `length_mm > 0` and `drill_tip_overextend_mm >= 0`, but `seg_l2 = dr * dr + length_mm * length_mm` underflows to `0.0` at `<= 1e-154`, crashing with uncaught `ZeroDivisionError` (and NumPy divide-by-zero/overflow/invalid `RuntimeWarning`s).
- **Exact Repros:**
  - `ZygomaticImplantSpec("T1", (0,0,0), (0,0,1), 35.0, 4.2, 3.6, 1e-200)` (or `1e-320`) passed to `evaluate_zygomatic_anchorage_qc(..., orbital_floor_...)` -> uncaught **`ZeroDivisionError: division by zero`**.
  - `ZygomaticImplantSpec("T1", (0,0,0), (0,0,1), 1e-200, 1e-200, 1e-200, 0.0)` -> uncaught **`ZeroDivisionError: division by zero`**.
  - `_project_frustum_mirror(np.array([5., 0., 0.]), np.array([0., 0., 1.]), 1e-200, 1.8, 1.8)` -> uncaught **`ZeroDivisionError: division by zero`**.
- **Fix:** Scale-guard `(dr, length_mm)` via `scale = max(abs(dr), length_mm)` in `_frustum_sd_points`, `_frustum_sd_single`, `_project_point_onto_frustum`, and `_project_frustum_mirror` (and/or enforce a clean domain minimum on `length_mm` / diameters / nonzero `drill_tip_overextend_mm` raising `ZygomaticAnchorageError`).

### `[P2-3]` `ivn/zygomatic_anchorage_qc.py:385-427, 463-471, 774-782` & `slicer/ImplantVN/ImplantVNLib/logic/zygomatic_anchorage_step.py:676-712, 792-806` — Forged Impossible Metric Invariants & Boundary-Slacked Pairwise Forgery Accepted as `PASS`
- **Exact Repros (all accepted as `status="PASS"` by BOTH `ZygomaticAnchorageQC.validate()` and `zygomatic_anchorage_diagnostics()`):**
  1. `has_bone_intersection=True` with `axis_bone_engagement_mm=0.0, apical_bone_engagement_mm=0.0` (impossible: core sets `has_bone=False` when `axis_intervals` is empty) -> forges `PASS` under `min_apical_bone_engagement_mm=0.0`.
  2. `length_mm=38.0, drill_tip_overextend_mm=0.0, axis_bone_engagement_mm=38.0, apical_bone_engagement_mm=38.0, apical_cortex_protrusion_mm=38.0` (`axis_eng + protrusion = 76.0 > length + over = 38.0`, geometrically impossible since `b_exit >= axis_eng`) -> accepted as `PASS`.
  3. `apical_bone_engagement_mm = 18.0 + 5e-10 > axis_bone_engagement_mm = 18.0` accepted (`+ 1e-9` slack despite core clamping `min(apical_eng, axis_eng)`).
  4. `orbital_floor_clearance_mm = 5e-13 <= _CONTACT_TOL_MM (1e-12)` with `orbital_floor_collision = False` accepted as `PASS` under `min_orbital_floor_clearance_mm=0.0` (`L411`/`step:L693` only reject `== 0.0`; same for `neurovascular` and `pairwise`).
  5. Two parallel implants with true `exp_clr = 3.0 - 5e-9` (`FAIL` against `thr = 3.0`, `_boundary_tol(3.0) = 3e-9`) can be forged to `p_clr = 3.0 - 2.5e-9` (within `rel_tol=1e-9` of `exp_clr`) and accepted as **`PASS`** because `L779` & `step:L803` threshold-check caller-supplied `p_clr` instead of recomputed `exp_clr`.
- **Fix:** Enforce `has_bone => axis_eng > 0.0`, `axis_eng + protrusion <= length + over + 1e-9`, strict `apical_eng <= axis_eng <= length`, `col <=> clr == 0.0` with `not col => clr > _CONTACT_TOL_MM`, and evaluate `INTER_ZYGOMATIC_COLLISION` directly against recomputed `exp_clr`/`exp_col`.

### `[P3-1]` `ivn/zygomatic_anchorage_qc.py:2289-2290` — `implants` Sequence Parameter Accepts `EvilList` / `EvilTuple` / `UserList`
- `evaluate_zygomatic_anchorage_qc` uses `isinstance(implants, AbcSequence)` instead of `type(implants) in (list, tuple)`, unlike `_coerce_vec3` / `_coerce_mesh_arrays` / `_parse_ridge_crest_reference`. Low risk (copied into plain `list`/`tuple` and each element strictly checked), but inconsistent with exact-container hardening. **Fix:** Require `type(implants) in (list, tuple)`.

### `[P3-2]` `slicer/ImplantVN/ImplantVNLib/logic/zygomatic_anchorage_step.py:871-908` — Emitted Diagnostics JSON Fails Direct `ivn.phi_f06_guard.validate_clean_nested_payload(diag)`
- The wrapper masks `"cortex"` -> `"wall"` in a temporary projection (`_project_for_nested_guard`) before calling `_validate_clean_nested_payload`, so caller strings stay unmasked, but any downstream caller validating the returned `diag` dict directly with `ivn.phi_f06_guard.validate_clean_nested_payload(diag)` fails with `PhiF06GuardError: F06_DENSITY_CLAIM_DETECTED` on the 3 schema keys containing `cortex` and `EXCESSIVE_APICAL_CORTEX_PROTRUSION`. Document/coordinate with `ivn.phi_f06_guard` if downstream nested-payload gating is expected.

### `[P3-3]` `ivn/zygomatic_anchorage_qc.py:2150-2152` — `engaged_exits` Uses `a < t_tip` Instead of `a < L`, Allowing Drill-Tip Hit on a Distal Bone to Mask Cortical Exit Protrusion
- When an implant body `[0, 25]` engages bone block 1 `[10, 26]` and a `10 mm` drill overextension crosses a `7 mm` air gap `[26, 33]` into a separate distal bone block 2 `[33, 40]`, `engaged_exits = [b for a, b in line_intervals if b > 0.0 and a < t_tip]` picks `b_exit = 40`, reporting `apical_cortex_protrusion_mm = 0.0` (`PASS`) instead of `9.0 mm` (`35 - 26`). **Fix:** Filter `engaged_exits` by `a < L` (engaged implant body intervals) so distal drill-tip bone hits do not mask exit-cortex protrusion.

---

## 4. Verdict

**`VERDICT: FAIL`** (`P0: 0 | P1: 3 | P2: 3 | P3: 3`). Do **not** merge `V2-136` (`34eaf1b`) until **P1-1**, **P1-2**, and **P1-3** are remediated and re-audited (remediating **P2-1..P2-3** and **P3-1..P3-3** in the same pass is strongly recommended).
