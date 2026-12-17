VERDICT: FAIL
Audited Commit SHA: 8ee7dd71 (`8ee7dd7107de7b75081d414370aac52ff98e300e`, branch `team/AUDIT-V2163` / `V2-163`)
Main Base SHA: 98bf9230 (`98bf92305b116069ba3393cae6cd15fbc82a53c7`, `merge-base: 34ed38875ab3dada90ee68eaa36bb67b52f91376`)
Finding Counts: P0: 0 | P1: 2 | P2: 3 | P3: 3

# Independent Adversarial Audit — `AUDIT-V2163` (`V2-163` Provisional All-on-X Pick-up Cylinder QC)

## 1. Scope, Static Gates & Dual-Runtime Baseline
- **Diff Scope (`git diff --stat main...HEAD`):** Exact 4 NEW files (`ivn/provisional_pickup_qc.py` +933, `slicer/ImplantVN/ImplantVNLib/logic/provisional_pickup_step.py` +640, `tests/test_v2_163_provisional_pickup_cylinder_qc.py` +891, `outputs/agent_mailbox/to_claude/V2-163_DONE.md` +13); `0` existing-file edits, `0` `tests/contracts/` edits, `0` legacy ortho branding, `0` duplicated regexes (direct module-load-bound `ivn.phi_f06_guard` reuse), `0` hardcoded clinical thresholds.
- **Static Gates & Live-Main Merge-Tree (ALL PASS):**
  - `git merge-tree --write-tree main HEAD`: CLEAN (`cb21fa53c50e110c2ea228fbf472ffa7eebf5e6e`, `0` conflicts against `main @ 98bf9230`).
  - `git diff --check main...HEAD`: CLEAN (`0` whitespace issues).
  - `AST_39_OK 3` (all 3 `.py` files parse under `feature_version=(3, 9)`).
  - `scripts/check_portability.py ivn slicer scripts`: `OK: 0 portability violations found.`
  - `scripts/check_windows_readiness.py ivn slicer scripts`: `276 files, 0 findings (advisory)`.
  - `scripts/check_wp_gate.py --wp V2-163 --base main`: `OK: WP V2-163 passed anti-shortcut & anti-overfit gate.`
- **Dual-Runtime Verification (all runs wrapped via `resource_guard.py --kind python --wait --`; `ivn.__file__` and `ImplantVNLib.__file__` verified strictly inside `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2163`; no Slicer GUI launched):**
  - **`.venv` (`Python 3.14.6` / `NumPy 2.5.5`):** `pytest -q -n 2 -p no:cacheprovider -rs tests/test_v2_163_provisional_pickup_cylinder_qc.py` -> **`15 passed in 9.18s`** (`0` failed, `0` skipped).
  - **Headless `PythonSlicer` (`3.9.10` / `NumPy 1.26.4`) & `.venv 3.14.6` independent probes:**
    - Opposing plane rim-clearance matches dense 3D cylinder point cloud (`720 x 41`) to `8.88e-16 mm` across `0..180 deg`; `32x SE(3) 1000 mm` exact 6-way boundary (incl. `labial_emergence_margin_deg`) `0/32` flips (`max_drift=1.48e-13 / 1.47e-13`).
    - All 18 hostile container/scalar/dtype inputs (`bool`, `np.bool_`, `NaN`, `±Inf`, `±10**400`, `EvilArray`, 0D/2D/complex/object/structured arrays, `Decimal`, `Fraction`, `memoryview`), inner-dataclass tampering, governance-flag tampering, reversed `failure_reasons`, and class `@property` shadowing blocked fail-closed.
    - All 60 hostile PHI/DICOM/F06/Vietnamese/homoglyph/combining-mark payloads blocked with **`0` echo** across `str(exc)`, `exc.__cause__`, and `exc.__context__` in BOTH core and step; all 9 clean ASCII/Vietnamese IDs accepted.
    - Live demo bundles (`IMPLANTVN_DEMO_BUNDLE_DIR=.../outputs/demo_bundles`): `real_lower` (`mandible`, `234,459` verts, `PASS`, `opp=3.7215`, `wall=1.6934`, `inter=7.4000`, `SE(3) 1000mm drift=3.55e-14 / 1.24e-14`) & `real_upper` (`maxilla`, `146,269` verts, `PASS`, `opp=3.7215`, `wall=1.6934`, `inter=7.4000`, `SE(3) 1000mm drift=2.75e-14 / 3.38e-14`); `ReviewGraph` `100%` immutable; `json.dumps(..., allow_nan=False)` OK.

---

## 2. Blocking Findings (`0 P0`, `2 P1`)

### `P1-1` — Apically-Directed / Inverted / Horizontal Pick-Up Cylinders (`dot(u_axis, u_occ) <= 0`) Silently Return `PASS` (3-Way Clinical Safety Bypass)
- **Locations:**
  - `ivn/provisional_pickup_qc.py:598-662` (`_compute_pickup_metrics`)
  - `slicer/ImplantVN/ImplantVNLib/logic/provisional_pickup_step.py:321-370` (`_verify_and_serialize_qc`)
- **Root Cause:** Neither core nor step verifies that `axis_apical_to_coronal_lps` emerges coronally toward the occlusal plane (`dot(u_axis, u_occ) > 0`). When a caller passes a coronal-to-apical axis sign (e.g., forgetting to negate `+Z` on a maxillary arch or forwarding a coronal-to-apical implant axis) or a `90°` horizontal axis, `opp_clr = min(top_center_clr, base_center_clr) - r * sin_tilt` drops the coronal tip entirely (`trimmed_height_mm` is ignored!), labial alignment flips sign from `+` to `-`, and coronally-converging colliding cylinders diverge apically — turning simultaneous **3-way clinical failures** into a silent **`PASS`**.
- **Deterministic Repro (verified identical on `.venv 3.14.6` & `PythonSlicer 3.9.10`):**
  1. **Inverted 20 mm cylinder in 9 mm space (mandible & maxilla):**
     ```python
     c = PickupCylinderSpec("INV-180", (0, 0, 0), (0, 0, -1), 1.8, 20.0, 3, (0, -1, 0))
     qc = evaluate_provisional_pickup_qc([c], envelope=ConversionProsthesisEnvelopeSpec((0,0,9),(0,0,1),4.5,15.0),
                                         thresholds=ProvisionalPickupThresholds(4.0,2,2.0,1.5,2.0,0.35))
     # Observed: status="PASS", failure_reasons=(), min_opposing_clearance_mm=9.000 (trimmed_height_mm=20.0 ignored!)
     # Same silent PASS (opp=9.000) for maxillary plane z=-9, occ=(0,0,-1) with forgotten axis=(0,0,+1),
     # and for 90-deg horizontal axis=(1,0,0), H=20.0 (status="PASS", opp=7.200)!
     ```
  2. **Simultaneous 3-way clinical failure silently flipped to `PASS` on sign inversion:**
     ```python
     # True coronal pair: bases (-3.5,0,0) & (+3.5,0,0), axes (±0.4, -0.573576, +0.71485), r=1.8, H=10.0, plane z=9.0, hw=12.0:
     # -> FAIL ('OPPOSING_OCCLUSAL_INTERFERENCE', 'INTER_CYLINDER_COLLISION_OR_CROWDING', 'LABIAL_ESTHETIC_EMERGENCE_VIOLATION')
     #    opp=+0.593 mm, inter=-3.600 mm (collision!), lab_cos=+0.574
     # Negated (coronal-to-apical) axes (∓0.4, +0.573576, -0.71485):
     # -> Observed: status="PASS", failure_reasons=(), opp=+7.741 mm, inter=+3.400 mm, lab_cos=-0.574!
     ```
- **Required Fix:** Fail closed whenever `_dot3(u_axis, u_occ) <= 1e-6` (either raise `ProvisionalPickupQCError("axis_apical_to_coronal_lps: MUST_POINT_CORONALLY")` in both core and step, or add a dedicated closed failure reason so non-coronal/inverted cylinders can never return `PASS`; update `test_tilted_cylinder_rim_poking_into_opposing_occlusion_fails_even_when_center_clears` accordingly).

### `P1-2` — `_segment_to_segment_distance_3d` / `_seg_seg_dist3` Catastrophic Cancellation in `b*f - c*e` & `a*f - b*c` Causes Physically Intersecting Cylinders to `FALSE PASS` (`+0.622 mm` vs `-0.500 mm`) & `1e-5 mm` Clinical `SE(3)` Drift
- **Locations:**
  - `ivn/provisional_pickup_qc.py:311-328` (specifically lines `317-318`)
  - `slicer/ImplantVN/ImplantVNLib/logic/provisional_pickup_step.py:195-211` (specifically lines `201-202`)
- **Root Cause:** Although `denom = _dot3(cx, cx)` avoids denominator cancellation, lines `317-318` (`201-202` in step) still evaluate `s = (b * f - c * e) / denom` and `t = (a * f - b * c) / denom`, which suffer `O(1/theta^2)` catastrophic cancellation for near-parallel cylinders (contradicting the docstring claim at `ivn/provisional_pickup_qc.py:288`: `"zero catastrophic cancellation for near-parallel cylinders"`). Any `O(eps/theta^2)` error in `s - t` multiplies by segment length `L`, causing large distance overestimation (missed interior collisions) and breaking `SE(3) 1000 mm` invariance.
- **Deterministic Repro (verified identical on `.venv 3.14.6` & `PythonSlicer 3.9.10`):**
  1. **Physically intersecting cylinders within `_MAX_LENGTH_MM = 1e6` return `FALSE PASS`:**
     ```python
     th, L = 1e-5, 1e6
     u1, u2 = (0.0, 0.0, 1.0), (math.sin(th), 0.0, math.cos(th))
     c1 = PickupCylinderSpec("C1", (0.0, 0.0, -0.8*L), u1, 0.25, L, 3, (0.0, -1.0, 0.0))
     c2 = PickupCylinderSpec("C2", (-0.2*L*u2[0], 0.0, -0.2*L*u2[2]), u2, 0.25, L, 3, (0.0, -1.0, 0.0))
     # Exact centerline intersection at s=0.8, t=0.2 -> both pass through (0, 0, 0), true clearance = -0.500 mm (COLLISION!)
     env = ConversionProsthesisEnvelopeSpec((0.0, 0.0, 1e6), (0.0, 0.0, 1.0), 100.0, 15.0)
     thr = ProvisionalPickupThresholds(4.0, 2, 2.0, 1.5, 0.5, 0.35)
     qc = evaluate_provisional_pickup_qc([c1, c2], envelope=env, thresholds=thr)
     # Observed: status="PASS", failure_reasons=(), min_inter_cylinder_clearance_mm=+0.621792 mm (error=+1.1218 mm!)
     ```
  2. **Clinical height (`L = 5.5 mm`, `th = 1e-5 rad`) `SE(3) 1000 mm` error breaks `< 1e-11` claim by `10^6x`:**
     - Same `s=0.8, t=0.2` geometry at `L=5.5 mm, r=1.8 mm` yields `id_err = 3.470e-6 mm` and `16x SE(3) 1000 mm` max error **`1.030e-5 mm`** (and at `L=100 mm, gap=5.6 mm, th=1e-5`, `SE(3) 1000 mm` drift `3.43e-9 mm > _btol(2.0) = 2e-9 mm`).
- **Required Fix (Lagrange triple-product identity in BOTH core and step):** Replace lines `314-318` (and step `198-202`) with:
  ```python
  s = _dot3(cx, _cross3(d2, r)) / denom
  t = _dot3(cx, _cross3(d1, r)) / denom
  ```
  Verified across both runtimes: drops `L=1e6, th=1e-5` from `+0.6218 mm PASS` to exact `-0.500000 mm FAIL`, and drops clinical `L=5.5 mm, th=1e-5` error from `3.47e-6 / 1.03e-5 mm` to `6.66e-16 / 3.88e-11 mm`.

---

## 3. Non-Blocking Findings (`3 P2`, `3 P3`)

- **`P2-1` (`slicer/ImplantVN/ImplantVNLib/logic/provisional_pickup_step.py:57-58, 635`) — `max_nodes=10_000` crashes well below declared `_MAX_CASES=32` x `_MAX_CYLINDERS=64`:**
  - Each serialized cylinder occupies 21 JSON nodes (~`38 + 21*n_cyl` per case; max `32 x 64 = 2048` cylinders = `~44,254` nodes).
  - Repro (both runtimes): `(8 cases x 64 cyls = 512 cyls)` and `(32 cases x 15 cyls = 480 cyls)` crash with `ProvisionalPickupStepError: payload: MAX_NODES_EXCEEDED` (< 25% of declared capacity).
  - **Fix:** Raise `max_nodes` at line `635` to `60_000` (or derive dynamically from `_MAX_CASES * _MAX_CYLINDERS`).
- **`P2-2` (`ivn/provisional_pickup_qc.py:106`, `slicer/ImplantVN/ImplantVNLib/logic/provisional_pickup_step.py:74, 635`) — Core-vs-step identifier parity mismatch (`allow_iso_utc=False` vs `True`):**
  - Core `_clean_id` calls `validate_clean_identifier(..., allow_iso_utc=False)`, while step line `635` calls `_VALIDATE_CLEAN_NESTED(payload, max_depth=32, max_nodes=10_000)` which defaults to `allow_iso_utc=True`.
  - Repro (both runtimes): `case_id="2026-01-01T00:00:00+07:00"`, `case_id="2026-02-30T00:00:00Z"`, and `site_id="2026-01-01T00:00:00+07:00"` are **accepted** by `evaluate_provisional_pickup_qc` (and `qc.validate()`), then **rejected** by `provisional_pickup_diagnostics(qc)` with `INVALID_ISO_UTC_TIMESTAMP`.
  - **Fix:** Pass `allow_iso_utc=False, allow_dicom_geometry_keys=False` in `_VALIDATE_CLEAN_NESTED` (matching `guide_shrinkage_step.py:660-664`) or align `_clean_id` consistently across both modules.
- **`P2-3` (`ivn/provisional_pickup_qc.py:603-616, 646-661`, `slicer/ImplantVN/ImplantVNLib/logic/provisional_pickup_step.py:338-351, 364-370`) — Non-orthogonal `labial_dir_lps` decouples Check #4 (`u_labial_perp`) from Check #6 (raw `u_labial`):**
  - Repro (both runtimes): A `45°` labially-flared cylinder (`axis=(0, -0.7071, +0.7071)`) paired with an apically-slanted `labial_dir_lps=(0, -0.5, -0.866)` (whose horizontal projection `u_labial_perp` is still `(0, -1, 0)`) evaluates `lab_cos=-0.2588, lab_angle_deg=105.0°` and returns `status="PASS"` despite `max_labial_flare_component_cos=0.35`.
  - **Fix:** Either evaluate Check #6 against `u_labial_perp` (consistent horizontal labial flare) or explicitly constrain/document `labial_dir_lps` orthogonality to `occlusal_up_normal_lps`.
- **`P3-1` (`slicer/ImplantVN/ImplantVNLib/logic/provisional_pickup_step.py:561, 587-589`) — Multi-case `blocking_reasons` ordering depends on input case permutation:** `[qc_lab, qc_short]` yields `['LABIAL_ESTHETIC_EMERGENCE_VIOLATION', 'CYLINDER_RETENTION_HEIGHT_TOO_SHORT']` while `[qc_short, qc_lab]` reverses it; sort by `PROVISIONAL_PICKUP_FAILURE_REASONS` canonical order.
- **`P3-2` (`ivn/provisional_pickup_qc.py:1-22, 749-752`, `slicer/ImplantVN/ImplantVNLib/logic/provisional_pickup_step.py:1-9, 608-632`) — No explicit `RESEARCH ONLY` / `not_for_clinical_use` banner/flag:** Governance flags (`evidence_tier="ESTIMATED"`, `review_mode="draft_ai"`, `requires_doctor_confirmation=True`, `approval="not_approved"`, `phi_free=True`) match `occlusal_clearance_*`, but adding `not_for_clinical_use: True` / `RESEARCH ONLY` docstring would align with `guide_shrinkage_*` and `mucosa_guide_*`.
- **`P3-3` (`ivn/provisional_pickup_qc.py:77-91, 177-179, 636-641`, `slicer/ImplantVN/ImplantVNLib/logic/provisional_pickup_step.py:362, 545`) — Minor model & type-hygiene notes:** (a) Check #4 formula (`half_width - r - h*|dot(u_axis, u_labial_perp)|`) omits the `||u_axis x u_labial_perp||` rim-tilt factor (conservative underestimate by `r*(1 - cos tilt)`: `0.268 mm` at `30°` with `r=2.0`, turning exact `1.768 mm >= 1.6 mm` into `1.500 mm FAIL`; inline comment calls it `"Exact"`); (b) Check #5 capsule bound (`seg_dist - r_i - r_j`) is conservative by `0.24 mm` on `30°`-vs-vertical flat-capped cylinders; (c) on LP64, `np.longlong` passes `_coerce_vec3:177` (`np.issubdtype(..., np.integer)`) then fails `_CONCRETE_NP_INTS:129`; (d) `provisional_pickup_step.py:545` uses `isinstance(review_graph, _ReviewGraphCls)` (allows subclasses; zero mutation/PHI impact since untouched).

---

## 4. Verdict
**`VERDICT: FAIL`** (`P0: 0 | P1: 2 | P2: 3 | P3: 3`). Do **NOT** merge `V2-163` (`8ee7dd71`) until **`P1-1`** (non-coronal/inverted cylinder 3-way safety bypass) and **`P1-2`** (`_segment_to_segment_distance_3d` / `_seg_seg_dist3` numerator cancellation causing `FALSE PASS` on intersecting cylinders and `1e-5 mm` clinical `SE(3)` drift) are closed in both `ivn/provisional_pickup_qc.py` and `slicer/ImplantVN/ImplantVNLib/logic/provisional_pickup_step.py` with regression tests. *Verification level: headless dual-runtime (`.venv 3.14.6` + `PythonSlicer 3.9.10`) + live `real_lower`/`real_upper` bundles; no Slicer GUI, Windows, printer calibration, or clinical validation.*
