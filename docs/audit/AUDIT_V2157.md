# AUDIT-V2157 — Independent Adversarial Clinical Audit (`V2-157`)

- **VERDICT:** `FAIL`
- **Audited Commit SHA:** `b8c31ada` (`team/AUDIT-V2157` / `V2-157` Panoramic / Cross-Sectional CPR Curvature Caustic Fold-Over & Oblique Ridge-Width Projection Distortion QC)
- **Main Base SHA:** `f3cdd988`
- **Auditor:** `Neon Extra` (Independent Adversarial Clinical Auditor)
- **Finding Counts:** `P0: 0 | P1: 3 | P2: 5 | P3: 2`
- **Blocking Gate:** **FAIL** (`P1 == 3 > 0`; merge blocked until `P1-1`, `P1-2`, and `P1-3` are closed with regression tests).

---

## Verification Environment & Static Gates (Read-Only Sandbox Inside `cwd`)

- **Runtime:** Python `3.14` inside sandbox (`cwd=/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2157`; external `.git`, `PythonSlicer`, and real demo bundles blocked by CLI sandbox as expected).
- **Existing Test Suite (`not real_lower`, in-memory `pydicom` stub):**
  - `PYTHONPATH=".:slicer/ImplantVN" python3 -m pytest -q -p no:cacheprovider -k "not real_lower" tests/test_v2_157_cpr_curvature_and_obliquity_distortion_qc.py` -> **`12 passed, 1 deselected in 0.34s`**.
- **Static Gates (ALL PASS):**
  - `python3 scripts/check_portability.py ivn slicer scripts` -> **`OK: 0 portability violations found.`**
  - `python3 scripts/check_windows_readiness.py ivn slicer scripts` -> **`Windows readiness: 276 files, 0 findings (advisory)`**
  - Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))`) -> **`AST_39_OK`** on all 3 Python files ([cpr_distortion_qc.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2157/ivn/cpr_distortion_qc.py), [cpr_distortion_step.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2157/slicer/ImplantVN/ImplantVNLib/logic/cpr_distortion_step.py), [test_v2_157_cpr_curvature_and_obliquity_distortion_qc.py](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2157/tests/test_v2_157_cpr_curvature_and_obliquity_distortion_qc.py)).
  - Legacy ortho branding scan across all 4 `V2-157` files -> **`0` hits**.
  - Production `re` import scan -> **`0` imports** (canonical `ivn.phi_f06_guard` reuse).
  - Unpatched invariants verified PASS: zero hardcoded clinical defaults; `EvilStr`/`EvilTuple`/`EvilList`/`EvilArray`/`EvilFloat`/`EvilInt`/`bool`/`np.bool_`/`NaN`/`Inf`/`10**400` rejection; dataclass subclass & `@property` shadowing rejection (subclass and class-level); NFC/NFD/NFKC duplicate ID rejection; zero-echo on 19/21 PHI/DICOM/F06/homoglyph payloads & clean Vietnamese PASS (`"Hàm dưới: răng 46"`, NFD form, `"Cung hàm trên: răng 16-26"`, etc.); `ReviewGraph` read-only immutability; 3D helix 2D self-intersection detection; `per_site` permutation invariance; `50/50` random engine-vs-step parity; `0/32` `SE(3) 1000 mm` status flips across all 7 simultaneous exact boundaries; `0/2000` integer-grid segment-intersection mismatches vs exact `Fraction` oracle.

---

## Blocking Findings (`P1: 3`)

### `P1-1` — Acute-Angle Hairpin (`90° < kink < 180°`) Menger Circumradius Diverges to `+∞` (`1.76×10⁶ mm`), Suppressing `CAUSTIC_SLICE_FOLDOVER_RISK`, Plus 90° Hairpin Bisector Flip
- **Files:**
  - [ivn/cpr_distortion_qc.py:555-575](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2157/ivn/cpr_distortion_qc.py#L555-L575) & [ivn/cpr_distortion_qc.py:649-657](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2157/ivn/cpr_distortion_qc.py#L649-L657)
  - [slicer/ImplantVN/ImplantVNLib/logic/cpr_distortion_step.py:407-427](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2157/slicer/ImplantVN/ImplantVNLib/logic/cpr_distortion_step.py#L407-L427) & [slicer/ImplantVN/ImplantVNLib/logic/cpr_distortion_step.py:488-496](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2157/slicer/ImplantVN/ImplantVNLib/logic/cpr_distortion_step.py#L488-L496)
- **Root Cause:**
  Discrete Menger circumradius `radius_i = chord / (2.0 * cross_uv)` is applied unconditionally whenever `dot_uv > _FOLDBACK_DOT_LIMIT` (`-1.0 + 1e-12`) and `cross_uv > 1e-12`. For adjacent segment lengths $L_1, L_2$ and turning angle $\alpha \in (0, \pi)$:
  $$R_{\text{Menger}}(\alpha) = \frac{\sqrt{L_1^2 + L_2^2 + 2 L_1 L_2 \cos\alpha}}{2 \sin\alpha}$$
  Differentiating w.r.t. $\cos\alpha$ shows a minimum at $\alpha^* = \arccos(-L_{\min}/L_{\max}) \in (90^\circ, 180^\circ)$; for every sharper bend $\alpha > \alpha^*$, **$R_{\text{Menger}}(\alpha)$ strictly increases toward $+\infty$ as $\alpha \to 180^\circ$** whenever $L_1 \ne L_2$ (and stays $\ge L/2$ when $L_1 = L_2$), because the circumcircle passes through the major arc $> 180^\circ$. Consequently, catastrophic hairpin fold-backs (`150°..179.9999°`) report enormous "safe" radii of curvature, **completely suppress `CAUSTIC_SLICE_FOLDOVER_RISK`**, suffer an infinite discontinuity at `_FOLDBACK_DOT_LIMIT` (`1.76×10⁶ mm` -> `0.0 mm`), and return **`status="PASS"`** whenever `max_arch_kink_angle_deg` permits $\alpha$. In addition, the vertex bisector `u_prev + u_next` at a `179.9°` hairpin rotates nearly **`90°` perpendicular to both arch segments** (`obliquity_deg = 89.95°` for a ridge parallel to both legs), then jumps discontinuously to `0.0°` at `180.0°`.
- **Deterministic Repro:**
  ```python
  import math
  from ivn.cpr_distortion_qc import CprArchCurveSpec, CprDistortionThresholds, evaluate_cpr_distortion_qc

  th = CprDistortionThresholds(1.25, 179.999999, 1.5, 15.0, 5.0, 2.0, 30.0)
  for beta in (1.41e-6, 1.42e-6, 1e-2, 0.5):  # kink = pi - beta
      a = math.pi - beta
      pts = ((-20.0, 0.0, 0.0), (0.0, 0.0, 0.0), (25.0 * math.cos(a), 25.0 * math.sin(a), 0.0))
      qc = evaluate_cpr_distortion_qc(CprArchCurveSpec("HP", pts, (0, 0, 1), 10.0, 1.0), thresholds=th)
      print(beta, qc.min_radius_of_curvature_mm, qc.caustic_safety_ratio, qc.status, qc.failure_reasons)
  ```
- **Observed Output:**
  - `beta = 1.41e-6 rad` (`179.9999192°`): `R_min = 0.000 mm`, `SI = True`, `status = FAIL`, `('ARCH_CURVE_SELF_INTERSECTS', 'CAUSTIC_SLICE_FOLDOVER_RISK')`
  - `beta = 1.42e-6 rad` (`179.9999186°`): **`R_min = 1,760,563.380 mm`, `ratio = 176,056.3`, `SI = False`, `status = PASS`, `()`**
  - `alpha = 179.9°`: **`R_min = 1,432.439 mm`, `ratio = 143.244`, `status = PASS`** (and even under default `max_arch_kink_angle_deg=25°`, `CAUSTIC_SLICE_FOLDOVER_RISK` is omitted; site parallel to legs gets `obliquity_deg = 89.950°`)
  - `alpha = 150.0°`: **`R_min = 12.609 mm`, `ratio = 1.261`, `status = PASS`**
  - Equal legs `L1 = L2 = 30.0 mm`, `alpha = 179.9999°`: **`R_min = 15.000 mm`, `ratio = 1.500`, `status = PASS`**
- **Recommended Fix:**
  For acute interior corners (`dot_uv <= 0.0`, $\alpha \ge 90^\circ$), cap effective local curvature radius by the inscribed tangent-fillet radius $R_{\text{fillet}} = \frac{\min(L_{i-1}, L_i)}{2 \tan(\alpha / 2)}$ (monotonically $\to 0$ as $\alpha \to 180^\circ$ with no discontinuity at `_FOLDBACK_DOT_LIMIT`), and evaluate `u_prev` and `u_next` separately instead of summing `u_prev + u_next` when `dot_uv <= 0.0`.

---

### `P1-2` — Non-Local CPR Slab Caustic Fold-Over Blind Spot: Opposing Arch Limbs (`4 mm` Gap, `16 mm` Physical Slab Overlap) & Near-Closing Loops (`355°`) Silently `PASS` All Default Thresholds
- **Files:**
  - [ivn/cpr_distortion_qc.py:551-594, 716-726](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2157/ivn/cpr_distortion_qc.py#L551-L594)
  - [slicer/ImplantVN/ImplantVNLib/logic/cpr_distortion_step.py:404-444, 552-562](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2157/slicer/ImplantVN/ImplantVNLib/logic/cpr_distortion_step.py#L404-L444)
- **Root Cause:**
  The engine checks only local 3-point Menger radius `R_min` and 0-width centerline segment intersections (`_segments_intersect_2d`). It never checks whether the actual CPR slab ribbon (`±half_slab_width_mm` along planar normals) self-intersects or overlaps across non-adjacent branches of a constricted/omega-shaped or near-closing arch.
- **Deterministic Repro:**
  ```python
  import math
  from ivn.cpr_distortion_qc import CprArchCurveSpec, CprDistortionThresholds, evaluate_cpr_distortion_qc
  from ImplantVNLib.logic.cpr_distortion_step import cpr_distortion_diagnostics

  def arc(cx, cy, r, a0, a1, n):
      return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
               cy + r * math.sin(math.radians(a0 + (a1 - a0) * i / n)), 0.0) for i in range(n)]

  pts = [(-2.0, y, 0.0) for y in (-20.0, -15.0, -10.0, -5.0)]
  pts += arc(-22.0, 0.0, 20.0, 0.0, 60.0, 4)
  pts += arc(0.0, 38.1051177665153, 24.0, 240.0, -60.0, 24)
  pts += arc(22.0, 0.0, 20.0, 120.0, 180.0, 4)
  pts += [(2.0, y, 0.0) for y in (0.0, -5.0, -10.0, -15.0, -20.0)]

  th = CprDistortionThresholds(1.25, 25.0, 1.5, 15.0, 5.0, 2.0, 30.0)  # 100% unmodified defaults
  qc = evaluate_cpr_distortion_qc(CprArchCurveSpec("OMEGA", tuple(pts), (0, 0, 1), 10.0, 1.0), thresholds=th)
  diag = cpr_distortion_diagnostics(qc, case_tag="OMEGA")
  print(qc.status, diag["status"], qc.min_radius_of_curvature_mm, qc.caustic_safety_ratio, qc.failure_reasons)
  ```
- **Observed Output:**
  - `OMEGA` (opposing posterior limbs at `x = -2 mm` and `x = +2 mm` — `4 mm` apart — with `half_slab_width_mm = 10.0 mm`, so normal slabs `[-12, +8]` and `[-8, +12]` overlap by **`16.0 mm` / 80% of slab width**): **`status = PASS`, `diag["status"] = PASS`, `R_min = 20.000 mm`, `ratio = 2.000`, `kink = 15.00°`, `seg_ratio = 1.045`, `len = 207.18 mm`, `SI = False`, `failure_reasons = ()`**.
  - Near-closing `355°` circle (`R = 20 mm`, `36` pts, `half_slab = 10 mm`, endpoint gap `1.74 mm` << `2 * half_slab = 20 mm`): **`status = PASS`, `SI = False`, `failure_reasons = ()`**.
- **Recommended Fix:**
  Add a non-local slab-collision check (`CAUSTIC_SLICE_FOLDOVER_RISK`): check intersection of normal-slice segments `q_i ± half_w * n_i` across non-adjacent vertices/segments (and/or minimum non-adjacent centerline clearance `< 2 * half_w` for pairs separated by sufficient arc length), reusing `_segments_intersect_2d`.

---

### `P1-3` — Monkeypatch Defense Bypass via Unpinned `math.*`, Unpinned Wrapper Internals, Unpinned `_btol`/`_fmatch`, and Unpinned `phi_f06_guard._validate_clean_identifier_impl` (Silent Forged `PASS` & PHI/F06 Leak)
- **Files:**
  - [ivn/cpr_distortion_qc.py:54-60, 767-789](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2157/ivn/cpr_distortion_qc.py#L767-L789)
  - [slicer/ImplantVN/ImplantVNLib/logic/cpr_distortion_step.py:50-74, 247-274](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2157/slicer/ImplantVN/ImplantVNLib/logic/cpr_distortion_step.py#L247-L274)
- **Root Cause:**
  Both modules claim to be `"monkeypatch-proof"` (`cpr_distortion_step.py:6, 864`, `V2-157_DONE.md:7`), yet leave four direct bypass surfaces unchecked:
  1. **Stdlib `math.*` is completely unpinned and unchecked in BOTH modules:** Because `_compute_cpr_metrics` and `_independent_recompute` both call live `math.atan2`, `math.cos`, `math.degrees`, `math.hypot`, `math.isfinite`, and `math.inf`, a single `math.*` monkeypatch defeats BOTH the engine AND the independent recomputation simultaneously.
  2. **`cpr_distortion_step._assert_not_monkeypatched()` never checks its own module helpers** (`_verify_single_qc`, `_independent_recompute`, `_inspect_review_graph_readonly`, `_guard_id`, `_norm_id_key`, `_btol`, `_fmatch`, `_assert_not_monkeypatched`).
  3. **`ivn/cpr_distortion_qc._assert_qc_module_integrity()` does not pin or check `_btol` or `_fmatch`** (nor the 5 dataclass types).
  4. **`ivn.phi_f06_guard._validate_clean_identifier_impl` is unpinned/unchecked:** `validate_clean_identifier` delegates to `_validate_clean_identifier_impl`, so patching the private helper leaves `validate_clean_identifier` identity intact and passes both integrity checks.
- **Deterministic Repro:**
  ```python
  import copy, math
  import ivn.cpr_distortion_qc as qc_mod, ivn.phi_f06_guard as phi_mod
  import ImplantVNLib.logic.cpr_distortion_step as step_mod
  from ivn.cpr_distortion_qc import CprArchCurveSpec, CprDistortionThresholds, CprSliceSiteCheckSpec, evaluate_cpr_distortion_qc
  from ImplantVNLib.logic.cpr_distortion_step import cpr_distortion_diagnostics

  th = CprDistortionThresholds(1.25, 25.0, 1.5, 15.0, 5.0, 2.0, 30.0)
  pts = tuple((20.0 * math.cos(math.radians(180 * i / 16)), 20.0 * math.sin(math.radians(180 * i / 16)), 0.0) for i in range(17))

  # (a) 90-deg oblique site -> forged PASS through BOTH engine and diagnostics via math.{atan2,cos}
  orig_atan2, orig_cos = math.atan2, math.cos
  try:
      math.atan2, math.cos = (lambda y, x: 0.0), (lambda x: 1.0)
      s90 = CprSliceSiteCheckSpec("S90", (0.0, 20.0, 0.0), (0.0, 1.0, 0.0), 6.0)
      q = evaluate_cpr_distortion_qc(CprArchCurveSpec("OBL90", pts, (0, 0, 1), 10.0, 1.0), site_checks=(s90,), thresholds=th)
      d = cpr_distortion_diagnostics(q, case_tag="FORGED_90")
      assert q.status == "PASS" and d["status"] == "PASS" and d["summary"]["max_slice_obliquity_deg"] == 0.0
  finally:
      math.atan2, math.cos = orig_atan2, orig_cos

  # (b) R=8mm hairpin caustic fold-over -> forged PASS (R_min=72.0 mm) via math.hypot
  orig_hypot = math.hypot
  try:
      math.hypot = lambda *a: 3.0 * orig_hypot(*a)
      hp = tuple((8.0 * math.cos(math.radians(240 * i / 24)), 8.0 * math.sin(math.radians(240 * i / 24)), 0.0) for i in range(25))
      q = evaluate_cpr_distortion_qc(CprArchCurveSpec("HP8", hp, (0, 0, 1), 10.0, 1.0), thresholds=CprDistortionThresholds(1.25, 25.0, 1.5, 15.0, 5.0, 2.0, 20.0))
      d = cpr_distortion_diagnostics(q, case_tag="FORGED_HP8")
      assert q.status == "PASS" and d["status"] == "PASS" and d["summary"]["min_radius_of_curvature_mm"] > 71.9
  finally:
      math.hypot = orig_hypot

  # (c) Full PHI/F06 leak via phi_f06_guard._validate_clean_identifier_impl
  orig_impl = phi_mod._validate_clean_identifier_impl
  try:
      phi_mod._validate_clean_identifier_impl = lambda v, **kw: v
      q = evaluate_cpr_distortion_qc(CprArchCurveSpec("PatientName=Nguyen_Van_A_850HU", pts, (0, 0, 1), 10.0, 1.0), thresholds=th, case_id="SSN_123-45-6789")
      d = cpr_distortion_diagnostics(q, case_tag="Misch_D2_0912345678")
      assert d["status"] == "PASS" and d["phi_free"] is True and d["case_tag"] == "Misch_D2_0912345678"
  finally:
      phi_mod._validate_clean_identifier_impl = orig_impl
  ```
- **Additional Verified Vectors:**
  - `math.isfinite = lambda x: True` admits `float("nan")` into `CprArchCurveSpec.half_slab_width_mm`.
  - `math.inf = -1.0` causes an unhandled `IndexError: list index out of range` at `ivn/cpr_distortion_qc.py:667` / `cpr_distortion_step.py:504`.
  - Patching `cpr_distortion_step._verify_single_qc` turns any failing hairpin QC into `status="PASS"` with zero detection.
  - Patching `ivn.cpr_distortion_qc._fmatch = lambda a, b: True` lets a forged `min_radius_of_curvature_mm = 9999.0` pass `qc.validate()`; patching `qc_mod._btol` (and `step_mod._btol`) turns a `45°` kink into `status="PASS"`.
- **Recommended Fix:**
  Bind and verify `math.isfinite`, `math.hypot`, `math.atan2`, `math.degrees`, `math.cos` (and use `float("inf")` instead of mutable `math.inf`), bind and verify `_btol`, `_fmatch`, and `cpr_distortion_step`'s own helpers via `sys.modules.get(__name__)`, and pin `getattr(_phi_guard_mod, "_validate_clean_identifier_impl", None)` alongside the public guard functions in both integrity checks.

---

## Non-Blocking Findings (`P2: 5`, `P3: 2`)

### `P2-1` — Engine-vs-Wrapper PHI/DICOM Allowlist Inconsistency (`"image_position_patient_mm"`, `"image_orientation_patient"`)
- **Files:** [ivn/cpr_distortion_qc.py:124-135](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2157/ivn/cpr_distortion_qc.py#L124-L135), [slicer/ImplantVN/ImplantVNLib/logic/cpr_distortion_step.py:118-129, 970-976](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2157/slicer/ImplantVN/ImplantVNLib/logic/cpr_distortion_step.py#L118-L129)
- **Details & Repro:** `phi_f06_guard.validate_clean_identifier` hardcodes `allow_dicom_geometry_keys=True`, so `CprArchCurveSpec("image_position_patient_mm", ...)` and `evaluate_cpr_distortion_qc(..., case_id="image_orientation_patient")` succeed and stamp `phi_free=True, status="PASS"` despite containing `"patient"`. Passing the resulting valid `CprDistortionQC` into `cpr_distortion_diagnostics()` then crashes at line 970 (`allow_dicom_geometry_keys=False`) with `CprDistortionStepError: payload[val#9][0][val#1]: PHI_MARKER_DETECTED`.
- **Fix:** Reject `value in DICOM_GEOMETRY_ALLOWLIST_KEYS` inside `_guard_id` in both modules so engine and wrapper enforce identical identifier rules.

### `P2-2` — `validate_clean_nested_payload(max_nodes=10_000)` Rejects Valid Batches Within Declared `_MAX_BATCH_SIZE=64` × `_MAX_SITE_CHECKS=512` Limits
- **Files:** [slicer/ImplantVN/ImplantVNLib/logic/cpr_distortion_step.py:85-87, 970-974](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2157/slicer/ImplantVN/ImplantVNLib/logic/cpr_distortion_step.py#L970-L974)
- **Details & Repro:** Each site entry adds 8 payload nodes, so `3 curves × 512 sites` (4.7% of `_MAX_BATCH_SIZE`) and `64 curves × 20 sites` (3.9% of `_MAX_SITE_CHECKS`) both fail closed with `CprDistortionStepError: payload: MAX_NODES_EXCEEDED`.
- **Fix:** Pass an explicit `max_nodes` budget aligned with the declared batch/site bounds (or enforce an explicit total-site cap across the batch).

### `P2-3` — `_segments_intersect_2d` Catastrophic Cancellation False Negatives (`exact=True, got=False`) at High Aspect Ratios (`l2 / l1 >= 1e5`)
- **Files:** [ivn/cpr_distortion_qc.py:306-312](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2157/ivn/cpr_distortion_qc.py#L306-L312), [slicer/ImplantVN/ImplantVNLib/logic/cpr_distortion_step.py:227-233](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2157/slicer/ImplantVN/ImplantVNLib/logic/cpr_distortion_step.py#L227-L233)
- **Details & Repro:** When `abs(denom_unit) > 1e-12` and `|q| / l1 >> 1`, `(qx / l1) * u2y - (qy / l1) * u2x` suffers catastrophic cancellation, producing `50` false negatives vs an exact `Fraction` oracle (e.g., `_segments_intersect_2d((0.0, 0.0), (1e-10, 0.0), (-500.0, 5.5e-10), (500.0, -5.5e-10))` computes `t = -8.074e-4` and returns `False` despite exact intersection at `(0, 0)`; reproduces up to `l1 = 0.01 mm, l2 = 1000 mm, ang = 1e-11`; `0` false negatives on normal clinical `0.1..50 mm` lengths).
- **Fix:** Fall back to exact `fractions.Fraction` 2D orientation predicates when `abs(denom_unit) < 1e-6` or `max(l1, l2) / min(l1, l2) > 1e3`.

### `P2-4` — `slice_thickness_mm` Is Dead Metadata Unused in Any Geometric or QC Check
- **Files:** [ivn/cpr_distortion_qc.py:364, 374-378, 502-764](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2157/ivn/cpr_distortion_qc.py#L364-L384), [slicer/ImplantVN/ImplantVNLib/logic/cpr_distortion_step.py:636-638, 849](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2157/slicer/ImplantVN/ImplantVNLib/logic/cpr_distortion_step.py#L636-L638)
- **Details & Repro:** `CprArchCurveSpec("THICK_500MM", circ(20, 17), (0, 0, 1), half_slab_width_mm=10.0, slice_thickness_mm=500.0)` returns `status="PASS", failure_reasons=()` despite a `500 mm` slice thickness (25× `R_min`).
- **Fix:** Either incorporate `slice_thickness_mm` into an explicit geometric partial-volume/curvature check or explicitly document it as informational metadata in API docstrings and JSON output.

### `P2-5` — `SE(3) 1000 mm` Tie & Short-Collinear Boundary Drift
- **Files:** [ivn/cpr_distortion_qc.py:570, 679](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2157/ivn/cpr_distortion_qc.py#L570), [slicer/ImplantVN/ImplantVNLib/logic/cpr_distortion_step.py:422, 516](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2157/slicer/ImplantVN/ImplantVNLib/logic/cpr_distortion_step.py#L422)
- **Details & Repro:**
  1. On a symmetric lingual site `(0.0, 15.0, 0.0)` with tangent `(-1.0, 0.0, 0.0)` equidistant from segments `7` & `8` of `circ(20, 17)`, `if theta_cand > chosen_theta:` flips `closest_segment_index` across `{7, 8}` over 32 `SE(3) 1000 mm` poses (`obliquity_deg` span `1.68e-12`, 0 status flips). Fix: require `theta_cand > chosen_theta + 1e-12` to keep the lowest canonical segment index on ties.
  2. On a straight collinear arch with short segments (`seg_len = 0.1 mm`), `SE(3) 1000 mm` coordinate roundoff lifts `cross_uv` above `_COLLINEAR_CROSS_EPS = 1e-12`, flipping `min_radius_of_curvature_mm` from `None` to `6.20e10 mm` on `3/16` poses (`14/16` at `0.01 mm`; `0/16` for `>= 1.0 mm`; 0 status flips).
  3. *(Advisory note)* Near singular obliquity (`89.0°..89.99°`), absolute `SE(3) 1000 mm` exaggeration drift reaches `2.19e-9..2.19e-5` due to `sec(theta) * tan(theta)` conditioning, while relative drift stays `<= 3.82e-11` with `0` status flips.

### `P3-1` — Extreme-Scale Intermediate Overflows (`pts ~ 1e307` Centroid Sum & `half_slab_width_mm = 1e-320`)
- **Files:** [ivn/cpr_distortion_qc.py:517-519, 593](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2157/ivn/cpr_distortion_qc.py#L517-L519), [slicer/ImplantVN/ImplantVNLib/logic/cpr_distortion_step.py:368-370, 443](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2157/slicer/ImplantVN/ImplantVNLib/logic/cpr_distortion_step.py#L368-L370)
- **Details:** `CprArchCurveSpec` accepts 30 points at `~1e307`, then `sum(v[0] for v in rel0) * inv_n` overflows to `inf` (`out_of_plane_deviation: NON_FINITE`); compute `sum(v[0] * inv_n for v in rel0)`. Likewise, `half_slab_width_mm = 1e-320` on `R = 20 mm` overflows `min_radius / half_w` to `inf` unchecked until `validate()` raises `caustic_safety_ratio: INVALID_FLOAT_FIELD`.

### `P3-2` — Minor Hardening in `_inspect_review_graph_readonly` & Standalone `CprSliceSiteResult`
- **Files:** [slicer/ImplantVN/ImplantVNLib/logic/cpr_distortion_step.py:327-337](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2157/slicer/ImplantVN/ImplantVNLib/logic/cpr_distortion_step.py#L327-L337), [ivn/cpr_distortion_qc.py:494](file:///Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2157/ivn/cpr_distortion_qc.py#L494)
- **Details:** `_inspect_review_graph_readonly` does not check `Artifact.state in ivn.review.ALLOWED` (accepting `state="FAKE_STATE"`, though not echoed); standalone `CprSliceSiteResult` does not enforce `true_corrected_width_mm <= measured_buccolingual_width_mm` (caught whenever validated inside `CprDistortionQC`).
