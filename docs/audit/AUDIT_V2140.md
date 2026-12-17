VERDICT: FAIL

# Independent Adversarial Audit — `AUDIT-V2140` (`V2-140`) · Neon Extra (`gultra2`)

- **Audited Commit SHA:** `25cc894` (branch `team/AUDIT-V2140`)
- **Main Base SHA:** `0cb110f`
- **Finding Counts:** `P0: 0 | P1: 2 | P2: 2 | P3: 2` (`2` blocking `P1` findings require remediation before Lead merge)
- **Audited Files (4 new files, read-only):** `ivn/stackable_guide_qc.py`, `slicer/ImplantVN/ImplantVNLib/logic/stackable_guide_step.py`, `tests/test_v2_140_stackable_guide_alignment_and_reduction_qc.py`, `outputs/agent_mailbox/to_claude/V2-140_DONE.md`

---

## 1. Static Gates, Pytest & Verified Passing Invariants

- **Pytest (`.venv` Python 3.14.6, `PYTHONPATH=".:slicer/ImplantVN"`):** `50 passed, 2 skipped (real_lower/real_upper demo bundles blocked in CLI sandbox), 0 failed in 0.56s`.
- **Static Checks (ALL PASS):**
  - `python3 scripts/check_portability.py ivn slicer scripts` -> `OK: 0 portability violations found.`
  - `python3 scripts/check_windows_readiness.py ivn slicer scripts` -> `Windows readiness: 274 files, 0 findings (advisory)`
  - Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))`) on all 3 Python files -> `AST_39_OK 3`
  - Direct canonical `ivn.phi_f06_guard` reuse verified (`0` `import re` in core/step modules; `0` legacy ortho branding across all 4 files).
- **Verified Adversarial Passes (Standalone Probes):**
  - **Analytical `SO(3)` Kabsch Optimality (50 random 2D/3D trials, seed `140`):** `max_err = 1.238e-14 mm`, `0` optimality violations against `1000` random `SO(3)` rotations.
  - **2D Convex Hull Area & Span (`k in {3,4,5,6,8,12,32}` + interior + collinear midpoint + `SE(3) 1000 mm`):** `max_area_err = 2.046e-12 mm²`, `max_span_err = 7.816e-14 mm`.
  - **Zero-Threshold `SE(3) 1000 mm` Consistency (`20` poses, seeds `601..620`):** `0/20` failures.
  - **Permutation Invariance (`120` anchor permutations + reversed platforms):** `0` status/reason mismatches, `max_kabsch_diff = 3.28e-15 mm`, `0.0` drift on all other metrics.
  - **`1e200`/`1e-200`/`1e-320`/`5e-324` Direction Norm Safety & Zero Hardcoded Clinical Defaults:** All 8 `StackableGuideThresholds` fields and 3 `BoneReductionPlaneSpec` fields are mandatory; direction norms safe across `[5e-324, 1e308]`.
  - **PHI / DICOM / F06 / Homoglyph / Zero-Echo (`123` probes across `anchor_id`/`assembly_id`/`case_tag` + `23` clean Vietnamese/ASCII IDs including `"Hàm dưới: răng 46"`, `"Hàm trên: răng 16, 26"`, `"QUAD_1"`, `"SITE_ID_4"`):** `0` bypasses, `0` echo/`__cause__` leaks, `0` clean-ID false positives.
  - **Tamper / Monkeypatch / `ReviewGraph`:** Class-level `@property` shadowing and `EvilStr` `__dict__` keys blocked on all 4 dataclasses (`IndexingAnchorSpec`, `BoneReductionPlaneSpec`, `StackableGuideThresholds`, `StackableGuideAssemblyQC`); forged `PASS` under monkeypatched `validate` + `_compute_stackable_qc_core` + `ivn.phi_f06_guard` + `ivn.frames.assert_rigid` blocked by `_independent_recompute`; `ReviewGraph` 100% immutable; `512` anchors + `512` platforms pass both core QC and `validate_clean_nested_payload` (`max_nodes=10_000`) with `allow_nan=False` JSON.

---

## 2. Blocking Findings (`P1`)

### `[P1-1]` Flawed 3D/2D Improper-Reflection Detection: False Positives on Valid Near-Planar Arches, `SE(3) 1000 mm` Verdict Flips, and Squared-SV False-Negative Bypass
- **Locations:**
  - `ivn/stackable_guide_qc.py:94,823-853` (`_kabsch_so3_and_reflection`)
  - `slicer/ImplantVN/ImplantVNLib/logic/stackable_guide_step.py:67,378-402` (`_independent_recompute`)
- **Root Cause:** Three coupled mathematical errors in the same 25-line block:
  1. **Squared covariance singular values compared against a linear threshold (`_COPLANAR_SV_REL_TOL = 1e-6`):** `s_vals` are singular values of `H_3d = X^T Y` (`s_vals[i] ~ sigma_i(X)^2`), NOT of `X`/`Y`. Thus `s_vals[2] > 1e-6 * s_vals[0]` enters the 3D branch whenever linear out-of-plane relief exceeds `1e-3 * sigma_0(X)` (just `~0.04 mm` across a `40 mm` arch). In that branch, `improper = det_orth < 0.0` triggers unconditionally whenever normal sub-tolerance Z-seating jitter (`0.05..0.10 mm`, well below `max_anchor_position_mismatch_mm = 0.15 mm`) flips the sign of a tiny out-of-plane saddle component — even when XY error is `0.000 mm` and `det_2d = +1.0`.
  2. **Discontinuous 3D/2D branch seam breaks `SE(3) 1000 mm` invariance:** The 3D branch (`s_vals[2] > 1e-6 * s_vals[0]`) checks only `det_orth < 0` (ignoring `det_2d`), while the 2D branch (`<= 1e-6`) checks only `det_2d < 0` (ignoring `det_orth`). Float64 roundoff under `1000 mm` rigid transforms crosses the seam and randomly flips `PASS`/`FAIL` verdicts in BOTH directions (false-FAIL and false-PASS).
  3. **Squared-SV false-negative bypass in the 2D branch (`stackable_guide_qc.py:847`, `stackable_guide_step.py:397`):** `s2` are singular values of `H_2d = X_2d^T Y_2d` (squared!), yet checked against linear `1e-6` (`s2[1] > 1e-6 * s2[0]`), silently dropping genuine 2D reflections whose linear singular values are well-conditioned (`sx[1]/sx[0] ~ 5.8e-4 >> 1e-6`) and flipping exact 2D mirrors under `SE(3) 1000 mm`.
- **Exact Repros & Evidence:**
  - **Repro 1A (False Positive on the test suite's own `_allon4_4pin_anchors()` fixture):**
    - Inputs: `base = [(-20,-12.5,4.0), (20,-12.5,4.5), (20,12.5,5.2), (-20,12.5,4.8)]`; carrier perturbed in Z only by `[+0.10, -0.10, 0.0, 0.0]` (`max_anchor_position_mismatch_mm = 0.10 mm < 0.15 mm` threshold, `kabsch_rms_mm = 0.0500 mm`, XY error `= 0.000 mm`, all axes `(0,0,1)`).
    - Expected: `status="PASS"`, `improper_reflection_detected=False`, `failure_reasons=()`.
    - Actual: `status="FAIL"`, `improper_reflection_detected=True`, `failure_reasons=('IMPROPER_REFLECTION_DETECTED',)`.
  - **Repro 1B (Monte Carlo on realistic near-planar 40x25 mm 4-pin arches, `np.random.default_rng(777)`, `1000` trials):**
    - Inputs: `z_base = 4.5 + U(-0.05, +0.05)` mm, Gaussian 3D carrier error `sigma = 0.06 mm` norm-capped strictly `<= 0.14 mm < 0.15 mm` threshold (`0` mirroring).
    - Expected: `0/1000` false `IMPROPER_REFLECTION_DETECTED`.
    - Actual: **`49/1000 (4.9%)`** valid non-mirrored assemblies falsely FAIL with `IMPROPER_REFLECTION_DETECTED` (`31/1000` at `z_amp=±0.08 mm, sigma=0.05 mm`; `23/1000` at `z_amp=±0.15 mm, sigma=0.05 mm`; `11/1000` at `z_amp=±0.05 mm, sigma=0.04 mm`).
  - **Repro 2A (`SE(3) 1000 mm` Verdict Flip — Valid Assembly):**
    - Inputs: `a = 0.02 mm`, `base = [(-20,-12.5,4-a), (20,-12.5,4+a), (20,12.5,4-a), (-20,12.5,4+a)]`, `carrier = [(-20,-12.5,4+a), (20,-12.5,4-a), (20,12.5,4+a), (-20,12.5,4-a)]` (`max_mismatch = 0.04 mm < 0.15 mm`), transformed across 32 random `SE(3)` poses (`seeds 1..32`, `t_norm = 1000.0 mm`).
    - Expected: Identical `PASS` verdict across identity and all 32 rigid poses.
    - Actual: Identity = `PASS`; across identity + 32 `SE(3) 1000 mm` poses -> **`14 PASS / 19 FAIL`**.
  - **Repro 2B (`SE(3) 1000 mm` FALSE-PASS Flip — Flipped/Mirrored Carrier at Seam):**
    - Inputs: Same `base` (`a = 0.02 mm`), `carrier = [(-x, y, 8.0 - z)]` (left-right mirrored in insertion plane), `max_anchor_position_mismatch_mm = 100.0`, across `seeds 1..32` (`t_norm = 1000.0 mm`).
    - Expected: Identical `FAIL (IMPROPER_REFLECTION_DETECTED)` across all poses.
    - Actual: Identity = `FAIL (improper=True)`; across identity + 32 poses -> **`21 PASS / 12 FAIL`** (`21/32` FALSE-PASS flips, e.g. seeds `1, 2, 4, 5, 6`).
  - **Repro 3A & 3B (False Negative & `SE(3) 1000 mm` Flip on Exact Mirrored 2D Triangle):**
    - Inputs (3A): `base = [(-500,0,5), (500,0,5), (0,0.5,5)]`, exact mirror `carrier = [(-x,y,z)]`, `thresholds(max_mismatch=2000, min_span=25, min_area=250)` (`area = 250.0 mm²`, `sx[1]/sx[0] = 5.77e-4 >> 1e-6`, `s2[1]/s2[0] = 3.33e-7 < 1e-6`).
      - Expected: `status="FAIL"`, `improper_reflection_detected=True`.
      - Actual: `status="PASS"`, `improper_reflection_detected=False`.
    - Inputs (3B): `h = 1000 * sqrt(3)/2 * 1e-3` (`area = 433.01 mm²`), exact mirror `(-x, y, z)`, `seeds 201..232` (`t_norm = 1000.0 mm`).
      - Expected: `33/33 FAIL`.
      - Actual: **`17 PASS / 16 FAIL`**.
- **Fix:**
  1. Always evaluate 2D insertion-plane chirality (`x_2d`, `y_2d` perpendicular to `shared_axis_unit`) using linear rank checks `sx[1] > 1e-6 * sx[0]`, `sy[1] > 1e-6 * sy[0]`, and consistent squared tolerance `s2[1] > 1e-12 * s2[0]` (closing Repros 2B, 3A, 3B and making `det_2d < 0` unconditionally flag `IMPROPER_REFLECTION_DETECTED`).
  2. For pure out-of-plane 3D reflection (`det_orth < 0` while `det_2d >= 0`), compute linear singular values `sx3 = svd(x_centered)` and `sy3 = svd(y_centered)` and require genuine 3D non-coplanarity (e.g. `min(sx3[2]/sx3[0], sy3[2]/sy3[0]) > 2e-2` and `s_vals[2] > 4e-4 * s_vals[0]`) plus clear separation between proper `SO(3)` and improper `O(3)\SO(3)` RMS (`rms_so3 > rms_orth + 1e-6 * max(1.0, sx3[0])`) so sub-millimeter Z seating jitter on flat-ish bone-reduction arches never false-fires while true 3D vertical mirrors (such as `test_05`'s `6.5 mm` Z-range mirror with `sx3[2]/sx3[0] = 0.135`) remain caught. Apply identically in both `stackable_guide_qc.py` and `stackable_guide_step.py`.

---

### `[P1-2]` NFKC Compatibility Duplicate `anchor_id` Bypass in Both Core QC & Step Diagnostics
- **Locations:**
  - `ivn/stackable_guide_qc.py:126-127,541,1050` (`_canonical_id_key`)
  - `slicer/ImplantVN/ImplantVNLib/logic/stackable_guide_step.py:78-79,582` (`_canonical_key`)
- **Root Cause:** Both modules canonicalize `anchor_id` solely with `unicodedata.normalize("NFC", identifier)` instead of `unicodedata.normalize("NFKC", identifier)` (contrary to the `NFKC` standard used across 14 other `ivn/` modules and the explicit NFC/NFD/NFKC duplicate-ID invariant). Because `ivn.phi_f06_guard.validate_clean_identifier` permits fullwidth Latin letters/digits, Latin ligatures, superscript digits, and NBSP (`"LATIN"` in Unicode name or non-`L` category), NFKC-equivalent duplicate anchor IDs bypass uniqueness checks in `evaluate_stackable_guide_assembly_qc`, `StackableGuideAssemblyQC.validate`, and `stackable_guide_assembly_diagnostics`.
- **Exact Repro & Evidence (`6/6` pairs bypass both core QC & diagnostics with `status="PASS"`):**
  - Pairs: `("PIN_1", "ＰＩＮ＿１")` (fullwidth), `("PIN_1", "PIN_１")` (fullwidth digit), `("PIN_1", "PIN_¹")` (superscript `U+00B9`), `("fin_1", "ﬁn_1")` (`fi` ligature `U+FB01`), `("PIN 1", "PIN\u00a01")` (NBSP `U+00A0`), `("ANC_2", "ANC_²")` (superscript `U+00B2`).
  - Expected: Raise `StackableGuideError("anchors: DUPLICATE_ANCHOR_ID")` / `StackableGuideStepError("anchors: DUPLICATE_ANCHOR_ID")`.
  - Actual: Both `evaluate_stackable_guide_assembly_qc` and `stackable_guide_assembly_diagnostics` return `status="PASS"` with both compatibility-duplicate IDs emitted in `diag["anchors"]`.
- **Fix:** Replace `unicodedata.normalize("NFC", identifier)` with `unicodedata.normalize("NFKC", identifier)` in both `ivn/stackable_guide_qc.py:127` and `slicer/ImplantVN/ImplantVNLib/logic/stackable_guide_step.py:79` (which strictly subsumes NFC+NFD canonical equivalence and closes all NFKC compatibility duplicates).

---

## 3. Non-Blocking Findings (`P2` / `P3`)

### `[P2-1]` Forged Negative Metrics, `> 180°` Divergence & Self-Contradictory Aggregates Accepted Within `1e-12`
- **Locations:**
  - `ivn/stackable_guide_qc.py:645-672` (`StackableGuideAssemblyQC.validate`)
  - `slicer/ImplantVN/ImplantVNLib/logic/stackable_guide_step.py:668-717` (`stackable_guide_assembly_diagnostics`)
- **Evidence:**
  - Because `_float_matches` / `_fmatch` accept `±1e-12 * max(1, |expected|)` without physical domain or aggregate checks, direct `StackableGuideAssemblyQC(...)` construction AND `stackable_guide_assembly_diagnostics(...)` (no monkeypatching) accept and serialize:
    - All 5 non-negative optional metrics set to `-5e-13`: `max_anchor_position_mismatch_mm = -5e-13`, `kabsch_rms_mm = -5e-13`, `max_anchor_axis_divergence_deg = -5e-13`, `anchor_tripod_span_mm = -5e-13`, `anchor_tripod_area_mm2 = -5e-13`.
    - `max_anchor_axis_divergence_deg = 180.0000000001` (`> 180.0°` on antiparallel pins).
    - `max_anchor_position_mismatch_mm = 0.0999999999995 < max(per_anchor_position_mismatch_mm) = 0.10`, `min_reduction_plane_clearance_mm = 1.5000000000005 > min(per_platform_reduction_clearance_mm) = 1.5`, and `min_prosthetic_conversion_space_mm = 16.500000000005 != target_space + min_clr = 16.5`.
  - Additionally, under monkeypatched `StackableGuideAssemblyQC.validate`, `stackable_guide_step.py:673` omits the `>= 0.0` check on `per_anchor_position_mismatch_mm[i]` (present at `stackable_guide_qc.py:581`), accepting and emitting `[-5e-13, -5e-13, -5e-13]`.
- **Fix:** Enforce `>= 0.0` on all 6 non-negative metrics (including `per_anchor_position_mismatch_mm[i]` in `stackable_guide_step.py`), `<= 180.0` on `max_anchor_axis_divergence_deg`, and exact aggregate invariants (`max_mismatch == max(per_anchor)`, `min_clr == min(per_platform)`, `min_conv == target_space + min_clr`) in both validators.

### `[P2-2]` Uncaught Raw `TypeError` on Malformed `UserList` & Unhandled `RuntimeWarning` on Kabsch Residual Overflow
- **Locations:**
  - `ivn/stackable_guide_qc.py:1041-1045,1061-1064` (`_coerce_anchors_sequence`, `_coerce_platforms_sequence`)
  - `ivn/stackable_guide_qc.py:817` & `slicer/ImplantVN/ImplantVNLib/logic/stackable_guide_step.py:372`
- **Evidence:**
  - Passing `u = UserList(); u.data = None` to `anchors` or `implant_platforms_lps` leaks uncaught `TypeError: 'NoneType' object is not subscriptable` instead of `StackableGuideError` (and `list(anchors)` materializes before the `<= 512` cap, allowing `u.data = range(10**9)` OOM).
  - With finite `base_pts ~ 1e-100` and `carrier_pts ~ 1e200` (finite `h_3d ~ 1e100`, finite `resid ~ 1e200`), unscaled `row[0] * row[0] + ...` runs outside `np.errstate`, emitting 5 unhandled NumPy `RuntimeWarning: overflow encountered in scalar multiply` warnings before raising `KABSCH_RESIDUAL_OVERFLOW`.
- **Fix:** Guard `UserList` length (`len(container) <= _MAX_*`) and `list(container)` inside `try ... except TypeError` -> `StackableGuideError`; compute residual RMS via scale-normalized `math.hypot` inside `np.errstate`.

### `[P3-1]` Near-Antiparallel Insertion-Axis Discontinuity at `sum_norm == 1e-9` Under `SE(3) 1000 mm`
- **Locations:** `ivn/stackable_guide_qc.py:897`, `slicer/ImplantVN/ImplantVNLib/logic/stackable_guide_step.py:287`
- **Evidence:** 4 pins (`+Z, +Z, -Z, (sin(1e-9), 0, -cos(1e-9))`) with `max_anchor_axis_divergence_deg = 180.0` toggle across `sum_norm > 1e-9` under `20` `SE(3) 1000 mm` poses (`seeds 501..520`), jumping `anchor_tripod_area_mm2` between `0.00` and `800.00 mm²` (`15 PASS / 6 FAIL`). Low clinical impact since realistic `max_anchor_axis_divergence_deg << 180.0` always fails with `ANCHOR_AXIS_DIVERGENCE_EXCEEDED`.

### `[P3-2]` `ReviewGraph` Subclass Hygiene, Core-vs-Diagnostics DICOM Geometry Key Parity & `np.longlong`
- **Locations:** `slicer/ImplantVN/ImplantVNLib/logic/stackable_guide_step.py:483,779`, `ivn/stackable_guide_qc.py:96-107,132`
- **Evidence:**
  1. `isinstance(review_graph, ReviewGraph)` (`stackable_guide_step.py:483`) accepts `ReviewGraph` subclasses and `EvilStr` `__dict__` keys (zero PHI/mutation impact since attributes are never read or emitted; prefer `type(review_graph) is ReviewGraph`).
  2. `image_position_patient_mm` and `image_orientation_patient` pass `evaluate_stackable_guide_assembly_qc` (`validate_clean_identifier` allows DICOM geometry keys) but fail `stackable_guide_assembly_diagnostics` (`allow_dicom_geometry_keys=False`, fail-closed, zero PHI leak).
  3. `np.longlong` is distinct from `np.int64` on LP64 macOS NumPy and absent from `_ALLOWED_NUMPY_INT_TYPES` (`stackable_guide_qc.py:96-107`).

---

## 4. Verification Scope & Limits

- **Verification Level:** Headless CLI sandbox adversarial audit on macOS (`Python 3.14.6`), static portability / Windows readiness / Python 3.9 AST checks, analytical & Monte Carlo probes (`0` edits outside `docs/audit/AUDIT_V2140.md`, `0` temporary scripts left behind).
- **Not Executed in Sandbox (Lead Gate):** `PythonSlicer 3.9.10`, live `real_lower` / `real_upper` demo bundles (`IMPLANTVN_DEMO_BUNDLE_DIR`), `git` checks, Windows workstation, and clinical validation.
- **Final Decision:** **`VERDICT: FAIL`** (`P0: 0 | P1: 2 | P2: 2 | P3: 2`) — remediate **`P1-1`** and **`P1-2`** (plus recommended `P2-1`/`P2-2` hardening) and re-audit before merging `V2-140` into `main`.
