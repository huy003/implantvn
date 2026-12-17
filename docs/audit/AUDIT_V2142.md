VERDICT: PASS

# Independent Adversarial Audit — `AUDIT-V2142` (`V2-142`) · Neon Extra (`gpro3`)

- **Audited Commit SHA:** `2be4038` (branch `team/AUDIT-V2142`)
- **Main Base SHA:** `0cb110f`
- **Finding Counts:** `P0: 0 | P1: 0 | P2: 1 | P3: 2`
- **Scope Verified:** 4 NEW V2-142 files inspected (`ivn/crown_implant_ratio_qc.py`, `slicer/ImplantVN/ImplantVNLib/logic/crown_implant_ratio_step.py`, `tests/test_v2_142_crown_implant_ratio_and_off_axis_biomechanics_qc.py`, `outputs/agent_mailbox/to_claude/V2-142_DONE.md`). Strictly read-only audit (`0` edits to `ivn/`, `slicer/`, `tests/`, `scripts/`, or `outputs/`).

---

## 1. Static Gates, Compatibility & Test Execution

| Check | Command / Scope | Result |
|---|---|---|
| Python 3.9 AST | `ast.parse(..., feature_version=(3, 9))` on `ivn/crown_implant_ratio_qc.py`, `slicer/ImplantVN/ImplantVNLib/logic/crown_implant_ratio_step.py`, `tests/test_v2_142_crown_implant_ratio_and_off_axis_biomechanics_qc.py` | **PASS** (`AST_39_OK` 3/3) |
| Portability | `python3 scripts/check_portability.py ivn slicer scripts` | **PASS** (`OK: 0 portability violations found.`) |
| Windows Readiness | `python3 scripts/check_windows_readiness.py ivn slicer scripts` | **PASS** (`276 files, 0 findings (advisory)`) |
| WP Gate | `scripts/check_wp_gate.py:validate_wp_gate` on V2-142 4-file scope | **PASS** (`0` errors; BSR citations verified verbatim in `docs/knowledge/K4.md` and `docs/knowledge/K18.md`) |
| Canonical Guard Reuse & Pure Python | AST + source scan on core & step modules; standalone `importlib` load of `crown_implant_ratio_step.py` | **PASS** (`0` `import re`, `0` `re.compile`, direct `ivn.phi_f06_guard` bindings at import time; step module loads standalone with `0` `slicer`/`vtk`/`qt`/`pydicom` imports) |
| Legacy Ortho Branding | Case-insensitive scan across all 4 V2-142 files | **PASS** (`0` legacy ortho branding hits) |
| Pytest (`tests/test_v2_142*.py`) | System Python `3.14.6` (`numpy 2.5.1`, `pytest 9.2.0`) | **Sandbox Note:** bare system `python3` lacks `pydicom` (triggered on import of `ImplantVNLib.logic.__init__` -> `layers.py` -> `dicom_io.py`) and external demo bundles are blocked by CLI sandbox. With an in-memory `pydicom` stub for collection and `-k "not test_real_clinical_bundle_smoke"`, **`13 passed, 2 deselected, 0 failed in 0.91s`**. Lead will run full `.venv` + `PythonSlicer 3.9.10` + `real_lower`/`real_upper` verification. |

---

## 2. Independent Adversarial Probe Summary

All probes ran strictly against in-worktree modules (`ivn.__file__ = .../AUDIT-V2142/ivn/__init__.py` and standalone `crown_implant_ratio_step.py`).

1. **Analytical Geometry & 3D Crestal-Fulcrum Biomechanics (`seed=20261217`, `200` random 3D poses, random axis/force scales `1e-10..1e10`, `alpha in [0, 180] deg`, optional crown meshes `0..24` verts):**
   - Cross-checked all 9 metrics against independent NumPy cross-product eccentricity (`||(c - p) x u||`) and analytical C/I & lever-arm equations: **`max_ref_err = 4.974e-14 < 1e-11`**.
   - Verified `normalized_bending_lever_index` (`(r_ecc * |cos(alpha)| + h_clin * sin(alpha)) / R`) is a strict upper bound on exact 3D FBIC bending moment `||((c - p_fbic) x f_hat)_perp|| / R`: **`0/200` violations**, and matches exact worst-case lateral excursion azimuth within **`9.770e-15`** when `crown_vertices_lps is None`.
2. **`64x SE(3) 1000 mm` Invariance & Scale-Aware ULP Boundaries (`seed=99142`):**
   - Exact zero-eccentricity/zero-angle/zero-lever axial boundary + float64 subtraction cliff (`L=9.2, bone_loss=2.2 -> 6.999999999999999` vs `min_engaged=7.0`): **`64/64 PASS`**, `max_drift = 7.638e-14`.
   - Exact `90.0 deg` lateral load (`max_off_axis_load_angle_deg=90.0`): **`64/64 PASS`**, `max_drift = 7.283e-14`.
   - Exact `180.0 deg` tensile load: **`64/64 FAIL`** (`OFF_AXIS_LOAD_ANGLE_EXCEEDED`), `max_drift = 7.283e-14`.
   - Large threshold (`thr=500.0`, `_btol=5e-7`): exact `500.0` PASS, `500.0 - 1e-6` FAIL (`ANATOMICAL_CI_RATIO_EXCEEDED`).
3. **`1e308` / `1e200` / `1e-300` / `1e-320` / `5e-324` Direction Norm Safety & Extreme Inputs:**
   - Equal-component `(s, s, s)` for `s in {1e308, 1e200, 1e-300, 1e-320, 5e-324}`: all 9 metrics agree within `< 1e-12` (zero overflow/underflow).
   - Diagonal `(1s, 2s, 3s)` for `s in {1e200, 1e307, 1e-300, 1e-320}`: finite and scale-safe (for `1e-320`, IEEE-754 subnormal input quantization applies cleanly with no NaN/Inf/ZeroDivision).
   - Overflow stress (`implant_length_mm=1e-320`, `h_anat=10.0`) fails closed with `CrownImplantRatioError` (no raw `OverflowError` or `inf` leak).
   - Sub-ULP bone anchorage (`crestal_bone_loss_mm = math.nextafter(10.0, 0.0)`) returns finite `FAIL` (`CLINICAL_CI_RATIO_EXCEEDED`, `INSUFFICIENT_INTRAOSSEOUS_ANCHORAGE`).
   - DoS cap stress: `250,000` crown vertices pass in `0.66s` (`250,001` rejected); `256` max-failing sites (all `7` failure reasons each) pass diagnostics and `validate_clean_nested_payload(..., max_nodes=10_000)` (`257` sites rejected).
   - Zero hardcoded clinical defaults: all `7` fields of `CrownImplantRatioThresholds` have `MISSING` default/factory; `thresholds` is required keyword-only on `evaluate_crown_implant_ratio_qc`.
4. **Tamper, Subclass, Descriptor & Monkeypatch Hardening:**
   - Forged `PASS`/`FAIL`, permuted/duplicate/unknown/`EvilStr` `failure_reasons`, mismatched `site_id` or `crown_vertex_count`, forged safety flags (`evidence_tier`, `review_mode`, `requires_doctor_confirmation`, `frame`, `units`), extra/missing `__dict__` keys, and `EvilStr` keys in `__dict__` of `CrownImplantRatioQC`, `CrownImplantBiomechSpec`, and `CrownImplantRatioThresholds` all rejected fail-closed.
   - Subclasses of all 3 dataclasses, subclass `@property`, direct class-level `@property` injection onto all 3 base classes, `EvilList`/`EvilTuple`/`EvilArray`/`UserList`/`deque`/`set`, and simultaneous post-import monkeypatching of `.validate()` (all 3 classes), `_compute_crown_implant_biomechanics`, `ivn.phi_f06_guard.*`, and `json.dumps` all failed closed.
5. **Unicode, Zero-Echo PHI/DICOM/F06, Permutation Invariance & `ReviewGraph`:**
   - Rejected all 6 Unicode duplicate pairs (`NFC` vs `NFD`, ASCII vs fullwidth `NFKC`, `fi` vs `\ufb01`, space vs NBSP `\u00a0`, mixed `NFC`+fullwidth vs `NFD`+ASCII, `S1` vs `S①`) with zero echo.
   - Accepted clean Vietnamese labels (`"Hàm dưới: răng 46"`, `"Hàm trên: răng 16"`, `"Cấy ghép đơn lẻ vùng 36"`, `"Mão phục hình răng 26"`, `"Răng-47 (góc 15°)"`) with `allow_nan=False` JSON.
   - Rejected 22 adversarial PHI/DICOM/F06/bidi/control/homoglyph payloads (`\u202e`, `\u200b`, `\x00`, SSN, VN phone, 9-digit run, `"Bệnh nhân ..."`, `"Mật độ xương cao"`, `D1-region`, `PatientID_99`, `ReferringPhysicianName`, `file:///tmp/cbct.nii`, Cyrillic `R\u0430ng-46`) with `0` substring echo and `__cause__ is None`.
   - Verified byte-for-byte JSON permutation invariance across all `5! = 120` permutations of 5 mixed PASS/FAIL sites.
   - Verified `ReviewGraph` `100%` immutability (`rg.a` and `rg.log` unchanged on multi-artifact dependency graph; subclasses/dicts/strings rejected via strict `type(review_graph) is not _ReviewGraph`).

---

## 3. Non-Blocking Findings (`1 P2`, `2 P3`)

### `P2-1` — Metric Re-Verification (`_fmatch`) Accepts Negative Physical Metrics (`-1e-11`) & Boundary-Straddling Tampered Metrics Under `PASS`
- **Files & Lines:** `ivn/crown_implant_ratio_qc.py:106-107,720-733` (`_fmatch`, `_validate_qc_result_direct`) and `slicer/ImplantVN/ImplantVNLib/logic/crown_implant_ratio_step.py:92-93,428-442` (`_fmatch`, `_verify_single_qc_item`).
- **Root Cause:** Both validators check only `abs(av - exp[fkey]) <= 1e-11 * max(1.0, abs(exp[fkey]))` without enforcing non-negativity (`av >= 0.0`, and `av > 0.0` for heights/lengths/CI ratios) or predicate consistency on `av`, and `crown_implant_ratio_step.py:442` echoes caller-supplied `av` (`metrics_out[fkey] = av`) instead of recomputed `exp[fkey]`.
- **Repro 1 (Negative Physical Metrics via normal `dataclasses.replace`):**
  - *Input:* `CrownImplantBiomechSpec(site_id="AX-NEG", platform_center_lps=(0,0,0), axis_apical_to_coronal_lps=(0,0,1), implant_length_mm=10.0, implant_radius_mm=2.0, occlusal_contact_point_lps=(0,0,9.0), occlusal_force_dir_lps=(0,0,-1))` evaluated with standard thresholds (`r_ecc = ecc_to_diam = alpha_deg = m_norm = 0.0`), then `forged = dataclasses.replace(qc, occlusal_eccentricity_mm=-1e-11, eccentricity_to_diameter_ratio=-1e-11, off_axis_load_angle_deg=-1e-11, normalized_bending_lever_index=-1e-11)` followed by `crown_implant_ratio_diagnostics(forged)`.
  - *Expected:* Fail-closed (`CrownImplantRatioError` / `CrownImplantRatioStepError`) because Euclidean distance, angle, and normalized bending lever index cannot be negative.
  - *Actual:* Accepted by `CrownImplantRatioQC.__post_init__`, `.validate()`, and `crown_implant_ratio_diagnostics`; diagnostics emits `per_site[0]["metrics"]["occlusal_eccentricity_mm"] == -1e-11`, `off_axis_load_angle_deg == -1e-11`, `normalized_bending_lever_index == -1e-11`, and `summary_metrics["max_occlusal_eccentricity_mm"] == -1e-11`. (Additionally, `-0.0` is retained in `CrownImplantRatioQC` though cleaned to `0.0` in diagnostics.)
- **Repro 2 (Boundary-Straddling Metric Tamper Under `PASS`):**
  - *Input:* `L=10.0`, `max_anatomical_ci_ratio=1.25` (`_btol = 1.25e-9`), `occlusal_contact_point_lps=(0, 0, 10.0 * (1.25 + 1.25e-9 - 1e-14))` -> `status="PASS"`; then `forged = dataclasses.replace(qc, anatomical_ci_ratio=qc.anatomical_ci_ratio + 1e-11)` -> `crown_implant_ratio_diagnostics(forged)`.
  - *Expected:* Rejected (or recomputed value emitted) so a `PASS` payload never displays `metric > threshold + _btol`.
  - *Actual:* Accepted and emitted `anatomical_ci_ratio = 1.250000001259990 > 1.250000001250000` with `status="PASS"`.
- **Impact & Severity (`P2`, non-blocking):** Cannot flip `FAIL -> PASS` (verdict/reasons are always recomputed strictly from `site_spec` and `thresholds`) and numeric perturbation is bounded by `1e-11 * max(1, |exp|)`. Recommended follow-up: enforce `av >= 0.0` (and `av > 0.0` for strictly positive quantities, rejecting `-0.0`) in `_validate_qc_result_direct` & `_verify_single_qc_item`, and emit recomputed `exp[fkey]` in `crown_implant_ratio_step.py:442`.

### `P3-1` — DICOM Geometry Allowlist Key Accepted in Core QC, Rejected in Diagnostics
- **Files & Lines:** `ivn/crown_implant_ratio_qc.py:110-118` vs `slicer/ImplantVN/ImplantVNLib/logic/crown_implant_ratio_step.py:573-578`.
- **Repro:** `site_id="image_position_patient_mm"`, `case_id="image_orientation_patient"` pass `CrownImplantBiomechSpec` and `evaluate_crown_implant_ratio_qc` (since `ivn.phi_f06_guard.validate_clean_identifier` defaults to `allow_dicom_geometry_keys=True`), then fail closed in `crown_implant_ratio_diagnostics` (`payload[val#11][0][val#1]: PHI_MARKER_DETECTED`) because `_validate_clean_nested_payload(..., allow_dicom_geometry_keys=False)` disallows them.
- **Impact (`P3`):** Fail-closed at diagnostics boundary with zero PHI leak; minor core-vs-step identifier parity gap.

### `P3-2` — `np.longdouble` Array Input Parity Between `_coerce_vec3` and `_coerce_crown_vertices`
- **Files & Lines:** `ivn/crown_implant_ratio_qc.py:76-90,173-181` vs `ivn/crown_implant_ratio_qc.py:214-229`.
- **Repro:** `np.array([0.0, 0.0, 9.0], dtype=np.longdouble)` is rejected by `_coerce_vec3` (not in `_ALLOWED_NUMPY_SCALAR_TYPES`), whereas `np.array([[0.0, 0.0, 9.0]], dtype=np.longdouble)` is accepted by `_coerce_crown_vertices` (`arr.dtype.kind in "iuf"`).
- **Impact (`P3`):** Benign input-coercion inconsistency (`astype(np.float64)` normalizes safely); zero clinical or security impact.

---

## 4. Verdict & Verification Level

**`VERDICT: PASS`** (`P0: 0 | P1: 0 | P2: 1 | P3: 2`) — `V2-142` (`2be4038` against `main @ 0cb110f`) has **0 blocking findings** and is cleared for Lead's `PythonSlicer 3.9.10` + `real_lower`/`real_upper` run and merge gate.

*Verification level:* Static gates (`AST 3.9`, `check_portability`, `check_windows_readiness`, `check_wp_gate`) + synthetic unit tests (`13/13` non-bundle pytest tests with sandbox `pydicom` stub) + independent adversarial probe suite on Python `3.14.6` / NumPy `2.5.1`. Live `real_lower`/`real_upper` bundles, `PythonSlicer 3.9.10`, Slicer GUI, Windows runtime, and clinical validation were not executed inside this CLI sandbox.
