# AUDIT — Wave 27 Slice 8 · #221 ADAPTER-FRENUM-PALATAL-EXTENSION-QC (Step 5, independent cross-ecosystem)

- **Audited SHA:** `880cacc3` (branch `team/WAVE27-ADAPTER-FRENUM`, author Gemini 4 Neon High)
- **Base `main` SHA:** `8750cd4e`
- **Auditor:** Claude Opus 5.5 High · max5x
- **Date:** 2026-12-19
- **Mode:** Read-only review of code and tests, plus independent runtime probes. No code or test was modified and nothing was committed. Probe scripts lived only in `/tmp/a221_probe/`.

## VERDICT: PASS

**P0: 0 | P1: 0 | P2: 1 | P3: 4**

All Step 2 overrides (`X-A..X-D`, `221-1..221-5`, `T-1`, `T-4`) are implemented and were confirmed by independent probes. The one P2 is a hardening gap that the Step 2 review did not require: a caller-supplied flange-edge thickness is not checked against the nominal shell thickness. It does not block merge and is recommended as a follow-up.

---

## 1. Findings

| ID | Sev | Location | Finding |
|---|---|---|---|
| F-1 | **P2** | `slicer/ImplantVN/ImplantVNLib/logic/frenum_palatal_extension_step.py:2263-2268` | A caller-supplied `flange_edge_thickness_mm` is accepted as a measurement (`edge_thickness_assumed=False`, source `caller`) **without a cross-check against `md["guide_parameters"]["thickness_mm"]`**. Step 2 §221-2 itself treats the nominal shell thickness as an *upper bound* on edge thickness. Probe: nominal `thickness_mm=1.2` with caller `flange_edge_thickness_mm=5.0`, plus attested reliefs and vibrating line, returns **PASS**. The nominal fallback alone gives an honest `FAIL (FLANGE_EDGE_TOO_THIN)`. The value is physically inconsistent and could be detected. The adapter should reject it (e.g. `FLANGE_EDGE_EXCEEDS_NOMINAL_THICKNESS`) or use `min(caller, gp_thickness)`. This is not a forged-PASS vector against Step 2, because the caller is the trusted chairside layer and PASS still needs explicit relief and vibrating-line attestation, and `ReviewGraph` approval remains the final gate. |
| F-2 | P3 | `…/frenum_palatal_extension_step.py:2511, 2655-2677` | A bundle-only formatter has an inherent limit. A *coordinated* multi-field rewrite (`flange_edge_thickness_assumed=False` **and** `flange_edge_thickness_source="caller"`, plus cleared reasons and `status="PASS"`) still formats as PASS, because the diagnostics do not record where the edge thickness came from. The single-field X-D vector ("clear reasons, keep flags") **is** blocked, and so is flipping `edge_assumed` alone. Sibling Wave 27 adapters share the same limit, so this is informational only. |
| F-3 | P3 | `tests/test_v2_221_adapter_frenum_palatal_extension_qc.py:776-822, 825-930` | Verification tier for 221-5. `run_guide_pipeline` really runs, but on a synthetic box IOS. On `real_lower`/`real_upper` the unmocked real IOS meshes (582,090 / 347,801 faces) are evaluated *as an open scan*, which stops early with an honest `FAIL (MESH_TOPOLOGY_INVALID)`, and a closed box guide is anchored on the real CBCT_LPS bounds. No real guide body built from `real_*` goes through the full pipeline and BVH. The test docstring discloses this tier (not PythonSlicer UI, not clinical approval), and it meets the wording of 221-5 ("do not mock the mesh; log wall-clock"). |
| F-4 | P3 | `…/frenum_palatal_extension_step.py:2233-2235` | A pipeline `jaw_orientation.jaw` value outside `{"upper","lower"}` (e.g. `"maxilla"`) or of a non-string type is silently ignored. The case then degrades to `JAW_ARCH_UNSPECIFIED`, i.e. UNKNOWN, which fails safe. The real pipeline normalizes through `insertion._norm_jaw` → `upper`/`lower`, so this path cannot be reached in production. Consider raising `jaw_orientation: INVALID_METADATA` for clarity. |
| F-5 | P3 | `tests/test_v2_221_…py:276, 827-830` | (a) The test file contains the literal `"re.compile"` inside a negative assertion. The step module itself has zero occurrences (verified), so this is harmless. (b) `test_09` calls `pytest.skip` when the demo bundles are not mounted, so CI without `IMPLANTVN_DEMO_BUNDLE_DIR` would pass silently. In this audit it **ran** (not skipped). |

No P0 or P1 findings.

---

## 2. Hygiene checklist (Scope item 1)

| Check | Result |
|---|---|
| `git rev-parse --short HEAD` = `880cacc3` | ✅ |
| `git diff --stat 8750cd4e..HEAD` touches only the 3 allowed files (preset JSON +22, step +1633, test +981) | ✅ |
| Lines 1–1135 of step module byte-identical to `8750cd4e` (`diff` empty; base length 1135) | ✅ |
| Zero edits to `tests/contracts/` and `ivn/` (incl. `ivn/frenum_palatal_extension_qc.py`) | ✅ |
| Zero pre-existing top-level names rebound (AST probe: rebinds `[]`); `__all__.extend([...])` only | ✅ |
| New private symbols `_a221_`-prefixed. Only public non-prefixed: `DEFAULT_FRENUM_PALATAL_EXTENSION_QC_PRESET`, `FrenumPalatalExtensionQCPreset`, `load_…`, `evaluate_…`, `format_…` (all in `__all__`) | ✅ |
| Aliased imports only (`_a221_os_mod`, `_a221_stat_mod`, `_a221_Path`, `_a221_sys_mod`, …); reuses `_json_mod`/`_math_mod` | ✅ |
| Pure stdlib: no `numpy` import (`"numpy" not in module.__dict__`); zero `re.compile` substring in step module | ✅ |
| `ast.parse(..., feature_version=(3,9))` clean | ✅ |
| No `@dataclass` in new code; plain `__slots__` preset, no `__dict__`; `__setattr__`/`__delattr__` → `FrozenInstanceError`; `__init_subclass__` → `TypeError` (probe: subclass raises) | ✅ |
| Unregistered standalone `spec_from_file_location("a221_standalone_xyz", …)` load succeeds, and the default preset loads | ✅ |
| No `subprocess`/`git` in test file | ✅ |
| Preset JSON: `preset_source="ivn_estimated_no_bsr_formula"`, `ESTIMATED`, `draft_ai`, `requires_doctor_confirmation=true`, RESEARCH ONLY disclaimer | ✅ |

## 3. Opus Step 2 overrides — verification

| Item | Evidence | Result |
|---|---|---|
| **X-A** frozen title | `_a221_TITLE_PREFIX` (L1282). Probe: PASS line 1 = `QC khoảng hở phanh môi má lưỡi, lỗ cằm và giới hạn khẩu cái của máng hướng dẫn: PASS · ESTIMATED · draft_ai · nguồn ivn_estimated_no_bsr_formula · cần bác sĩ xác nhận`. A real upstream FAIL (nominal 1.2 mm) formats as **3 lines with line 1 `…: FAIL · …`**, not the fallback. Drill-stop formats as 3 lines `UNKNOWN (DRILL_STOP_HOUSING_NOT_MODELED)`. Fallback `UNKNOWN (QC_UNAVAILABLE)` is 1 line. | ✅ |
| **X-B** `__slots__` preset, rejects subclass | L1301-1371; probe | ✅ |
| **X-C** hardened loader | Symlink chain covers leaf + every parent, including junction/reparse tags (L1467-1513). `lstat` → `resolve(strict)` → `lstat`, plus a double `(st_dev, st_ino)` match before and after `O_RDONLY|O_NOFOLLOW` open and `fstat` (L1516-1586). Read is capped at ≤65,536 bytes by `st_size` and again by the bounded read loop. `NaN` and duplicate keys rejected. `bytes` and `bytes`-PathLike paths rejected. Load-time `validate_clean_identifier` runs on `disclaimer_vi` (L1440-1460). Errors are zero-echo. Probes: leaf symlink / parent-dir symlink → `SYMLINK_PATH_REJECTED`; 65,537 B → `PRESET_FILE_TOO_LARGE`; PHI disclaimer → `INVALID_DISCLAIMER` with no echo; bad `preset_source` → static code with no echo. | ✅ |
| **X-D** recompute `adapter_reasons` | L2655-2677 calls the same `_a221_compute_adapter_reasons` and `_a221_resolve_effective_verdict`. Probe: clearing reasons while keeping flags → `QC_UNAVAILABLE`; FAIL→UNKNOWN downgrade → `QC_UNAVAILABLE`; diag FAIL→PASS → `QC_UNAVAILABLE`; jaw flip in bundle → `QC_UNAVAILABLE`. | ✅ |
| **221-1** jaw anti-forgery | L2227-2254. Probes: `jaw="lower"` and `jaw="mandible"` on an upper pipeline → `JAW_MISMATCH_WITH_PIPELINE`; upper pipeline + mental landmark (no explicit jaw) → `JAW_LANDMARK_MISMATCH`; explicit `upper` + mental → `JAW_LANDMARK_MISMATCH`; lower pipeline + enforcing vibrating line → `JAW_LANDMARK_MISMATCH`; both absent → `JAW_ARCH_UNSPECIFIED` UNKNOWN; genuine `run_guide_pipeline` → `jaw_source="pipeline"`. The formatter re-checks jaw/landmark consistency (L2532-2538). | ✅ |
| **221-2** Rule-5 thickness fallback | L2256-2276. Probes: nominal 1.2 → **FAIL** `(FLANGE_EDGE_TOO_THIN, FLANGE_EDGE_THICKNESS_ASSUMED)`, source `guide_parameters_thickness_mm` (not masked); nominal 3.0 → UNKNOWN `(FLANGE_EDGE_THICKNESS_ASSUMED,)`; key absent → `preset_assumed` UNKNOWN. (See F-1 for the caller-side gap.) | ✅ |
| **221-3** unsurveyed vs unverified | L2082-2085. `None` and `[]` → `FRENUM_RELIEF_STRUCTURES_UNSURVEYED`; non-empty and unverified → `FRENUM_RELIEF_SURVEY_UNVERIFIED`, exclusive. `relief_survey_verified=True` with none → `VERIFIED_RELIEF_SURVEY_REQUIRED`; `vibrating_line_verified=True` without enforce → `VERIFIED_VIBRATING_LINE_REQUIRED`. | ✅ |
| **221-4** drill-stop reason | L2303-2337 returns `failure_reasons == adapter_reasons == ("DRILL_STOP_HOUSING_NOT_MODELED",)` while upstream `diag.failure_reasons == []`. All three triggers probed (`md["drill_stop"]`, `provenance["drill_stop"]`, `sleeve_sources[i].seat=None`). Clearing reasons on a drill-stop bundle → `QC_UNAVAILABLE`. | ✅ |
| **221-5** genuine pipeline + real meshes + timings | Logged: `[V2-221 genuine run_guide_pipeline] faces=43164 wall_s=2.237s`; `[real_lower] ios_faces=582090 open_ios_s=0.190s closed_def_s=0.023s closed_pass_s=0.030s`; `[real_upper] ios_faces=347801 open_ios_s=0.310s closed_def_s=0.027s closed_pass_s=0.033s`. (Tier caveat: F-3.) | ✅ |
| **T-1** single AST rebind test / **T-4** trimmed checklist | Test §1 uses one AST subset/identity test; the independent AST probe agrees. | ✅ |

## 4. Independent runtime log

Env: `PYTHONPATH="$PWD:$PWD/slicer/ImplantVN"`, `IMPLANTVN_DEMO_BUNDLE_DIR=IVN_EXTERNAL_SAMPLES_DIR=…/implantvn/outputs/demo_bundles`, `.venv/bin/pytest -o addopts=""`.

1. `tests/test_v2_221_adapter_frenum_palatal_extension_qc.py tests/test_v2_167*.py` → **38 passed in 39.74 s** (the real bundles ran, not skipped).
2. Regression check: `tests/test_v2_160_frenum_and_palatal_extension_qc.py tests/test_v2_221_… tests/contracts` → **523 passed, 4 warnings in 292.53 s**.
3. Adversarial probe script (`/tmp/a221_probe/probe.py`, outside the repo) → **54 / 54 checks OK**, covering:
   - Standalone unregistered load, frozen/subclass behaviour, AST hygiene
   - Jaw forgery ×5, thickness ×4, relief and vibrating-line attestation ×5, drill-stop ×4, X-D tamper ×7
   - Spoofed `ReviewGraph` (`FakeRG` → `review_graph: INVALID_REVIEW_GRAPH_TYPE`), and a real `ReviewGraph` left unmutated
   - Loader hardening ×9, PHI `case_tag` zero-echo, `result.metadata` deep-equal before/after, no `CANARY`/`secret` metadata echoed in the bundle
   - **F06 sweep:** 270 genuine bundles (jaw ∈ {upper, lower, None} × relief ∈ {none, unverified, verified} × vibrating line ∈ {none, unenforced, enforced-unverified, enforced-verified} × edge ∈ {None, 2.0, 1.0} × depth ∈ {None, 4.0, 9.0}) all formatted to 3 F06-clean lines whose line 1 matches `bundle.status`, with **0 false `QC_UNAVAILABLE` fallbacks**.
4. Informational probe outputs, all fail-safe:
   - Pipeline jaw `"maxilla"` → `JAW_ARCH_UNSPECIFIED` (F-4)
   - `gp.thickness_mm=None` → `guide_parameters.thickness_mm: INVALID_NUMERIC_TYPE` (raises; the real pipeline always writes a number)
   - Caller edge 5.0 over a 1.2 nominal → PASS (F-1)

Verification-tier statement: synthetic and genuine `run_guide_pipeline` (box), plus unmocked real `real_lower`/`real_upper` IOS meshes in CBCT_LPS mm, under the project `.venv` on macOS. **Not** PythonSlicer UI, **not** Windows, **not** clinical approval.

## 5. Pass/fail reasoning

- No test failures, no files outside scope, no contract edits, no rebinds of base symbols, the base prefix is byte-identical, and the module is pure stdlib.
- Every Step 2 P1 or forged-PASS item (X-A..X-D, 221-1, 221-2) is closed and verified by independent probes. The cheap items (221-3/4/5, T-1/T-4) are present.
- Safety posture holds: every assumed input keeps PASS at UNKNOWN; a genuine upstream FAIL is never masked; the formatter fails closed on tampering; the output is labelled `ESTIMATED · draft_ai`, the preset carries `ivn_estimated_no_bsr_formula` and `RESEARCH ONLY`; `ReviewGraph` is inspected read-only and never mutated.
- F-1 (P2) is a defense-in-depth recommendation outside the Step 2 mandate. It does not reach P1, because PASS needs an explicit caller measurement together with explicit relief and vibrating-line attestation, and final approval stays gated by `ReviewGraph`.

**→ VERDICT: PASS (P0: 0 | P1: 0 | P2: 1 | P3: 4).** Recommended follow-up: a small WP that rejects or clamps a caller `flange_edge_thickness_mm` above `guide_parameters.thickness_mm` (F-1), and optionally makes `test_09` fail rather than skip when `IMPLANTVN_DEMO_BUNDLE_DIR` is set but unreadable (F-5b).
