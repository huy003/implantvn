# AUDIT — Wave 26 Slice 6 `#211 ADAPTER-GUIDE-SHRINKAGE-QC` (V2-123 guide resin shrinkage QC → chairside adapter + hardened preset)

- **Audited SHA:** `7053dfb6` (branch `team/WAVE26-ADAPTER-SHRINKAGE`, audit worktree `AUDIT-WAVE26-211`)
- **Base `main` SHA:** `075f6a45`
- **Implementer:** Gemini 4 Neon High
- **Auditor:** Claude Opus 5.5 High · max5x (independent cross-ecosystem Step 5)
- **Date:** 2026-12-19
- **Reference:** `wave26_c2_opus_review.md` (Step 2 items `X-1..X-8`, `211-1..211-4`, Trim 1–5)

## VERDICT: PASS

**P0: 0 | P1: 0 | P2: 0 | P3: 4**

There are no blocking defects. I checked every Step 2 override in scope (`211-1..211-4`, `X-1..X-8`) in the code and confirmed each with an independent runtime probe. The four P3 items are optional hardening and traceability notes.

---

## 1. Findings

| ID | Sev | Location | Finding | Recommendation |
|---|---|---|---|---|
| P3-1 | P3 | `slicer/ImplantVN/ImplantVNLib/logic/guide_shrinkage_step.py:2065-2292` | The formatter recomputes the X-5 verdict from the bundle and blocks every single-field tamper I probed (§3.8). The bundle is still a plain `dict`, so a *coordinated* forgery can get through. Starting from a default bundle whose upstream verdict is `PASS`, set `caller_attested_printer_calibration=True`, `caller_attested_resin_ifu_lot=True` and `build_normal_assumed=False`, then rewrite `adapter_reasons`, `failure_reasons`, `status` and `passed` to match. The formatter renders a PASS line even though no `verified_model_spec` was supplied (`resin_profile_id` is still the preset `SLA_DLP_GUIDE_SHRINK_EST`). The adapter never emits such a bundle; it takes an in-process caller rewriting the dict on purpose. This is the same class of issue as #207 P3-1. | Optional: in the formatter, reject `caller_attested_*=True` when `resin_profile_id` equals the preset's estimated profile id. Alternatively, return an opaque or frozen result, or keep a module-private registry of the bundles the adapter issued. `ReviewGraph == approved` remains the final gate. |
| P3-2 | P3 | `guide_shrinkage_step.py:1055, 1075, 1216, 2097, 2256` | The new block introduces local names starting with lowercase `re`: `record`, `records`, `resolved`, `req_doc`, `reasons_suffix`. Every module-level symbol and import alias is `_a211_`-prefixed or a public API name. The locks themselves hold: `"import re"` is absent as a substring, `"re" not in __dict__`, and no import root or alias starts with `re` (§3.1). Under X-6 the "no `re` symbol" proxy applies to symbols and imports, and the API parameters `result`, `review_graph` and `resin_ifu_lot_verified` are required by the Step 2 spec itself, so this does not block. | Cosmetic: rename these locals with a `_` prefix in a later sweep. |
| P3-3 | P3 | `guide_shrinkage_step.py:1905, 1973, 1984` | The upstream wrapping catches `(GuideShrinkageError, ValueError, TypeError)`. An `ArithmeticError` or `FloatingPointError` (for example from numpy `errstate`) raised inside `evaluate_guide_resin_shrinkage_qc` would propagate unwrapped. No probe input triggered this: inputs are finite-checked, and coordinates are capped at `1e100` with normalisation done after rescaling. Such messages would be numeric, so there is no echo risk. | Optional: add `ArithmeticError` to the caught tuples (same as #207 P3-2). |
| P3-4 | P3 | commit `7053dfb6` message; `tests/test_v2_211_adapter_guide_shrinkage_qc.py:1042-1164` | (a) The commit message is a single title line ending in `(#145)`. It has no body, no `REAL_CASES:` / verification-level line, and does not mention upstream V2-123. (b) The `real_lower`/`real_upper` test (2 cases, **ran, not skipped**) builds `GuidePipelineResult` fixtures through production `place_sleeve` + `asdict(SleevePlacement)`, with sleeve platforms at the left/right extremal vertices of the real-bundle CBCT_LPS mesh. That makes it a **synthetic pose anchored on real coordinates**, not a `run_guide_pipeline` output. Nothing ran in PythonSlicer or on Windows, and there is no clinical acceptance. (c) `python scripts/check_wp_gate.py --wp ADAPTER-GUIDE-SHRINKAGE-QC` FAILs only because `outputs/agent_mailbox/to_claude/ADAPTER-GUIDE-SHRINKAGE-QC_DONE.md` is missing. That is a Lead and mailbox process item, not a code defect. | The Lead should record the exact verification level in the merge commit and the DONE note, and create the DONE file before the gate run. |

No P0, P1 or P2 findings.

---

## 2. Step 2 override checklist (code + runtime)

| Item | Status | Evidence |
|---|---|---|
| **X-1** disclaimer validated at load | ✅ | `_a211_validate_preset_disclaimer` (`:1126-1145`) does a strip/len check, rejects `/ \ µ μ`, then runs `_VALIDATE_CLEAN_TEXT_ID(ascii_only=False, max_len=1024, allow_iso_utc=False, allow_dicom_geometry_keys=False)`, raising `INVALID_DISCLAIMER`. The formatter re-runs it on every render (`:2140`). A disclaimer tampered with `/` is rejected (§3.9). |
| **X-2** nested sleeve reads | ✅ | `:1843-1866`: exact `_a211_SLEEVE_PLACEMENT_KEYS` / `_a211_SLEEVE_SPEC_DICT_KEYS` / `_a211_LIP_SPEC_DICT_KEYS`; `type(md["sleeves"]) is list`; `len == gp["n_sleeves"] == len(result.guide.seats) == len(gp["seats"])` (`:1764-1773`). |
| **X-3** drill-stop fail-closed | ✅ | `:1783-1822`: `"drill_stop" in md` OR (`gp["seats"][i] is not None` and `sleeve_sources[i]["seat"] is None`) returns a non-raising `UNKNOWN`, `passed=False`, `(DRILL_STOP_HOUSING_NOT_MODELED,)`. Walls, metrics and diagnostics are not computed (`qc=None`, `diagnostics=None`). Holds even with both flags True + VMS + explicit normal (§3.4). |
| **X-4** strict bool flags + echoes | ✅ | `:1706-1711`: `type(x) is bool` for `printer_calibration_verified`, `resin_ifu_lot_verified` and a non-None `precompensated`. `1` and `np.bool_` raise `INVALID_FLAG_TYPE` (4/4 probes). The bundle echoes `caller_attested_printer_calibration` and `caller_attested_resin_ifu_lot`. Upstream `qc.printer_calibration_verified` and `diag["printer_calibration_verified"]` are asserted `False` (`:1993-2003`) and stay `False` on PASS (probe). `review_mode="draft_ai"` and `requires_doctor_confirmation=True` are always set. |
| **X-5** shared downgrade + formatter recheck | ✅ | `_a211_resolve_effective_verdict` (`:1645-1663`) is used by both the adapter (`:2013`) and the formatter (`:2210`). Reasons are deduplicated in order. The upstream verdict sits under `upstream_status` and `diag` is not rewritten. Any inconsistency returns `UNKNOWN (QC_UNAVAILABLE)`. |
| **X-6** `re` lock | ✅ | No `"import re"` substring anywhere. `from ivn.phi_f06_guard import (` stays literal at `:30`. All new imports are parenthesised with `_a211_` aliases. See P3-2 for local names. |
| **X-7** zero metadata echo | ✅ | No `md` subtree is copied into the bundle. Canary sweep for `CANARY`, `aaaa…`, `bbbb…`, `secret` and `footprint` found 0 hits. `md` is unchanged, checked with deep-copy `==`, on standard, single and both drill-stop paths. |
| **X-8** self-contained validator | ✅ | `_a211_REVIEW_LAYOUTS` and the `_a211_storage_layout`/`_check_*` validator (`:723-1077`) follow the sterilization-step layout. There are no sibling step imports; only `ivn.review` / `ivn.guide_shrinkage_qc` are imported. |
| **211-1** RG validator before diagnostics, also on `None` | ✅ | `:1703` runs before the preset/flag work and before `_a211_DIAGNOSTICS_FN` (`:1988`). With `graph is None`, the class-layout check still runs: monkeypatching `ReviewGraph.add` raises `INVALID_CLASS_MEMBER`. A spy confirmed diagnostics is **not** called after a bad graph, and is passed the **same object** (`is`). |
| **211-2** axis as stored + ±axis invariance | ✅ | `:1872-1874`: `axis_unit = _safe_unit3(stored)`, no negation. Probe: flipping every `axis_lps` sign gives **identical** `diagnostics["metrics"]` and the same PASS. |
| **211-3** single-anchor / build normal / VMS | ✅ | `n_sleeves == 1` returns `CROSS_ARCH_SPAN_SINGLE_ANCHOR` even when fully verified (status `UNKNOWN`, no footprint echo). An omitted `build_normal_lps` gives `BUILD_NORMAL_ASSUMED`, downgrading a verified PASS to `UNKNOWN`. The mean-axis fallback rejects a norm below `1e-6` (`:1946-1948`). Either flag True without VMS raises `VERIFIED_MODEL_SPEC_REQUIRED`. |
| **211-4** precompensation | ✅ | `precompensated=None` takes the preset `False`; the loader pins `default_precompensated is False` (`:1394-1396`, Trim 2). `precompensated=True` without VMS raises `VERIFIED_MODEL_SPEC_REQUIRED` (`:1733-1734`). |
| **Loader hardening** (Trim 1/5) | ✅ | `type(raw_fspath) is str` after `fspath` (`:1286`); symlink/junction chain walk; reparse-tag helper; `O_NOFOLLOW`; 65536-byte cap enforced at lstat, resolve and read time; double `(st_dev, st_ino)` check (resolve `:1225`, fd `:1241`); `parse_constant` rejects NaN/Infinity; duplicate keys are rejected; zero-echo static codes throughout. |

---

## 3. Adversarial verification log (independent probes, `.venv` Python, PYTHONPATH = repo + `slicer/ImplantVN`)

1. **Hygiene:** `git rev-parse --short HEAD` = `7053dfb6`. `git diff --stat 075f6a45..HEAD` lists exactly 3 files (preset +26, step +1619, test +1164). Lines `1–673` of `guide_shrinkage_step.py` are byte-identical to base (`diff` empty). Diff vs `tests/contracts/` and `ivn/guide_shrinkage_qc.py` is empty. `ast.parse(feature_version=(3,9))` is clean. The only repeated top-level name is `__all__` (the established `[*__all__, …]` extension pattern, same as `mua_drawpath_step.py`). No `@dataclass` in the new block. The working tree is clean.
2. **Unregistered standalone load:** `spec_from_file_location("a211_standalone_x", path)` + `exec_module` without registering in `sys.modules` **succeeds**, and `load_guide_shrinkage_qc_preset()` returns `GuideShrinkageQCPreset` (plain frozen `__slots__` class).
3. **Default 2-sleeve stepped guide** (production `research_stepped_seat` dims 3.0/11.6/8.0/6.2/3.2): `UNKNOWN (PRINTER_CALIBRATION_UNVERIFIED, RESIN_IFU_LOT_UNVERIFIED, BUILD_NORMAL_ASSUMED)`, `md` unchanged. Verified VMS + both flags + explicit normal gives `PASS`, `failure_reasons=()`, with upstream `printer_calibration_verified=False` preserved.
4. **Drill-stop:** both triggers (`md["drill_stop"]` key, and seat with `sleeve_sources.seat=None`) return `UNKNOWN`, `(DRILL_STOP_HOUSING_NOT_MODELED,)`, `passed=False`, `md` unchanged, and the formatter outputs 3 clean lines. Fully verified inputs still give `UNKNOWN`.
5. **±axis invariance:** metrics are dict-equal and the status is unchanged.
6. **Single sleeve:** `UNKNOWN (CROSS_ARCH_SPAN_SINGLE_ANCHOR)` while fully verified. The footprint coordinates do not appear in the bundle repr.
7. **Anti-forgery:** `printer_calibration_verified=True`, `resin_ifu_lot_verified=True` and `precompensated=True` (each without VMS) all raise `VERIFIED_MODEL_SPEC_REQUIRED`. The flag-type probes (`1`, `np.bool_(True)`, `precompensated=1`, `np.bool_(False)`) all raise `INVALID_FLAG_TYPE`.
8. **ReviewGraph:** a subclass instance, an injected extra `__dict__` field and a plain `object()` are all rejected. Class-member tamper with `review_graph=None` raises `INVALID_CLASS_MEMBER`. A valid graph comes back unmutated (`(rg.a, rg.log)` deep-equal) with `review_graph_attached=True`.
9. **Formatter tamper (10 mutations × 2 base bundles):** every non-no-op mutation returns `QC_UNAVAILABLE`. That covers forged PASS, flipped attestation flags, flipped `build_normal_assumed`, emptied reasons, a negative metric, `drill_stop_detected` flipped on a normal bundle, an `upstream_status` mismatch and an extra adapter reason. Earlier sweep: `review_mode` tamper, PHI-name disclaimer, `diag.printer_calibration_verified=True`, `diag.status` flip, int `passed`, `/` in `resin_profile_id` and a `precompensated` mismatch are all rejected as well. `error_code` set and `bundle=None` both give the static UNKNOWN.
10. **F06 sweep:** 8 outputs (default, PASS, single-anchor, assumed-normal, drill-stop, RG-attached, static UNKNOWN, preset disclaimer). Every line passes `validate_clean_identifier(ascii_only=False, max_len=1024)`. There are 0 occurrences of `/ \ µ μ` and 0 of `calibrated`/`uncalibrated` (case-insensitive).
11. **Loader:** leaf symlink and parent-directory symlink give `SYMLINK_PATH_REJECTED`. Also probed: a 70 KB file gives `PRESET_FILE_TOO_LARGE`; a duplicate key gives `DUPLICATE_JSON_KEY`; `NaN` gives `NON_FINITE_JSON_CONSTANT`; `/` in the disclaimer gives `INVALID_DISCLAIMER`. A bytes-returning `__fspath__` and raw `bytes` both give `INVALID_PRESET_PATH`, and a missing file gives `UNREADABLE`. The error message does not echo the path or filename canary. **TOCTOU** (inode swapped via `os.replace` between lstat and `os.open`) gives `INVALID_FILE_DESCRIPTOR`.

### pytest

```
PYTHONPATH="$PWD:$PWD/slicer/ImplantVN" IMPLANTVN_DEMO_BUNDLE_DIR=… IVN_EXTERNAL_SAMPLES_DIR=…/outputs/demo_bundles
.venv/bin/pytest -o addopts="" -q tests/test_v2_211_adapter_guide_shrinkage_qc.py \
    tests/test_v2_123_guide_resin_shrinkage_and_ovality_qc.py tests/test_v2_145_fixation_pin_trajectory_and_safety_qc.py
185 passed in 74.94s
```

`-k real_clinical -rs` gives **2 passed, 0 skipped**, so `real_lower` and `real_upper` actually ran.

---

## 4. Pass/fail reasoning

- Diff hygiene is exact: 3 allowed files, base prefix byte-identical, no contract or core edits, Py3.9-clean, and unregistered standalone load works.
- All 12 Step 2 overrides are implemented and confirmed at runtime. The clinical-honesty invariants hold on every path: `draft_ai`, `requires_doctor_confirmation=True`, upstream `printer_calibration_verified=False`, `ESTIMATED`, and `preset_source="ivn_estimated_no_bsr_formula"`. The adapter can reach a PASS only with an explicit `ResinShrinkageModelSpec`, both attestations, an explicit build normal and at least 2 sleeves.
- The remaining items are a coordinated multi-field in-process bundle forgery (P3-1, same class accepted in #207), cosmetic local naming (P3-2), a narrow exception tuple (P3-3), and traceability/process notes (P3-4).

**Verification level (for the Lead):** synthetic analytical fixtures plus synthetic poses anchored on the real `real_lower`/`real_upper` CBCT_LPS mesh coordinates, run in the `.venv` Python on macOS. Not run in PythonSlicer, not run on Windows, and **no clinical acceptance**. The shrinkage coefficients and thresholds are `ESTIMATED` (no BSR formula) and need a doctor's confirmation.
