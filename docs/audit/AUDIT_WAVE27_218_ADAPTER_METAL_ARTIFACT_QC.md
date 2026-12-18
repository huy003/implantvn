# AUDIT — Wave 27 Slice 5 · #218 ADAPTER-METAL-ARTIFACT-QC (V2-146 chairside adapter)

- **Audited SHA:** `1edf00f3` (`1edf00f3c2139fc53564a05cfe2b781f364b7516`, branch `team/WAVE27-ADAPTER-METAL`, checked out in the audit worktree `team/AUDIT-WAVE27-218`)
- **Base `main` SHA:** `b60a7e90`
- **Implementer:** Gemini 4 Neon High
- **Auditor:** Claude Opus 5.5 High · max5x (independent Step 5 audit; different vendor and session from the implementer)
- **Date:** 2026-12-19
- **Mode:** read-only. No code or test edits and no commit. This report is the only file written.

## VERDICT: PASS

**Severity tally: `P0: 0 | P1: 0 | P2: 0 | P3: 5`**

All Opus Step 2 overrides `X-A..X-D` and `218-1..218-4` are implemented and verified by independent probes. Trims `T-1` and `T-3` are applied. No P0, P1 or P2 defect was found.

---

## Findings

| ID | Sev | Location | Finding | Recommended action |
|---|---|---|---|---|
| P3-1 | P3 | `slicer/ImplantVN/ImplantVNLib/logic/metal_artifact_step.py:2304-2330`, `:2451-2454` | **Inherent limit of an unsigned bundle.** X-D is satisfied: the formatter blocks the "clear reasons and keep flags" forgery. A caller can still flip *all* attestation flags together with `adapter_reasons`, `failure_reasons`, `status` and `passed` (for example `metal_segmentation_verified=True`, `scan_axis_calibrated=True`, reasons `()`, `PASS`). The probe confirmed the formatter then prints `PASS`. The `qc` cross-check is optional (`if qc_obj is not None`), so dropping the key also skips it. The attestation does not exist anywhere outside the dict, so a formatter cannot detect this. | No action for #218. If a stronger guarantee is ever needed, use an HMAC or seal over the bundle (cross-slice design item). `ReviewGraph == approved` remains the final safety gate. |
| P3-2 | P3 | `metal_artifact_step.py:1817-1866` (`_a218_derive_scan_axis_from_affine`) | The affine path uses volume k-column `r2` as `superior_axis_lps`, with no anatomical sign or orientation check. This is the same class of issue as 219-3. For #218 it **cannot produce a false PASS**, because this path always emits `CBCT_SCAN_AXIS_CONE_ANGLE_ASSUMED`, and `scan_axis_calibrated=True` with `volume_affine_lps` is rejected (`VERIFIED_SCAN_AXIS_REQUIRED`, verified by probe). A tilted or reoriented stack can at worst give a spurious FAIL, which is conservative. `scan_origin_lps` is informational only (probe: moving the origin by 500 mm leaves the metrics unchanged), as 218-2 requires. | Optional: sign-normalize `dot(r2,(0,0,1))>0` for parity with 219-3. Not required. |
| P3-3 | P3 | `metal_artifact_step.py:1715` vs `:1739`, `:1773` | Inconsistent NumPy duck-typing strictness. `_a218_coerce_float` accepts `type.__module__.startswith("numpy")`, while vec3 and affine require `== "numpy"`. A foreign class named e.g. `float64` in module `numpy_x` would pass the scalar gate. This is harmless in practice: the value goes through `float()`, then `isfinite`, then a range check, and nothing is echoed. | Use `== "numpy"` for consistency. |
| P3-4 | P3 | `metal_artifact_step.py:2229` | Dead defensive branch: `upstream_status == "UNKNOWN"`. `metal_artifact_diagnostics` only returns `PASS` or `FAIL` (`:1044`, `overall_status = "PASS" if n_failed == 0 else "FAIL"`). The formatter also rejects `diag_status` values outside {PASS, FAIL} (`:2372`), so an upstream UNKNOWN would fail closed to `QC_UNAVAILABLE`. Consistent and harmless. | None. |
| P3-5 | P3 | Process: commit `1edf00f3` message; `scripts/check_wp_gate.py --wp 218`; `tests/test_v2_218_adapter_metal_artifact_qc.py:44` | (a) `check_wp_gate.py --wp 218` reports **FAIL only because `outputs/agent_mailbox/to_claude/218_DONE.md` is missing**. This matches the Wave 26 convention (V2-206 P3-2, V2-212 P3-3). The DONE file is outside the 3-file slice scope. (b) The commit message is a single title line, with no body and no `REAL_CASES:` or verification-level line. (c) The test pins `_BASE_COMMIT = "876ea66b"`, not `b60a7e90`. I verified `git diff 876ea66b b60a7e90 -- metal_artifact_step.py ivn/metal_artifact_qc.py` is empty, so the byte-identity assertion is still valid. | Before merging, the Lead adds `218_DONE.md` with the exact verification tier: "synthetic targets and metal sources anchored on real_lower/real_upper CBCT_LPS affines; NOT PythonSlicer GUI; NOT Windows; NOT clinical". The Lead then re-runs the gate and puts the tier in the merge commit body. |

---

## 1. SHA and diff hygiene

| Check | Result |
|---|---|
| `git rev-parse --short HEAD` | `1edf00f3` ✅ |
| `git log b60a7e90..HEAD` | 1 commit (`1edf00f3`), cleanly on top of `b60a7e90` ✅ |
| `git diff --stat b60a7e90..HEAD` | Exactly 3 files: `config/presets/metal_artifact_qc_ivn.json` (+23), `metal_artifact_step.py` (+1472), `tests/test_v2_218_adapter_metal_artifact_qc.py` (+929) ✅ |
| `tests/contracts/`, `ivn/` touched | 0 files ✅ (so `ivn/metal_artifact_qc.py` is untouched) |
| Lines 1–1091 of the step file vs `b60a7e90` | `diff` empty: **byte-identical** ✅ (base 1091 lines → 2563 lines, append-only) |
| Pre-existing top-level rebinds (AST, base body vs appended body) | **0** ✅. The only appended `Expr` is `__all__.extend([...])` |
| New top-level symbols | All private ones are `_a218_`-prefixed. Public: `DEFAULT_METAL_ARTIFACT_QC_PRESET`, `MetalArtifactQCPreset`, `load_metal_artifact_qc_preset`, `evaluate_cbct_metal_artifact_qc`, `format_metal_artifact_qc_status` ✅ |
| `"import re"` / `re.compile` raw substring (whole file) | 0 ✅ |
| `numpy` import (AST) / `np` or `numpy` in module namespace | 0 / absent ✅ |
| `@dataclass` decorator anywhere | 0 ✅ |
| `ast.parse(..., feature_version=(3,9))` | clean ✅ |
| `git status` after audit | clean except this report ✅ |

## 2. Opus Step 2 overrides

| Item | Evidence | Status |
|---|---|---|
| **X-A** frozen title | `:2505-2508`, fallback `:1202-1205`. Probe: real upstream FAIL (`PLANNED_IMPLANT_IN_SCATTER_SLAB`, `CORRIDOR_SCATTER_OVERLAP_EXCEEDED`) gives **3 lines**, with line 1 exactly `QC vùng bóng nhiễu tán xạ và cầu vệt kim loại CBCT: FAIL · ESTIMATED · draft_ai · nguồn ivn_estimated_no_bsr_formula · cần bác sĩ xác nhận`, not the fallback. Test `test_07` and `test_12` (`:478-481`, `:905`) assert the same. | ✅ |
| **X-B** frozen `__slots__` preset | `:1218-1292`: plain class with `__slots__`, `__init_subclass__` raises `TypeError`, a `type(self)` guard in `__init__`, `FrozenInstanceError` alias on set/del, tuple `__eq__`/`__hash__`. Probe: subclass gives `TypeError`, setattr gives `FrozenInstanceError`, there is no `__dict__`. (`object.__setattr__` bypass is inherent to the #211 pattern and out of scope.) | ✅ |
| **X-C** aliased imports and hardened loader | `:1100-1106`: `os`, `stat`, `Path`, `sys`, `Union`, `Mapping` imported only under `_a218_*` aliases. `json` and `math` are reused through `_a218_JSON_LOADS`, `_a218_ISFINITE` and the other pinned bindings. Loader `:1435-1660`: `type(raw_fspath) is str` after `fspath`; lexical symlink/junction chain walk (relative and anchored); `lstat` S_ISREG; `resolve(strict)` with (st_dev, st_ino) equal to lstat; `O_NOFOLLOW` open; `fstat` (st_dev, st_ino) equal to lstat, which makes the TOCTOU check double; bounded read ≤ 65536; strict JSON (duplicate keys, NaN/Inf constants); exact key sets; load-time `validate_clean_identifier` on `disclaimer_vi` (`:1367-1385`). | ✅ |
| **X-D** formatter recomputation | `:2467-2477` recompute `adapter_reasons` from the bundle's own flags, plus Rule-5 re-derivation `:2479-2498`. Probe: clearing reasons while keeping flags (with or without a forged PASS) gives `QC_UNAVAILABLE`; FAIL→UNKNOWN downgrade gives `QC_UNAVAILABLE`; impossible attestation combos give `QC_UNAVAILABLE`. | ✅ (see P3-1 for the inherent limit) |
| **218-1** | `:1194` `"METAL_SEGMENTATION_UNVERIFIED"`. `METAL_THRESHOLD_SCALE_UNVERIFIED` appears nowhere in the file. | ✅ |
| **218-2** | `:1805-1814`: `type(d) is int`, `0 < d ≤ 1e6`. Probe rejects `(0,1,1)`, `(1,-2,3)`, `1.0`, `True`, `np.int64`, length 2, `str`, `2**40`, all with static `volume_shape_zyx: INVALID_VOLUME_SHAPE`. `scan_origin_lps` is informational only (P3-2 probe). | ✅ |
| **218-3** | `test_12` honest FAIL at canine/premolar span 36 mm ≤ 45 mm (`tests/…:880`). Independent probe FAIL uses `PLANNED_IMPLANT_IN_SCATTER_SLAB`. | ✅ |
| **218-4** | `_a218_verify_review_graph` (`:1663-1706`) is token-for-token identical to `guide_bridge_strength_step.py:1067-1108` `_inspect_review_graph_readonly`, apart from the `_a218_` prefixes and the error class. It has zero cross-step imports; the only new upstream imports are `ivn.metal_artifact_qc.evaluate_metal_artifact_qc` and `ivn.review._AuditLogList`. | ✅ |
| T-1 / T-3 | One AST no-rebind test (`test_01`); shape-centre math skipped, `affine[:3,3]` used directly. | ✅ |

## 3. Independent runtime verification

Environment: `.venv/bin/python` / `pytest -o addopts=""`, `PYTHONPATH="$PWD:$PWD/slicer/ImplantVN"`, `IMPLANTVN_DEMO_BUNDLE_DIR` = `IVN_EXTERNAL_SAMPLES_DIR` = `implantvn/outputs/demo_bundles`, `PYTHONDONTWRITEBYTECODE=1`.

```
pytest tests/test_v2_218_adapter_metal_artifact_qc.py tests/test_v2_146_cbct_metal_artifact_scatter_qc.py
→ 82 passed in 57.36s  (0 skipped)
test_12[real_lower] 6.88s · test_12[real_upper] 2.84s  → ran, NOT skipped
check_wp_gate.py --wp 218 → FAIL: missing outputs/agent_mailbox/to_claude/218_DONE.md only (P3-5)
```

### Adversarial probe log

The probe script lives outside the repo at `/tmp/a218probe/probe.py`. Every line below reported PASS.

- **Unregistered standalone load:** `spec_from_file_location("a218_unreg_probe", …)`. The module is absent from `sys.modules` before `exec_module`, after it, and at the end of the run. Under that load, `load_metal_artifact_qc_preset()`, `evaluate_cbct_metal_artifact_qc(...)` and `format_metal_artifact_qc_status(...)` all **succeed**.
- **Preset class:** `__slots__` with no `__dict__`; setattr gives `FrozenInstanceError`; subclassing gives `TypeError`.
- **Verdicts:**
  - verified inputs give `PASS ()`;
  - unverified metal gives `UNKNOWN`, with `METAL_SEGMENTATION_UNVERIFIED`;
  - the affine path with an `np.ndarray` 4×4 gives `UNKNOWN (CBCT_SCAN_AXIS_CONE_ANGLE_ASSUMED)`.
- **Affine rejections:** reflection gives `NON_RIGHT_HANDED_AFFINE`, shear gives `NON_ORTHONORMAL_AFFINE`, bool dtype gives `INVALID_AFFINE_TYPE`, NaN gives `NON_FINITE_NUMBER`.
- **Attestation guards:** a calibrated attestation on the affine path is rejected; a verified-metal attestation without sources is rejected.
- **Spoofed ReviewGraph:**
  - a duck object and a `ReviewGraph` subclass give `INVALID_REVIEW_GRAPH_TYPE`;
  - a class-level `log` property shadow gives `DESCRIPTOR_SHADOWING_DETECTED`, and the descriptor never ran;
  - a malformed `a` gives `MALFORMED_CONTAINERS`;
  - a real graph's `vars()` snapshot is unchanged after `evaluate`.
- **Loader, with a PHI-like secret in the file name:**
  - leaf symlink and parent-dir symlink give `SYMLINK_PATH_REJECTED`;
  - a file over 65536 bytes gives `PRESET_FILE_TOO_LARGE`;
  - a FIFO gives `NOT_REGULAR_FILE`;
  - a bytes `__fspath__`, an int path and a bytes path give `INVALID_PRESET_PATH`;
  - a missing file gives `UNREADABLE_PRESET_FILE`;
  - a PHI-like `disclaimer_vi` gives `DISCLAIMER_POLICY_REJECTED`;
  - duplicate keys give `DUPLICATE_JSON_KEY`; NaN gives `NON_FINITE_JSON_CONSTANT`;
  - an inode swap between `lstat` and `os.open` (module-alias patch) gives `INVALID_FILE_DESCRIPTOR`.
  - None of these messages echoes the path, the secret or the directory, and every one has `__cause__ is None` (zero-echo).
- **F06 sweep:** every legal combination of {explicit axis, affine} × {calibrated} × {surveyed} × {verified} × {dataclass targets, dict targets without radius} × {PASS geometry, FAIL geometry} was run, **36 combos** in total. All produced 3 non-fallback lines with the badge equal to `bundle["status"]`. Every line passes `validate_clean_identifier(status_line, ascii_only=False, max_len=1024, allow_dicom_geometry_keys=False)`, and every bundle minus `qc` is JSON-serializable.

## 4. Pass/fail reasoning

- **No P0 or P1.** The adapter is append-only (lines 1–1091 byte-identical), pure stdlib and Py3.9-clean. It has zero rebinds and zero contract or upstream edits.
- **Rule 5 holds** (FAIL > UNKNOWN > PASS).
  - Every assumption path (affine-derived axis, unverified axis, unsurveyed or unverified metal, assumed radii) downgrades PASS to UNKNOWN, and upstream FAIL is kept.
  - Attestation flags cannot be asserted without the backing input.
- **The formatter fails closed.** Tampering with governance fields, diagnostics invariants, the `qc` cross-check, recomputed reasons or the Rule-5 verdict gives the static `UNKNOWN (QC_UNAVAILABLE)` line. A real FAIL renders as an honest 3-line FAIL.
- **No P2.** The remaining items are an inherent design limit (P3-1), conservative-only geometry notes (P3-2), cosmetic consistency (P3-3, P3-4) and the standard pre-merge mailbox and gate step (P3-5).

**Verification tier (stated exactly):** synthetic, analytical and adversarial unit tests, plus synthetic targets and metal sources anchored on the real anonymized `real_lower`/`real_upper` CBCT_LPS affines and arch geometry. This was **NOT** run in PythonSlicer, **NOT** on Windows, and is **NOT** clinically accepted. Output stays `ESTIMATED · draft_ai · RESEARCH ONLY`, and `ReviewGraph == approved` remains the final gate.
