# AUDIT — Wave 26 Slice 7 · #212 ADAPTER-PLACEMENT-DEVIATION-QC (V2-151 → chairside adapter)

- **Audited SHA:** `69b64c7b` (branch `team/WAVE26-ADAPTER-DEVIATION`, worktree `AUDIT-WAVE26-212`)
- **Base `main` SHA:** `075f6a45`
- **Implementer:** Gemini 4 Neon High
- **Auditor:** Claude Opus 5.5 High · max5x (independent cross-ecosystem Step 5)
- **Date:** 2026-12-19

## VERDICT: PASS

**P0: 0 | P1: 0 | P2: 1 | P3: 4**

Verification level: pure-Python adapter. Ran pytest plus inline probes in `.venv` on macOS. **Not** run in PythonSlicer on `real_lower`/`real_upper`. The adapter needs a real post-op pose and `reg_rmse_mm`, and the demo bundles contain neither. Not run on Windows. Not clinically accepted.

---

## Findings

### P2-1 — A global caller `default_symmetry_fold` counts as a "verified" clocking fold (literal 212-1 says per-site)
- `slicer/ImplantVN/ImplantVNLib/logic/placement_deviation_step.py:1659-1665` and `:1697-1706`. The behaviour is locked in by `tests/test_v2_212_adapter_placement_deviation_qc.py:512-526`.
- Opus 212-1 requires `CLOCKING_SYMMETRY_FOLD_UNVERIFIED` when index directions are given "without a per-site explicit fold". The adapter also treats an explicit call-level `default_symmetry_fold=k` as verified for **every** site (`fold_verified = caller_fold_override`).
- Probe: plan index 0°, placed index 60°, no per-site fold, `default_symmetry_fold=6`. Result: `status=PASS`, `adapter_reasons=()`. The same input without the override correctly gives `FAIL`, and a 3° roll without the override gives `UNKNOWN (CLOCKING_SYMMETRY_FOLD_UNVERIFIED)`.
- Why only P2: the preset trap that 212-1 targets is closed. The preset is pinned to `1` and the loader rejects `6` and `True`. The override must be an exact `int` in `_ALLOWED_FOLDS`, so it is an explicit caller attestation, the same class of trust as a per-site fold. The remaining risk is a UI that hard-codes one global fold across a mixed multi-site case. The bundle echoes `default_symmetry_fold` but does not mark it as caller-attested.
- Recommendation (non-blocking): either downgrade whenever a site's fold comes only from the call-level override, or echo `caller_attested_default_symmetry_fold: True` and show it in the formatter line.

### P3-1 — The formatter cannot detect a self-consistent rewrite of the adapter's *inputs*
- `placement_deviation_step.py:1993-2019`. The formatter recomputes X-5 from bundle fields. If `clocking_symmetry_fold_unverified`, or `reg_rmse_mm` together with `reg_uncertainty_measured`, are rewritten **consistently** along with `status`, `passed` and the reasons, the formatter renders `PASS`. Probes `TAMPER_FOLD_FLAG` and `TAMPER_RMSE_INPUT` confirmed this.
- This is inherent to an unsigned dict bundle and goes beyond X-5, which only requires recomputation and consistency checks. All partial tampers fail closed (see the log below). Informational.

### P3-2 — `__all__` is reassigned at top level (the only duplicate top-level AST name)
- `placement_deviation_step.py:811` uses `__all__ = [*__all__, ...]`. Functionally correct, and the test's duplicate-name lock deliberately excludes `__all__` (`test:876,880`). #207 used `__all__.extend(...)`. Cosmetic only. Every other top-level name is unique.

### P3-3 — WP gate precondition: `V2-212_DONE.md` missing
- `python3 scripts/check_wp_gate.py --wp V2-212` reports FAIL with a missing DONE file. This is a procedural gap, not a code defect: already-merged `V2-207` reports the identical FAIL in this worktree. The Lead must add `outputs/agent_mailbox/to_claude/V2-212_DONE.md`, or follow the Wave 26 convention, before merging into `main`.

### P3-4 — The registration guard band covers only coronal 3D, apical 3D and depth (as specified)
- `placement_deviation_step.py:1519-1539`. Spec-compliant with 212-2. Coronal-lateral, apical-lateral, angular and clocking metrics get no `+reg_rmse_mm` margin, so a lateral metric within `rmse` of its threshold can still PASS. Informational, for a possible future tightening.

---

## Checklist results

| # | Item | Result |
|---|---|---|
| 1 | `git rev-parse --short HEAD` == `69b64c7b` | ✅ |
| 1 | `git diff --stat 075f6a45..HEAD` touches only the 3 allowed files (+28 / +1385 / +1049) | ✅ |
| 1 | Lines 1–695 of `placement_deviation_step.py` byte-identical to base (`diff` of base vs `head -695`) | ✅ IDENT |
| 1 | Zero diff to `tests/contracts/`, `ivn/placement_deviation_qc.py` | ✅ |
| 1 | Zero duplicate top-level AST names (except `__all__`, P3-2) | ✅ |
| 1 | `"import re"` raw substring anywhere: **False** | ✅ |
| 1 | `implant_edit` substring anywhere: **False** (212-4) | ✅ |
| 1 | Py3.9 AST (`feature_version=(3,9)`) for the step file and the test file | ✅ |
| 1 | Unregistered `spec_from_file_location` + `exec_module` (no `sys.modules` entry) loads and the preset works | ✅ |
| 1 | Plain `__slots__` frozen preset class, no `@dataclass` appended after line 695; `__setattr__` raises | ✅ |
| 212-1 | Preset `default_symmetry_fold == 1`; loader rejects `6` and `True` (`DEFAULT_SYMMETRY_FOLD_MUST_BE_ONE`) | ✅ |
| 212-1 | Index directions without a fold: 3° roll → `UNKNOWN (CLOCKING_SYMMETRY_FOLD_UNVERIFIED)`; 60° → upstream FAIL (no aliasing) | ✅ (see P2-1) |
| 212-2 | `reg_rmse_mm`: `True`, `-0.1`, `100.5`, `NaN`, `"0.1"`, `np.float64` all rejected with static codes | ✅ |
| 212-2 | Omitted → `POSTOP_REGISTRATION_RMSE_UNMEASURED` (UNKNOWN) | ✅ |
| 212-2 | `0.6 > 0.5` → `FAIL (POSTOP_REGISTRATION_RMSE_EXCEEDED)` | ✅ |
| 212-2 | Coronal 3D 1.360 + 0.2 > 1.5 (upstream PASS) → `UNKNOWN (WITHIN_REGISTRATION_UNCERTAINTY)`; same pose with rmse 0.1 → PASS | ✅ |
| 212-2 | Shallow 0.9 + 0.2 > 1.0 and overdrill 0.7 + 0.2 > 0.8 → WITHIN_REGISTRATION_UNCERTAINTY; overdrill 0.5 + 0.2 → no reason | ✅ |
| 212-3 | Copy-plan (endpoint form, platform+axis form, with index) → `UNKNOWN (POSTOP_POSE_IDENTICAL_TO_PLAN)` | ✅ |
| 212-4 | Length 10 vs 11.5 (both pose forms) → upstream `FAIL (IMPLANT_LENGTH_DISCREPANCY_EXCEEDED)`, no override | ✅ |
| X-1 | Disclaimer passes `validate_clean_identifier(ascii_only=False, max_len=1024, allow_iso_utc=False, allow_dicom_geometry_keys=False)` at load; a PHI-name disclaimer and a `/` disclaimer → `INVALID_DISCLAIMER` | ✅ |
| X-1 | No `/`, `\`, `µ`, `μ`, `calibrated`, `uncalibrated` in the disclaimer or any formatter line (4 bundles swept); each line also re-validated by F06 inside the formatter | ✅ |
| X-4/X-5 | `upstream_status` kept; `diag["status"]` stays upstream (`UNKNOWN [CLOCKING_INDEX_MISSING]`), never mutated; effective status recomputed | ✅ |
| X-5 | Tamper: upstream FAIL→PASS, drop UNMEASURED reason, drop WITHIN_UNC + flag, edit site metric → all `UNKNOWN (QC_UNAVAILABLE)` | ✅ |
| Loader | `type(raw_fspath) is str` after `fspath` (bytes PathLike and raw bytes → `INVALID_PRESET_PATH`); leaf and parent-dir symlinks → `SYMLINK_PATH_REJECTED`; darwin `/var` `/tmp` `/etc` exempt; `O_NOFOLLOW`; 70 KB → `PRESET_FILE_TOO_LARGE`; double `(st_dev, st_ino)` (resolve + fstat); `NaN` → `NON_FINITE_JSON_CONSTANT`; duplicate key → `DUPLICATE_JSON_KEY`; `bool` rmse → `INVALID_NUMERIC_PARAMETER` | ✅ |
| Trim 2 | `max_postop_reg_rmse_mm` lives under an explicitly labelled `adapter_thresholds`, not `assumptions`; `assumptions` holds only `default_symmetry_fold` (pinned) | ✅ |
| Zero-echo | Missing path containing a name → static `UNREADABLE_PRESET_FILE`; PHI `case_tag` → `INVALID_CASE_TAG` | ✅ |
| ReviewGraph | Real `ReviewGraph` accepted with `__dict__` unchanged; a fake class is rejected | ✅ |
| Preset labels | `preset_source="ivn_estimated_no_bsr_formula"`, `ESTIMATED`, `draft_ai`, `requires_doctor_confirmation=true`, `RESEARCH ONLY` in the disclaimer | ✅ |

## Adversarial verification log (abridged)

```
pytest -o addopts="" -q tests/test_v2_212_adapter_placement_deviation_qc.py tests/test_v2_151*.py
  → 110 passed in 22.54s
pytest -o addopts="" -q tests/contracts
  → 382 passed, 4 warnings in 259.15s
HONEST_PASS (lat 0.3, roll 3° explicit fold 1, rmse 0.2) → upstream PASS, status PASS, adapter_reasons ()
missing rmse                → UNKNOWN ('POSTOP_REGISTRATION_RMSE_UNMEASURED',)
GUARD_C3 c3=1.3601 rmse 0.2 → upstream PASS → UNKNOWN ('WITHIN_REGISTRATION_UNCERTAINTY',)
guard_shallow 0.9 / overdrill 0.7 (rmse 0.2) → UNKNOWN ('WITHIN_REGISTRATION_UNCERTAINTY',)
copyplan (3 variants)       → UNKNOWN ('POSTOP_POSE_IDENTICAL_TO_PLAN',)
rmse 0.6                    → FAIL ('POSTOP_REGISTRATION_RMSE_EXCEEDED',)
FOLD_UNVERIFIED_SMALL       → upstream PASS → UNKNOWN ('CLOCKING_SYMMETRY_FOLD_UNVERIFIED',)
fold unverified 60°         → FAIL (no hex aliasing)
caller_global_fold6 60°     → PASS ()                       ← P2-1
LEN_MISMATCH                → FAIL ('IMPLANT_LENGTH_DISCREPANCY_EXCEEDED',)
tamper1..4                  → "QC độ lệch đặt implant sau mổ: UNKNOWN (QC_UNAVAILABLE) · ..."
TAMPER_FOLD_FLAG / TAMPER_RMSE_INPUT (consistent input rewrite) → PASS   ← P3-1
loader: fold6/bool-fold/phi-disc/slash-disc/dupkey/NaN/big/symlink/dir-symlink/bytes-PathLike/raw-bytes → all rejected (static codes)
standalone unregistered load: OK ('pd212_unreg' not in sys.modules)
check_wp_gate --wp V2-212   → FAIL: missing DONE file (same as merged V2-207)   ← P3-3
```

## Reasoning

All Opus Step 2 must-fixes that apply to #212 are implemented and confirmed at runtime: 212-1 (preset fold pinned to 1, unverified-fold downgrade), 212-2 (strict rmse type and range, UNMEASURED, EXCEEDED, and the guard band on coronal 3D, apical 3D, shallow and overdrill), 212-3 (copy-plan trap) and 212-4 (no `implant_edit`; length mismatch left to upstream). The same holds for X-1 (load-time disclaimer F06, formatter line F06 and banned characters), X-5 (shared downgrade function used by both adapter and formatter, upstream `diag` untouched, fail-closed `QC_UNAVAILABLE`), X-6 (no `import re` substring) and Trim 2 (`adapter_thresholds`). The diff is append-only after line 695 and confined to the 3 allowed files. Contracts and upstream are untouched. The module loads standalone without `sys.modules` registration.

No P0 or P1 found. The only real deviation is P2-1: a call-level fold override is trusted as an explicit attestation. It does not reopen the preset-default aliasing trap, so it is recommended but non-blocking. Before merging, the Lead must satisfy the WP-gate DONE-file precondition (P3-3).
