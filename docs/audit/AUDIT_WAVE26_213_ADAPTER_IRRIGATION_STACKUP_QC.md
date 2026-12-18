# AUDIT — Wave 26 Slice 8 · #213 ADAPTER-IRRIGATION-STACKUP-QC (Step 5, independent cross-ecosystem)

- **Audited SHA:** `52ad7b0e` (branch `team/WAVE26-ADAPTER-IRRIGATION`, audit worktree `AUDIT-WAVE26-213`)
- **Base `main` SHA:** `075f6a45`
- **Implementer:** Gemini 4 Neon High
- **Auditor:** Claude Opus 5.5 High · max5x
- **Date:** 2026-12-19
- **Reference:** Opus Step 2 review `wave26_c2_opus_review.md` (`X-1..X-8`, `213-1..213-5`, Trim 1–5)

## VERDICT: PASS

**P0: 0 | P1: 0 | P2: 1 | P3: 4**

There are no P0 or P1 findings. Every Step 2 must-fix that applies to #213 (`X-1`–`X-5`, `X-7`, `213-1`–`213-5`) is implemented and checked with independent probes. The single P2 is a hardening follow-up and does not block the merge. It is worth fixing in the next adapter touch because it can flip a geometry-derived FAIL into a PASS.

---

## Findings

### P2-1: Caller can override the guided height on a sleeveless stepped seat and silently flip FAIL → PASS
- **Location:** `slicer/ImplantVN/ImplantVNLib/logic/irrigation_drill_stackup_step.py:1921-1933` (dict override) and `:1935-1942` (a `DrillStackupToleranceSpec` instance supplies its own `guided_sleeve_height_mm`).
- **Defect:** in a sleeveless stepped seat (`sleeve_ref is None`, `seat` present), 213-2 says `guided_h = shoulder` (3.0 mm on real cases). The adapter computes that default, but a caller-supplied `guided_sleeve_height_mm` (dict key, or the required field of a `DrillStackupToleranceSpec`) replaces it with no cross-check against the seat geometry and no adapter reason. Upstream only bounds `guided_h ≤ sleeve_len` (`ivn/irrigation_drill_stackup_qc.py:696`).
- **Reproduced:** production research seat (6.2/3.2, coronal, shoulder 3.0, h = 8.0), explicit crest, valid vent, `kit_stackup_verified=True`, `sleeve_radial_play_mm=0.07`:
  - default `guided_h = 3.0` → **FAIL** (`angular_play = 2.672°`; `DRILL_ANGULAR_PLAY_EXCEEDED`, `APICAL_LATERAL_PLAY_EXCEEDED`)
  - dict `guided_sleeve_height_mm = 8.0` → **PASS** (`angular_play = 1.003°`, `failure_reasons = ()`)
- **Why not P1:** the key is explicitly allowed by 213-1 ("optional `guided_sleeve_height_mm`"). The caller already controls every other stack-up tolerance, including radial play. PASS still needs `kit_stackup_verified=True`, and the bundle stays `draft_ai` with `requires_doctor_confirmation=True`. So this does not open a new trust boundary. It does, however, let a plausible honest mistake through: pasting the catalog sleeve length into a sleeveless seat gives an optimistic PASS.
- **Recommended fix:** in the sleeveless stepped-seat branch (and for `DrillStackupToleranceSpec` entries without a metal sleeve), either reject `guided_h > shoulder geometry (+tol)` or add an adapter reason such as `GUIDED_SLEEVE_HEIGHT_CALLER_OVERRIDE` that downgrades PASS → UNKNOWN (X-5 rule) and is disclosed in line 3 of the formatter.

### P3-1: The X-3 seat-mismatch clause only fires when `sleeve_sources` is present
- **Location:** `irrigation_drill_stackup_step.py:1621-1627`, `:1664-1670`.
- `md["sleeve_sources"]` is optional. If it is absent, the `gp["seats"][i] is not None and ss[i]["seat"] is None` trigger cannot fire, and a stepped seat is evaluated normally. The probe confirmed this: popping `sleeve_sources` gives PASS. Production always writes `sleeve_sources` (`ivn/guide_pipeline.py:1510`), and drill-stop runs also write `md["drill_stop"]` (`guide_window_step.py:460`) or `provenance["drill_stop"]` (`ivn/guide_window.py:1195`). All three are checked, so this is defence in depth only. Suggestion: require `sleeve_sources` (fail closed) when any `gp["seats"][i]` is not `None`.

### P3-2: Dead branch for upstream `UNKNOWN`
- **Location:** `irrigation_drill_stackup_step.py:2110`. The upstream `irrigation_drill_stackup_diagnostics` only emits `PASS`/`FAIL` (`:634`), and the formatter (`:2272`) correctly rejects anything else. This is harmless and keeps the shared X-5 rule literal. Informational only.

### P3-3: The test file contains the raw substring `"import re"`
- **Location:** `tests/test_v2_213_adapter_irrigation_stackup_qc.py:38` (`from ImplantVNLib.logic import real_sample, reg_step`). The X-6 lock targets the step module source, which is clean (verified, 0 occurrences). The test file is not scanned by any lock. Cosmetic: if a future repo-wide scan includes `tests/`, switch to a parenthesized multi-line import.

### P3-4: Verification level of the real-case test
- **Location:** `tests/test_v2_213_adapter_irrigation_stackup_qc.py:1157-1283`. `real_lower`/`real_upper` load the real meshes and the production BSR seat preset values. The `GuidePipelineResult` itself is a hand-assembled stub (`SimpleNamespace` body), not a full `run_guide_pipeline` output, and it ran under `.venv` pytest, not `PythonSlicer`. `PythonSlicer` was not found in `/Applications/Slicer.app` on this host, so the standalone load was checked under `.venv` Python only. Record this as **"real-mesh, stub pipeline result, .venv"**, not as a full Slicer run.

---

## Step 2 override compliance matrix

| Item | Status | Evidence |
|---|---|---|
| X-1 load-time disclaimer validation | ✅ | `_a213_validate_preset_disclaimer` `:997-1024` runs `validate_clean_identifier(ascii_only=False, max_len=1024, allow_iso_utc=False, allow_dicom_geometry_keys=False)` plus a glued-F06 check, and rejects `/`, `\`, `µ`, `μ`. It is called at load (`:1289`) and again in the formatter (`:2223`). The probe disclaimer with "calibrated" appended → `QC_UNAVAILABLE` |
| X-2 nested sleeve paths | ✅ | `:1611-1619` checks the exact key sets for the placement and the nested `sleeve`. Dimensions are read only from `slv["sleeve"][...]` (`:1732-1756`). `lip None → 0.0`, otherwise `lip["height_mm"]` with an exact key set. `len == n_sleeves == len(guide.seats)` (`:1606-1613`) |
| X-3 drill-stop fail-closed | ✅ | `:1661-1681` checks `"drill_stop" in md`, `provenance["drill_stop"]`, or seat present with `ss.seat is None`. All return the non-raising `UNKNOWN`/`passed=False`/`DRILL_STOP_HOUSING_NOT_MODELED` bundle **before** stackups, p_cor, walls or guided_h are touched (even with `site_stackups=None`). See P3-1 |
| X-4 flag type and attestation echo | ✅ | `type(kit_stackup_verified) is bool` (`:1575`). `1`, `0`, `np.bool_`, `None` and `"True"` are all rejected with `INVALID_FLAG_TYPE`. The value is echoed as `caller_attested_kit_stackup`, with `review_mode="draft_ai"` and `requires_doctor_confirmation=True` on every bundle path |
| X-5 shared downgrade and formatter recompute | ✅ | `:2095-2117`. Upstream `diag` is not mutated (verdict goes in `upstream_status`). The formatter recomputes independently (`:2301-2329`) and fails closed on 12 tamper vectors (see log) |
| X-7 zero metadata echo | ✅ | Deep-copying `md` before and after the call gives `==`. The bundle JSON plus `qc_results` repr contains no `deadbeef`/`cafebabe`/`CANARY`/`mesh_sha256`/`prepared_digest`/`guide_preset`/`footprint` |
| 213-1 exact stack-up entries | ✅ | `:1698-1712` accepts only `type is DrillStackupToleranceSpec` or `type is dict` with the 9 mandatory keys plus the optional keys. `SimpleNamespace` and `dict` subclasses → `INVALID_STACKUP_ENTRY_TYPE`; an extra key → `INVALID_STACKUP_KEYS`; a missing key → `EXPLICIT_KIT_STACKUP_REQUIRED`. (Upstream already forbids `DrillStackupToleranceSpec` subclasses.) |
| 213-2 metal-sleeve dimensions / stepped seat / guided_h ≤ 0 | ✅ (see P2-1) | `:1879-1897`: if either dimension is missing, or the entry is a spec instance → `METAL_SLEEVE_DIMENSIONS_REQUIRED`. Stepped seat: `r_in = 0.5·chan_d = 1.6`, `guided_h = shoulder = 3.0` (probe). `guided_h ≤ 0` → non-raising `UNKNOWN (GUIDED_SLEEVE_HEIGHT_NON_POSITIVE)` (`:1906-1916`); no division by zero |
| 213-3 crest assumed / explicit crest | ✅ | Crest omitted (globally or per site, `None`) → `p_crest` = platform projection plus `BONE_CREST_ASSUMED_AT_PLATFORM`, which downgrades PASS → UNKNOWN even with `kit_stackup_verified=True`. An explicit crest gets the on-axis radial check (`OFF_AXIS_BONE_CREST`) and the coronal-exit check (`:1836-1852`) |
| 213-4 no `lip_height` cross-check; ref↔top consistency | ✅ | `sleeve_sources[i]["lip_height"]` is never read. `abs(|top−ref| − lip_h) ≤ 1e-6·(1+max|coord|)` plus axial/radial checks when `lip_h > 0` (`:1782-1797`). `p_cor = reference_point_lps` |
| 213-5 vents=None → honest FAIL | ✅ | `md["windows"]` is never read. `irrigation_vents=None` with BSR windows present → `FAIL`, `IRRIGATION_VENT_MISSING`, `has_any_irrigation_vent=False`. Formatter line 3 says the inspection windows are not irrigation vents |
| Trim 2 decorative knobs | ✅ | `assumptions` has only `default_has_irrigation_vent`, pinned to `false` by the loader (`:1296-1300`) |
| Trim 5 reused loader | ✅ | Symlink/junction chain, `O_NOFOLLOW`, ≤ 65536 bytes (lstat, resolved, fstat and read loop), double `(st_dev, st_ino)` check (resolved and fd), `type(raw) is str` after `fspath`, non-finite and duplicate-key JSON rejection |

## Hygiene verification

| Check | Result |
|---|---|
| `git rev-parse --short HEAD` | `52ad7b0e` ✅ |
| `git diff --stat 075f6a45..HEAD` | exactly 3 files: preset JSON (+25), step module (+1733), test (+1283) ✅ |
| Lines 1–658 of the step module vs base | byte-identical (`diff` empty) ✅ |
| `tests/contracts/`, `ivn/` | 0 changes ✅ |
| `"import re"` raw substring in the step module | 0 ✅ (see P3-3 for the test file) |
| Duplicate top-level def/class or `_a213_*` names | none ✅ |
| `ast.parse(feature_version=(3,9))` | clean; `from __future__ import annotations`; no PEP 604/585 runtime use in the appended block ✅ |
| Unregistered `spec_from_file_location` plus `exec_module` (no `sys.modules` entry) | succeeds; preset loads; `__slots__` class with no `@dataclass`, assignment raises `AttributeError` ✅ |
| Worktree after audit | clean apart from this report; nothing committed ✅ |

## Adversarial verification log

**pytest** (`.venv`, `-o addopts=""`, `PYTHONPATH=$PWD:$PWD/slicer/ImplantVN`, demo-bundle env vars set):
`tests/test_v2_213_adapter_irrigation_stackup_qc.py` + `tests/test_v2_154*.py` → **89 passed in 23.6 s**, 0 skipped. This includes `real_lower`/`real_upper`.

**Independent probe** (`/tmp/audit213/probe.py`, outside the repo): 54 recorded checks; 52 PASS on the first run. The other 2 were probe-authoring mistakes and PASS once corrected in the addendum. One reused an already-true kit flag; the other compared presets across two separately loaded module copies, where `__eq__` is intentionally strict on type.
- Static: no `import re`, no duplicate names, Py3.9 AST, no dataclass decorator on the preset class.
- Standalone unregistered load, and frozen preset.
- X-3: `md["drill_stop"]` → UNKNOWN; `ss.seat=None` with gp seat → UNKNOWN; the formatter shows `UNKNOWN (DRILL_STOP_HOUSING_NOT_MODELED)`.
- X-4: `1`, `0`, `np.bool_(True)`, `None` and `"True"` → `INVALID_FLAG_TYPE`.
- 213-1: SimpleNamespace, dict subclass, extra key and missing key all rejected.
- 213-2: metal sleeve with none, only-h, only-r and Spec instance → `METAL_SLEEVE_DIMENSIONS_REQUIRED`; stepped `r_in=1.6`, `guided_h=3.0`.
- Explicit crest + vent + `kit_stackup_verified=True` → `PASS`, and the formatter renders `PASS ·`.
- 213-3: crest omitted → UNKNOWN; per-site `[None]` → UNKNOWN.
- 213-5: `vents=None` with windows → FAIL `IRRIGATION_VENT_MISSING`.
- X-5 formatter tamper → `UNKNOWN (QC_UNAVAILABLE)` for each of these: status→PASS, passed→True, attest flip (kit=False bundle), crest flip, reasons dropped, `/` in disclaimer, "calibrated" in disclaimer, diag status→UNKNOWN, review_mode→approved, `passed=np.bool_`, vent flag flip, `error_code` set.
- X-7: md unchanged; zero echo.
- F06 sweep: every formatted line from PASS, UNKNOWN, FAIL and drill-stop bundles plus the disclaimer passes `validate_clean_identifier(ascii_only=False, …)` with no `/`, `\`, `µ`, `μ`, "calibrated" or "uncalibrated".
- Loader: leaf symlink and directory symlink → `SYMLINK_PATH_REJECTED`; bytes `PathLike` and raw `bytes` → `INVALID_PRESET_PATH`; 70000 B → `PRESET_FILE_TOO_LARGE`; duplicate key → `DUPLICATE_JSON_KEY`; NaN → `NON_FINITE_JSON_CONSTANT`. Error messages never echo the temp path. A valid copy in `/tmp` loads equal to the default.
- Exploratory: guided_h override 8.0 → accepted (P2-1); 11, 20 and 30 → rejected upstream (`> sleeve_len`). Without `sleeve_sources`, a stepped seat → PASS (P3-1).

**Not run:** `PythonSlicer` is not present on this host (`/Applications/Slicer.app` has no `PythonSlicer` binary), and there is no Windows run (see P3-4).

## Pass/fail reasoning

The diff is strictly append-only within the 3 permitted files, with a byte-identical base prefix and no contract or `ivn/` edits. Every Step 2 override for #213 shows up both in code and in runtime behaviour, and each fail-closed path (drill-stop, non-positive guided height, missing metal-sleeve dimensions, assumed crest, missing vents, unverified kit, formatter tamper) refuses to produce a PASS. The loader matches the hardened reference pattern, and the zero-echo and F06 guarantees hold on every output line. P2-1 is real: a caller override of a geometry-derived value can flip FAIL → PASS. But the review explicitly allowed that key, and PASS remains gated by caller kit attestation and the doctor-confirmation draft state, so it is a recommended follow-up rather than a merge blocker. With 0 P0 and 0 P1, the verdict is **PASS**.
