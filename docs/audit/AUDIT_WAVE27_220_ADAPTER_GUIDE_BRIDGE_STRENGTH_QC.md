# AUDIT — Wave 27 Slice 7 · #220 ADAPTER-GUIDE-BRIDGE-STRENGTH-QC (Step 5)

- **Audited SHA:** `613bd88c` (`team/WAVE27-ADAPTER-BRIDGE`, `feat(wave27): #220 ADAPTER-GUIDE-BRIDGE-STRENGTH-QC`)
- **Base `main` SHA:** `8750cd4e`
- **Auditor:** Claude Opus 5.5 High · max5x (independent cross-ecosystem Step 5; implementer was Gemini 4 Neon High)
- **Date:** 2026-12-19
- **Mode:** Read-only. No code or test edits and no commit. Probes ran from `/tmp/a220probe/` with `PYTHONDONTWRITEBYTECODE=1`, and `git status` stayed clean.

## VERDICT: PASS

**P0: 0 | P1: 0 | P2: 0 | P3: 5**

All Opus Step 2 overrides were verified by code reading and by independent runtime probes: X-A..X-D, 220-1..220-4 and T-2, with T-1 and T-4 honoured. None of the findings is a correctness or safety defect. All 5 P3 items are non-blocking notes.

---

## 1. Findings

| # | Sev | Location | Finding |
|---|---|---|---|
| F1 | P3 | `slicer/ImplantVN/ImplantVNLib/logic/guide_bridge_strength_step.py:2989` (`stepped_seat_detected`) | The optional 220-1 seat-bounding cylinder (`r = 0.5·max(outer_d, lip_d, seat_d)`) is not implemented. Probe: 2 seated sleeves 6.5 mm apart (seat Ø6.2, so the real seat wall is about 0.3 mm) gives body PASS → `UNKNOWN (STEPPED_SEAT_CAVITY_NOT_MODELED)`. This fails safe: there is no false PASS, but it does not surface a definite FAIL. Optional enhancement. |
| F2 | P3 | `guide_bridge_strength_step.py:3313-3330` (formatter X-D recompute) | X-D works against "clear reasons, keep flags": the probe falls back to `QC_UNAVAILABLE`. A coordinated forgery is not detectable, because the bundle is unsigned and the diagnostics carry no seat data: flip `stepped_seat_detected=False`, clear the reasons and set PASS, and the formatter renders PASS. This is inherent to the unsigned-bundle design shared with #211/#213/#214/#217, and the final gate is still `ReviewGraph == approved`. Not a regression. |
| F3 | P3 | `guide_bridge_strength_step.py:3336-3352` (metrics display) | The formatter does not cross-check displayed metrics against the verdict. Tampering `cases[0].metrics.min_inter_sleeve_bridge_wall_mm` from 0.5 to 9.99 on a FAIL bundle still renders `FAIL` with "Bề dày cầu nối nhỏ nhất: 9.99 mm". The verdict cannot be flipped, only the displayed number. Display-integrity nicety. |
| F4 | P3 | `tests/test_v2_220_adapter_guide_bridge_strength_qc.py:996-1116` | The real-case test loads `real_lower`/`real_upper` (vertex count ≥ 1000, arch extrema > 20 mm) and places sleeves at real LPS extrema. The `GuidePipelineResult` itself is hand-built with a 1-triangle body; `run_guide_pipeline` is not executed. The metadata schema matches the real pipeline (`ivn/guide_pipeline.py:1510-1515`, `ivn/guide_body.py:2010-2011`, `ivn/guide.py:283-291` `SleevePlacement`). The adapter is metadata-only, so this is acceptable. Record the verification level as "real coordinates + synthetic pipeline wrapper", not a full real-pipeline run. Wall-clock: real_lower 6.45 s, real_upper 2.87 s. |
| F5 | P3 | `guide_bridge_strength_step.py:2375-2380` (`_a220_coerce_adapter_float`) | NumPy scalar acceptance is duck-typed (`__module__.startswith("numpy")` plus a type-name allowlist), so a crafted class could pass the type gate. Its value is still forced through `float()` and the `isfinite` check, so the impact is negligible. Same pattern as earlier slices. |

---

## 2. Checklist verification

### 2.1 SHA and diff hygiene — PASS
- `git rev-parse --short HEAD` → `613bd88c`. ✅
- `git diff --stat 8750cd4e..HEAD` touches exactly 3 files, all additions:
  - `config/presets/guide_bridge_strength_qc_ivn.json` (+25)
  - `.../logic/guide_bridge_strength_step.py` (+1792)
  - `tests/test_v2_220_...py` (+1116)
- No edits to `tests/contracts/` or `ivn/guide_bridge_strength_qc.py`. ✅
- Base file is 1599 lines. `diff <(git show 8750cd4e:…) <(head -1599 …)` is empty, so lines 1–1599 are byte-identical. ✅
- AST (my own probe, not the PR test):
  - the pre-existing top-level binding sequence is an exact prefix of the new one;
  - **0** pre-existing names are rebound, there are **0** duplicate new names and **0** new `__all__ =` assignments (only `__all__.extend([...])` at :1748);
  - all new private symbols carry the `_a220_` prefix; the 5 public names are new.
- No `"import re"` substring and no `re.compile` anywhere. `"re" not in module.__dict__`. `@dataclass` does not occur in the appended region. `ast.parse(src, feature_version=(3,9))` is clean. ✅
- The test file contains no `subprocess` or `git` call (grep is empty). ✅

### 2.2 Opus Step 2 overrides
| Item | Status | Evidence |
|---|---|---|
| **X-A** frozen title | ✅ | `_a220_TITLE_PREFIX` at :1739 matches the frozen string exactly. A real upstream-FAIL bundle (overloaded wing) formats as 3 lines with line 1 = `QC cầu nối nhựa giữa ống dẫn và cánh vươn tự do của máng hướng dẫn: FAIL · ESTIMATED · draft_ai · nguồn ivn_estimated_no_bsr_formula · cần bác sĩ xác nhận`, not the fallback. |
| **X-B** frozen `__slots__` preset | ✅ | :1758-1838 uses plain `__slots__`. `__init_subclass__` raises `TypeError` (probe: subclass rejected). `__setattr__` and `__delattr__` raise `FrozenInstanceError` (probe confirmed). Tuple `__eq__`/`__hash__`. |
| **X-C** aliased imports and hardened loader | ✅ | Imports are `os as _a220_os_mod`, `stat as _a220_stat_mod`, `Path as _a220_Path`. `json`/`math` reuse existing aliases. Loader features: symlink chain walk over the lexical parents and the leaf, `O_NOFOLLOW`, `≤ 65536` bytes checked at lstat, resolved-lstat, fstat and while reading, and `(st_dev, st_ino)` compared twice (lstat vs resolved, lstat vs fstat). `disclaimer_vi` is checked with `validate_clean_identifier` at load. Probes: a symlinked dir and a symlinked leaf give `SYMLINK_PATH_REJECTED`; a 70 kB file gives `PRESET_FILE_TOO_LARGE`; a PHI-canary disclaimer gives `INVALID_DISCLAIMER`; a forged tier gives `EVIDENCE_TIER_MUST_BE_ESTIMATED`; a `bytes` path gives `INVALID_PRESET_PATH`; a directory and `/dev/null` give `NOT_REGULAR_FILE`. **No error message echoes the path, the canary or the PHI.** |
| **X-D** formatter recompute | ✅ | :3313-3330 recomputes `adapter_reasons` from the flags with the same `_a220_compute_adapter_reasons` / `_a220_resolve_effective_verdict` used by the adapter. Probes: "clear reasons, keep `stepped_seat_detected=True`" gives `QC_UNAVAILABLE`, and FAIL→PASS status tamper gives `QC_UNAVAILABLE`. |
| **220-1** stepped seat | ✅ | :2989 `stepped_seat_detected = any(st is not None …)` (drill-stop has already returned earlier). Probes: 2 seated sleeves 12 mm apart give upstream PASS → `UNKNOWN (STEPPED_SEAT_CAVITY_NOT_MODELED)`, and the same at 6.5 mm (real seat wall about 0.3 mm). With seats at 5.5 mm, upstream FAIL is kept as `FAIL` (reasons `INTER_SLEEVE_BRIDGE_TOO_THIN`, `STEPPED_SEAT_CAVITY_NOT_MODELED`) and formats as 3 lines with `FAIL` on line 1. |
| **220-2** body vs bounding | ✅ | :3062-3076. Lip-only FAIL (body wall 2.0 mm, Ø7 lip touching) gives PASS → `UNKNOWN (STEPPED_LIP_HOUSING_CLEARANCE_AMBIGUOUS)`. Body FAIL plus lip FAIL (5.8 mm) gives **`FAIL`** with `lip_clearance_ambiguous=False`, not UNKNOWN. |
| **220-3** sleeve cap | ✅ | :2908-2909 runs before any housing is built. `n_sleeves=33` raises static `sleeves: TOO_MANY_SLEEVES`. |
| **220-4** drill-stop | ✅ | :2848-2858 matches `guide_shrinkage_step.py:1783-1788` in logic, plus `guide.provenance["drill_stop"]` (the real key comes from `ivn/guide_window.py:1195`; the pipeline enforces a plain-dict provenance at `guide_pipeline.py:311`). Probes for `md["drill_stop"]`, provenance and seat-without-source-seat: each gives `UNKNOWN (DRILL_STOP_HOUSING_NOT_MODELED)` and formats as 3 lines. `md["drill_stop"]=None` is also treated as drill-stop (conservative, same as #211). |
| **T-2** | ✅ | :3079-3081. Surveyed 0-wing guide with no implant lengths, verified resin: **PASS**, `drill_reach_assumed=False`, no spurious UNKNOWN. Surveyed 1-wing guide gives `UNKNOWN (DRILL_REACH_TO_APEX_ASSUMED)`. The formatter recomputes the same predicate at :3221-3225. |
| **T-1 / T-4** | ✅ | The PR test uses a single AST prefix and identity check instead of a verbatim name list. The checklist is consolidated into 7 tests. |

### 2.3 Independent runtime verification
- `pytest -o addopts="" -q tests/test_v2_220_adapter_guide_bridge_strength_qc.py tests/test_v2_160*.py`, with `PYTHONPATH=$PWD:$PWD/slicer/ImplantVN` and `IMPLANTVN_DEMO_BUNDLE_DIR` = `IVN_EXTERNAL_SAMPLES_DIR` = `…/implantvn/outputs/demo_bundles`: **139 passed in 36.48 s**. Both real-case parametrisations executed and were not skipped (`-rs`): real_lower 6.45 s, real_upper 2.87 s.
- **Unregistered standalone `spec_from_file_location`** (module not in `sys.modules`):
  - module exec succeeds and the preset loads;
  - subclassing is rejected and the instance is frozen;
  - **`evaluate_guide_result_bridge_strength_qc` succeeds** (status PASS on a verified 2-sleeve fixture) and the formatter emits the frozen title. Unlike #219, this module has no `sys.modules` integrity assert on this path.
- **Default call** gives `UNKNOWN (RESIN_MECHANICS_UNVERIFIED, DRILL_REACH_TO_APEX_ASSUMED, CANTILEVER_WINGS_UNSURVEYED)`. There is no false PASS without attestation.
- **ReviewGraph:**
  - a `ReviewGraph` subclass and a bare `object()` both raise `review_graph: INVALID_REVIEW_GRAPH_TYPE`;
  - a genuine graph's `__dict__` is unchanged after evaluate.
- **F06 sweep:** all 13 codes (6 upstream + 7 adapter) pass `validate_clean_identifier(status_line, ascii_only=False, …)`. The joined "Lý do" line of every code passes, and the frozen title passes for PASS, FAIL, `UNKNOWN (QC_UNAVAILABLE)`, `UNKNOWN (DRILL_STOP_HOUSING_NOT_MODELED)` and `UNKNOWN (<all 7 adapter codes>)`.

## 3. Pass/fail reasoning
- **No false-PASS vector.** All the geometry gaps named in Step 2 (stepped seat, stepped lip, drill-stop housing, unsurveyed wings, assumed drill reach, unverified resin) downgrade PASS→UNKNOWN. Upstream `FAIL` is never masked: `_a220_resolve_effective_verdict` gives FAIL precedence.
- **Zero-echo loader and zero-mutation adapter.** Both are confirmed by probe.
- **Append-only diff.** Byte-identical base, no rebinding, Py3.9/`re` hygiene clean.
- **The 5 P3 notes are non-blocking.** F1 is an optional enhancement that already fails safe. F2 and F3 are inherent limits of an unsigned bundle, shared with prior slices and backstopped by the `ReviewGraph` approval gate. F4 is a verification-level label. F5 is negligible.

**VERDICT: PASS (P0 0 / P1 0 / P2 0 / P3 5) @ `613bd88c`.**
