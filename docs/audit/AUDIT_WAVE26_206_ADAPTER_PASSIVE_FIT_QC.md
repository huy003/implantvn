# AUDIT — Wave 26 Slice 1 `#206 ADAPTER-PASSIVE-FIT-QC` (V2-110 chairside adapter + hardened preset)

- **Audited SHA:** `3382ff31` (branch `team/WAVE26-ADAPTER-PASSIVE-FIT`, audit worktree `AUDIT-WAVE26-206`)
- **Base `main` SHA:** `075f6a45`
- **Implementer:** Gemini 4 Neon High
- **Auditor:** Claude Opus 5.5 High · max5x (independent cross-ecosystem Step 5)
- **Date:** 2026-12-19
- **Reference:** `wave26_c1_opus_review.md` (Step 2 items `X-1..X-8`, `206-1..206-4`, Trim 1–4)

## VERDICT: PASS

**P0: 0 | P1: 0 | P2: 1 | P3: 3**

Nothing blocks the merge. I checked every Step 2 override in scope (`206-1..206-4`, `X-2`, `X-3`, `X-4`, `X-5`, `X-7`, `X-8`) in the code and confirmed each one with an independent runtime probe. The one P2 is a usability problem that comes from upstream and fails safe: the default mode almost never reaches PASS. It cannot forge a PASS. The Lead should track it before the UI is wired up.

---

## 1. Findings

| ID | Sev | Location | Finding | Recommendation |
|---|---|---|---|---|
| P2-1 | P2 | `config/presets/passive_fit_qc_ivn.json:14` (`default_optimize_mua_angles: true`) × `slicer/ImplantVN/ImplantVNLib/logic/passive_fit_step.py:1537` × upstream `ivn/passive_fit_qc.py:1234-1245` | The engine ranks MUA candidates by residual corrected-divergence half-angle first. `sum_mua` only breaks exact ties (≤1e-12), and there is no tolerance band. So in the preset's **default** optimize mode, almost-parallel implants still get angled MUAs on **every** site. **Probe:** 4 mandibular implants with tilts `(0,1,0,0)°` select `(17,17,17,17)`. With `(0,±0.5,0)°`, `(0,±3,0)°` or `(−10,0,0,10)°` it selects `(30,30,30,30)`, and the reported draw path is tilted about 30° (`(0,−0.5,0.866)`). The 206-3 downgrade then turns these into `UNKNOWN (ANGLED_MUA_HEX_INDEX_UNCONFIRMED)`, so in default mode **PASS is reachable only for exactly parallel axes**. Line 2 also prints "Góc MUA lớn nhất: 30.0 độ" for near-parallel implants, which is clinically misleading. It fails safe: the status is never PASS. Fixed mode (`optimize_mua_angles=False`) gives PASS on all of these cases. | Owner or Lead decision, in a follow-up WP: **(a)** set the preset default to `default_optimize_mua_angles: false` and make optimize opt-in, or **(b)** open an upstream V2-110 WP that adds a labelled `ESTIMATED` residual tolerance band preferring the smallest `sum_mua`, which needs a sourced tolerance. Add a near-parallel regression test either way. `ivn/passive_fit_qc.py` is out of scope for #206 and must not be edited here. |
| P3-1 | P3 | `passive_fit_step.py:1593-1841` | The formatter re-checks the 206-3 and X-5 consistency, and every single-field tamper I tried was rejected (forged PASS on an angled bundle, emptied FAIL reasons). The bundle is still a plain `dict`, though, and `diag` is a plain `dict` that is not re-derived from `bundle["qc"]`. A *coordinated* in-process rewrite of both `diagnostics` and the bundle fields would render a PASS line. The adapter never produces such a bundle. This is the same class as `#207 P3-1`. | Optional later: return an opaque or frozen result, or keep a module-private registry of bundles the adapter created. `ReviewGraph == approved` remains the final gate. |
| P3-2 | P3 | process (`scripts/check_wp_gate.py --wp V2-206 --base 075f6a45`) | The gate reports `FAIL` **only** because `outputs/agent_mailbox/to_claude/V2-206_DONE.md` is missing. That is expected, since the slice scope is limited to 3 files. Neither commit message has a `REAL_CASES:` line. The X-6 wording appears in the test header (`tests/test_v2_206_adapter_passive_fit_qc.py:16`, `:994`). | Before merging, the Lead adds the DONE note with the X-6 wording "synthetic multi-site poses on real-bundle CBCT_LPS anatomy" and the test-injected wording, then re-runs the gate. |
| P3-3 | P3 | repository-wide grep | `evaluate_multi_implant_passive_fit_qc` and `format_passive_fit_qc_status` have no callers outside the test file. There is no pipeline or Slicer UI wiring yet (CLAUDE.md BSR principle 2). This matches the slice scope of adapter plus preset. | Track UI and pipeline wiring in `docs/PARITY_BACKLOG.md` for the next wave. Resolve P2-1 first, otherwise the chairside panel will show UNKNOWN in almost every case. |

Informational (not a finding): `AMBIGUOUS_MUA_ANGLE_MODE` also fires when only `site_mua_rotation_dirs_lps` is given in optimize mode (`passive_fit_step.py:1336-1337`). This is stricter than the 206-3 wording, but it is documented in the docstring and fails closed, so it is acceptable.

---

## 2. Checklist verification

### 2.1 SHA and diff hygiene
| Check | Result |
|---|---|
| `git rev-parse --short HEAD` | `3382ff31` ✅ |
| `git diff --stat 075f6a45..HEAD` | Exactly 3 files: `config/presets/passive_fit_qc_ivn.json` (+23), `passive_fit_step.py` (+1385), `tests/test_v2_206_adapter_passive_fit_qc.py` (+1119) ✅ |
| `passive_fit_step.py` lines 1–456 against base | `diff` is byte-identical ✅ (base file = 456 lines, new = 1841) |
| `tests/contracts/` and `ivn/passive_fit_qc.py` | Zero diff ✅ |
| X-3: duplicate top-level AST names | **0** ✅. All new names are `_a206_`-prefixed except the 5 intended public APIs (`DEFAULT_PASSIVE_FIT_QC_PRESET`, `PassiveFitQCPreset`, `load_passive_fit_qc_preset`, `evaluate_multi_implant_passive_fit_qc`, `format_passive_fit_qc_status`), and none of them collide. No `_ORIG_*` is rebound. `__all__` is extended, not reassigned. |
| X-8: `re` import / ortho tokens | No `re` import node, and `"brack"+"ets"` / `"invisa"+"lign"` match count (case-insensitive, whole file) = **0** ✅ |
| X-7: numpy | Still only the pre-existing function-local `import numpy` (L235). The appended block duck-types through `type(v).__module__` and `__name__` and does not import numpy ✅ |
| Py3.9 | `from __future__ import annotations` is present, and `ast.parse(feature_version=(3,9))` succeeds ✅ |
| Unregistered standalone `spec_from_file_location` | Loads and `load_passive_fit_qc_preset()` succeeds with nothing added to `sys.modules` ✅. The preset class is a plain `__slots__` class and is immutable: `__setattr__` raises `AttributeError`. No `@dataclass`. |

### 2.2 Step 2 overrides
| Item | Evidence | Result |
|---|---|---|
| 206-1 | The signature is `sites, optimize_mua_angles, site_mua_angles_deg, site_mua_rotation_dirs_lps, screw_channel_radius_mm, preset_path, case_tag, review_graph`, with no `measured_sheffield_verified` and no `allowed_mua_angles_deg`. `sheffield_gap_measured` is hard-coded `False` and disclosed in line 3. | ✅ |
| 206-2 | `_assert_not_monkeypatched()` is the first statement (L1310-1313) and is wrapped to the static `MONKEYPATCH_DETECTED`. `json.loads` and the guard are bound at module load (`_a206_JSON_LOADS`, `_a206_VALIDATE_CLEAN_ID`). The base guard is unchanged. | ✅ |
| 206-3a | Default optimize (preset `true`) plus `site_mua_angles_deg` gives `AMBIGUOUS_MUA_ANGLE_MODE`. Explicit `True` plus angles gives the same. | ✅ |
| 206-3b | Fixed mode with 17° and no direction gives `MISSING_ROTATION_DIR_FOR_FIXED_ANGLED_MUA`. A direction collinear with the axis gives the same (perp-norm check L1460-1473). | ✅ |
| 206-3c | `(−20,0,0,20)°` optimize: upstream `PASS`, adapter `UNKNOWN`, `failure_reasons=adapter_reasons=("ANGLED_MUA_HEX_INDEX_UNCONFIRMED",)` | ✅ |
| 206-3d | 1 site: `UNKNOWN (INSUFFICIENT_SITES_FOR_PASSIVE_FIT)` passes through, `adapter_reasons=()` | ✅ |
| 206-4 | `axis_lps` is negated to coronal (L1418-1422). The draw path is reported as `optimal_draw_path_coronal_lps=(0,0,1)` for the mandible, with `draw_path_convention="apical_to_coronal_lps"`. **Flip invariance:** in 8 configs × {optimize, fixed}, negating every input axis left the status unchanged (8/8 OK). | ✅ |
| X-2 | Every `_a206_VALIDATE_CLEAN_ID` call passes `field_name=` as a keyword and `allow_dicom_geometry_keys=False` (disclaimer, preset_id, case_tag, site_id, map keys, status lines). | ✅ |
| X-4 | Spec construction, evaluation and diagnostics catch `PassiveFitQCError`, `PassiveFitStepError`, `PhiF06GuardError`, `ValueError` and `TypeError`, and raise a static `PassiveFitStepError("passive_fit_qc: <CODE>") from None` (L1499, L1516, L1527). | ✅ |
| X-5 | Upstream FAIL `(−70,0,0,70)°` optimize: `status=FAIL` and `failure_reasons` equal the upstream `(DRAW_PATH_DEVIATION_EXCEEDED, PAIRWISE_DIVERGENCE_EXCEEDED, NO_VALID_MUA_CORRECTION)` unchanged. `adapter_reasons=(ANGLED_MUA_HEX_INDEX_UNCONFIRMED,)`. Line 3 reads "Giả định: FAIL tính trên giá trị giả định (ANGLED_MUA_HEX_INDEX_UNCONFIRMED); …". A fixed-mode FAIL still lists the catalog and Sheffield assumptions in line 3. | ✅ |
| X-8 / F06 | All 14 emitted lines (PASS, UNKNOWN-angled, FAIL ×2, single-site, static fallback) plus the preset disclaimer contain no `/`, `\`, `µ` or `μ`, and every one passes `validate_clean_identifier(..., allow_dicom_geometry_keys=False)`. | ✅ |
| Preset loader | `parents[4]` resolves to the repo root. Rejections: leaf symlink and parent-directory symlink give `SYMLINK_PATH_REJECTED`. Raw `bytes` and a `bytes`-returning `PathLike` give `INVALID_PRESET_PATH`. 65537 B gives `PRESET_FILE_TOO_LARGE`. `NaN` gives `NON_FINITE_JSON_CONSTANT`. A duplicate key gives `DUPLICATE_JSON_KEY`. Source `bsr_observed` gives `INVALID_PRESET_SOURCE`. `/` in the disclaimer gives `DISCLAIMER_POLICY_REJECTED`. A `bool` parameter gives `INVALID_NUMERIC_PARAMETER`. A FIFO gives `NOT_REGULAR_FILE`. **TOCTOU:** swapping the file inside `os.open` gives `INVALID_FILE_DESCRIPTOR`, so the `(st_dev, st_ino)` check works. **Zero-echo:** a path containing `SECRETNAME_Nguyen` is not echoed. `O_NOFOLLOW` is used, and the darwin `/var`, `/tmp`, `/etc` exemption applies to exactly those 3 roots. | ✅ |
| ReviewGraph | A subclass spoof and a duck-typed object both give `INVALID_REVIEW_GRAPH` (exact `type` check). A real `ReviewGraph` gives PASS, and its `__dict__` is unchanged. | ✅ |
| Monkeypatch | Patching `_pqc.evaluate_multi_unit_passive_fit_qc` or `json.dumps` gives `MONKEYPATCH_DETECTED`. Patching `json.loads` after load has no effect because of the bound copy. | ✅ |
| Trim 2 | 23 test functions, within the 20–25 target. | ✅ |
| Trim 4 | There is no existing `_canon_key` in `passive_fit_step.py` or `ivn/passive_fit_qc.py`. `_a206_canonical_dup_key` reuses `_pqc._DASH_MAP` read-only. | ✅ acceptable |

---

## 3. Adversarial verification log

Environment: macOS (darwin), `.venv` of the main repo, `PYTHONPATH="$PWD:$PWD/slicer/ImplantVN"`, `LANG/LC_ALL=en_US.UTF-8`, `PYTHONUTF8=1`, `IMPLANTVN_DEMO_BUNDLE_DIR=IVN_EXTERNAL_SAMPLES_DIR=…/implantvn/outputs/demo_bundles`.

```
pytest -o addopts="" -q tests/test_v2_206_adapter_passive_fit_qc.py tests/test_v2_110*.py -rs
→ 180 passed in 50.12s (0 skipped; real_lower/real_upper test_22 executed)
```

The inline probes are throwaway scripts in `/tmp/a206probe/`, outside the repo:
- `probe.py`: unregistered standalone load, signature, frozen preset, 206-3 a/b/c/d, flip invariance (8 cases), X-5 disclosure, formatter tamper ×2, F06 sweep (14 lines), monkeypatch ×3, ReviewGraph ×3, loader ×13 (symlink leaf and parent, bytes, bytes PathLike, oversize, NaN, dup-key, source, slash, bool, FIFO, zero-echo, TOCTOU swap). Every result is as expected.
- `probe2.py`: near-parallel optimize sweep (this produced P2-1) and the upstream-FAIL line-3 disclosure.

Selected P2-1 evidence (default preset, mandible FDI 36, 34, 44, 46, platforms 12 mm apart):
```
(0,1,0,0)      UNKNOWN  upstream PASS  sel=(17,17,17,17)  corr=0.00  draw=(-0.008,-0.292,0.956)  fixed: PASS
(0,3,-3,0)     UNKNOWN  upstream PASS  sel=(30,30,30,30)  corr=0.14  draw=(0.0,-0.499,0.867)     fixed: PASS
(-10,0,0,10)   UNKNOWN  upstream PASS  sel=(30,30,30,30)  corr=1.50  draw=(0.0,0.488,0.873)      fixed: PASS
(0,0,0,0)      PASS     upstream PASS  sel=(0,0,0,0)      corr=0.00  draw=(0,0,1)
```

`scripts/check_wp_gate.py --wp V2-206 --repo . --base 075f6a45` reports `FAIL` only for the missing DONE file (P3-2).

**Verification level:** unit and synthetic tests, plus synthetic multi-site poses on the real-bundle CBCT_LPS anatomy of `real_lower` and `real_upper` (X-6). Nothing was run in PythonSlicer GUI or on Windows, and there has been no clinical acceptance.

---

## 4. Pass/fail reasoning

- **No P0 or P1.** No PASS can be forged: angled auto-selection always downgrades, the formatter independently re-derives the decision table, and bypass flags are absent. Every error is fail-closed, static and zero-echo. Base lines 1–456 and the contracts are untouched. All 180 tests pass, including the real-bundle case.
- **P2-1** is a usability defect: with the default preset, PASS is effectively unreachable and line 2 shows misleading angled-MUA numbers. It comes from the upstream V2-110 ranking that this slice may not edit, and it fails safe as `UNKNOWN`. I recommend fixing it before the Slicer UI is wired up (P3-3), not before this merge.
- **P3-1..P3-3** are optional hardening and process items.

**VERDICT: PASS** (`P0: 0 | P1: 0 | P2: 1 | P3: 3`). Merge once the Lead adds the DONE note with the X-6 wording (P3-2), and log P2-1 as a follow-up WP for an Owner decision.
