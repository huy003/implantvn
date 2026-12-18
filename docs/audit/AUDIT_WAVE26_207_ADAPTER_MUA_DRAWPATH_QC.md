# AUDIT — Wave 26 Slice 2 `#207 ADAPTER-MUA-DRAWPATH-QC` (V2-141 chairside adapter + hardened preset)

- **Audited SHA:** `559b47e8` (branch `team/WAVE26-ADAPTER-MUA-DRAWPATH`, audit worktree `AUDIT-WAVE26-207`)
- **Base `main` SHA:** `f8dddb5f`
- **Implementer:** Gemini 4 Neon High
- **Auditor:** Claude Opus 5.5 High · max5x (independent cross-ecosystem Step 5)
- **Date:** 2026-12-19
- **Reference:** `wave26_c1_opus_review.md` (Step 2 items `X-1..X-8`, `207-1..207-2`, Trim 1–4)

## VERDICT: PASS

**P0: 0 | P1: 0 | P2: 0 | P3: 4**

No blocking defects. Every Step 2 override in scope (`207-1`, `207-2`, `X-2`, `X-3`, `X-4`, `X-5`, `X-8`) was checked in the code and with an independent runtime probe. The P3 items below are optional hardening and usability notes.

---

## 1. Findings

| ID | Sev | Location | Finding | Recommendation |
|---|---|---|---|---|
| P3-1 | P3 | `slicer/ImplantVN/ImplantVNLib/logic/mua_drawpath_step.py:2047-2156` | The formatter re-checks Rule 5 consistency and blocks every single-field tamper probed: UNKNOWN→PASS, FAIL→PASS, dropping `adapter_reasons` on FAIL, an int-typed preset float, and an unmeasured row height that differs from the assumed value. The bundle is still a plain `dict`, though. A *coordinated* forgery that sets `collar_heights_measured=True` and `site_angles_confirmed=True` and rewrites `status/passed/reasons` while leaving the assumed values in place (2.0 mm, 0°) renders a PASS line saying "đã nhập đo thực tế". The formatter cannot tell real measurements from assumed ones. The adapter itself never produces such a bundle; it would take an in-process caller deliberately rewriting the dict. | Optional later: return a frozen or opaque result type, or keep a module-private registry (`id`/`WeakSet`) of bundles the adapter created and have the formatter accept only those. Not required for this slice. `ReviewGraph == approved` remains the final gate. |
| P3-2 | P3 | `mua_drawpath_step.py:1946-1957` | X-4 wrapping covers exactly the required set (`MuaDrawPathError`, `MuaDrawPathStepError`, `PhiF06GuardError`, `ValueError`, `TypeError`). Upstream `ArithmeticError` or `FloatingPointError` (numpy `errstate`) would propagate unwrapped. No input triggered this, and such messages are numeric with no identifiers, so there is no echo risk. | Optionally add `ArithmeticError` to the caught tuple in a later hardening wave. |
| P3-3 | P3 | `mua_drawpath_step.py:1953` | `NON_HEMISPHERE_MUA_AXES` is chosen by checking whether the upstream message contains `"hemisphere"`. The emitted code is static (zero-echo holds), but the classification would silently fall back to `EVALUATION_FAILED` if the upstream wording changed. | Pin it with a contract test on the upstream message, or have upstream expose a code. Cosmetic. |
| P3-4 | P3 | `mua_drawpath_step.py:1651`, `1689` | Positional per-site inputs accept only built-in `tuple` and `list`, so a 1-D `np.ndarray` of collar heights is rejected (`INVALID_TYPE`). This fails closed and is safe; it is a usability note for chairside callers that hold numpy arrays. | Optionally accept 1-D real ndarrays through `.tolist()`, as `_a207_coerce_vec3` already does. |

No P0, P1 or P2 findings.

---

## 2. Checklist verification

### 2.1 SHA and diff hygiene

| Check | Result |
|---|---|
| `git rev-parse --short HEAD` == `559b47e8` | ✅ |
| `git diff --stat f8dddb5f..HEAD` touches only the 3 allowed files | ✅ `config/presets/mua_drawpath_qc_ivn.json` (+26), `mua_drawpath_step.py` (+1297), `tests/test_v2_207_adapter_mua_drawpath_qc.py` (+886) |
| `mua_drawpath_step.py` lines 1–946 byte-identical to base | ✅ `cmp` of `git show f8dddb5f:…` against `head -n 946` is identical (the base file has exactly 946 lines; this is a pure append) |
| Zero edits to `tests/contracts/` and `ivn/mua_drawpath_qc.py` | ✅ empty diff |
| X-3: zero duplicate top-level AST names | ✅ independent AST scan (Assign, AnnAssign, AugAssign, def, class, import aliases) found **0 duplicates**. `_THR_FIELDS`, `_QC_FIELDS` and `_SITE_FIELDS` are only read (`L1415`), never rebound. |
| New symbols prefixed | ✅ All new private names are `_a207_*`. The only unprefixed new names are the 5 public API names (`DEFAULT_MUA_DRAWPATH_QC_PRESET`, `MuaDrawPathQCPreset`, `load_mua_drawpath_qc_preset`, `evaluate_multi_implant_mua_drawpath_qc`, `format_mua_drawpath_qc_status`), added via `__all__.extend` (an in-place mutation, not a rebind). |
| X-8: no `"import re"` or `"re.compile"` substring anywhere; no `re` import node | ✅ |
| Py3.9 AST (`feature_version=(3, 9)`) | ✅ parses clean; `from __future__ import annotations` is retained from the base |
| Standalone `spec_from_file_location` load | ✅ covered by `test_x3_zero_duplicate_top_level_names_ast39_and_standalone_load` (passing) |

### 2.2 Step 2 overrides

| Item | Code evidence | Runtime probe |
|---|---|---|
| **207-1** collar height per site is finite, in `(0, 10]`, not bool | `_a207_resolve_per_site_floats(... allow_zero=False, max_value=10.0)` at `L1873-1880`, using `_a207_coerce_float`, which rejects `bool` and `numpy.bool_` and allows only an allow-list of numpy scalar types (`L1488-1507`) | Rejected: `True`, `np.True_`, `0.0`, `-0.0`, `10.0001`, `nan`, `inf`, `"2.0"`. Accepted: `10.0`, `np.float32(2)`, `int 2` ✅ |
| **207-1** positional values aligned **before** the FDI sort | Per-site values are bound into each `rec` (`L1901-1916`) before `sorted(... order_key)` (`L1919`) | Caller order `(35,32,42,45)` with heights `[3.5,3.2,4.2,4.5]` gives `FDI-35=3.5 … FDI-45=4.5` after canonical ordering `45,42,32,35` ✅. A positional angle and azimuth on caller index 0 (FDI 35, tilted 30°) gives PASS with divergence `1.6e-15` ✅ |
| **207-1** mapping input | FDI int or `site_id` str keys; `bool` key gives `INVALID_SITE_KEY`; partial or duplicate keys rejected | Bool key, partial mapping and short sequence each fail closed with a static code ✅ |
| **207-1** explicit all-`0.0` angles count as confirmed | `site_angles_confirmed = True` whenever the input is given (`L1886`) | `{…: 0.0}` gives `adapter_reasons == ("MUA_COLLAR_HEIGHT_UNMEASURED",)` ✅ |
| **207-1** angle > 0 needs a non-collinear azimuth | Perpendicular-component check against `u_coronal` with tol `1e-6` (`L1902-1913`) | Missing, anti-collinear `(0,0,-5)` and near-collinear `(1e-9,0,1)` each give `MISSING_OR_COLLINEAR_MUA_AZIMUTH`; `90°` gives `OUT_OF_RANGE` ✅ |
| **207-2** pinned defaults plus PASS→UNKNOWN | Preset loader forces `assumed_mua_nominal_angle_deg == 0.0` (`L1384`); collar default 2.0 comes from the preset; downgrade at `L1964-1983` | Engine `PASS` gives adapter `UNKNOWN` with reasons in fixed order. `qc.sites` carry 2.0 mm and 0.0° ✅. Same poses with measured heights and confirmed angles give `PASS` ✅ |
| **X-5** FAIL preserved and disclosed | `failure_reasons = diag["failure_reasons"]` unchanged on FAIL (`L1975`). Line 3 gets the prefix `"FAIL tính trên giá trị giả định: "` (`L2221-2224`) | Crowded 2-site case: `failure_reasons == upstream` (no adapter codes mixed in), and line 3 discloses both reasons ✅ |
| **X-2** module-bound guard with keyword arguments | `_a207_VALIDATE_CLEAN_ID = _validate_clean_identifier` (`L968`). All 6 call sites pass `field_name=` and `allow_dicom_geometry_keys=False` (`L1165, 1346, 1592, 1735, 1818, 2232`) | — ✅ |
| **X-4** static wrapping with `from None` | `L1466`, `1941-1942`, `1952-1957`, `1961-1962` | Mixed inverted axis gives `mua_drawpath_qc: NON_HEMISPHERE_MUA_AXES`. PHI-like `case_tag` and `site_id` give `INVALID_CASE_TAG` and `INVALID_SITE_ID` with no echo ✅ |
| **X-8 / F06** prose hygiene | `_a207_has_forbidden_prose_char` plus guard on the disclaimer (loader and formatter) and on every status line (`L2227-2241`) | Swept 12 texts (UNKNOWN, PASS, FAIL, partial, positional, angled, single-site, custom-ID, static fallback, disclaimer). No `/`, `\`, `µ` or `μ`; no `cort/density/mineral/bmd/calibrated/mật độ/hounsfield/misch/lekholm/zarb`; no token `HU`, `GV` or `D1`–`D5`; `validate_clean_identifier(..., allow_dicom_geometry_keys=False)` passes on every line ✅. Injecting "mật độ" into the preset disclaimer gives `DISCLAIMER_POLICY_REJECTED` ✅ |
| **Axis sign** | `u_coronal = -normalize(axis_lps)` (`L1844-1850`) | `EditPose.axis_lps=(0,0,-1)` gives `qc.sites[*].implant_axis_lps == (0,0,1)` ✅. A uniform flip leaves the status unchanged ✅ |
| **Loader hardening** | `parents[4]` default (`L977-979`); lexical plus anchored walk with darwin `/var,/tmp,/etc` exemption (`L1177-1222`); `O_NOFOLLOW`; ≤65536 bytes checked at lstat, resolved and fstat; `(st_dev, st_ino)` compared lstat↔resolved and lstat↔fstat; `bytes` PathLike rejected; duplicate-key and non-finite hooks | Leaf symlink and parent-directory symlink give `SYMLINK_PATH_REJECTED`. Inode swap between lstat and `os.open` gives `INVALID_FILE_DESCRIPTOR`. `bytes` PathLike and raw `bytes` give `INVALID_PRESET_PATH`. 65 KB+ gives `PRESET_FILE_TOO_LARGE`. Duplicate key gives `DUPLICATE_JSON_KEY`; `NaN` gives `NON_FINITE_JSON_CONSTANT`; bool value gives `INVALID_NUMERIC_PARAMETER` ✅ |
| **ReviewGraph** | `type(review_graph) is not _ReviewGraph` (`L1745`), plus the base diagnostics re-check (`L650`) | Subclass and duck type give `INVALID_REVIEW_GRAPH`. `(rg.a, rg.log)` deep-equal after PASS and FAIL runs ✅ |

### 2.3 Hand-computed checks on the probe output (mandible All-on-4: 45, 42, 32, 35)
- Minimum MUA edge clearance = `|42–32| − 2·r_plat` = 16 − 4.8 = **11.20 mm** ✅ (printed 11.20)
- Minimum driver clearance = 16 − 2·1.2 = **13.60 mm** ✅
- Arch span = 18 − (−18) = **36.0 mm** ✅
- Crowded pair 4 mm apart: edge = 4 − 4.8 = **−0.80 mm**, driver = 4 − 2.4 = **1.60 mm**, span **4.0 mm**, giving `MUA_PLATFORM_COLLISION_OR_CROWDING` and `ARCH_SPAN_INSUFFICIENT` ✅

---

## 3. Runtime log

Environment: macOS (darwin), `/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python` run from the audit worktree (`ivn.__file__` confirmed to resolve to the worktree), with `IMPLANTVN_DEMO_BUNDLE_DIR` and `IVN_EXTERNAL_SAMPLES_DIR` set to `…/implantvn/outputs/demo_bundles`. The audit worktree has no `.venv` of its own, so the main checkout's venv was used.

```
pytest -o addopts="" -q tests/test_v2_207_adapter_mua_drawpath_qc.py tests/test_v2_141*.py
89 passed in 27.08s
pytest -o addopts="" -q -rs tests/test_v2_207_adapter_mua_drawpath_qc.py
69 passed in 13.52s   (0 skipped; real_lower and real_upper both executed)
Independent adversarial probe (/tmp, outside repo): 50 / 50 PASS
pytest -o addopts="" -q tests/contracts
382 passed, 4 warnings in 286.46s
```

**Level of verification (X-6):** `real_lower` and `real_upper` run as **synthetic multi-site All-on-4 poses anchored on the real-bundle CBCT_LPS mesh centroid**. The "PASS measured" collar heights and angles are **test-injected**, not measured chairside. Nothing was run in PythonSlicer or on Windows, and there has been no clinical acceptance. The commit message has no `REAL_CASES:` line; the X-6 wording appears in the test section header (`tests/test_v2_207_adapter_mua_drawpath_qc.py:790`). The Lead should make sure the DONE mailbox note uses the same wording.

## 4. Reasoning
- The append-only change keeps every pre-existing global intact (zero AST duplicates, lines 1–946 byte-identical), so the V2-141 diagnostics contracts cannot drift silently. The `test_v2_141*` regressions pass.
- Rule 5 holds. With assumptions, an engine PASS is reported as UNKNOWN. FAIL is never weakened, and its line 3 discloses the assumptions. PASS requires explicit collar heights and explicit angles, and an azimuth for any angled MUA.
- Zero-echo and F06 hygiene hold on every error path and every status line probed.
- The remaining items are P3 defense-in-depth and usability notes. **0 P0, 0 P1, so VERDICT: PASS.**
