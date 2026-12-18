# AUDIT — Wave 26 Slice 3 `#208 ADAPTER-OVERDENTURE-LOCATOR-QC` (R2, Step 5)

- **Audited SHA:** `415e77d9` (branch `team/WAVE26-ADAPTER-OVERDENTURE`, audit worktree `AUDIT-WAVE26-208`)
- **Base `main` SHA:** `075f6a45`
- **Implementer:** Gemini 4 Neon High
- **Auditor:** Claude Opus 5.5 High · max5x (independent, cross-ecosystem)
- **Date:** 2026-12-19
- **Round:** R2 (re-audit after gpro2 Opus R1 `FAIL` on `P1-1`, `P2-1`, `P3-2`)

## VERDICT: PASS

**P0: 0 | P1: 0 | P2: 0 | P3: 2**

The three R1 findings are fixed and verified independently at runtime: `P1-1` (unregistered standalone load), `P2-1` (`AXIS_NOT_CORONAL`), and `P3-2` (a hostile pose getter now gives a static `INVALID_SITE_ENTRY`). All Opus Step 2 overrides that apply to #208 hold (`208-1..208-4`, `X-2..X-8`). The audit found no blocker. The two P3 items below are hardening notes. They do not block the merge.

Verification level: synthetic analytic probes and pytest, including the `real_lower`/`real_upper` demo-bundle smoke test (`test_21`). Not run in `PythonSlicer`, not run on Windows, and no clinical acceptance.

---

## Findings

### P3-A — Caller-container exceptions bypass the static-code wrapping (zero-echo residue)
- `slicer/ImplantVN/ImplantVNLib/logic/overdenture_locator_step.py:2170` (`for item in sites:`)
- `slicer/ImplantVN/ImplantVNLib/logic/overdenture_locator_step.py:1834` (`getattr(value, "ndim", None)` on a numpy-lookalike, i.e. a class with `__module__ == "numpy"` and `__name__ == "ndarray"`)
- `slicer/ImplantVN/ImplantVNLib/logic/overdenture_locator_step.py:1968` / `:2012` (`measured_cuff_heights_mm.items()` / `site_sides.items()`)

The R1 `P3-2` fix covers the pose attribute getters (`:1907`, `:2231`). It does not cover a hostile iterable, a hostile Mapping, or a numpy-lookalike. In those cases the raw exception and its message pass straight through. Probe results: `RuntimeError SECRET-ITER`, `SECRET-NDIM` and `SECRET-MAP` each surfaced un-wrapped.

Impact is low. Every one of these objects is built by the calling code, not loaded from patient data. No PASS can be forged this way: the call raises instead of returning a result.

Suggested follow-up (non-blocking): wrap site iteration, Mapping `.items()` and the ndarray duck-typing probes in `except Exception` → static `<prefix>: INVALID_*` `from None`.

### P3-B — The formatter's "tamper re-verification" cannot detect consistently forged measurement flags
- `slicer/ImplantVN/ImplantVNLib/logic/overdenture_locator_step.py:2539`

The formatter re-derives the Rule 5 outcome from the bundle's own booleans (`occlusal_frame_explicit`, `cuff_height_measured`, `opposing_space_measured`, `flange_width_measured`). A mutated bundle that flips all four flags to `True` and also sets `status=PASS`, `passed=True` and empty `adapter_reasons`/`failure_reasons` is rendered as `PASS`. Probe: `[tamper] consistent flag-flip forge renders PASS`.

This happens because the diagnostics hold no record of where each measurement came from. The assumed values (10.0 mm, 5.5 mm) pass the `_fmatch` cross-check against `diag.cases[0].arch_frame`.

Every partial or inconsistent tamper I tried was rejected: a status-only forge and emptied diagnostics reasons both gave `UNKNOWN (QC_UNAVAILABLE)`.

Impact: this is a display-layer trust boundary. The only way in is direct in-process mutation of the returned dict. The final safety gate is still `ReviewGraph == approved`, and line 1 always shows `ESTIMATED · draft_ai · cần bác sĩ xác nhận`.

Suggested follow-up (non-blocking): reword the docstring claim to "blocks inconsistent tampered bundles", or carry the measured-provenance flags inside a sealed or derived record.

---

## Checklist results

### 1. SHA and diff hygiene
| Check | Result |
|---|---|
| `git rev-parse --short HEAD` == `415e77d9` | ✅ |
| `git diff --stat 075f6a45..HEAD` touches only the 3 allowed files (`config/presets/overdenture_locator_qc_ivn.json` +30, `overdenture_locator_step.py` +1545, `tests/test_v2_208_…py` +1184) | ✅ |
| `overdenture_locator_step.py` L1–1134 byte-identical to base (`diff <(git show 075f6a45:F \| head -1134) <(head -1134 F)`) | ✅ IDENTICAL; additions only after L1134 |
| Zero edits to `tests/contracts/` or `ivn/overdenture_locator_qc.py` | ✅ (not in the diff) |
| Raw substring `"import re"` in `overdenture_locator_step.py` | ✅ absent. It appears only in the test file, as the assertion literal itself, which is outside X-8 scope. |
| `numpy` import node in `overdenture_locator_step.py` (X-7) | ✅ none. Duck typing uses only the `__module__`/`__name__` strings (`:1801`, `:1832`). |
| Py3.9 AST (`ast.parse(..., feature_version=(3,9))`) | ✅ clean |
| X-3: top-level names rebound in the appended block (AST, L≤1134 ∩ L>1134) | ✅ only `__all__`, which is intentionally extended with `[*__all__, ...]`. `_JSON_DUMPS`, `_clean_zero`, `_dot3`, `_cross3`, `_canon_key`, `_THR_FIELDS` and `_safe_unit3` are read-only. |
| Unregistered `spec_from_file_location` (no `sys.modules` entry) | ✅ loads; `name in sys.modules == False` |

### 2. R1 fixes
| ID | Verification | Result |
|---|---|---|
| `P1-1` | `OverdentureLocatorQCPreset` (`:1257`) is a plain `__slots__` class with no `@dataclass`, so the unregistered standalone load succeeds. `setattr`/`delattr` → `AttributeError` (`:1324`). No `__dict__`. `__eq__` holds across two loads. `__repr__` is well-formed. `test_v2_148` + `test_wave20_geom_p1` with `pydicom` blocked (`sys.modules["pydicom"]=None` via a `-p` plugin) → **61 passed, 2 skipped**. The skips are the existing `pydicom`/real-bundle skips at `test_v2_148:1254`, and the standalone fallback branch was exercised. | ✅ |
| `P2-1` | `:2336`: all axes inverted → `overdenture_locator_qc: AXIS_NOT_CORONAL`. One axis inverted → the same, which is stricter than required and fails closed. | ✅ |
| `P3-2` | A raising `platform_lps` property or a raising `entry.pose` → `sites: INVALID_SITE_ENTRY`. No echo of the secret text, `__suppress_context__=True`. | ✅ |

### 3. Opus Step 2 overrides
| ID | Verification | Result |
|---|---|---|
| `208-1` | With nothing measured, `adapter_reasons` = (`OCCLUSAL_FRAME_ASSUMED_FROM_CBCT_AXES`, `MUCOSAL_CUFF_HEIGHT_UNMEASURED`, `OPPOSING_OCCLUSAL_SPACE_UNMEASURED`, `DENTURE_FLANGE_WIDTH_UNMEASURED`), frame reason first. Omitting only `anterior_dir_lps`, or only `occlusal_normal_lps`, gives `UNKNOWN (OCCLUSAL_FRAME_ASSUMED_FROM_CBCT_AXES)`. | ✅ |
| `208-2` | `_a208_JSON_LOADS = _json_mod.loads` (`:1154`); `_JSON_DUMPS` is not rebound. | ✅ |
| `208-3` | Docstring at `:2061` pins the offset as measured "from `origin_lps` along `+e_occ`". Analytic probe: platforms at z=+1.5 and −0.5 put the origin at z=0.5, so the higher site has plat_h=1.0. With cuff 2.0, housing 3.2 and offset 12.0, the expected clearance is 12−(1+2+3.2) = **5.8**. Measured **5.8**. | ✅ |
| `208-4` | `(qc,)` is passed to `overdenture_locator_diagnostics` (`:2379`). Adapter reasons are applied after diagnostics (`:2389`) and never enter the closed `_ALLOWED_REASON_SET`. | ✅ |
| `X-2` | Every `_VALIDATE_CLEAN_ID` call (disclaimer, `preset_id`, `case_tag`, `site_id`, `site_key`, `status_line`) passes `field_name=` and `allow_dicom_geometry_keys=False`. | ✅ |
| `X-4` | Upstream `_CORE_ERROR_CLS`, `PhiF06GuardError`, `ValueError` and `TypeError` are wrapped into static `EVALUATION_FAILED`, `NO_OPEN_HEMISPHERE_PATH` or `DIAGNOSTICS_FAILED` codes, raised `from None`. | ✅ |
| `X-5` | A span-too-small case gives `FAIL`, and `failure_reasons == diag.blocking_reasons` (`INTER_ATTACHMENT_SPAN_OUT_OF_RANGE`) is unchanged. `adapter_reasons` is still recorded. Line 3 reads `Cảnh báo: FAIL tính trên giá trị giả định (...)` (`:2648`). | ✅ |
| `X-6` | `test_21` covers `real_lower`/`real_upper` and skips only on `pydicom` or bundle unavailability. In the normal run both cases ran: no skips reported. | ✅ |
| `X-7` | ndarray poses → PASS. `np.array([True,False,True])`, `True` and `np.bool_` → `INVALID_NUMERIC_TYPE`. | ✅ |
| `X-8` | Formatter output on 4 bundles (PASS, UNKNOWN, FAIL, analytic) contains no `/`, `\`, `µ` or `μ`. It uses `trước-sau:` (`:2620`) and never `A-P:`. Each line is re-validated by the F06 guard. The preset `disclaimer_vi` contains no `/`. | ✅ |
| `ReviewGraph` | A subclass → `review_graph: INVALID_REVIEW_GRAPH_TYPE`. With an exact `ReviewGraph`: `review_graph_mutated=False`, and the pickled `(a, log)` state is unchanged. | ✅ |
| Zero-echo loader | `preset_source="SECRET-…"` → `INVALID_PRESET_SOURCE`. A `/` in the disclaimer → `DISCLAIMER_POLICY_REJECTED`. `NaN` → `NON_FINITE_JSON_CONSTANT`. A duplicate key → `DUPLICATE_JSON_KEY`. A bool where an int is expected → `INVALID_INT_PARAMETER`. `requires_doctor_confirmation=1` → `CONFIRMATION_MUST_BE_TRUE`. A symlink → `SYMLINK_PATH_REJECTED`. A missing secret path → `UNREADABLE_PRESET_FILE`. None of these echo the input. | ✅ |
| Rule 5 matrix | All 4 inputs measured plus an explicit frame → `PASS`, `()`. Omitting any single input → `UNKNOWN` carrying exactly that one reason. | ✅ |
| FDI permutation | Reversed input order gives canonical order (`FDI-43`, `FDI-33`) and the same status. | ✅ |
| Preset labeling | `preset_source="ivn_estimated_no_bsr_formula"`, `ESTIMATED`, `draft_ai`, `requires_doctor_confirmation=true`, `RESEARCH ONLY` in the disclaimer. | ✅ |

---

## Adversarial verification log (independent runtime)

```
# pytest (PYTHONPATH="$PWD:$PWD/slicer/ImplantVN", IMPLANTVN_DEMO_BUNDLE_DIR & IVN_EXTERNAL_SAMPLES_DIR = implantvn/outputs/demo_bundles)
pytest -o addopts="" -q -rs tests/test_v2_208_adapter_overdenture_locator_qc.py tests/test_v2_142*.py \
       tests/test_v2_148*.py tests/test_wave20_geom_p1*.py
  -> 131 passed in 41.74s (0 skipped)

# pydicom blocked (-p plugin setting sys.modules["pydicom"]=None)
pytest -p a208_block_pydicom ... tests/test_v2_148_overdenture_locator_retention_qc.py tests/test_wave20_geom_p1_metal_locator_socket_mesh.py
  -> 61 passed, 2 skipped (pre-existing pydicom/real-bundle skips at test_v2_148:1254)
  (test_v2_208 itself imports the ImplantVNLib.logic package, so it needs pydicom. That is expected; its
   standalone coverage is test_20 plus the external probe below.)

# External probe (/tmp/a208_probe/probe.py, module loaded unregistered via spec_from_file_location, pydicom blocked)
[1] unregistered standalone load OK; in sys.modules: False
[1] 'import re' in module src: False | 'numpy' import nodes: []
[X-3] names rebound in appended block: ['__all__']
[imm] set -> AttributeError OK ; del -> AttributeError OK ; eq True ; no __dict__
[R5] all measured: PASS () ; each single omission -> UNKNOWN (<that reason>)
[208-1] none measured: UNKNOWN (FRAME, CUFF, OPPOSING, FLANGE)  # fixed order
[208-3] overhead clearance: 5.8 expected 5.8
[X-5] FAIL ('INTER_ATTACHMENT_SPAN_OUT_OF_RANGE',) + 4 adapter_reasons, diag reasons preserved; line3 "Cảnh báo: FAIL tính trên giá trị giả định (...)"
[fmt] hygiene OK on 4 bundles
[tamper] status-only forge -> QC_UNAVAILABLE ; diag reasons emptied -> QC_UNAVAILABLE
[tamper] consistent 4-flag flip forge -> renders PASS                 # P3-B
[P2-1] all-inverted / one-inverted -> AXIS_NOT_CORONAL
[P3-2] hostile platform getter / entry.pose -> sites: INVALID_SITE_ENTRY (no echo, context suppressed)
[resid] hostile sites iterator / numpy-lookalike ndim / hostile cuff Mapping -> RAW RuntimeError   # P3-A
[X-7] ndarray PASS ; bool ndarray / bool / np.bool_ rejected
[RG] subclass -> INVALID_REVIEW_GRAPH_TYPE ; exact RG unmutated
[load] 6 malformed presets + symlink + missing path -> static codes, zero echo
[perm] reversed order -> canonical ('FDI-43','FDI-33'), PASS
```

## Why this passes
- No P0 or P1 findings. The R1 blocker `P1-1` is fixed: the module loads standalone without registration, and the `pydicom`-blocked downstream tests pass.
- Clinical honesty (Rule 5) holds. PASS is reachable only when all four measurements and the occlusal frame are given explicitly. Upstream FAIL is never softened, and its assumptions are disclosed. Inverted axes fail closed.
- The diff respects scope and leaves existing code byte-identical. The X-3 global-collision analysis is clean.
- Both remaining items are P3 hardening on the caller-controlled and display-layer trust boundaries. Neither can produce a forged PASS through the adapter API. P3-B needs direct in-process mutation of the returned dict, and the `ReviewGraph` approval gate stays authoritative.

No code or test files were modified by this audit. Nothing was committed.
