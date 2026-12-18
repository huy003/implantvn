# AUDIT — Wave 26 Slice 4 `#209 ADAPTER-PROVISIONAL-PICKUP-QC` (V2-143/V2-163 chairside adapter + hardened preset)

- **Audited SHA:** `8aba94ec` (branch `team/WAVE26-ADAPTER-PROVISIONAL`, audit worktree `AUDIT-WAVE26-209`)
- **Base `main` SHA:** `075f6a45`
- **Implementer:** Gemini 4 Neon High
- **Auditor:** Claude Opus 5.5 High · max5x (independent cross-ecosystem Step 5)
- **Date:** 2026-12-19
- **Reference:** `wave26_c1_opus_review.md` (Step 2 items `X-1..X-8`, `209-1..209-4`, Trim 1–4)

## VERDICT: PASS

**P0: 0 | P1: 0 | P2: 1 | P3: 5**

No blocking defects. Every Step 2 override in scope (`209-1..209-4`, `X-2..X-5`, `X-7`, `X-8`) was checked in the code and confirmed with an independent runtime probe that is separate from the implementer's test suite. P2-1 is a documentation and semantics gap. It does not violate the spec, but it should be closed before this adapter is wired to a Slicer UI input field.

---

## 1. Findings

| ID | Sev | Location | Finding | Recommendation |
|---|---|---|---|---|
| P2-1 | P2 | `slicer/ImplantVN/ImplantVNLib/logic/provisional_pickup_step.py:2040-2054` (docstring `:1758-1768`) | **The reference level of the scalar opposing offset is not documented.** As 209-4 requires, the plane is placed at `mean_seat + off·u_occ`, and `mean_seat` includes `site_cylinder_base_lift_mm`. My probe confirms the result: with the scalar path, clearance stays **5.00 mm** for lifts of 0.0, 2.0 and 3.5 mm, so the lift cancels out. That is correct only if the clinician measures the scalar **from the seated MUA or cylinder base**. A clinician who enters the inter-arch distance **from the implant platform** gets clearance overestimated by the MUA height (1–4 mm). That is the same forged-PASS hazard 209-1 was written to close. The adapter docstring, the parameter name and the status lines never say which reference is meant. Test `test_07` (`tests/test_v2_209_…:507-512`) pins the formula but not the meaning. The absolute `measured_opposing_plane_point_lps` path is unaffected and correct (probe: plane z=12 gives 7.0, 5.0 and 3.5 mm for lifts 0, 2.0 and 3.5). | Before UI wiring, add one docstring sentence that pins `measured_opposing_plane_offset_mm` as "measured from the seated cylinder base (implant platform + MUA lift) along `+u_occ`". Label the future UI field the same way, or prefer the absolute point path in the UI. Neither change touches the 209-4 formula. |
| P3-1 | P3 | `provisional_pickup_step.py:2152-2398` | The formatter re-checks Rule 5 consistency and blocks single-field forgery (probe: UNKNOWN→PASS with `adapter_reasons=()` falls back to `UNKNOWN (QC_UNAVAILABLE)`). The bundle is still a plain `dict`, though. A *coordinated* in-process rewrite that sets all 8 `*_measured` flags to `True`, clears the reasons and sets `PASS` renders a PASS line (probe `tamper_flags_all_true`). The formatter also does not cross-check `diagnostics` minima against `bundle["qc"]`. This is the same class as #207 P3-1. The adapter never produces such a bundle. | Optional: return a frozen or opaque result, or keep a module-private registry of adapter-issued bundles. `ReviewGraph == approved` remains the final gate. |
| P3-2 | P3 | `provisional_pickup_step.py:1010-1017` | `__all__` is **rebound** with `[*__all__, …]`, which makes it the only duplicate top-level AST name. #207 used `__all__.extend(...)` instead. It is benign: no pre-existing function reads `__all__`, the test `:904-933` explicitly exempts it, and X-3's protected-name list does not include it. | Cosmetic. For consistency, prefer `__all__.extend([...])` in future slices. |
| P3-3 | P3 | `provisional_pickup_step.py:1697-1705` | The engine exception is classified by a substring search (`"MUST_POINT_CORONALLY"`, `"PARALLEL_TO_OCCLUSAL_NORMAL"`). The output is static, so zero-echo holds, but the classification would silently fall back to `EVALUATION_FAILED` or `INVALID_SPEC` if the upstream wording changed. Still fail-closed. | Pin it with a contract test on the upstream message. |
| P3-4 | P3 | `provisional_pickup_step.py:1976-1984` | The MUA seat lift is applied along the **implant** coronal axis (`u_coronal`), while the engine uses `site_cylinder_axes_lps` as the cylinder axis. For a straight MUA this is exact. For an angled MUA the true seat lies slightly off the implant axis (by the lateral offset of the angled cone), so the base centre carries a sub-mm approximation. The spec says only "seated height along the coronal axis", so this is compliant. | Document it in the docstring, or later accept an explicit per-site `site_cylinder_base_center_lps`. |
| P3-5 | P3 | `provisional_pickup_step.py:1660-1665`, `1814`, `1860` | Positional per-site inputs accept only built-in `list` or `tuple`, so a 1-D ndarray of lifts or heights gets `INVALID_TYPE`. That is fail-closed and safe. Separately, arbitrary exceptions raised by caller-supplied iterators or pose property getters are not wrapped and propagate with their own text. Inputs are caller-owned objects, so there is no PHI path in practice. | Optional: accept 1-D real ndarrays through `.tolist()`, and wrap site iteration in a static `sites: INVALID_SITE_ENTRY`. |

---

## 2. Checklist verification

### 2.1 SHA and diff hygiene

| Check | Result |
|---|---|
| `git rev-parse --short HEAD` == `8aba94ec` | ✅ worktree clean |
| `git diff --stat 075f6a45..HEAD` touches only the 3 allowed files | ✅ `config/presets/provisional_pickup_qc_ivn.json` (+28), `provisional_pickup_step.py` (+1519), `tests/test_v2_209_adapter_provisional_pickup_qc.py` (+1065) |
| `provisional_pickup_step.py` lines 1–879 byte-identical to base | ✅ `diff <(git show 075f6a45:…) <(head -879 …)` is empty. The base has exactly 879 lines, so this is a pure append. |
| Zero edits to `tests/contracts/` and `ivn/provisional_pickup_qc.py` | ✅ neither file is in the diff |
| X-3: no protected global rebound (`_THRESHOLDS_FIELDS`, `_clean_id`, `_btol`, `_dot3`, `_cross3`, `_sub3`, `_unit_vec3`, `_exact_vec3`) | ✅ AST: the only duplicate top-level name is `__all__` (P3-2). Every appended symbol is `_a209_`-prefixed or one of the 5 public exports. Existing helpers are only *read* (`_a209_DOT3_FN = _dot3`, etc.). |
| X-8: no raw substring `"import re"` | ✅ `False` |
| X-7: no `numpy` import node | ✅ 0 import nodes. `numpy` appears only in module-name string checks. |
| Py3.9 grammar | ✅ `ast.parse(feature_version=(3,9))` passes. `from __future__ import annotations` is in place, and `os.path.isjunction` is reached through a `getattr` guard. |
| Unregistered standalone `spec_from_file_location` | ✅ loads with no `sys.modules` entry. `ProvisionalPickupQCPreset` is a plain `__slots__` class with no `@dataclass` in the appended block, and mutation raises `AttributeError`. |

### 2.2 Opus Step 2 overrides (independent probe on 4-site mandible 45/42/32/35, analytic geometry)

| Item | Probe | Result |
|---|---|---|
| **209-1** lift or axes omitted | omit `site_cylinder_base_lift_mm`; omit `site_cylinder_axes_lps` | ✅ both give `UNKNOWN`, `('CYLINDER_SEAT_GEOMETRY_UNMEASURED',)`, and line 3 contains "ống pick-up đặt trên tâm bệ implant, chưa cộng chiều cao trụ MUA" |
| **209-1** lift shifts base | lift 0, 2.0, 3.5 | ✅ `base_center_lps.z` = 0, 2.0, 3.5. Absolute plane z=12 gives clearance 7.0, 5.0, 3.5 mm (exact `12 − lift − h`). |
| **209-2** labial omitted | — | ✅ `UNKNOWN`, `('LABIAL_DIRECTION_ESTIMATED_FROM_ARCH',)` |
| **209-2** occlusal omitted | — | ✅ `UNKNOWN`, `('OCCLUSAL_FRAME_ASSUMED_FROM_CBCT_AXES',)` |
| Labial normal signs | arch-chord estimate | ✅ Mandible FDI45 at (−15,10,0): `(−0.743, −0.669, 0)`, pointing right and anterior (buccal). Maxilla (`u_occ=(0,0,−1)`, `u_occ×t`): identical outward vector. Both match the hand derivation in the Step 2 review. |
| All measured | full kwargs | ✅ `PASS`, `adapter_reasons=()` |
| **209-3** non-coronal | cyl axis (0,0,−1); horizontal (1,0,0); flipped pose axis | ✅ all three raise `provisional_pickup_qc: CYLINDER_AXIS_NOT_CORONAL` with `__cause__=None` and `__suppress_context__=True` (`from None`), never PASS or 0 |
| **209-3** grooves | `[True]*4`, `[1,1,1,True]`, `np.bool_`, `10001`, `-1`, `2.0` | ✅ all raise `measured_retention_grooves: INVALID_EXACT_INT` (routed through the existing `_exact_int`). `np.int64(3)` is accepted. |
| **209-4** `_clean_id` | PHI-like `preset_id="PatientName"` | ✅ `INVALID_PRESET_ID`. `case_tag` and `site_id` go through `_a209_clean_id_strict` (`_clean_id` plus `_VALIDATE_CLEAN_ID(field_name=…, allow_dicom_geometry_keys=False)`). |
| **209-4** scalar offset | lift 2.5, off 10 | ✅ plane z = 12.5, and the implementer's `test_07` agrees. See P2-1 for the semantics. |
| **X-2** | code review `:1128-1142`, `:1207-1215`, `:2387-2394` | ✅ the bound `_VALIDATE_CLEAN_ID` is reused, with `field_name=` given as a keyword and `allow_dicom_geometry_keys=False` passed explicitly at every new call site |
| **X-4** | code review `:2063-2099` | ✅ spec construction, evaluation and diagnostics are each wrapped (`ProvisionalPickupQCError`, step error, `PhiF06GuardError`, `ValueError`, `TypeError`) and re-raised as static codes `from None` |
| **X-5** FAIL preserved | heights 3.0 mm, nothing else measured | ✅ `status=FAIL`, `failure_reasons == ('CYLINDER_RETENTION_HEIGHT_TOO_SHORT',) ==` the upstream `blocking_reasons`. All 8 `adapter_reasons` are kept, and line 3 begins "FAIL tính trên giá trị giả định (OCCLUSAL_FRAME_…". |
| **X-7** numpy duck typing | ndarray platform/axis/occlusal, `np.int64` grooves, `np.float32` offset | ✅ PASS. Rejected with `INVALID_VEC3`: a bool ndarray, a `(1,3)` ndarray, a `<U1` ndarray. |
| **X-8 / F06** | 389 distinct lines (preset disclaimer, plus status lines over a combinatorial sweep of omitted kwargs, the FAIL case and the fallback) | ✅ no `/`, `\`, `µ` or `μ`, and every line passes `validate_clean_identifier(..., allow_dicom_geometry_keys=False)`. No omission combination forged PASS. |

### 2.3 Preset loader hardening

| Probe | Result |
|---|---|
| default path via `parents[4]` | ✅ loads `config/presets/provisional_pickup_qc_ivn.json` |
| symlinked leaf / symlinked parent dir | ✅ `SYMLINK_PATH_REJECTED` / `SYMLINK_PATH_REJECTED` (the darwin `/tmp` root alias is exempt and works) |
| `bytes` path / `PathLike` returning `bytes` | ✅ `INVALID_PRESET_PATH` / `INVALID_PRESET_PATH` |
| >65536 bytes | ✅ `PRESET_FILE_TOO_LARGE` |
| `NaN` literal / duplicate key | ✅ `NON_FINITE_JSON_CONSTANT` / `DUPLICATE_JSON_KEY` |
| `/` in disclaimer / `true` as an int threshold | ✅ `DISCLAIMER_POLICY_REJECTED` / `INVALID_INTEGER_PARAMETER` |
| directory path | ✅ `NOT_REGULAR_FILE` |
| TOCTOU inode swap between `lstat` and `open` (patched `_a209_os.open`) | ✅ `INVALID_FILE_DESCRIPTOR` (`fstat` vs `lstat` `(st_dev, st_ino)`). `O_NOFOLLOW` is set, and a second `resolve()`/`lstat` inode check is present at `:1285-1296`. |
| All errors static, zero-echo | ✅ no path or value is echoed |

### 2.4 ReviewGraph

| Probe | Result |
|---|---|
| `review_graph=object()` / a `ReviewGraph` subclass | ✅ both raise `review_graph: MUST_BE_REVIEW_GRAPH_OR_NONE` (exact `type` check at `:1771`) |
| real `ReviewGraph()` passed in during a full-PASS evaluation | ✅ the pickled state is byte-identical before and after (no mutation) |

### 2.5 Runtime test suite

```
PYTHONPATH="$PWD:$PWD/slicer/ImplantVN" IMPLANTVN_DEMO_BUNDLE_DIR=…/outputs/demo_bundles IVN_EXTERNAL_SAMPLES_DIR=…/outputs/demo_bundles \
  …/.venv/bin/pytest -o addopts="" -q tests/test_v2_209_adapter_provisional_pickup_qc.py tests/test_v2_143*.py tests/test_v2_163*.py
153 passed in 49.15s
pytest -rs tests/test_wave20_p2_geom_hardening.py + 209 (-k "real or geom")  → 18 passed, 0 skipped
```

- `test_19_real_lower_and_real_upper_provisional_pickup_smoke[real_lower|real_upper]` **executed and did not skip**: the real demo bundles loaded. It skips only on `pydicom` or `RealSampleError`, as X-6 requires.
- **Verification level, stated honestly:** the real-bundle runs used the project venv CPython, not `PythonSlicer`, because Slicer.app is not installed on this audit host. Multi-site poses are synthetic, built on real-bundle `CBCT_LPS` anatomy, and the PASS measurements are test-injected rather than measured chairside (X-6). The preset is `ivn_estimated_no_bsr_formula` / `ESTIMATED` / `draft_ai`, and doctor confirmation is required. There is no clinical acceptance.

---

## 3. Pass/fail reasoning

- No P0 or P1 findings: diff hygiene is exact, the 879-line prefix is untouched, there are no protected-global rebinds, and no `import re` or numpy import is present.
- Every Rule 5 downgrade the Step 2 review asked for (209-1 and 209-2) works and is disclosed on line 3.
- `CYLINDER_AXIS_NOT_CORONAL` is raised statically, never as PASS or 0.
- Upstream FAIL is preserved, with `failure_reasons` unchanged and assumptions disclosed.
- The loader passes every hardening probe. `ReviewGraph` gets an exact type check and is not mutated.
- The standalone unregistered load succeeds.

**→ VERDICT: PASS (P0 0 | P1 0 | P2 1 | P3 5).**

Recommend merging, with P2-1 (one docstring sentence pinning the scalar-offset reference level) tracked as a required follow-up before the Slicer UI wiring step that exposes `measured_opposing_plane_offset_mm`.
