# AUDIT — Wave 27 Slice 1 · #214 ADAPTER-ASC-EMERGENCE-QC (Step 5, independent)

- **Audited SHA:** `61f0b15d` (`team/WAVE27-ADAPTER-ASC`), checked out in `AUDIT-WAVE27-214`
- **Base `main`:** `b60a7e90`
- **Implementer:** Gemini 4 Neon High
- **Auditor:** Claude Opus 5.5 High · max5x (separate session and vendor from the implementer)
- **Date:** 2026-12-19
- **Mode:** read-only. The only file written is this report. Nothing was committed and no code or tests were modified.

## VERDICT: PASS

**P0: 0 | P1: 0 | P2: 0 | P3: 4**

---

## 1. Findings

| ID | Sev | Location | Finding | Recommendation |
|---|---|---|---|---|
| F-1 | P3 | `slicer/ImplantVN/ImplantVNLib/logic/asc_emergence_step.py:2100-2101` | Line 2 prints `Vách sứ nhỏ nhất` and `Chiều dài kênh` as bare numbers. When `tibase_channel_geometry_measured=False`, both depend on the preset's assumed radius (1.00 mm) and pivot (1.20 mm). Line 3 discloses this ("kênh vít giả định bán kính 1.00 mm và tâm xoay 1.20 mm"), `TIBASE_CHANNEL_GEOMETRY_ASSUMED` sits on line 1, and on FAIL line 3 reads "FAIL tính trên giá trị giả định". So nothing is hidden. X-4 as written (exit-cos under an assumed facial normal) is fully met. | Optional: when Ti-base geometry is not measured, suffix these two values with `(theo kênh vít giả định)`. |
| F-2 | P3 | `asc_emergence_step.py:1843-1850, 2031-2061` | The formatter's tamper check verifies consistency only, not authenticity. A caller who flips an attestation flag (e.g. `esthetic_zone_confirmed=True`) and also rewrites `status`, `passed`, `adapter_reasons` and `failure_reasons` consistently gets a PASS line. The probe confirmed this. The bundle is an in-process dict produced by the caller, so the formatter cannot authenticate attestations. Clinical gating still rests on `ReviewGraph == approved`. | Informational only. If a stronger guarantee is ever needed, the bundle would need a sealed or HMAC token. Out of scope for #214. |
| F-3 | P3 | `tests/test_v2_214_adapter_asc_emergence_qc.py:1055` | `except Exception: pytest.skip(...)` around `get_real_bundle` would let a real-case regression (e.g. a bundle-loader bug) degrade silently into a SKIP. In this audit test_17 **ran** (9.88 s, not skipped). | Narrow the skip to `FileNotFoundError` / `ModuleNotFoundError`, or fail when `IMPLANTVN_DEMO_BUNDLE_DIR` is set. |
| F-4 | P3 | verification level | The real-case smoke ran under the repo `.venv` pytest (CPython), not `PythonSlicer`. No `Slicer*.app` exists under `/Applications` on this host. The adapter is pure stdlib with no VTK or Qt, so the risk is low. | Record the evidence as "venv pytest on real_lower/real_upper". Do not record it as a PythonSlicer run until one is done. |

No P0, P1 or P2 issues were found.

---

## 2. Checklist results

### 2.1 SHA and diff hygiene

| Check | Result |
|---|---|
| `git rev-parse --short HEAD` == `61f0b15d` | ✅ |
| `git diff --stat b60a7e90..HEAD` touches only the 3 allowed files (`config/presets/asc_emergence_qc_ivn.json` +24, `asc_emergence_step.py` +1415, `tests/test_v2_214_adapter_asc_emergence_qc.py` +1144) | ✅ |
| Lines 1–727 of `asc_emergence_step.py` byte-identical to base (`diff` of base vs `head -727`) | ✅ |
| Zero edits to `tests/contracts/` and to `ivn/asc_emergence_qc.py` | ✅ empty diff |
| No duplicate top-level AST names except `__all__` | ✅ independent AST walk |
| No `numpy` import, no `re` import (AST) | ✅ |
| No `aligner` / `bracket` / `orthodontic` anywhere in the file, comments included (case-insensitive) | ✅ |
| `ast.parse(feature_version=(3, 9))` | ✅ |
| No decorators and no `dataclass` import in the appended block (L728+) | ✅ |
| Unregistered `spec_from_file_location`: name absent from `sys.modules` before and after `exec_module`, and the default preset loads | ✅ |
| `AscEmergenceQCPreset` uses plain `__slots__` with no `__dict__`. `__setattr__` and `__delattr__` raise a plain `AttributeError`. Instantiating a subclass raises `SUBCLASS_FORBIDDEN`. | ✅ |

### 2.2 Opus Step 2 overrides

| ID | Verified behaviour | Result |
|---|---|---|
| X-1 | Standalone, unregistered load works; no `@dataclass`; AST duplicate check exempts only `__all__` (see 2.1). | ✅ |
| X-2 | `_a214_REASON_DISPLAY` (L855) is closed over the 6 upstream and 6 adapter codes. All 6 upstream ASC codes pass F06 bare, so identity mapping is correct here (the `CORTEX` issue was #216 only). For each code, a verified FAIL renders line 1 as `…: FAIL · ESTIMATED · draft_ai · nguồn … · cần bác sĩ xác nhận`; every line passes F06; the longest line is 456 chars. With `_a214_validate_formatted_lines` forced to `None`, a verified FAIL returns `_a214_FAIL_QC_STATUS`, not `QC_UNAVAILABLE`. `None`, `error_code` and tamper still return static `UNKNOWN (QC_UNAVAILABLE)`. A FAIL→UNKNOWN tamper is rejected. | ✅ |
| X-3 | Every wrap catches exactly `(ValueError, TypeError, ArithmeticError, LookupError, AttributeError, RuntimeError)` plus `AscEmergenceQCError`, `AscPhiF06Error` and `PhiF06GuardError`, then re-raises a static code `from None`. There is no bare `except Exception` in the appended block. In probes, a `MemoryError` from a numpy-duck `__float__` **propagates**. A `KeyError("PATIENT_…")` raised from a pose property becomes `pose: INVALID_POSE` with no echo, `__cause__` is None and `__suppress_context__` is set. | ✅ |
| X-4 | The bundle carries `exit_facial_cos_assumed` and `facial_incisal_margin_assumed` (equal to `facial_normal_assumed`). The formatter prints `chưa đo (giả định)` for both, and the angle shows `(giả định)` when unconfirmed. The tamper check rejects a flipped single flag, and also all three flipped together while the adapter reasons stay inconsistent. | ✅ (see F-1 for an optional wording nit) |
| 214-1 | Identity comes only from the `site_fdi` / `site_id` kwargs. A duck-typed pose with `fdi=11, site_id="FDI-11"` gives `site_fdi=None` and `site_id="SITE-UNCONFIRMED"`. Without `facial_normal_lps` it gives `MISSING_FACIAL_NORMAL`, so spoofed `pose.fdi` never drives defaults. `site_fdi` values `True`, `19`, `51`, `"11"` and `11.0` are rejected. | ✅ |
| 214-2 | FDI 16 with all other inputs measured and `is_esthetic_zone=None`: upstream PASS, adapter UNKNOWN with reasons `('ESTHETIC_ZONE_UNCONFIRMED',)`. With explicit `is_esthetic_zone=False` it gives PASS, as expected. With no FDI and no confirmation, the effective esthetic zone defaults to `True` (conservative). | ✅ |
| 214-3 | A spy on `AscImplantSiteSpec` kwargs shows `EditPose.axis_lps=(0,0,-3)` becomes `implant_axis_lps=(0,0,1)` (normalised and negated). Facial normals in LPS: x1–x3 give `(0,-1,0)`, Q1/Q4 posterior `(-1,0,0)`, Q2/Q3 posterior `(+1,0,0)`. The canine approximation is documented in the docstring (L1468-1473). `asc_angle_deg=0.0` counts as confirmed. `ASC_HEX_AZIMUTH_UNCONFIRMED` fires only for angle > 0 with no tilt direction and clears once a tilt is given. | ✅ |
| Loader | `type(raw) is str` after `fspath`: a bytes PathLike, a bytes path and a `str` subclass are all rejected as `INVALID_PRESET_PATH`. A symlink at the leaf and a symlinked parent dir both give `SYMLINK_PATH_REJECTED`. A FIFO and a directory are rejected. Files over 65,536 bytes give `PRESET_FILE_TOO_LARGE`. `NaN` gives `NON_FINITE_JSON_CONSTANT`; duplicate keys give `DUPLICATE_JSON_KEY`; `-0.0` gives `NEGATIVE_ZERO_REJECTED`; `true` as a number is rejected; invalid UTF-8 gives `INVALID_UTF8`; `preset_source="bsr_observed"` is rejected; `assumed_asc_angle_deg != 0` is rejected. A PHI-laden `disclaimer_vi` gives `INVALID_DISCLAIMER` with no echo. A TOCTOU swap via `os.replace` between `lstat` and `resolve` gives `NOT_REGULAR_FILE` (the `(st_dev, st_ino)` check fires). `O_NOFOLLOW` and an fstat inode re-check are present (L1162-1172). | ✅ |
| ReviewGraph | A `ReviewGraph` subclass is rejected with a static code. A real graph is identical before and after the call (`a`, `_events`, `_log_entries`, `_graph_nonce`). | ✅ |

### 2.3 Upstream / governance

- The preset is tagged `ESTIMATED`, `draft_ai`, `requires_doctor_confirmation=true`, `preset_source="ivn_estimated_no_bsr_formula"`. The disclaimer states that a PASS is impossible without chairside data and verified CAD, and carries `RESEARCH ONLY`.
- The downgrade formula preserves FAIL, turns PASS into UNKNOWN when any adapter reason is present, and dedups failure reasons in order. The formatter recomputes it independently.
- Upstream `asc_emergence_diagnostics` returns UNKNOWN only when there are zero sites. The adapter always passes one site, so the formatter's restriction of `upstream_status` to PASS/FAIL is sound.

---

## 3. Adversarial verification log

Environment: macOS host; `.venv` CPython from `implantvn`; `PYTHONPATH="$PWD:$PWD/slicer/ImplantVN"`; `IMPLANTVN_DEMO_BUNDLE_DIR` and `IVN_EXTERNAL_SAMPLES_DIR` set to `…/implantvn/outputs/demo_bundles`.

```
pytest -o addopts="" -q tests/test_v2_214_adapter_asc_emergence_qc.py tests/test_v2_132*.py
→ 286 passed in 50.68s

pytest -q -rs --durations=5 tests/test_v2_214_adapter_asc_emergence_qc.py
→ 48 passed, 0 skipped; test_17 real_lower + real_upper smoke = 9.88s (ran, not skipped)
```

An independent probe script, written outside the repo (`/tmp/a214probe/probe.py`, `axis.py`), gave **73/73 PASS**. It covered:

- static AST checks and the unregistered load;
- frozen and subclass behaviour of the preset;
- FDI 16 with `is_esthetic_zone=None` → UNKNOWN;
- spoofed `pose.fdi` ignored;
- assumed facial normal → `*_assumed` flags plus `chưa đo (giả định)`;
- assumed-flag tamper → `QC_UNAVAILABLE`;
- a verified FAIL for all 6 upstream reasons, at FDI 21, 13, 26, 36, 46 and 11, renders FAIL on line 1 and every line passes F06 (`validate_clean_identifier(ascii_only=False, max_len=1024)`, with no `/` or `\`);
- verified-FAIL static fallback;
- forged-PASS and FAIL→UNKNOWN tamper rejected;
- numpy `float32`/`float64`/`int32`/`int64` scalars and arrays accepted as plain floats, while `np.bool_`, `bool`, NaN, `np.inf`, `str`, an ndarray passed as a scalar, and a bool ndarray are all rejected;
- `MemoryError` not swallowed;
- zero echo for PHI `site_id` and for a raising pose;
- spoofed and subclassed ReviewGraph rejected, real graph not mutated;
- the full set of loader cases (symlink leaf and parent, size, NaN, duplicate key, PHI disclaimer, preset_source, nonzero assumed angle, `-0.0`, bool, bad UTF-8, bytes PathLike, bytes path, `str` subclass, directory, missing file, FIFO, TOCTOU swap);
- axis negation and per-quadrant LPS facial normals via a kwargs spy.

## 4. Reasoning

Every mandatory Step 2 override is implemented and was confirmed at runtime by independent probes, not only by the implementer's tests: X-1 through X-4, 214-1 through 214-3, the hardened loader, and ReviewGraph immutability. Diff hygiene is exact: 3 files, the base file is byte-identical through line 727, and there are no contract or upstream edits. The real-case smoke on `real_lower` and `real_upper` ran and produced an honest FAIL, then UNKNOWN, then PASS (the PASS only with explicit chairside measurements and attested CAD). The four P3 items are wording, test-robustness and evidence-labelling notes. None can mask a FAIL or forge a PASS through the adapter's own path.

**→ VERDICT: PASS (P0 0 · P1 0 · P2 0 · P3 4).**
