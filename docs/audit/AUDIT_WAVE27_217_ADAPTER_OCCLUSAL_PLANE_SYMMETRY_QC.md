# AUDIT — Wave 27 Slice 4: #217 ADAPTER-OCCLUSAL-PLANE-SYMMETRY-QC

- **Audited SHA:** `38e58c22` (branch `team/WAVE27-ADAPTER-OCCLUSAL`, audit worktree `AUDIT-WAVE27-217`)
- **Base `main` SHA:** `b60a7e90`
- **Implementer:** Gemini 4 Neon High
- **Auditor:** Claude Opus 5.5 High · max5x (independent, different vendor and session)
- **Date:** 2026-12-19
- **Reference:** Opus Step 2 review `wave27_c1_opus_review.md` (X-1..X-4, 217-1..217-3, T-3..T-4)

## VERDICT: PASS

**P0: 0 | P1: 0 | P2: 0 | P3: 4**

---

## 1. Findings

| ID | Sev | Location | Finding |
|---|---|---|---|
| F-1 | P3 | `slicer/ImplantVN/ImplantVNLib/logic/occlusal_plane_symmetry_step.py:1225` | `_a217_REASON_DISPLAY` is a plain mutable `dict` at module level. The other `_a217_*` sets are `frozenset`. A post-import mutation could change the display text. A deleted key would raise a raw `KeyError` from the formatter at `:2741`, which sits outside any guarded block. The map is not a safety gate, because reasons are first checked against the frozen `_a217_COMBINED_ALLOWED_REASONS`. Hardening it with `types.MappingProxyType` is recommended. |
| F-2 | P3 | `occlusal_plane_symmetry_step.py:2589-2607` | The formatter accepts any `collections.abc.Mapping` and calls `bundle.get(...)` on it. A hostile `Mapping` whose `get` raises an exception outside the X-3 tuple would propagate instead of returning the static `UNKNOWN (QC_UNAVAILABLE)` line. The adapter only ever produces a plain `dict`, so the impact is theoretical. Optionally require `type(bundle) is dict`. |
| F-3 | P3 | `tests/test_v2_217_adapter_occlusal_plane_symmetry_qc.py:907-1000` | The real-case smoke (`test_16`) runs under the project `.venv` pytest on the real `real_lower`/`real_upper` IOS meshes. It does **not** run under `PythonSlicer`. Its landmarks are heuristic picks of the occlusal-most vertex in y-quantile bands, not anatomical cusps. Record the verification level as "real IOS mesh, pytest, heuristic landmarks". It must not be recorded as a PythonSlicer run or as clinical validation (CLAUDE.md, Merge section). |
| F-4 | P3 | `config/presets/occlusal_plane_symmetry_qc_ivn.json:4` | `preset_source="ivn_estimated_no_bsr_formula"`: all 8 thresholds and the 8.0 mm zenith offset are IVN estimates with no BSR or OSS trace. They are correctly labelled `ESTIMATED`, `draft_ai`, `requires_doctor_confirmation` and `RESEARCH ONLY`, so this does not block the merge. Still, a BSR/OSS exhaustion item for occlusal-plane and midline thresholds should stay `OPEN` in `BSR_OSS_EXHAUSTION_TRACKER.json`. |

No P0, P1 or P2 defects were found.

---

## 2. Adversarial verification log

### 2.1 SHA and diff hygiene

| Check | Result |
|---|---|
| `git rev-parse --short HEAD` | `38e58c22` ✅ |
| `git diff --stat b60a7e90..HEAD` | Only 3 files: preset JSON (+27), `occlusal_plane_symmetry_step.py` (+1719), `test_v2_217_…py` (+1000) ✅ |
| Lines 1–1111 of the step module vs base | Byte-identical (`diff` against `git show b60a7e90:…` is empty; base file is exactly 1111 lines) ✅ |
| `tests/contracts/`, `ivn/` (including `ivn/occlusal_plane_symmetry_qc.py`) | 0 changes ✅ |
| `"import re"` substring anywhere in the module | Absent ✅ |
| Py3.9 AST parse (`feature_version=(3,9)`) | Clean ✅ |
| Duplicate top-level names (excluding `__all__`) | None ✅ |
| Appended block: decorators or `dataclass` imports (AST) | None ✅ |
| Appended block: `except Exception`, `except BaseException`, `except MemoryError` or bare `except` | None ✅ |

### 2.2 X-1: standalone, unregistered load

- `spec_from_file_location("a217_unreg_probe", …)` followed by `exec_module` works. The module name is absent from `sys.modules` both before and after ✅
- `OcclusalPlaneSymmetryQCPreset` is a plain `__slots__` class with no `__dict__`. Assigning or deleting an attribute raises plain `AttributeError`. Subclassing raises `SUBCLASS_FORBIDDEN` ✅

### 2.3 217-1 and X-4: no fabricated midline metrics

| Input | `midline_metrics_assumed` | Line 2 |
|---|---|---|
| Neither frame nor midline supplied | `True` | `Đường giữa răng: chưa đo` ✅ |
| `cranial_frame` supplied, `dental_midline=None` | `True` (`dental_midline_assumed=True`) | `chưa đo` ✅ |
| Both supplied | `False` | `lệch 0.00 mm, nghiêng 0.00 độ` (measured) ✅ |
| Tamper: set flag `False` on the assumed bundle, or `True` on the measured one | — | Both return `UNKNOWN (QC_UNAVAILABLE)` (the flag is part of the tamper check at `:2637`) ✅ |

### 2.4 217-2: unbiased origin

- **Skewed arch** (maxilla, 25/26/27 missing): the contralateral-pair origin x is **0.000 mm**, which is the true midline. The AABB origin x would be **−2.370 mm**. The status is `UNKNOWN`, with only adapter reasons and **no** fabricated `DENTAL_MIDLINE_SHIFT_EXCEEDED`/`BILATERAL_ARCH_ASYMMETRY_EXCEEDED` ✅
- **SE(3) equivariance:** under an arbitrary rotation (R det +1) plus translation, the origin error is `0.0` ✅
- **No pairs** (11–14 only): `landmark_aabb_fallback` is used, and upstream emits `MISSING_BILATERAL_PAIRS`. Line 3 says `gốc tọa độ tạm theo khung bao mốc do thiếu cặp đối xứng` and lists `DENTAL_MIDLINE_SHIFT_EXCEEDED` as assumption-dependent ✅
- The formatter re-derives the expected `cranial_origin_method` from `cranial_assumed` and `n_pairs` (`:2643-2649`) ✅
- **Line 3 frame dependence:** `_a217_FRAME_DEPENDENT_FAIL_REASONS` covers cant, pitch, midline shift and cant, Spee and symmetry. It is applied when the frame is assumed, and midline reasons are flagged when the midline is assumed (`:2795-2800`) ✅

### 2.5 217-3: zenith sign

- `s_sign = +1` for the maxilla and `-1` for the mandible (`:2348`). This matches upstream `ivn/occlusal_plane_symmetry_qc.py:875-876`: the maxilla needs `v_s > eps` and the mandible needs `v_s < -eps`. The comment cites L875-878, as required.
- A mandible probe with an assumed midline evaluates without `INCONSISTENT_ZENITH_DIRECTION` and returns `UNKNOWN` ✅

### 2.6 X-2: FAIL never masked

- `_a217_REASON_DISPLAY` is a closed map that covers upstream and adapter reasons.
- **Injection sweep:** each of the 9 upstream reasons, plus all 9 together, was injected into a consistent forged-but-verified FAIL bundle. This was run on both an assumed-input bundle and a fully explicit one: 20/20 cases put `FAIL` on line 1 ✅
- **Static fallback:** with `_a217_validate_status_lines` forced to reject, a verified FAIL bundle returns `FAIL · QC mặt phẳng nhai… · ESTIMATED · draft_ai · cần bác sĩ xác nhận`. A non-FAIL bundle returns `UNKNOWN (QC_UNAVAILABLE)` ✅
- **Mask through range checks:** upstream metrics are unsigned (`abs`, `atan2(|·|, n_s>0)`, so at most 90°), and upstream only emits `PASS` or `FAIL`. The formatter's range and status gates (`:2620`, `:2715-2730`) therefore cannot reject a legitimate bundle ✅

### 2.7 X-3: exception wrapping

- The `evaluate` wrapper catches the step error class, the upstream `OcclusalPlaneSymmetryError`, `PhiF06GuardError` and `FrameError`, plus `ValueError`, `TypeError`, `ArithmeticError`, `LookupError`, `AttributeError` and `RuntimeError`. Each is re-raised as the static `EVALUATION_FAILED` `from None`. There is no bare `Exception` or `MemoryError` (`:2471-2487`) ✅
- **Probes:** NaN, `1e300`, string vectors, `object()` items, invalid FDI `99`, `True` as a key, mixed arch, and extra dict keys. Every one gives a static code with no echo ✅
- **Hostile `Mapping`** whose `__getitem__` raises `KeyError("PHI_SECRET")`: the result is `INVALID_LANDMARKS_CONTAINER`, and the secret is not echoed ✅

### 2.8 Hardened preset loader (zero echo)

The default preset, a `str` path and a `Path` all load. The following inputs were each rejected with a static code. The temp path and the PHI text were never echoed:

| Case | Code |
|---|---|
| Symlink leaf, or symlinked parent directory | `SYMLINK_PATH_REJECTED` |
| `bytes`, or a `PathLike` returning `bytes` | `INVALID_PRESET_PATH` |
| `PathLike` whose `__fspath__` raises | `INVALID_PRESET_PATH` (`from None`) |
| `NaN` | `NON_FINITE_JSON_CONSTANT` |
| Duplicate key | `DUPLICATE_JSON_KEY` |
| Larger than 65536 bytes | `PRESET_FILE_TOO_LARGE` |
| PHI in the disclaimer | `DISCLAIMER_POLICY_REJECTED` |
| `/` in the disclaimer | `DISCLAIMER_POLICY_REJECTED` |
| Directory, or FIFO | `NOT_REGULAR_FILE` |
| `-0.0` | `NEGATIVE_ZERO_REJECTED` |
| `true` as the schema version | `UNSUPPORTED_SCHEMA_VERSION` |
| Left-handed assumed axes | `ASSUMED_FRAME_NOT_RIGHT_HANDED` |
| `preset_source="bsr_observed"` | `INVALID_PRESET_SOURCE` |

The code-read confirms these mechanisms:

- `O_NOFOLLOW` open.
- A double `(st_dev, st_ino)` check: lstat against resolved against fstat (`:1586-1626`).
- A bounded read loop.
- The disclaimer is checked with `validate_clean_identifier` and the marker checks at load time.

### 2.9 ReviewGraph

- A spoofed duck-typed class and a `ReviewGraph` subclass are both rejected with `MUST_BE_REVIEW_GRAPH_OR_NONE` (exact `type is`).
- A real `ReviewGraph` is accepted, and `__dict__` is unchanged after evaluation (zero mutation) ✅

### 2.10 F06 sweep

- Every line of 6 real formatter outputs passed `validate_clean_identifier(ascii_only=False, max_len=1024, allow_iso_utc=False, allow_dicom_geometry_keys=False)` and `_check_identifier_markers`. The outputs were: assumed, cf-only, explicit, skewed, no-pairs, and mandible.
- The lines contain no `/`, `\`, `µ` or `μ`, and none collapsed to `QC_UNAVAILABLE` ✅

### 2.11 Test run

```
PYTHONPATH="$PWD:$PWD/slicer/ImplantVN" IMPLANTVN_DEMO_BUNDLE_DIR=… IVN_EXTERNAL_SAMPLES_DIR=…/outputs/demo_bundles
.venv/bin/pytest -o addopts="" -q tests/test_v2_217_adapter_occlusal_plane_symmetry_qc.py tests/test_v2_150*.py
202 passed in 36.90s   (0 skipped — test_16 real_lower/real_upper executed)
```

---

## 3. Pass/fail reasoning

- **Diff hygiene:** exact; the change is append-only and the base is byte-identical.
- **X-1:** standalone load, frozen `__slots__` preset and the AST rules are all satisfied and probed.
- **217-1 / X-4:** midline metrics are never shown as measured when either input is assumed, and the flag is tamper-checked.
- **217-2:** the origin is unbiased and SE(3)-equivariant, as shown on a skewed arch (0.000 vs AABB −2.370 mm). It falls back to the AABB only when there are no pairs.
- **217-3:** the zenith sign is correct against upstream L875-878.
- **X-2:** no FAIL is masked, either by the injection sweep or by the static fallback.
- **X-3:** exceptions are caught by the narrow tuple and re-raised with static codes `from None`.
- **Loader and `ReviewGraph`:** hardening was verified adversarially.

The 4 findings are P3 hardening, documentation or traceability notes. None of them affects verdict safety. With **0 P0 and 0 P1**, the verdict is **PASS**.

**Verification level:** code-read plus pytest in the project `.venv` on macOS, with synthetic analytic probes and the real `real_lower`/`real_upper` IOS meshes. This was **not** a `PythonSlicer` run, was not run on Windows, and is not clinical acceptance.
