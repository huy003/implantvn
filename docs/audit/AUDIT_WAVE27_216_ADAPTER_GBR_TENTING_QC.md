# AUDIT — Wave 27 Slice 3 · #216 ADAPTER-GBR-TENTING-QC (V2-147 → chairside adapter)

- **Audited SHA:** `f2e4e2cc` (`team/AUDIT-WAVE27-216` = `team/WAVE27-ADAPTER-GBR`)
- **Base `main` SHA:** `b60a7e90`
- **Implementer:** Gemini 4 Neon High
- **Auditor:** Claude Opus 5.5 High · max5x (independent cross-ecosystem Step 5)
- **Date:** 2026-12-19
- **Mode:** read-only. The only file written is this report. No code or tests were modified, and nothing was committed.

## VERDICT: PASS

**P0: 0 | P1: 0 | P2: 2 | P3: 2**

The Opus Step 2 overrides were all verified at runtime: X-1, X-2/216-1, X-3, X-4 and 216-2 on the code side, and T-3/T-4 on the test side. There are no P0 or P1 findings.

Two P2 items are **merge-process preconditions for the Lead**, not code defects in the diff:
- The DONE file is missing, so the WP gate fails, and no PythonSlicer timing exists yet.
- The formatter's tamper check does not catch a fully re-forged diagnostics dict. This is defense-in-depth only.

---

## 1. Findings

| ID | Sev | Location | Finding |
|---|---|---|---|
| F-1 | **P2** | `outputs/agent_mailbox/to_claude/V2-216_DONE.md` (missing) | See F-1 below. |
| F-2 | **P2** | `slicer/ImplantVN/ImplantVNLib/logic/gbr_tenting_step.py:2458-2469`, `:2510-2528` | See F-2 below. |
| F-3 | P3 | `gbr_tenting_step.py:2300` vs `:2510-2515` | See F-3 below. |
| F-4 | P3 | `gbr_tenting_step.py:2075-2101` | See F-4 below. |

**F-1 (P2) — missing DONE file and no PythonSlicer evidence.**
- `python scripts/check_wp_gate.py --wp V2-216` returns `FAIL: Missing DONE file`.
- Per CLAUDE.md the Lead must reject merge while the gate fails.
- No PythonSlicer (UTF-8) run on `real_lower`/`real_upper` exists yet. Only venv pytest has run, and no Slicer.app is installed on this host.
- This has the same shape as #199 F-1, which was closed by a follow-up `DONE.md` commit with timings.
- **Action before merge:** land `V2-216_DONE.md` with PythonSlicer timings for `real_lower` and `real_upper`, then re-run the gate.

**F-2 (P2) — formatter tamper check misses a coherent forgery.**
- The formatter does not bind `diagnostics` to `bundle["qc"]`, and it does not re-derive the verdict from metrics versus thresholds.
- A coherently forged bundle therefore renders `PASS`. The probe:
  - took a verified FAIL bundle with `max_apical_overpenetration_mm = 3.50 > 0.25`;
  - rewrote `diag.status`, `diag.passed` and `diag.failure_reasons`, plus the bundle status, passed and reasons fields;
  - the formatter printed `PASS · …`.
- Likewise, `mesh_topology_valid=False` together with `status=PASS` renders `PASS` on line 1 and "Lưới xương không hợp lệ" on line 2.
- This is only reachable by deliberate in-process dict forgery. The honest pipeline cannot produce it, and `ReviewGraph == approved` remains the final gate.
- **Suggested hardening (follow-up):**
  - Require `mesh_topo_ok or "MESH_TOPOLOGY_INVALID" in diag_reasons`.
  - Require `type(bundle["qc"])` to be the upstream result type, with `qc.status == diag_status`.

**F-3 (P3) — dead UNKNOWN branch in the evaluator.**
- The evaluator branch `upstream_status == "UNKNOWN"` is dead code, because `GBR_TENTING_ALLOWED_STATUSES == {"PASS","FAIL"}` (`ivn/gbr_tenting_qc.py:90`).
- The formatter's recompute omits that branch, so the two are equivalent today.
- If upstream ever adds UNKNOWN, the formatter fails closed to `UNKNOWN (QC_UNAVAILABLE)`, which is safe. Cosmetic only.

**F-4 (P3) — `planned_implants` accepts more ID forms than 216-2 required.**
- 216-2 required synthesized `IMPLANT-{k}` IDs. The code also accepts `(raw_id, pose)` tuples:
  - an int FDI becomes `IMPLANT-FDI-{fdi}` (FDI validated against the permanent set);
  - a str ID passes through after `validate_clean_identifier`.
- Both paths are zero-echo and covered by the merged uniqueness check, so this is safe.
- `k` is the 1-based position over all entries, so numbering skips the positions of tuple entries. Document this or keep it as is.

---

## 2. Adversarial verification log

Everything below was run on `f2e4e2cc`.
- Interpreter: `/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python`.
- `PYTHONPATH="$PWD:$PWD/slicer/ImplantVN"`.
- `IMPLANTVN_DEMO_BUNDLE_DIR` and `IVN_EXTERNAL_SAMPLES_DIR` set to `…/implantvn/outputs/demo_bundles`.
- Probe scripts lived in `/tmp/audit216/`, outside the repo.

### 2.1 SHA and diff hygiene

| Check | Result |
|---|---|
| `git rev-parse --short HEAD` | `f2e4e2cc` ✅ |
| `git diff --stat b60a7e90..HEAD` | Exactly 3 files: the preset JSON (+28), `gbr_tenting_step.py` (+1524), and `tests/test_v2_216_…py` (+1321) ✅ |
| Lines 1–1142 of `gbr_tenting_step.py` against base | `diff` is empty, so they are byte-identical ✅ |
| `tests/contracts/` and `ivn/gbr_tenting_qc.py` | 0 changes ✅ |
| Duplicate top-level AST names | Only `__all__` ✅ |
| `"import re"` raw substring | Absent ✅ |
| `numpy` import (AST, whole file) | None ✅ |
| `"re"` or `"np"` in the module `__dict__` | Absent ✅ |
| `from ivn.phi_f06_guard import` literal | Preserved ✅ |
| `ast.parse(..., feature_version=(3,9))` | Clean ✅ |
| Appended block | 0 class decorators, 0 `dataclass` imports, 0 bare `except` / `Exception` / `BaseException` / `MemoryError` handlers ✅ |

### 2.2 X-1: standalone, frozen preset

These checks ran with `pydicom` blocked by a `meta_path` finder.
- **Unregistered load:** `spec_from_file_location("_audit216_unreg", …)` followed by `exec_module` succeeds. The module name is absent from `sys.modules` both before and after ✅
- **Frozen preset:**
  - `GbrTentingQCPreset.__setattr__` and `__delattr__` raise plain `AttributeError` ✅
  - a subclass gets `GbrTentingStepError("…SUBCLASS_FORBIDDEN")` ✅
- **`test_v2_147` with `pydicom` blocked** (raising `ModuleNotFoundError(name="pydicom")`):
  - Collection succeeds through the standalone fallback at `test_v2_147:83-92`, and **205 tests passed**.
  - 4 tests failed: `test_17[real_*]` and `test_29[real_*]`. These are real-bundle tests whose demo-bundle loader itself imports `pydicom`. That is environmental and not caused by the step module.

### 2.3 X-2 / 216-1: a FAIL is never masked as UNKNOWN

- **Over-long screw:** a real engine run on the analytic ridge box with screw TS-1 of 12 mm gives:
  - `status = FAIL`;
  - raw `failure_reasons = ("APICAL_CORTEX_OVERPENETRATION",)`, kept in the bundle;
  - line 1 = `FAIL (APICAL_TIP_OVERPENETRATION) · QC vít chống sập màng GBR (tenting) · ESTIMATED · draft_ai · nguồn ivn_estimated_no_bsr_formula · cần bác sĩ xác nhận`;
  - `"CORTEX"` does not appear anywhere in the rendered text ✅
- **Every upstream reason:** each of the 9 upstream `GBR_TENTING_FAILURE_REASONS` was injected into a verified FAIL bundle. Line 1 starts with `FAIL (` every time, and all 3 lines pass F06 + `/ \ µ μ` ✅
- **Display map:** `_a216_REASON_DISPLAY` covers exactly the 9 upstream codes plus the 4 adapter codes. It is closed, so a `KeyError` cannot occur after tamper verification ✅
- **Forced fallback:** after monkeypatching the display map to re-emit `CORTEX`, the output is the static `_a216_FAIL_QC_STATUS` (`FAIL · …`), not UNKNOWN ✅
- **Null and error inputs:** `None` and `error_code` yield `UNKNOWN (QC_UNAVAILABLE)` ✅

### 2.4 216-2: planned implants

- **`EditPose` mapping:** `EditPose(platform=(0,-3,4), axis=(0,0,-1), d=3.2, L=8)` produces:
  - obstacle `IMPLANT-1`, kind `planned_implant`;
  - `safety_radius 1.6`;
  - points `(0,-3,4) → (0,-3,-4)`, so `plat + L·axis` with **no negation** ✅
- **Duck-typed pose without importing numpy:** a pose with `np.ndarray` platform, unnormalized `axis=[0,0,-2]`, `np.float64` diameter and `int` length was accepted. The coordinates became plain Python `float` and the axis was normalized ✅
- **Rejections, all with static codes:**
  - `np.array([True,False,True])` → `INVALID_VEC3`
  - `diameter_mm=True` → `INVALID_NUMERIC_TYPE`
  - NaN platform → `NON_FINITE_NUMBER`
  - a spoofed class with `__module__="numpy"` / `float64` whose `__float__` raises a secret → `INVALID_NUMERIC_VALUE`
  - a property raising `KeyError("SECRET-PATIENT")` or `ZeroDivisionError` → `INVALID_IMPLANT_POSE`
  - none of these echo the input ✅
- **IDs:**
  - an anatomical obstacle ID `IMPLANT-1` colliding with the synthesized ID → `obstacles: DUPLICATE_UNICODE_IDENTIFIER` ✅
  - a PHI-like `raw_id` → `planned_implants: INVALID_IMPLANT_ID`, no echo ✅
  - FDI 36 → `IMPLANT-FDI-36`; FDI 99 is rejected ✅

### 2.5 X-3, X-4 and Rule 5

- **X-3 static errors:** a screw dict subclass, a PHI `screw_id` and a PHI `case_tag` each give a static code. A generator of screws is accepted.
- **Catch tuples:** every catch is `(ValueError, TypeError, ArithmeticError, LookupError, AttributeError, RuntimeError)` plus the upstream error classes, re-raised `from None` ✅
- **Defaults:** dict screws with no targets and no anatomy → `UNKNOWN (SCREW_CATALOG_DIMENSIONS_ASSUMED, DEFECT_TARGETS_UNSPECIFIED, ANATOMICAL_OBSTACLES_UNSPECIFIED)`. Line 2 tags purchase, overpenetration and standoff as `(giả định)` and shows obstacle and graft as `chưa đo` ✅
- **Assumed dims with an overlong screw (`np.float32(12.0)`):** line 1 is FAIL, and line 3 reads `FAIL tính trên giá trị giả định (…)` ✅
- **Planned implant only, no anatomy:** `UNKNOWN`, with `adapter_reasons = (ANATOMICAL_OBSTACLES_UNSPECIFIED,)` and `obstacle_clearance_assumed = True` ✅
- **Fully specified:** `PASS` ✅
- **Tamper probes, all returning `UNKNOWN (QC_UNAVAILABLE)`:**
  - forging an UNKNOWN bundle up to PASS;
  - flipping `screw_catalog_dimensions_assumed`, `screw_metrics_assumed` or `defect_margin_assumed` ✅
  - The `*_assumed` tags are part of the tamper check (L2429-2435). The coherent re-forgery case is F-2.

### 2.6 Preset loader, zero-echo

Each case below gave a static code with no path echo:

| Case | Code |
|---|---|
| Symlink at the leaf | `SYMLINK_PATH_REJECTED` |
| Symlinked parent directory | `SYMLINK_PATH_REJECTED` |
| PathLike returning `bytes` | `INVALID_PRESET_PATH` |
| Raw `bytes` | `INVALID_PRESET_PATH` |
| `str` subclass | `INVALID_PRESET_PATH` |
| File of more than 65536 bytes | `PRESET_FILE_TOO_LARGE` |
| Duplicate JSON key | `DUPLICATE_JSON_KEY` |
| `NaN` constant | `NON_FINITE_JSON_CONSTANT` |
| PHI-laden disclaimer | `DISCLAIMER_POLICY_REJECTED` |
| `CORTEX` in disclaimer | `DISCLAIMER_POLICY_REJECTED` |
| FIFO or directory | `NOT_REGULAR_FILE` |
| Missing file with a patient-like name | `UNREADABLE_PRESET_FILE` |

- A good copy in a temp directory loads ✅ (the darwin `/var` root alias exemption is intentional).
- Code review confirms:
  - `O_NOFOLLOW`;
  - a double `(st_dev, st_ino)` check across lstat, resolve and fstat;
  - a bounded read loop;
  - a load-time `validate_clean_identifier` on `disclaimer_vi`.

### 2.7 ReviewGraph

- A spoofed `FakeRG` gives `review_graph: INVALID_REVIEW_GRAPH_TYPE`. The check is delegated to the base `_inspect_review_graph_readonly`.
- `test_15` covers exact-type handling, zero mutation and monkeypatch immunity, and it passed ✅

### 2.8 Pytest

- `pytest -o addopts="" -q tests/test_v2_216_adapter_gbr_tenting_qc.py tests/test_v2_147*.py` → **271 passed, 0 skipped, 0 failed** (80.3 s).
- `test_16[real_lower]` and `test_16[real_upper]` ran on the real anonymized BlueSky demo bundles, not skipped: **6.99 s and 2.99 s** (venv pytest, not PythonSlicer — see F-1).
- `check_wp_gate.py --wp V2-216` → FAIL because the DONE file is missing (F-1).

---

## 3. Pass/fail reasoning

- **Clinical-safety P1s are closed:**
  - X-2/216-1: the real FAIL renders as FAIL, the raw code is preserved, and the static FAIL fallback works.
  - 216-2: axis direction, float coercion, deterministic IDs and uniqueness are all correct.
  - X-3: exception wrapping is complete.
  - X-4: assumed-metric tagging is in place and included in the tamper check.
  - Standalone and stdlib constraints hold.
  - Rule 5 holds: no forged PASS on any honest input, and an upstream FAIL is always preserved.
- **No P0 or P1 remains, so the verdict is PASS.**
- **Before merging into `main`, the Lead must close F-1:** land `V2-216_DONE.md` with PythonSlicer UTF-8 timings for `real_lower` and `real_upper`, then confirm `check_wp_gate --wp V2-216` passes.
- F-2 is recommended as a follow-up hardening item and does not block merge.
