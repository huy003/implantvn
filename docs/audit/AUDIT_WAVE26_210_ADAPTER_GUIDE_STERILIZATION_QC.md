# AUDIT — Wave 26 Slice 5 `#210 ADAPTER-GUIDE-STERILIZATION-QC` (Step 5, independent cross-ecosystem)

- **Audited SHA:** `87a459fc` (branch `team/WAVE26-ADAPTER-STERILIZATION`, 2 commits: `3b5c1e5b`, `87a459fc`)
- **Base `main` SHA:** `075f6a45`
- **Implementer:** Gemini 4 Neon High
- **Auditor:** Claude Opus 5.5 High · max5x
- **Date:** 2026-12-19
- **Scope:** read-only audit. No code or test edits, no commits. This report is the only file written.

## VERDICT: PASS

**P0: 0 | P1: 0 | P2: 1 | P3: 3**

The audit found no P0 or P1 issues. The work meets all Opus Step 2 overrides in scope (`X-1`..`X-5`, `X-7`, `210-1`..`210-4`), the loader hardening requirements and diff hygiene. I confirmed each of these with independent runtime probes, not only by reading the implementer's tests. The one P2 is about evidence for `210-5` (real-case wall reporting). It does not change any verdict the code produces.

---

## 1. Findings

### P2-1: `210-5` real-case wall is injected, and the commits carry no `REAL_CASES:` line
- **Where:** `tests/test_v2_210_adapter_guide_sterilization_qc.py:1250-1254`, `:1274-1281` (`min_thickness_mm=2.6`, `thickness_mm=3.2`). Commit messages `3b5c1e5b` and `87a459fc` have no body.
- **What:** `test_18` takes real arch-site and sleeve geometry from `real_lower`/`real_upper`. But it builds the `GuidePipelineResult` with the hand-written `_make_guide_result` and sets the wall to **2.6 mm**. That wall was not measured on a grid by `run_guide_pipeline` on the real bundles. `210-5` asked for the *expected real-case verdict from the grid-measured `min_thickness_mm`* to be stated in a `REAL_CASES:` line, and if that value is below 2.30 mm, for an honest FAIL to be reported. `test_17` does run the real `run_guide_pipeline`, but only on a synthetic box. On that box it asserts the honest branch, FAIL if `min_t < 2.30`, which is correct logic.
- **Impact:** the threshold logic is honest. Both an injected 2.05 mm wall and a 2.1 mm probe wall give `FAIL` with `GUIDE_WALL_TOO_THIN_FOR_STERILIZATION`, and no thresholds were tuned. What is missing is evidence: we do not know the real-bundle verdict from a measured wall.
- **Fix (non-blocking, merge note):** run `run_guide_pipeline` on `real_lower` and `real_upper` (the A11-18 research sleeve path), feed `res.metadata["min_thickness_mm"]` to the adapter, and record `REAL_CASES: real_lower=<status>/<wall> real_upper=<status>/<wall>` in the merge commit.

### P3-1: Drill-stop detection through the seat gap needs `metadata["sleeve_sources"]`
- **Where:** `guide_sterilization_step.py:1852-1860`
- The `gp["seats"][i] is not None and ss[i]["seat"] is None` branch is only checked when `sleeve_sources is not None`. The risk is low:
  - `run_guide_pipeline` always writes `sleeve_sources` (`ivn/guide_pipeline.py:1510`).
  - The real drill-stop path also sets `"drill_stop"` in both `metadata` (through `recheck()`, `ivn/guide_window.py:1005`) and `guide.provenance` (`ivn/guide_window.py:1195`). The adapter checks both.
- A stricter option is to treat a missing `sleeve_sources` with any non-`None` `gp["seats"]` as unmodeled.

### P3-2: The formatter does not cross-check `build_axis_assumed` on the drill-stop branch
- **Where:** `guide_sterilization_step.py:2275-2283`
- The drill-stop bundle sets `build_axis_assumed = caller_build_axis is None` (`:1879`), and the formatter accepts any `bool` for it on that branch. The field is not shown on that branch, and the verdict there is pinned to `UNKNOWN`, so the formatter's output cannot change.

### P3-3: The `"import re"` guard string appears in the test file
- **Where:** `tests/test_v2_210_adapter_guide_sterilization_qc.py:1052` (`assert "import re" not in src`)
- `X-6` scopes the substring lock to the module source, so this is expected. The guarded module `guide_sterilization_step.py` and the preset JSON have zero occurrences. I note it only because the audit checklist says "ANYWHERE".

---

## 2. Diff hygiene (checklist item 1)

| Check | Result |
|---|---|
| `git rev-parse --short HEAD` | `87a459fc` ✅ |
| `git diff --stat 075f6a45..HEAD` | exactly 3 files: preset JSON (+36), `guide_sterilization_step.py` (+1673), `tests/test_v2_210_…py` (+1331) ✅ |
| Lines 1–742 of `guide_sterilization_step.py` vs base | `cmp` byte-identical (`IDENT742`) ✅ |
| `tests/contracts/`, `ivn/guide_sterilization_qc.py`, `ivn/` | 0 files changed ✅ |
| Duplicate top-level AST def/class/assign (except `__all__` extension) | 0 ✅ |
| `"import re"` raw substring in module and preset | 0 ✅ (see P3-3 for the test file) |
| Py3.9 AST (`feature_version=(3,9)`) module and test | parse OK ✅ |
| Unregistered `spec_from_file_location` + `exec_module`, no `sys.modules` entry | succeeds; default preset loads; module name absent from `sys.modules` ✅ |
| Preset class | plain `__slots__` class, no `__dict__`, `__setattr__`/`__delattr__` raise, no `@dataclass` after line 742 ✅ |

## 3. Opus Step 2 overrides: line verification

| ID | Code | Verified |
|---|---|---|
| **X-1** | Preset `disclaimer_vi` contains "quy trình hấp hơi nước 121 độ C trong 15 phút". `_a210_validate_disclaimer` (`:1151-1171`) applies the `/ \ µ μ` pre-filter, then `_VALIDATE_CLEAN_TEXT_ID(ascii_only=False, max_len=1024, allow_iso_utc=False, allow_dicom_geometry_keys=False)`, then `_identifier_violation`, and fails with the static `INVALID_DISCLAIMER`. The same F06 sweep runs on every status line (`:2394-2415`). | Probe: replacing "quy trình" with "chu trình hấp" gives `INVALID_DISCLAIMER`. Inserting a `/` gives `INVALID_DISCLAIMER`. The disclaimer and all PASS/FAIL/UNKNOWN/drill-stop lines are free of `/`, `\`, `µ`, `μ`, "calibrated" and "chu trình" ✅ |
| **X-2** | `type(md["sleeves"]) is list`, `len == n_sleeves == len(gp["seats"]) == len(guide.seats)` (`:1825-1832`). Exact placement key set and exact nested `sleeve` key set (`:1834-1840`). Dimensions are read only from `s_entry["sleeve"][…]`, and `lip` is `None` or has the exact key set (`:1921-1975`). | ✅ (code read; test_06) |
| **X-3** | `"drill_stop" in md` or in `guide.provenance`, or `gp_seats[i] is not None and ss[i].get("seat") is None`, returns a non-raising bundle with `status="UNKNOWN"`, `passed=False`, `("DRILL_STOP_HOUSING_NOT_MODELED",)`, `qc_results=()`, `min_guide_wall_thickness_mm=None`. No walls or `p_cor` are computed (`:1849-1891`). | Probe: md key, seat gap, and `guide.provenance` alone each give UNKNOWN, including with both flags True, verified specs and an explicit axis. The formatter renders `UNKNOWN (DRILL_STOP_HOUSING_NOT_MODELED)`, not the fallback ✅ |
| **X-4** | `type(x) is bool` for both flags, otherwise `INVALID_FLAG_TYPE` (`:1745-1749`). The bundle echoes `caller_attested_resin_ifu_lot` and `caller_attested_printer_calibration` and pins `review_mode="draft_ai"` and `requires_doctor_confirmation=True` on PASS. | Probe: `1`, `0`, `np.True_`, `None` and `"True"` are each rejected for both flags. The PASS bundle keeps `draft_ai` and `True` ✅ |
| **210-1** | One `GuideSterilizationQC` per sleeve, `SLV-01..`, with all centers as `sleeve_points_lps` (`:2060-2080`). A stepped seat uses `max(seat, channel)` (`:1995-1996`). A plain bore uses `inner + bore_gap`. "GUIDE-BODY" appears nowhere. | Probe: `site_ids == ("SLV-01","SLV-02")` and the bore equals `6.2` ✅ |
| **210-2** | `n_sleeves == 1` adds `CROSS_ARCH_SPAN_SINGLE_ANCHOR` (`:2095-2096`). `footprint_points_lps` is never read. | Probe: single sleeve with both flags, specs and explicit axis gives `UNKNOWN` and `('CROSS_ARCH_SPAN_SINGLE_ANCHOR',)` ✅ |
| **210-3** | Omitted axis adds `BUILD_AXIS_ASSUMED` (`:2097-2098`). Fallback order is `-insertion.direction`, then the mean of `-axis`. The mean axis is rejected below `1e-6` with static `DEGENERATE_MEAN_SLEEVE_AXIS` (`:2048-2056`). | Probe: 2 sleeves with flags and specs but no axis give `UNKNOWN ('BUILD_AXIS_ASSUMED',)`. Opposed axes with no insertion give `DEGENERATE_MEAN_SLEEVE_AXIS` ✅ |
| **210-4** | Either flag True requires both specs to be non-`None`, with `type is` the exact class plus `.validate()` (`:1752-1771`). | Probe: each flag alone, or with only one spec, gives `EXPLICIT_VERIFIED_SPECS_REQUIRED`. A dict-forged profile gives `INVALID_RESIN_PROFILE_TYPE` ✅ |
| **X-5** | `_a210_combine_verdict` (`:1690-1709`): FAIL > UNKNOWN > PASS, with order-preserving dedup. The upstream `diag` is untouched and the upstream verdict is kept under `upstream_status`. The formatter recomputes the expected adapter reasons from the attested flags, `n_sleeves` and `build_axis_assumed`, then compares status, passed and both reason tuples. | Probe: tampering with `status`, `passed`, `adapter_reasons`, `failure_reasons`, `review_mode`, `requires_doctor_confirmation`, `evidence_tier` or `caller_attested_*=1` gives `QC_UNAVAILABLE`. Upstream PASS→FAIL and FAIL→PASS also give `QC_UNAVAILABLE`. A fully consistent forged "PASS" with flags still False gives `QC_UNAVAILABLE`. `None` and `error_code` give `QC_UNAVAILABLE` ✅ |
| **X-7** | The bundle holds only derived scalars, preset tokens and the untouched upstream `diag`. | Probe with canary metadata: `md == deepcopy(md)` after the call. `repr(bundle)` contains no `deadbeef`, `cafebabe`, `CANARY_PRESET_PATH_210`, `111.0`, `444.0`, `footprint`, `mesh_sha256`, `prepared_digest` or `guide_preset` ✅ |

## 4. Hardened zero-echo loader (`:1174-1497`)

| Check | Probe result |
|---|---|
| Symlink leaf | `SYMLINK_PATH_REJECTED` ✅ |
| Symlinked parent directory in the chain | `SYMLINK_PATH_REJECTED` ✅ |
| `bytes` path / `PathLike` whose `__fspath__` returns bytes | `INVALID_PRESET_PATH` ✅ (`type(raw_fspath) is str`) |
| File larger than 65536 bytes | `PRESET_FILE_TOO_LARGE` ✅ (checked by lstat, resolved lstat, fstat and a bounded read loop) |
| Inode swap between `lstat` and `os.open` (monkeypatched private `_a210_os.open`) | `INVALID_FILE_DESCRIPTOR` ✅ (double `(st_dev, st_ino)` check) |
| `O_NOFOLLOW` | Present in the open flags ✅ |
| `NaN` literal / duplicate key | `NON_FINITE_JSON_CONSTANT` / `DUPLICATE_JSON_KEY` ✅ |
| Missing file whose name contains `SECRET_NAME_ZZ` | `UNREADABLE_PRESET_FILE`; neither the name nor the directory is echoed ✅ |
| Exact top-level, assumptions and parameters key sets; `preset_source` allowlist; frame, units, tier, mode and confirmation pinned | Read in code ✅ (test_05) |

## 5. Runtime verification log

Environment: macOS, `/Users/dinhphuhuy/Desktop/implant/implantvn/.venv`. Variables set: `PYTHONPATH="$PWD:$PWD/slicer/ImplantVN"`, `IMPLANTVN_DEMO_BUNDLE_DIR` and `IVN_EXTERNAL_SAMPLES_DIR` pointing at `…/implantvn/outputs/demo_bundles`.

```
pytest -o addopts="" -q tests/test_v2_210_adapter_guide_sterilization_qc.py tests/test_v2_144*.py
225 passed in 46.38s          (0 skipped, 0 failed)

pytest -k "test_17 or test_18"  → 3 passed (real_lower + real_upper NOT skipped; genuine run_guide_pipeline box)
```

The independent probe script (`/tmp/audit210/probe.py` plus `p2.py`, outside the repo) ran 83 checks. 81 passed. The 2 apparent failures were both mistakes in my probe, not in the code:
1. The `"import re"` substring in the test file is the guard assertion itself (P3-3).
2. My `upstream_status='PASS'` tamper changed nothing because that baseline was already upstream PASS. I re-ran it with a real change: PASS→FAIL and FAIL→PASS both gave `QC_UNAVAILABLE` ✅.

Sample PASS status (2 sleeves, explicit axis, verified specs, both flags):
```
QC tiệt trùng và biến dạng nhiệt máng hướng dẫn: PASS · ESTIMATED · draft_ai · nguồn ivn_estimated_no_bsr_formula · cần bác sĩ xác nhận
Số ống dẫn: 2 · Lệch nhịp cung lớn nhất: 0.030 mm · Lệch lỗ ống dẫn lớn nhất: 0.016 mm · Khe mặt trong còn lại: 0.170 đến 0.230 mm · Thành máng nhỏ nhất: 2.50 mm
Nhựa SLA_GUIDE_RESIN_EST · chế độ STEAM_121C_15M_EST (hấp hơi nước 121 độ C, 121.0 độ C, 15.0 phút, 1 lượt): đã được người gọi xác nhận lô nhựa IFU, đã được người gọi xác nhận hiệu chuẩn máy in, trục in được cung cấp tường minh — cần bác sĩ xác nhận.
```
For a 20 mm span, the analytical value is arch drift = 20 × 0.15 % = 0.030 mm, which matches. In `test_18` the 24 mm span gives 24 × 0.0015 = 0.036 mm, which is asserted to `1e-9`.

Extra edge probes:
- A thin wall (2.1 mm) gives `FAIL`, with upstream `GUIDE_WALL_TOO_THIN_FOR_STERILIZATION` first and then the adapter reasons, and the FAIL badge renders.
- An int-typed `verified_cycle` is normalised to `float` upstream, so the formatter does not wrongly fall back.
- A `cold_chemical` cycle renders `UNKNOWN (…)` cleanly.
- With `sleeve_sources` missing, the result is UNKNOWN through the adapter reasons (see P3-1).

## 6. Reasoning

All fail-closed paths behave as specified. Drill-stop → UNKNOWN, single anchor → UNKNOWN, assumed build axis → UNKNOWN, unverified flags → UNKNOWN, and a forged or tampered bundle → `QC_UNAVAILABLE`. No code path reaches `PASS` unless there are ≥2 sleeves, an explicit build axis, both exact-type verified specs and both exact-`bool` flags set to True. Even then the bundle stays `draft_ai` with `requires_doctor_confirmation=True` and does not touch `ReviewGraph`, whose snapshot is unchanged in `test_18`.

The loader hardening, the zero-echo rule and the F06 sweep all hold under adversarial input. Diff hygiene is exact. The single P2 is a gap in evidence and reporting for `210-5`, not a correctness or safety defect. **PASS**, provided the Lead records `REAL_CASES:` from a real `run_guide_pipeline` wall measurement at merge time (P2-1).

**Verification level:** this ran on Python under macOS with pytest, on `real_lower`/`real_upper` geometry with an injected wall thickness. It has not been run in `PythonSlicer`, has not been run on Windows, and has not received clinical acceptance.
