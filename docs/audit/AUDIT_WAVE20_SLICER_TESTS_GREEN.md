# Independent Delta Cross-Audit — `WAVE20-SLICER-TESTS-GREEN`

- **Exact Audited SHA:** `85cf4cc838e7445067f23c44c5592b78b2acd689` (`85cf4cc8`, branch `team/WAVE20-SLICER-TESTS-GREEN`)
- **Base SHA:** `9f4d6b1d`
- **Author:** Anthropic Claude Opus 5.5 High
- **Auditor:** Google Gemini 4 Neon High (Independent Cross-Vendor Auditor)
- **Scope:** `git diff 9f4d6b1d..85cf4cc8` (7 files: `ivn/phi_f06_guard.py`, `ivn/decision/constraints.py`, `ivn/decision/model.py`, `slicer/ImplantVN/ImplantVNLib/logic/real_plan.py`, `slicer/ImplantVN/tests/test_decision_panel.py`, `slicer/ImplantVN/tests/test_v2_33_guide_insertion_drill_ui.py`, `tests/test_wave20_slicer_tests_green_regression.py`)

## VERDICT: FAIL (1 P0 / 1 P1 / 1 P2 / 1 P3)

`85cf4cc8` passes the targeted Slicer/Wave20 suites in both runtimes, passes all security probes on `ivn/phi_f06_guard.py`, keeps `tests/contracts/` untouched, and is Py3.9-AST-clean — **however, `_fmt_msg_num` / `_fmt_msg_pair` in `ivn/decision/constraints.py` introduces a blocking P0 contract test regression (`tests/contracts/test_de01_decision_engine.py:56`) and a P1 EKB crash when `.7e` / 8-digit integer output collides with `_DICOM_HEX_TAG_RE` / `_PHI_DICOM_NUMERIC_TAG_RE`.**

---

## Findings

### P0-1 (Blocking — Contract Regression): `_fmt_msg_num` strips `.0` from integral `float`, breaking immutable contract test `tests/contracts/test_de01_decision_engine.py:56`
- **File:** `ivn/decision/constraints.py:41-42`
- **Defect:**
  ```python
  if f.is_integer() and abs(f) < 10.0 ** _MSG_MAX_DIGITS:
      return str(int(f))
  ```
  Coercing integral `float` values such as `1.0` to `str(int(f))` (`"1"`) changes the rejection text from `'C-IAN: clearance_ian_mm=1.0 vi phạm >= 2.0'` to `'C-IAN: clearance_ian_mm=1 vi phạm >= 2'`.
- **Repro:** `tests/contracts/test_de01_decision_engine.py::test_hard_constraints_remove_before_pareto_even_if_better_everywhere` (line 56) asserts `"1.0" in r.rejected["D"][0]` and **FAILS** (`1 failed, 15 passed` in `test_de01_decision_engine.py`; `1 failed, 540 passed` across core decision/PHI/EKB suites).
- **Why P0:** Direct violation of `AGENTS.md` Rules 3 & 4 (no merge with failing pytest; contract tests in `tests/contracts/` are immutable).
- **Recommended Fix:** Preserve `str(f)` (retaining `.0`, e.g. `"1.0"`) when `type(x) is float` and `f.is_integer()` with `abs(f) < 10.0 ** (_MSG_MAX_DIGITS - 2)` (≤ 6 integer digits + `.0` = ≤ 7 digits total, also avoiding P1-1 below), while emitting `str(int(x))` only when `type(x) is int` (and `abs(x) < 10 ** 7`).

### P1-1 (EKB Crash — DICOM 8-Hex-Digit False Positive in `_fmt_msg_pair` `.7e` and 8-Digit Integers)
- **File:** `ivn/decision/constraints.py:41-42, 54` interacting with `ivn/phi_f06_guard.py:298-317` (`_DICOM_HEX_TAG_RE`, `_PHI_DICOM_NUMERIC_TAG_RE`)
- **Defect:**
  1. When `sv == st and v != t`, `_fmt_msg_pair` (line 54) formats values with `format(v, ".7e")` → `d.XXXXYYYe±NN`. Because **`e` is a hexadecimal digit**, the 7 fractional digits plus `e` form an **8-hex-digit token** immediately after `.`. Whenever those 7 fractional digits start with a DICOM confidentiality group (`0002`, `0008`, `0010`, `0012`, `0016`, `0018`, `0020`, `0032`, `0038`, `0040`, `3006`), `_DICOM_HEX_TAG_RE` (and for `0002`/`0010`/`3006`, `_PHI_DICOM_NUMERIC_TAG_RE`) rejects the decision reason as `PHI_MARKER_DETECTED` and crashes `KnowledgeBase.record_proposal(...)` with `KnowledgeError`.
     - Verified end-to-end crashes on `KnowledgeBase.record_proposal`:
       - `v = math.nextafter(1.00105, 0.0)`, `t = 1.00105` → `'C1: m=1.0010500e+00 vi phạm >= 1.0010500e+00'` (`0010500e`)
       - `v = math.nextafter(0.0010038531, 0.0)`, `t = 0.0010038531` → `'1.0038531e-03'` (`0038531e`)
       - `v = math.nextafter(2.0008123, 0.0)`, `t = 2.0008123` → `'2.0008123e+00'` (`0008123e`)
       - `v = math.nextafter(1.3006123, 0.0)`, `t = 1.3006123` → `'1.3006123e+00'` (`3006123e`)
     - In an 8,200-float adversarial fuzz sweep, **8 distinct float pairs** crashed `validate_clean_identifier` via this exact mechanism.
  2. In `_fmt_msg_num` (lines 41-42), 8-digit integers starting with `3006` (e.g. `30060010.0` → `"30060010"`) are emitted verbatim and crash `KnowledgeBase.record_proposal` via `_DICOM_HEX_TAG_RE` / `_PHI_DICOM_NUMERIC_TAG_RE`.
- **Recommended Fix:** Cap non-scientific integer/decimal digit runs at **7 digits** (`< 10 ** 7`, never 8 contiguous digits) and use `.6e` (6 fractional digits + `e` = 7 hex chars, structurally incapable of matching an 8-hex-digit DICOM tag; note `.7e` also failed to disambiguate `nextafter(0.8, 0.0)` vs `0.8`, both printing `8.0000000e-01`).

### P2-1 (Incomplete EKB Sanitization in Type-Error Rejection Branches)
- **File:** `ivn/decision/constraints.py:86, 96, 106, 114, 117, 119`
- **Defect:** Type-error rejection messages still interpolate raw `{cons.value}`, `{target}`, and `{v!r}` without `_fmt_msg_num` or sanitization.
- **Repro (end-to-end `KnowledgeBase.record_proposal`):**
  - `Constraint("C1", "m", ">=", 0.7999999999999999, "d")` with `v=True` → `C1: m=True sai kiểu cho phép so sánh >= 0.7999999999999999` → `KnowledgeError` (`LONG_DIGIT_RUN_DETECTED`).
  - `Constraint("C1", "m", "==", 0.7999999999999999, "d")` with `v=True`, and `Constraint("C1", "m", "==", False, "d")` / `== "ok"` with `v=0.7999999999999999` → `KnowledgeError`.
  - `Constraint("C1", "m", ">=", 1.0, "d")` with `v="bad/path"` or `v="123456789"` → `KnowledgeError` (`PHI_PATH_DETECTED` / `LONG_DIGIT_RUN_DETECTED`).
- **Recommended Fix:** Format numeric `cons.value`/`target` (and numeric `v`) via `_fmt_msg_num` in lines 86/96/106/114, and report `type(v).__name__` (instead of raw `{v!r}`) for untrusted non-numeric type mismatches.

### P3-1 (Minor / Informational — Documented Edge Cases in `phi_f06_guard.py`)
- **File:** `ivn/phi_f06_guard.py:344-348, 406-407, 911-916`
- **Notes (non-blocking, no regression vs `9f4d6b1d`):**
  - `_CLINICIAN_TITLE_PREFIX_RE` allows repeated identical titles (`"BS.BS. Nguyễn Văn Minh"`) when `allow_clinician_title=True`; `"Dr. Mr. John Smith"` passes (pre-existing behavior from base `9f4d6b1d`). All PHI payloads after titles (DICOM tags, phones, paths, emails) remain blocked, and `allow_clinician_title=False` rejects all titled names.
  - `_VN_PROGRESSIVE_DANG` intentionally allows mixed-case 3-token spans starting with exact `"đang"`/`"Đang"` when only one of `w1`/`w2` is capitalized (required for `"Hồ sơ đang khóa QC tại máy."` where `w2="QC"`), which also lets `"Đang khoa Nam"` / `"Đang Văn minh"` pass while blocking all `"Đặng"`/`"Dang"`/`"ĐANG"` and all TitleCase (`"Đang Khoa Nam"`, `"Đang Văn Minh"`, `"đang Văn Minh"`) forms.

---

## Verification Evidence Table

| Check | Runtime / Scope | Result | Details |
|---|---|---|---|
| **Targeted Wave20 + Slicer suite** | `.venv` Python 3.14.6 (`ivn` in audit worktree, `IMPLANTVN_DEMO_BUNDLE_DIR` set) | **PASS (249 passed in 7.56s)** | `test_wave20_slicer_tests_green_regression.py`, `test_v2_105_centralized_dicom_glued_hu_titlecase_regression.py`, `test_decision_panel.py`, `test_v2_31_session_roundtrip.py`, `test_v2_33_guide_insertion_drill_ui.py`, `test_real_unlock.py` |
| **Headless PythonSlicer Py3.9** | `PythonSlicer 3.9.10`, cached `pytest 8.4.2` (7 uv archive dirs, `-o addopts=""`) | **PASS (72 passed in 3.54s)** | `tests/test_wave20_slicer_tests_green_regression.py` (`ivn` resolved to audit worktree) |
| **Core Decision / EKB / PHI Suites** | `.venv` Python 3.14.6 | **FAIL (1 failed, 540 passed in 25.11s)** | **P0-1:** `tests/contracts/test_de01_decision_engine.py:56` failed (`1` instead of `1.0`); `test_de01b_hardening`, `test_de02_knowledge_base`, `test_de02b_hardening`, `test_de03_adapter`, `test_decision_hardening`, `test_v2_105_canonical_phi_f06_guard`, `test_ekb_report` all passed |
| **Py3.9 AST & Contracts Guard** | Python `ast.parse(..., feature_version=(3, 9))` + `git diff --name-only` | **PASS** | 7/7 modified files Py3.9-AST clean; 0 edits in `tests/contracts/` |
| **Adversarial Probe: `_CLINICIAN_TITLE_PREFIX_RE`** | 21 functional cases + 7 ReDoS stress inputs (`"BS."*2000`, `"PGS.TS."*1000`, etc.) | **PASS** | `allow_clinician_title=False` blocks 100%; malformed (`BS.Nguyễn...`, `PGS..TS.`, `Dr.Mr.`, `X.TS.`, `BSCKIII.TS.`) blocked; post-title PHI/path/phone/email blocked; ReDoS < 0.6 ms max |
| **Adversarial Probe: `_VN_PROGRESSIVE_DANG`** | 44 NFC/NFD/case/separator/CamelCase/2-token probes | **PASS** | 100% of `"Đặng"`/`"Dang"`/`"ĐẶNG"`/`"ĐANG"`, `"Đang Văn Minh"`, `"đang Văn Minh"`, `"Đang Khoa Nam"`, `"Đang_khoa_qc"`, `"Đặng khóa QC"`, NFD variants, and glued 2-token forms blocked; `"Hồ sơ đang khóa QC tại máy."` (NFC & NFD) passes |
| **Adversarial Probe: `_fmt_msg_num` / `_fmt_msg_pair` + EKB** | 50 boundary floats + 31 close pairs + 8,200-float fuzz + 8 type-error EKB probes | **FAIL (P1-1, P2-1)** | 0 `LONG_DIGIT_RUN_DETECTED` on normal numeric pairs, but **8/8,200** `.7e` pairs + 8-digit `3006xxxx` ints crash EKB via `_DICOM_HEX_TAG_RE` (**P1-1**), and **6/8** type-error paths crash EKB via raw `{cons.value}`/`{target}`/`{v!r}` (**P2-1**) |
| **`_finite_number` & `real_plan.py` Version** | Grep + direct probe | **PASS** | `_finite_number` (`ivn/decision/model.py:320-333`) has 0 `/` in messages and passes EKB cleanly; zero callers/tests expect `real-case-approved-values/1` |
| **Misch `"D1".."D4"` & Analytic Area** | Repo grep + analytic verification | **PASS** | Zero production files in `ivn/` or `slicer/ImplantVN/ImplantVNLib/` emit `"D1".."D4"` candidate IDs; EKB still rejects all Misch D1–D4 variants (`F06_DENSITY_CLAIM_DETECTED`); `box((3,3,1))` (`6×6` end faces) clipped to `4×4` rim (`[-2,2]²`) yields exact `16 mm²` per face → `region_area_mm2 = 32.0`, `undercut_area_mm2 = 16.0`, `fraction = 0.5` |
