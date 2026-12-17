VERDICT: FAIL
Audit: `AUDIT-V2102R` (Carbon High adversarial re-audit of `V2-102` R2 `team/AUDIT-V2102 @ 2a42c09`).
Counts: **0 P0 · 1 P1 · 0 P2 · 0 P3** (`P1-1` 100% closed; `22/22` `AUDIT-V2102` `P1-2` vectors closed; `1` residual sibling PHI/F06 P1 reproduced on `.venv` 3.14.6 & `PythonSlicer` 3.9.10).

## Scope, Gates & Closure Status
- Branch diff `main...HEAD`: exact 11 allowed files (10 V2-102 + `docs/audit/AUDIT_V2102.md`), `guide_window_step.py:1-557` (`CS-2`) untouched, `0` `tests/contracts/` edits, `0 legacy ortho branding`, clean `git merge-tree --write-tree main HEAD`.
- Imports strictly inside `AUDIT-V2102` on `.venv` 3.14.6 & `PythonSlicer` 3.9.10; `pytest` `390 passed in 16.42s`; `AST_39_OK`, `check_portability` `0`, `check_windows_readiness` `0`, `check_wp_gate` `OK`; `ReviewGraph` immutable; Ti-base `spacing=0.4` (`2.31s`/`1.06s`, `PASS`) & `real_lower`/`real_upper` pass on both runtimes.
- **P1-1 (`ivn/crown_eval.py`) — CLOSED (0 regressions):**
  - Open-bottom `[-5,5]^2x[-1,0]` crown + convex closed tetrahedron spike -> `map=FAIL, sum=FAIL, clr=-0.002321 mm, pen=0.000357 mm²` (`SE(3) 1000 mm` diff `4.79e-14`); flush-touching open crown -> `PASS` (`0.000000`).
  - Closed crown + `-0.01 mm` pad + off-grid `0.20 mm` crossed bar (`tol=0.05`) -> `map=FAIL, sum=FAIL, clr=-0.099959 mm, pen=0.149272 mm²` (`SE(3)` diff `3.53e-14`); pad-only -> `PASS`; narrow `0.02 mm` bar -> `FAIL`; open crown + pad + `0.20 mm` box (`tol=0.05`) -> `FAIL`.
- **P1-2 (`AUDIT-V2102` 22/22 + clean labels) — 22/22 CLOSED, 6/6 clean labels PASS:**
  - All 22 `AUDIT-V2102` vectors (`MRN12345`, `DOB19850412`, `SITEPatientName`, `H_U`, `GV_850`, etc.) + `OtherPatientNames`, `PatientBirthDate`, `AccessionNumber-TEST`, `SITEd2` blocked with `0` echo; `"vùng bên:1"`, `"nguyên nhân:1"`, `"tên:46"`, `"IMP-46"`, `"Guide-16"`, `"huấn_luyện_mô_hình"` all pass.

## Residual P1 Finding (Must Fix)
- **P1-1 (`ivn/multi_implant.py:1283-1315`; `ivn/guide_hug.py:589-646`; `ivn/insertion.py:856-914`; `logic/guide_window_step.py:605-662`; `logic/real_plan.py:620-658`) — Sibling PHI/F06 & separator-grouped 10-digit ID bypasses echoed with `phi_free: true`:**
  - All 5 modules accept & echo with `phi_free=True`: (a) separator-grouped 10-digit IDs/phones using allowed ID chars `:` / `_` / `.` (`123:456:7890`, `012:345:6789`, `123_456_7890`, `123.456.7890` — `_PHI_ID_GROUPED_RE` only allows `[\s-]`); (b) DICOM study tag `StudyID-SYN` (only `study_instance_uid` listed); (c) lowercase `SITEhu_850` (`hu(?:[\s_.-]*calibrated|\d+)` omits `[\s_.-]*` before `\d+`, and `(?-i:HU)` is uppercase-only); (d) repeated-separator F06 `D__2` (`d[\s_-]?[1-4]` / `d_?[1-4]` allow at most one separator).
  - **Fix:** Check `re.search(r"\d{9,}", re.sub(r"[\s_.:-]+", "", cleaned))` (or extend grouped-ID separators to `[\s_.:-]`), add `study[\s_-]*id` to `_PHI_PATIENT_MARKER_RE`, change `hu(?:[\s_.-]*calibrated|\d+)` -> `hu[\s_.-]*(?:calibrated|\d+)`, and `d[\s_-]?[1-4]` / `d_?[1-4]` -> `d[\s_-]+[1-4]|d[1-4]` (keeping all 6 clean labels passing).
