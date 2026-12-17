VERDICT: FAIL

# Independent Cross-Model Audit — `AUDIT-V2106` (`V2-106 @ cfec2c7`)
- **Counts:** `P0: 0 | P1: 3 | P2: 1 | P3: 0` (3 blocking `P1`s require remediation before merge to `main`).
- **Scope & Static Gates (ALL PASS):** Exact 5 allowed files (`0` deletions on `studio_chrome.py`), `0` `tests/contracts/` edits, `0` binary files, `0 legacy ortho branding`, clean `git merge-tree --write-tree main HEAD` (`615c3a2d8144f22fec8336ab2aeaa07321f99ccf`); `AST_39_OK 4`, `check_portability.py` (`0`), `check_windows_readiness.py` (`0` / 269 files), `check_wp_gate.py --wp V2-106 --base main` (`OK`).
- **Confirmed Solid Controls (Dual-Runtime `.venv 3.14.6` & `PythonSlicer 3.9.10`, in-worktree `ImplantVNLib`):**
  - Anti-forgery on `CaseQcDashboardState`/`QcDomainCard`/`studio_chrome.build_studio_qc_badge_text`: forged `overall_status='PASS'`, `requires_doctor_confirmation=False`, `evidence_tier='L7'/'CERTIFIED'`, `review_mode='approved'`, `phi_free=False`, shadowed `inst.__dict__['validate']`, `@property` subclass override, free-text PHI in `reason_codes`/`case_label`, `NaN` inputs all rejected; clean labels (`Hàm dưới`, `Hàm trên`, `IMP-46`, `QUAD_1`, `huấn_luyện_mô_hình`, `thu_nghiem_1`) all `PASS`.
  - `dibix_windows_package_check.py --json`: `0` host username or `/Users/` path leaks, honest `platform_verified_windows=false` & `windows_native_gui_verified=false`, missing `.bat` fails closed.
  - Real cases via `ShellSession.load_demo_bundle` on both runtimes: `real_lower` & `real_upper` both build 7 cards (`overall_status=BLOCKED`, `intensity_mode=GV_UNCALIBRATED`, `f06_calibrated_hu=False`, `ESTIMATED`).

## Blocking Findings (`P1`)
1. **`[P1-1]` `slicer/ImplantVN/ImplantVNLib/ui/case_qc_dashboard.py:263-317,426-577` — 15/29 PHI / DICOM PS3.15 / F06 bypasses pass `validate_qc_label` with `phi_free=True`:**
   - **Dual-runtime repro (`3.14.6` & `3.9.10`):** Missing PS3.15 tags (`RequestedProcedureID-Q7`, `AdmissionID-Q7`), separator/all-caps PHI (`D.O.B`, `SITEMRN88991`, comma digits `1,2,3,4,5,6,7,8,9`), `Me`/`Mc` combining-mark obfuscation (`P\u20ddatientName`, `H\u20ddU_850`, `D\u20dd2`, `12345\u20dd6789`, `P\u0903atientBirthDate`), and embedded/separated F06 (`HUvalue850`, `SITEhu_850`, `D__2`, `d.e.n.s.i.t.y`, `SITEd2`) ALL pass `validate_qc_label` verbatim.
   - **Fix:** Add `RequestedProcedureID`/`AdmissionID` to `_BASE_DICOM_FORBIDDEN_TAGS`; reject/strip `Me`/`Mc` marks; add `,` to `_PHI_STRIP_DIGIT_SEPS_RE`; add separator-stripped compact checks for `dob`, `mrn`, `density`, `hu\d+`, `\d+hu`, `gv\d+`, `\d+gv`, `(?<![0-9])d[1-5](?![a-z0-9])`, and change `?` to `*` on word-bounded `d[\s_.:;|/-]*[1-5]` while preserving `QUAD_1`/`Hàm dưới`/`huấn_luyện_mô_hình`.
2. **`[P1-2]` `slicer/ImplantVN/ImplantVNLib/ui/case_qc_dashboard.py:1505-1535,1731-1745` — `actor` parameter unvalidated for PHI/F06/control chars:**
   - **Dual-runtime repro (`3.14.6` & `3.9.10`):** `build_case_qc_dashboard_state(None, actor="PatientName=NguyenVanA")` (both standalone and when `domain_cards` overrides `export_governance`) succeeds with `phi_free=True`. **Fix:** Unconditionally call `validate_qc_label(actor, field_name="actor", max_len=128)` when `actor is not None`.
3. **`[P1-3]` `tests/test_v2_106_dibix_studio_qc_dashboard_and_windows_pkg.py:979` — `pytest` FAILS when `IMPLANTVN_DEMO_BUNDLE_DIR` is set:**
   - **Repro (`.venv 3.14.6`):** `test_15_py39_ast_and_subprocess_cli_and_real_bundles_when_available` fails (`1 failed, 110 passed`): `AttributeError: 'ShellSession' object has no attribute 'attach_demo_bundle'` (method is `load_demo_bundle`; `V2-106_DONE.md` ran without `IMPLANTVN_DEMO_BUNDLE_DIR`). **Fix:** Use `sess.load_demo_bundle(bundle)` and align `V2-106_DONE.md` real-case `overall_status` (`BLOCKED`).

## Non-Blocking Finding (`P2`)
4. **`[P2-1]` `scripts/dibix_windows_package_check.py:123-145,193-218` — Sub-threshold hardware round-up, `EvilFloat`, & inconsistent `UNDER_SPEC` reason code:**
   - **Dual-runtime repro (`3.14.6` & `3.9.10`):** `round(num, 2)` before threshold checks promotes sub-spec values (`ram=14.996->CPU_CHAIRSIDE 15.0`, `vram=5.996->GPU_ACCELERATED 6.0`, `disk=9.996->CPU_CHAIRSIDE 10.0`); `EvilFloat(32.0)` accepted; `HardwareTierResult('UNDER_SPEC', 32.0, 8.0, True, 100.0, False, False, ('GPU_CUDA_READY',))` accepted. **Fix:** Compare unrounded floats, require `type(value) in (int, float)`, and enforce tier-specific reason-code subsets in `HardwareTierResult.validate()`.

*Verification level: headless dual-runtime (`Python 3.14.6` + `PythonSlicer 3.9.10`), `pytest` + CLI `--json` + `real_lower`/`real_upper`; no Slicer GUI launched.*
