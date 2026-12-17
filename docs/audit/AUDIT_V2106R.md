VERDICT: FAIL
Audited commit SHA: `e7b229f` (`team/AUDIT-V2106`) | Main base SHA: `e236f53` (`main`) | Auditor: `Neon Extra`
Counts: `P0: 0 | P1: 1 | P2: 1 | P3: 0`

## Scope, Static Gates & Verified Closures (Dual-Runtime `.venv 3.14.6` & `PythonSlicer 3.9.10`)
- **Scope/Gates (ALL PASS):** Exact 5 V2-106 files (+ `AUDIT_V2106.md`), `0` deletions on `studio_chrome.py` (`+19/-0`), `0` `tests/contracts/` edits, `0` legacy ortho branding, clean `git merge-tree --write-tree main HEAD` (`4461022`), `AST 3.9` PASS, `check_portability` (`0`), `check_windows_readiness` (`0` / 269 files), `check_wp_gate --wp V2-106 --base main` PASS, `pytest` (`IMPLANTVN_DEMO_BUNDLE_DIR=.../implantvn/outputs/demo_bundles`): `136 passed, 0 skipped`.
- **Closed Findings (`3/4` 100% CLOSED + original 15 `P1-1` payloads CLOSED):**
  - `P1-1 (original 15 + SITED2/HUmean/GVraw/mật độ xương)`: ALL blocked with `0` echo; `0/20` clean-label FPs (`QUAD_1`, `Hàm dưới`, `Hàm trên`, `IMP-46`, `huấn_luyện_mô_hình`, `thu_nghiem_1`, `mand_1`, `GUIDED2`, `ID_1`, `CAD_2`, `BAC-SI-TAI-MAY`).
  - `P1-2 (CLOSED)`: `actor` unconditionally validated at `case_qc_dashboard.py:1603-1604` even with `domain_cards` override (`export_governance`).
  - `P1-3 (CLOSED)`: `test_15` uses `ShellSession.load_demo_bundle(bundle)`; `real_lower` & `real_upper` verified (`overall_status=BLOCKED`, 7 cards, `GV_UNCALIBRATED`, `f06_calibrated_hu=False`, `ESTIMATED`, `ReviewGraph` immutable) on both `.venv 3.14.6` & `PythonSlicer 3.9.10` (`ivn` & `ImplantVNLib` resolved inside `AUDIT-V2106`; note local bundles live under `implantvn/outputs/demo_bundles`).
  - `P2-1 (CLOSED)`: `ram=14.996` (`UNDER_SPEC`), `vram=5.996` (`CPU_CHAIRSIDE`), `disk=9.996` (`UNDER_SPEC`), `EvilFloat`/`EvilInt`/`bool`/`NaN`/`10**400` rejected, `audit_windows_package` `overall_ok=True` with `0` path/user leaks & honest `platform_verified_windows=False`.

## Remaining Findings (Dual-Runtime Reproduced on `.venv 3.14.6` & `PythonSlicer 3.9.10`)
- **`P1-1R` (`slicer/ImplantVN/ImplantVNLib/ui/case_qc_dashboard.py:375-460,550-553`) — 20 homoglyph, `=`/dotted-PHI & dot-spaced F06 bypasses pass `validate_qc_label` and serialize to JSON with `phi_free=True`:**
  - **Repro:** `build_case_qc_dashboard_state(None, case_label=p, actor=p)` succeeds (`phi_free=True`, serialized verbatim by `dumps_case_qc_dashboard_json`) for:
    - 12 Greek/Cyrillic/IPA homoglyphs: `pa\u03c4ient`, `Pa\u03c4ientName`, `patie\u03b7t`, `H\u03bfu\u03b7sfield_850`, `850g\u03bd`, `G\u03bd_850`, `850\u0261v`, `\u0261v_850`, `\u05012`, `\u0501ob=123`, `\u043dU_850`, `\u043du_850`.
    - 4 `=`/dotted PHI markers: `SITEMRN=88991`, `C.C.C.D=12345678`, `C_M_N_D=12345678`, `B.N=Nguyen` (`_PHI_UPPER_EMBEDDED_RE` lookahead omits `=`; `_PHI_ACRONYM_LOW_RE` omits dotted `c.c.c.d`/`c.m.n.d`/`b.n`).
    - 4 dot-spaced F06 terms: `c.o.r.t`, `b.m.d`, `t.r.a.b.e.c`, `m.i.n.e.r.a.l` (`_F06_COMPACT_RE` omits `bmd`/`cort`/`trabec`/`mineral`).
  - **Fix:** Expand `_CONFUSABLE_MAP` (`\u03c4/\u03b7/\u03bd/\u0261/\u0501/\u043d`) & reject non-Latin Greek/Cyrillic chars, add `=` to `_PHI_UPPER_EMBEDDED_RE`, add dotted `c.c.c.d`/`c.m.n.d`/`b.n` to `_PHI_ACRONYM_LOW_RE`, and scan `bmd`/`cort`/`trabec`/`mineral` on dot-separated tokens (or delegate to `ivn/phi_f06_guard.py` on `main @ e236f53`) while keeping all 20 clean labels passing.
- **`P2-1R` (`scripts/dibix_windows_package_check.py:242-256`) — `HardwareTierResult.validate()` omits exact `UNDER_SPEC` deficiency-set check:**
  - **Repro:** `HardwareTierResult('UNDER_SPEC', 8.0, 0.0, False, 2.0, False, False, ('INSUFFICIENT_RAM',))` is accepted despite missing `'INSUFFICIENT_FREE_DISK'`. **Fix:** Enforce `rc_set == expected_under_reasons`.
