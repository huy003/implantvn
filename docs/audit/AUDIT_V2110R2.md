VERDICT: FAIL
Audited Commit SHA: 5e81432e
Findings: P0=0 | P1=1 | P2=1 | P3=0

# AUDIT-V2110R2 — V2-110 R3

Sign-off remains blocked by P1-1R. Both runtimes reproduced the findings below. P1-2R is closed for the requested replacements.

## P1-1R · DICOM and F06 labels still reach diagnostics

Use two parallel +Z sites 10 mm apart and thresholds `(25, 15, 2, 30, 4)`. For each synthetic string below, independently set `MultiUnitSiteSpec.site_id`, `evaluate_multi_unit_passive_fit_qc(..., case_tag=s)`, then `multi_unit_passive_fit_diagnostics(clean_qc, case_tag=s)`. All three accept it. Diagnostics repeat the exact string in `site_ids` or `case_tag` with `phi_free=True`, including when inheriting the evaluator tag.

- `300E0008` is `ReviewerName` (`ivn/case_store.py:99`, confirmed via `pydicom.datadict.tag_for_keyword`). Of 47 repository identifiers × two uppercase formats, 93/94 were blocked. Group `300E` is missing from `ivn/passive_fit_qc.py:240–242,340`. Uppercase `300E:0008` trips the path filter incidentally. Lowercase `300e:0008` and `300e0008` pass. The trailing hex lookahead also allows `0010:0010DEMO`, `00100010DEMO` and `0020:000D123`.
- `HUrawvalues850`, `GVrawvalues850`, `HURAWVALUE850`, `GVRAWVALUE500`, `HUrawmean850` and `GVrawmean850` pass. The HU/GV branches at lines 263 and 266 match a single suffix and miss adjacent descriptors.
- All 15 original P1-1R strings were rejected without echo across all three paths (45/45 per runtime). The 11 variants above passed out of 31 additional probes. Cover all denylisted tag numbers, attached values and chained F06 descriptors in the guard and regression tests.

## P2 · Clean Vietnamese labels rejected

41/43 clean labels passed, including all 18 test_17 controls and `Hàm dưới: răng 46`. All three paths rejected `Chụp thử 1` and `Phục hình thử 2` as F06. Diacritic folding turns `thử 1` into `thu 1`, and the unanchored HU expression matches `hu 1` (lines 263, 334–350). This also occurs in `ad295f75`. Preserve these word boundaries while retaining the glued SITE probes.

## P1-2R · Closed

Replaced each of `_detect_phi_or_f06`, `_is_allowed_id_char`, `_evaluate_draw_candidate`, `_solve_spherical_minimax_cone_exact`, `_tilt_axis_toward_target`, `_tilt_axis_along_dir`, `_verify_exact_inst_dict` and `reject_quantitative_density`, then each corresponding core `_ORIG_*` binding separately. Both `_assert_not_monkeypatched()` and diagnostics raised `PassiveFitStepError` for 16/16 replacements per runtime. With helper names patched, direct evaluation rejected the synthetic patient marker and invalid characters. Automatic and fixed-rotation ±40° cases retained PASS, (30°, 30°) and 10° draw deviation. Diagnostics recovered after restoration.

## Scope and verification tier

- HEAD and `team/V2-110` matched `5e81432e7060b87593c362946cc4979d1f09fab2`. Delta `ad295f75..5e81432e` changed only `ivn/passive_fit_qc.py`, `slicer/ImplantVN/ImplantVNLib/logic/passive_fit_step.py`, `outputs/agent_mailbox/to_claude/V2-110_DONE.md` and `tests/test_v2_110_multi_unit_passive_fit_and_mua_qc.py`. The brief’s `_and_draw_qc.py` is absent in both revisions. The tracked MUA module matches DONE. Zero contract edits. Delta and working-tree `git diff --check` clean.
- Both runtimes imported the audited worktree. Python 3.9 AST passed for all three files. Portability reported 0 violations and Windows readiness reported 0 findings across 269 files. `check_wp_gate.py --wp V2-110 --base main` passed on both with main at `f5840c54`.
- Full tracked module on macOS including both test_19 cases, 0 failures and 0 skips each. Shared .venv 3.14.6 passed 113 in 35.15 s (`-n 1`). Headless PythonSlicer 3.9.10 passed 113 in 90.91 s (serial pytest 8.4.2 from existing local dependencies). Sandbox denied resource_guard’s `top`. Slicer lacked pytest and available xdist 3.9.0 failed to import on Python 3.9, so Slicer used one process without xdist.
- Synthetic adversarial and analytic checks plus local `real_lower` and `real_upper` bundle smoke. Four synthetic sites used each loaded CBCT_LPS frame. Both cases in both runtimes measured raw 80° FAIL → corrected 20° pairwise, 10° draw PASS with (30°, 0°, 0°, 30°). Maximum 1000 mm SE(3) drift was below 1.8e-14° and 5.6e-14 mm. ReviewGraph stayed unchanged. Diagnostics remained `ESTIMATED`, `draft_ai`, requiring doctor confirmation. No GUI, Windows workstation, physical fit or clinical validation.
