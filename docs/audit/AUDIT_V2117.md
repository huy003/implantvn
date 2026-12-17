VERDICT: FAIL — P0=0, P1=1, P2=2, P3=4 (one-line test fix of P1 => re-audit expected PASS)
Audited commit SHA: 301fc48 | Main base SHA: bcc5efe | Auditor: Claude Opus 5.5 (gpro3), cross-ecosystem, read-only
Scope: ivn/dual_scan_marker_qc.py, slicer/.../dual_scan_marker_step.py, tests/test_v2_117_*. SHA per brief (git meta outside sandbox).
Tests (sandbox python3 3.14, numpy 2.5.1, PYTHONPATH=.:slicer/ImplantVN): 62 passed, 2 skipped (real_* skip: no pydicom/bundles).
Gates: check_portability OK 0 violations; check_windows_readiness 270 files 0 findings; ast feature_version=(3,9) OK x3 files.
P1-1. test_16_real_demo_bundles_..._se3_1000mm L1306 calls `load_real_bundle(case_key)` with bare "real_lower"/"real_upper" =>
   Path relative to CWD, manifest missing => RealSampleError on BOTH cases on host .venv (AGENTS §2.3 no merge with failing pytest;
   REAL_CASES unproven). Fix: `get_real_bundle(case_key)` (real_sample.py:356) or `load_real_bundle(real_bundle_dir(case_key))`.
## P2
2. Forged self-consistent PASS: residuals & target_lever_arm_factors are not re-derivable (raw markers/targets not persisted).
   Repro: dataclasses.replace(FAIL qc, levers=(1/sqrt(N-2),), tre=fre*g, reasons=(), PASS) => __post_init__, validate() AND
   dual_scan_marker_diagnostics accept PASS (PREDICTED_TRE_EXCEEDED->PASS); same with residuals*0.7 (FRE_EXCEEDED->PASS).
   Step docstring "full independent FRE/TRE verification, tamper-proof" overclaims. Fix: persist inputs or HMAC/recompute.
3. <FLE^2> estimated only from FRE (N/(N-2)*FRE^2, correct unbiased form) with no caller-supplied FLE floor: FRE~1e-14 =>
   predicted TRE 1.5e-12 mm at 700 mm lever => PASS. Small-N FRE has 3N-6 dof (Fitzpatrick 2009: FRE uncorrelated w/ TRE).
## P3
4. Docstring claims "exact 1-ULP scale-aware boundary consistency": not implemented; at FRE/TRE/spacing/span/thick/mismatch ==
   threshold, independent SE(3) 1000 mm on both frames flips reasons both ways (1-ULP-beyond FRE_EXCEEDED -> dropped). Inherent fp.
5. Rotation-symmetric marker layouts (D2 set, swap 0<->1,2<->3) give FRE 3e-14 PASS: wrong correspondence undetectable; doc/UI
   must require asymmetric marker placement. Mirror/partial swaps correctly flagged (REFLECTION + MISMATCH + FRE).
6. Module + step not wired into pipeline / Slicer UI path (only tests import them) — AGENTS §2.11 main-path wiring pending.
7. case_id/case_tag ascii_only=False lets a bare personal name "Nguyễn Văn A" through (guard-wide limitation, not V2-117 regex).
Verified correct: Fitzpatrick Eq.46: f_k^2=(s_j^2+s_l^2)/N (NOT lambda_k/N), d_k paired with axis k; independent numpy oracle N=3..6, 80 random
SE(3) 1000 mm poses: max rel err 4.3e-14; centroid gamma=1/sqrt(N-2) exact. Kabsch H=Xp^T Xd, R=U diag(1,1,sgn) Vt, det=+1,
assert_rigid. Mirror => REFLECTION_DETECTED; coplanar/collinear/duplicate/1e-200 fail closed; 1e200/NaN/Inf/bool/np.bool_/EvilFloat
rejected; 180° proper flip PASS. 0 re.compile (direct phi_f06_guard reuse); forged status, EvilStr __dict__ key, @property subclass,
monkeypatched .validate()/guard rejected, zero echo; ReviewGraph untouched. Only this file created (own .pyc removed).
