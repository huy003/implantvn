# A3-08F DONE — Fix 3 Clinical-Safety False-Pass Bugs in `ivn/reg.py` (`wp/A3-08F`)
- Files changed (strictly 4 allowed; 0 edits to `tests/contracts/`, `ivn/bite.py`, `tests/e2e/`): `ivn/reg.py`, `tests/hardening/test_reg_bite_hardening.py` (removed ONLY 3 `ivn.reg` `@pytest.mark.xfail` decorators = 4 reg cases; `A3-07F`'s 3 bite xfails untouched), `tests/test_reg_extra.py` (+11 regression tests), `outputs/agent_mailbox/to_claude/A3-08F_DONE.md`.
- Contract invariants preserved: `len(fields(RegistrationConfig)) == 8` (zero defaults, zero clinical thresholds, zero public numeric constants), zero `* -1` flips, `_analyze_landmarks` 3-tuple kept intact for `ivn.bite`, `assert_rigid` SE(3) always holds.
- Fix (a) 1-tooth coverage: added reverse `target_coverage_ratio` (CBCT->aligned IOS within 1 mm + normal agreement, gated by `config.min_landmark_spread_ratio`) & relative landmark-to-surface RMS extent (`_relative_landmark_extent_ratio`); both logged in `GateReport.metrics`.
- Fix (b) Coplanar-landmark mirror (`det=-1`): added post-ICP 3D Householder surface chirality check (`H = I - 2 n n^T`, `n' = H @ n`, landmark plane + 3 PCA planes, triggered on degenerate covariance `sv[2]/sv[0]<=1e-6` or elevated residual) setting `det_rotation = -1.0` while keeping rigid `transform_ios_to_cbct`.
- Fix (c) 3D anisotropic scale: added 13-DoF target-regressed (`q`) IRLS point-to-plane affine + normal-offset estimator (`_estimate_surface_anisotropic_scales`) along well-leveraged PCA axes (`std>=4.0 mm`, `svdvals(A[:, well_idx])`), conservatively folded into `estimated_scale` & logged in `GateReport.metrics`.
- Analytic vs measured: 5% crop `cov=0.050 < 0.10` (`target_coverage_ratio` fail); coplanar mirror `refl_rms=0.049 mm` vs `proper=0.425 mm` (`det=-1.0`, fail under `SYNTH` & `LOOSE`); aniso `(1.03,0.97,1.0)` true dev `3.09%` vs measured `3.08%` (`scale_deviation` fail); 4-tooth partial arch & DICOM valid (`dev<=0.04%`, pass).
- Reg + E2E (`test_wp07_reg`, `test_wp07b_reg_robustness`, `test_reg_extra`, `test_e2e_full_chain`): **`118 passed in 246.05s`** (103 existing reg + 11 new + 4 E2E; 0 failed).
- Hardening (`tests/hardening/test_reg_bite_hardening.py`): **`130 passed, 3 xfailed in 162.39s`** (0 reg xfails left; only A3-07F's 3 bite xfails remain).
- Real Py3.9 (`scripts/test_py39.py`, `py=3.9.6 numpy=1.26.4 scipy=1.13.1 pydicom=2.4.4` on `wp07_reg` + `wp07b` + `hardening`): **`212 passed, 3 xfailed in 560.41s`** (0 failed, 0 errors).
- Portability & AST (`scripts/check_portability.py ivn/reg.py` + Py3.9 AST): **`OK: 0 portability violations found.`**, Py3.9 AST OK.
- Full repo pytest (`PYTHONPATH=. ... -m pytest -q`): **`1627 passed, 9 xfailed in 1334.71s`** (0 failed, 0 errors).
- Verification level: `synthetic/unit + real Py3.9 on Mac` (real patient CBCT/IOS pending workstation).
- Model tier: `Neon / inherit`
TIẾP: Neon khác kiểm A3-08FR.
