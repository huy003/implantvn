# A3-06H DONE — Hardening & Breakdown-Curve Tests (`ivn.reg` + `ivn.bite`)
- Scope: TEST-ONLY (`tests/hardening/test_reg_bite_hardening.py`, `outputs/agent_mailbox/to_claude/A3-06H_DONE.md`); 0 edits in `ivn/`, `scripts/`, `slicer/`, `tests/contracts/`.
- Verification: `synthetic/unit + real Py3.9 on Mac` | Model/Tier: `Neon / inherit` | Branch: `wp/A3-06H`
| Stress Axis | Pass-Rate Curve (Breakdown Threshold) | False Passes (0 target) |
|---|---|---|---|
| `reg` landmark noise (0..8mm, 6s) | SYNTH `0/0.5:6/6, 1.0:4/6, 1.5:1/6, >=2.5:0/6`; COARSE `<=1.5:6/6, 2.5:4/6, >=4.0:0/6` (DICOM: `<=1.5` pass, `8.0` fail) | **0** |
| `reg` surface noise (0..2mm, 3s) & outliers | Surf `<=0.5:3/3, >=1.0:0/3` (breakdown ~0.7mm); Outliers COARSE `1x5–15mm:3/3`, `2x10mm:2/3`, `2x15/3x10mm:0/3` | **0** |
| `reg` & `bite` shrinking overlap | `reg` w/ count `>=4t` pass, `<=2t` fail; `bite` SYNTH `>=30%(3u/3l)` pass, `<=20%/single-arch/<2%` fail (`10%` `BiteError`) | **2 BUG xfails** (below) |
| `bite` surface noise (0..1.2mm, 2s) | NOISY & SYNTH `0/0.1/0.15/0.3:2/2` (`lTRE<=0.08mm`), `0.6/1.2:0/2` (breakdown ~0.40mm) | **0** |
| Corrupt topology / Units / Scale / Mirror | Holes/STL-soup/dup/zero-area/NaN/Inf/empty, `m/cm/um/in`, iso `0.85–1.15x`, `(1.12,1,1)`, 3D mirror: 0 crashes, fail-closed | **5 BUG xfails** (below) |
- **BUGS FOUND (7 `xfail(strict=True)` false passes — `ivn/` untouched):** (1) `ivn/bite.py`: 2-tooth left molar crop (`2u/2l`) under `UNILATERAL_BITE_CONFIG` locks contralateral (`u_res=0.235mm`) -> **false pass `lTRE=73.26mm`**, `clr` off `+0.48mm`; (2) `ivn/reg.py`: 5% single-tooth IOS crop (`reference_tooth_count=None`) -> **false pass `TRE=0.969mm`** (source-only `icp_fitness=1.0`, scale-invariant spread); (3) `ivn/reg.py`: mirrored IOS + coplanar landmarks (`SYNTH` & `LOOSE`) -> **false pass `det=+1.0, TRE=6.26mm`** (no post-ICP 3D chirality check); (4) `ivn/reg.py` & `ivn/bite.py` (`lower` & `bite`): opposite-sign anisotropic scale `(1.03,0.97,1.0)` cancels isotropic scalar scale -> **false pass `TRE=0.619mm` (`reg`) / `lTRE=0.545–0.662mm` (`bite`)**.
- Standalone hardening (`-v --durations=10`): **`126 passed, 7 xfailed in 89.67s (0:01:29)`** (0 failed, 0 errors; 0 false passes across all 126 passing checks).
- Real Py3.9 (`scripts/test_py39.py`, `py=3.9.6 numpy=1.26.4 scipy=1.13.1 pydicom=2.4.4`): **`126 passed, 7 xfailed in 103.25s (0:01:43)`**; portability: `OK: 0 portability violations found.`; Py3.9 AST OK.
- Full repo pytest (`PYTHONPATH=. ... -m pytest -q`): **`1484 passed, 7 xfailed in 680.02s (0:11:20)`** (0 regressions).
TIẾP: Claude review & merge wp/A3-06H.
