# A3-05R2 DONE — Carbon cross-review of A3-05 FIX (PASS)
- Verdict: **PASS** | Branch: `wp/A3-05` (`d100346`, diff `1f5cc38..d100346`) | Model/Role: `Carbon / pro` | Verification: `synthetic/unit`
- Remaining blockers: **0** (zero untracked files; strictly allowed files, `ivn/reg.py` untouched, `BiteConfig` thresholds unchanged, `test_wp07c_bite.py` xfail-removal only, `A3-05_DONE.md` 15L).
- Diff & fix audit (`ivn/bite.py`): unique edge-deduplicated `_dense_surface_samples`, canonical tie-broken `_fps_indices`, stable `lexsort`/`kind="stable"` PPF + dual-scale scoring + 2-stage ICP + Pass-2 fallback, monotone edge-continuous `_icp_tri_refine`.
- Seed `40–99` sweep (60 seeds, bilateral `0.15 mm`, `NOISY_BITE_CONFIG`): **60/60 `passed=True`**, `max lTRE = 0.079773 mm` (`<= 0.40 mm`), `max bTRE = 0.055212 mm`, `max u/l_res = 0.1553/0.1555 mm`, runtime `71.23s`.
- Single-threaded BLAS (`OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1`): noisy contract `[0,1,2]` + `A3-05 FIX` FPS/perturbation/permutation tests -> **9 passed in 26.64s** (`seed=2` PASS).
- Extra perturbation + permutation + cyclic vertex order `(v0,v1,v2)->(v1,v2,v0)` stress (`1e-9 mm` noise, seeds `2,40,47,55,68,79,88,99`): **8/8 identical `passed=True`**, `max |ΔlTRE| = 3.704e-10 mm`, `max |ΔbTRE| = 3.665e-10 mm` (`<= 1e-3 mm`).
- A3-05R non-regression (`LOOSE_RES`): `reflect_upper` (3 seeds), `reflect_bite` (dual `det=-1`), 3-anchor planar `reflect_lower`, `1.15x/1.06x/0.94x` & `(1,1.12,1)` aniso scale (lower & bite), `upper_only/lower_only/insufficient_overlap` all fail closed; shifted `(+500,-400,+300)` unilateral `s=999` PASS (`lTRE=8.806e-14 mm`, `clr=0.250000 mm`).
- Targeted pytest: `PYTHONPATH=. /Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python -m pytest -q tests/contracts/test_wp07c_bite.py tests/test_bite_extra.py` -> **`80 passed in 178.60s (0:02:58)`** (0 failed, 0 warnings).
- Portability & Py3.9 AST: `scripts/check_portability.py ivn/bite.py` -> `OK: 0 portability violations found.`; `ast.parse(..., feature_version=(3, 9))` OK.
TIẾP: Claude review & merge wp/A3-05.
