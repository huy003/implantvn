# A3-04R DONE — Independent adversarial cross-review (PASS)
- Branch: `wp/A3-04` (reviewed `c1bd667`) | Model/Role: `Neon / inherit` | Verdict: **PASS**
- Verification: `synthetic/unit` (không ca thật; zero untracked files; `ivn/geom/phantom_ios.py` untouched)
- Diff scope: ONLY 4 files (`ivn/bite.py` pure stub, `ivn/geom/phantom_bite.py`, `tests/contracts/test_wp07c_bite.py`, `A3-04_DONE.md`)
- Blocker 1 fix verified: ray-projected buccal bias `max=7.54e-15` mm (`v2v min=0.0383` mm); clean gaps `1.50/0.25/0.00` -> `lTRE<=1.7e-14` mm; unilateral `[16,0,1,2]` 4/4 PASS (`lTRE=0.062..0.261<=0.40`, `clr err<=0.069<=0.20`, `ov>=0.121`)
- Global solvability (zero GT): honest pure-numpy/scipy PPF+P2Pl ICP passed bilateral clean (`lTRE=0.080`), noisy `0.15` mm (`lTRE=0.100`), severe collision (`lTRE=0.147`), and unilateral `seed=16` (`lTRE=0.247`, `clr=+0.191`)
- Blocker 2 fix verified: `(pts_bite_ios, pts_arch_input)` order/frames explicit in `ivn/bite.py`; positive anchors test solved via Kabsch+P2Pl (`lTRE=0.032`, `clr=+0.240`); invalid/bool/non-2-tuple anchors raise `BiteError`
- Blocker 3 fix verified (cheaters): 6/6 in-memory cheaters (`identity`, `dummy_zeros`, `upper_only`, `scaled_sim_1.15`, `mirror_det_-1`, `sloppy_gates`) caught on **36/36** xfail tests (**0/36 escapes**)
- Should-Fix 4–6 verified: `subdivisions` threaded (`sub=3` bias `7.54e-15`), bite->arch residual spec explicit, `unit_*` raises `BiteError` vs `scale_*` fails closed, scale/det/provenance asserted
- Hygiene: 11 mandatory `BiteConfig` fields (zero defaults/`THAM_SO_MO`), `review_status="draft_ai"`, `CBCT_LPS`, 0 permanent `NotImplementedError` assertions
- Portability & Py3.9: `scripts/check_portability.py` -> `OK: 0 portability violations found.`; Py3.9 AST + runtime audit PASS (all 3 `.py` files)
- Pytest: `PYTHONPATH=. .venv/bin/python -m pytest -v tests/contracts/test_wp07c_bite.py` -> `10 passed, 36 xfailed in 9.04s`
TIẾP: Claude review & merge wp/A3-04.
