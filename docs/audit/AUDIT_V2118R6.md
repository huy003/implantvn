VERDICT: PASS
Audited Commit SHA: 2c9ec69b
P0: 0 | P1: 0 | P2: 0 | P3: 0

# AUDIT-V2118R6 · V2-118 R7 Delta Cross-Ecosystem Sign-Off

**Sign-off granted.** Commit `2c9ec69b` (`team/V2-118`) closes `AUDIT_V2118R5` `P1-1` via scale-aware plane-distance coplanarity in `_em_annulus_support_faces` (`ivn/crown_bottom.py`) with zero loosening of negative controls or clinical gates.

## Root-Cause Closure (P1-1)

- Replaced the fixed `1e-9` unit-normal difference cutoff with `plane_tol = min(err_len, 1e-10 * mesh_scale)` (`err_len = 64 * eps_f64 * raw_scale`), testing the smaller-area neighbor's vertices against the larger-area neighbor's plane (`same_side` `dot > 0`) and rechecking each connected patch against its largest-area anchor (`argmax(area2[patch])`).
- Because shared base `L` enforces `h_other / h_ref = area2[other] / area2[ref] <= 1`, sliver normal roundoff `~delta_v / h_ref` cancels in apex distance. Flatness (`nr_mid <= 0.015`), gap, angle, G1–G3, and contract gates are unchanged.

## Independent Replay & Verification (Both Runtimes)

Verified identically on `.venv` Python 3.14.6 and headless `PythonSlicer` 3.9.10 (worktree `ivn/crown_bottom.py` imports confirmed, cached `pytest 8.4.2` + `xdist 3.6.1`, zero installs):

- **Git & Contracts**: `HEAD == team/V2-118 == 2c9ec69b9abad202ba3acc664f0a6b7bdefe1335`; `0` edits in `tests/contracts/`; clean `git diff --check main...HEAD`; clean `git merge-tree --write-tree main HEAD`.
- **Positive near-endpoint splits (`72/72` PASS/runtime)**: `watertight_cup` & `watertight_intaglio` across origin, rotated origin, `SE(3)` `1000 mm` & `5000 mm` (R4 rotation `(0.6,-0.8,0.4)`, `1.23 rad`) for `(243,244)` `alphas=(2e-4,), (1-2e-4,), (1e-5,1e-4,2e-4), (1e-5,), (1-1e-5,)`, triple splits `(0.0002,0.37,0.83)` on `(265,266)` (`b=4/2`, `stagger=0.25`) & `(243,244)` (`b=2`, `stagger=0.50`), and face `775` centroid + `(243,244)` `(0.0002,0.26,0.92)` (`968` faces). All `PASS` (`0°`/`20°`, max drift `7.77e-11°`, gap `< 1e-6 mm`, unchanged sample counts).
- **Baseline & subdivision controls (`48/48` PASS/runtime)**: unsplit, `(240,241)` bisection (`0°`/`20°`), and uniform `1->4` (`3,840` faces: `0°` / `20.062163173°`) across both modes, stagger `0.25/0.50`, origin & `SE(3)` `1000 mm`.
- **Knife-edge negative controls (`168/168` FAIL/runtime + `12/12` sliver probe FAIL/runtime)**: ALL ramps `80°, 81°, 82°, 85°, 88°, 89°, 89.5°` (`dr=0.08/1.0 mm`, flat & scalloped, unsplit / `(0,1)` bisected / `1->4`, origin & `SE(3)`) strictly `FAIL` (`emergence_angle_exceeds_max`, gap `< 1e-6 mm`) with strictly increasing maxima; extra `89.5°` (`dr=0.08`) near-endpoint splits `alphas=(2e-4, 1e-5, 1e-7)` at origin & `5000 mm` also strictly `FAIL` (max diff vs unsplit `1.22e-4°`).
- **C-slot negative controls (`18/18` FAIL/runtime)**: `0.5°, 2°, 10°` unsplit, bisected, and `1->4` at origin & `SE(3)` strictly `FAIL` (`emergence_angle_exceeds_max`) with strictly increasing maxima (`59.975766°, 59.975968°, 59.977031°`).
- **Pytest (`tests/test_v2_118_crown_margin_astra_hotfix.py` + `tests/test_v2_100_*`, `-n 1`, UTF-8 demo env)**:
  - `.venv` 3.14.6: `134 passed, 0 failed, 0 skipped` (`370.25s`).
  - Headless `PythonSlicer` 3.9.10: `134 passed, 0 failed, 0 skipped` (`913.18s`).
- **Static & WP Gates (both runtimes)**: Python 3.9 AST parse (`4` changed `.py` files OK), `check_portability.py ivn slicer scripts` (`0` violations), `check_windows_readiness.py ivn slicer scripts` (`314` files, `0` findings), `check_wp_gate.py --wp V2-118 --base main` (OK).

## Verification Tier

Synthetic geometry and local headless UTF-8 module smoke (including local `real_lower`/`real_upper` demo bundles retaining `ESTIMATED`, `draft_ai`, and mandatory doctor confirmation) only. Not Slicer GUI, Windows workstation, or clinical validation.
