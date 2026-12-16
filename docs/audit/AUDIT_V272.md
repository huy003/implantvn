# AUDIT-V272 — independent audit of `V2-72` (`bc3ee69`, base `f91d797`) — Claude Sonnet 5.5 High
VERDICT: PASS (0 P0 · 0 P1 · 2 P2 · 3 P3)
Level: synthetic + `real_lower`/`real_upper` in headless `PythonSlicer 3.9.10` (no GUI); no Qt drag, no Windows, no clinical validation.

## 1. Scope
- 7 files only (`crown_tibase.py`, `crown_bottom.py`, `prosthetic_step.py`, `prosthetic_panel.py`, `tests/test_v2_72_*`, preset JSON, `V2-72_DONE.md`); `0` edits in `tests/contracts/`; `0` file overlap with `team/V2-70/71/73/74/75`; `git merge-tree --write-tree main HEAD` clean (rc=0); worktree clean.
- `ivn.__file__` and `ImplantVNLib.__file__` resolve inside `AUDIT-V272` (venv 3.14 and PythonSlicer). The worktree has no `.venv`, so I used `implantvn/.venv` with `PYTHONPATH`. `/Applications/Slicer.app` doesn't exist; I used `~/Applications/Slicer.app/.../PythonSlicer`.

## 2. Gates
- Pytest `-n 1`: `test_v2_72`, `v2_49`, `v2_52`, `v2_57`, `v2_67`, `slicer/.../test_prosthetic_step.py` = **170 passed, 1 skipped** (158 s).
- `ast.parse(feature_version=(3,9))` 5/5 OK; `check_portability` 0 violations; `check_windows_readiness` 266 files, 0 findings; `check_wp_gate --wp V2-72 --base main` OK.

## 3. Independent probes
- **Ti-base 45°**: default path is bit-identical to `f91d797` (V and F `array_equal`, vol 63.5563). Profile (4.0 mm): `(r0,0.01)→(r0+0.45,-0.44)` exact. Cutter has `V=1002 F=2000 Euler=2 SI=0 zero-area=0`. 4 random SE(3) with `||t||=1000 mm` (`transform_lps` and axis/origin): local error `<1e-9`, same volume and radii. Pipeline with Slicer `flying_edges`: Euler 2, SI 0, 1 component, closed. Pipeline SE(3) vs local: volume diff `4.5e-5`. About 70 bad inputs (bool/str/None/NaN/±Inf/≤0/`1e308`/sides 2, True, 3.0/bad transform/both loader args/NaN diameter) all raise `CrownTiBaseError`.
- **KS steep flag**: analytic 90° box gives 90.000000° flagged (12 edges), SE(3)-identical; icosphere (11.5°, 5.8°) and a 20° frustum side (5.3°) are not flagged; the cap rim (110°) is flagged. NaN, Inf, zero-area, index-degenerate, OOB, non-manifold and bad threshold/seed/cutoff inputs all raise `CrownBottomError` (0 silent NaN warnings).
- **Step 6 on real cases** (real MRML `vtkMRMLMarkupsClosedCurveNode`, `ShellSession(audit)`, steps 1–4 approved): `real_lower` (F=466789) and `real_upper` (F=347801) both pass snap, SE(3)-invariant ids, in-place drag, far-drag fail-closed, restore, `6→1` cleanup (py and VTK observers 0, 0 preview nodes), late event inert, re-entry, `dispose()` (0 observers) and `ReviewGraph (a, log)` deep-equal throughout.

## 4. Findings
- **P2-1** `snap_margin_curve_geodesic` doesn't reject a degenerate or self-crossing margin. Repro: 3 collinear points `(-2,0,0),(0,0,0),(2,0,0)` on a 41×41 grid gives nV=32 with 17 unique vertices (loop doubles back). A crossed-order square `(-2,-2),(2,2),(2,-2),(-2,2)` gives 80 vertices with 79 unique (the loop crosses itself and shares a vertex). Draft preview only: it doesn't feed K23 (`trace_margin_line` is separate) and it's ESTIMATED. Fix: reject repeated vertices in `loop_roi` and a near-zero-area loop.
- **P2-2** The live preview recomputes synchronously on every `PointModifiedEvent`: 4.6–7.4 s per update on real IOS (this machine), with no throttle or `PointEndInteraction` gating, so a drag may freeze the UI. Not verified in a Qt GUI.
- **P3-1** Without VTK (the venv `marching_tets` fallback), the profile build on a synthetic sphere crown gives Euler −26 and SI>0 (baseline already has SI 16). Slicer/FlyingEdges gives Euler 2 and SI 0. Non-production path.
- **P3-2** In `_on_tibase`, the Ti-base diameter comes from `pose.diameter_mm` (the implant diameter) or `2*max(radius)` of the mesh (includes any flange). Heuristic, opt-in checkbox only.
- **P3-3** My real-case steep check only covered a non-prep ring (33.9°/34.7°, not flagged). The `steep=True 96.6°` claim in `V2-72_DONE.md` was not reproduced.

Probes are in the AUDIT scratch dir (`probe_a/c/s.py`); no production or test file was modified.
