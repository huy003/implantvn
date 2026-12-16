# AUDIT-V277 — Independent adversarial audit of `V2-77` (`b723871`, Claude Sonnet 5.5 High)

**VERDICT: PASS** — `0 P0 · 0 P1 · 3 P2 · 3 P3`. No production/test code edited. Evidence level: **synthetic + `real_lower`/`real_upper` via `.venv` Python** (no Slicer GUI, not clinical).

## 1. Scope & integration
- `git diff 299f166..HEAD --stat`: only the 5 declared code files + `tests/test_v2_77_*.py` + `V2-77_DONE.md`; `0` edits in `tests/contracts/`. `main` moved to `669049d` (V2-74: report/guide_window_panel/studio_chrome) — disjoint files; `team/V2-76` has `0` delta vs `main`. `git merge-tree --write-tree main HEAD` (temp object dir) clean (`1552d88`, `0` conflicts). `ivn.__file__` / `ImplantVNLib.__file__` inside `AUDIT-V277`.

## 2. Gates
- 8 targeted suites (`-q -n 1`): **153 passed, 2 skipped, 0 failed** (271s); V2-77 real-case tests re-run `-rs`: `2 passed` (the skips are elsewhere).
- `AST_39_OK 6 3.9.10` (PythonSlicer) · `check_portability.py` 0 violations · `check_windows_readiness.py ivn slicer scripts` 266 files/0 findings · `check_wp_gate.py --wp V2-77 --base main` OK.

## 3. Adversarial results
- **P2-3**: 71 bad-bone attacks eating 11–30% of the teeth (oblique half-spaces 0–330°, scattered blobs, asymmetric wedges; mandible 35 + maxilla 36) × 3 six-tooth fragments: **71/71** `arch_perimeter_truncated`, max of 4 coverage metrics `<=0.171` (UNKNOWN). SE(3) `||t||=1000mm` on iso, oblique-shear, gantry-tilt, rotated+aniso grids: `max|Δ| <= 4.2e-16` (metrics), `1.1e-13` (pts). Real cases stay `ESTIMATED/draft_ai`, filtered=True (centroid_shift `0.056/0.092` vs gate `0.18`); real IOS cropped to 4/14 and 5/14 arcs (3 windows each, both jaws): **12/12 UNKNOWN**, cov `<=0.30`.
- **P2-4a**: all 9 pairs of `tapered/cylindrical/custom`: differing → `same_as=False`, `_require_same_plan` BLOCK, `require_plan_matches_approved` BLOCK; equal pairs pass. Bad kinds (`""`, `"  "`, `True/False`, `0`, `1.5`, `[]`, `b"x"`) → `PlacementEditError`; legacy 6-field ctor → `"custom"`; 7-field session record rejected; deepcopy/pickle keep kind.
- **Rec #2**: `observability_ratio` real_lower `0.482` (`6.03x` headroom), real_upper `0.486` (`6.08x`), both `> 0.08`; `json.dumps(allow_nan=False)` OK; 9-positional ctor works; `nan/±inf/-0.01/True/False/"0.2"/np.float32` → `RegistrationError`.
- **Step 6**: 50× `PointModified` → 0 sync recompute, 1 on timer fire (49 timers stopped+`deleteLater`); Start+20 Modified+End → 0 timers/0 recompute in drag, exactly 1 on release; stale timers after `6→1→6` (with `refresh`) and after `dispose()`: `0` callbacks/active timers/observers/preview nodes; End after leaving step → 0; `ReviewGraph` snapshot identical; `flush_margin_preview()` sync OK.

## 4. Findings
- **P2-A (pre-existing, not a V2-77 regression)**: aniso grid `diag(1,1,1.6)` at 1000 mm: pts Δ `9.3e-5 mm`, normals `1.9e-4`, filter metrics `8.9e-9` (> `1e-12`). Reproduced on the *unfiltered* `teeth_surface_from_mask` path (untouched by diff); the V2-77 filter is exact on identical points. Other aniso `(1.4,.8,1.9)`/oblique grids exact.
- **P2-B**: `session_state._record(EditPose)` uses `fields()`, so save/load silently downgrades `implant_kind` `tapered → custom`. `same_as` is tolerant when one side is legacy-`None` (legacy vs `tapered` → `True`, `==` → `False`); the `to_plan()` gates still BLOCK, so no bypass found.
- **P2-C**: headless/no-Qt without `margin_timer_factory`: 50 `PointModified` → 50 synchronous recomputes (coalescing requires `QTimer`/factory; Start/End gating + `flush` still work).
- **P3**: lost `PointEndInteractionEvent` leaves `_margin_dragging=True` (preview frozen until Step 6 button/`flush`); `6→1→6` without `panel.refresh()` lets the pending timer fire one legitimate recompute; `p2v_diagnostics` accepts ratio `0`/`5` (negative margin / `>1`) — producer already raises when `<= 0.08`.
- Not verified: Slicer GUI `QTimer` on a real markups node; clinical acceptance.
- Repro scripts (uncommitted): `scratch/atk_p23.py`, `atk_se3.py`, `atk_se3b.py`, `atk_p24.py`, `atk_p6.py`, `atk_real.py`.
