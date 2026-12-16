# V2-120 DONE — P0 Clinical-Safety Hotfix (`ivn/canal.py` — `XA-CORE-GEO1`)
- Base SHA: `e236f5327694d95cd289c3a24af81f3fc623bf5d` (`main`), branch `team/V2-120`; Audited report: `XA_CORE_GEO1_ASTRA.md` (`1 P0 · 2 P1` in `ivn/canal.py`).
- Scope (3 files, 0 `tests/contracts/`, 0 legacy ortho branding): `ivn/canal.py`, `tests/test_v2_120_canal_p0_coverage_and_continuity_hotfix.py`, `outputs/agent_mailbox/to_claude/V2-120_DONE.md`.
- BSR_READ: `docs/knowledge/K2.md` (`BSP!0x140730e80` Catmull-Rom curve eval, `BSP!0x140aa2fc0` uniform sampler, `BSP!0x140a4caf0`/`0x140a97ae0` ghost padding, `BSP!0x1405eb930`/`0x1406d5470` proximity/penetration alerts) & `XA_CORE_GEO1_ASTRA.md`.
- OSS_READ: `opensource/Dental-CBCT-Viewer/src/core/safety.ts` (`distPointToSegment3`, `distSegmentToSegment3`, `distSegmentToPolyline3` swept-sphere clearance).
- BSR_VS_OSS: Adopted exact swept-sphere point/segment-to-polyline geometry (OSS `safety.ts` + provable Catmull-Rom chord error bound `K2.md`) and strictly exceeded both BSR and OSS by adding 100% certified source-component voxel-cell coverage (`dist + voxel_half_diagonal + bound`), adaptive spline control refinement, 3D connected-component/transverse-corridor continuity binding, and max-abs overflow-safe axis normalization.
- GENERALIZATION: Analytic & adversarial tests across elliptical cross-sections (`(Y/4)^2+(Z/0.75)^2<=1`), coarse arcs (`control_spacing_mm=22` & `1e5`), 2-voxel minimal masks, detached noise islands, uncertified `provenance` fail-closed, fat/full-length/2-voxel-jump/window=0 terminal-hijack continuity decoys, ambiguous parallel canals vs explicit `path=`, `(0,0,1e200)/(0,0,1e308)/oblique 1e250` axis overflow, precision-collapsed `1e18/1e15` platforms, `10**400`/mixed-bool inputs, and `SE(3) 1000 mm` rigid invariance (`328 passed, 0 failed` across 10 suites).
- REAL_CASES: Headless `PythonSlicer 3.9.10` (`ivn.__file__` in `V2-120`) + `.venv 3.14.6` PASS on BOTH `real_lower` (`0/41,448` missed, `max_cell_res=-0.019967 mm`, `1.66s` PythonSlicer / `1.08s` venv; was `3,420` missed / `+6.156 mm`) and `real_upper` (`0/9,579` missed, `max_cell_res=-0.019786 mm`, `0.33s` PythonSlicer / `0.20s` venv; was `450` missed / `+3.617 mm`).

## Closed Findings (`3/3 = 100%`)
1. **P0-1 (`centerline_from_mask` / `bounded_polyline` / clearance / anterior-loop QC):**
   - Retains exact 26-connected source component (`np.isfinite(dist)`), adaptively inserts controls on coarse `control_spacing_mm`, lifts adjacent control `radii_upper_mm` to cover `dist + half_diag + bound` for every source voxel, and verifies `0` uncovered cells/centers post-fit (fail-closed `GeometryError`; records `mask_coverage_certified=True`).
   - Elliptical canal: **`0/11,583` missed** (was `7,290`), clearance **`-0.716506 mm` / `COLLISION`** (was `+2.209431 PASS`).
   - Coarse arc (`cspace=22`): **`0/6,099` missed** (was `5,471`), `9` controls (`+7`), clearance **`-3.144092 mm` / `COLLISION`** (was `+6.896351 PASS`).
2. **P1-2 (`canal_continuity_from_mask`):**
   - 26-connected components + `SE(3)`-invariant arch `(buccal, vertical)` 3D-chain binding (+ optional `path=`/`corridor_mm=`); preserves gaps & fails closed on ambiguous chains.
   - Astra `(i,15,16)` repro: `require_continuous()` preserves **`canal_gap: 5.0 mm exceeds 1.0 mm`**; `measure_safety` returns **`None`** (was `+0.500000`).
3. **P1-3 (`implant_canal_clearance_mm` / `_from_implant`):**
   - Max-abs scaled `_safe_unit_vec3`, non-collapsed segment length verification, recursive mixed-bool rejection in `_num_array`.
   - Astra `(0,0,1e200)` / `(0,0,1e308)` repro: exact **`-3.000000 mm` / `collides=True`** (was `+5.000000 CLEAR`).

## Gates
- `pytest -q -n 1 --tb=short` (10 suites): **`328 passed, 0 failed`** (`18` new + `310` existing).
- Headless `PythonSlicer 3.9.10`: **`PYTHONSLICER_39_ALL_OK`** (bit-identical to `.venv 3.14.6`).
- Static gates: `AST_39_OK`, `check_portability.py` (`0` violations), `check_windows_readiness.py` (`0` findings), `check_wp_gate.py --wp V2-120 --base main` (`OK`).
