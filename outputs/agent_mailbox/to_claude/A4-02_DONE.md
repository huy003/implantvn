# A4-02 DONE — Memory budget 400^3 CBCT & fail-closed affine (wp/A4-02)
- Files: `ivn/geom/geometry.py`, `ivn/geom/grid.py`, `ivn/geom/batch.py`, `tests/geom/test_memory_budget.py`
- Changes: low-mem bit-exact 3D EDT (`_edt_3d_low_mem`, ~20 vs ~49 B/vox), O(N) direct `order=0` sampling (0 3D copy in `width_profile`/`bone_wall_profile`/`clearance_to_structure`/`batch`), lazy certified ROI cache in `BatchClearanceEvaluator`, in-place slab aug (`_SLAB_MAX_VOXELS=1e6`), docstring exactness proof (FOV-edge/aniso/oblique), fast finite affine check, NaN/Inf `bbox_lps` guard; all `ivn.geom` APIs fail closed (`GeometryError`, 0 `DeprecationWarning`) on bare `ndarray`.
- 400^3 (6.4e7 vox) `tracemalloc` peak vs limit `61.04 MiB` (1/4 of `244.14 MiB` float32):
| Function | Before | After | Equiv vs full ref |
|---|---|---|---|
| `BatchClearanceEvaluator` (1.95M ROI / full 400^3) | 91.27 / 12.52 MiB | **38.09 / 9.31 MiB** | `<=1e-9` (0.0 EDT diff) |
| `clearance_to_structure` (near / expand / Tier-2 FOV-edge) | 11.56 / 27.84 / 3.85 MiB | **5.45 / 12.25 / 3.85 MiB** | `<=1e-9` (oblique+aniso) |
| `rasterize_occupancy` / `planned_augmentation` (occ/LM/f32/other) | 1.92 / 0.16–32.99 MiB | **1.92 / 0.16–13.74 MiB** | `<=1e-9` (empty/disjoint) |
| `width_profile`(oblique 50mm) / `bone_wall` / `axial_h` / `contain` | 13.09 / 0.13 / 0.23 / 1.50 MiB | **0.30 / 0.10 / 0.23 / 1.50 MiB** | `<=1e-9` |
- Runtime vs `main` (<=1.5x): R46 planner `0.74x` (776 vs 1047 ms), R16 `0.83x` (445 vs 539 ms), batch R46 `1.11x` (114 vs 103 ms), batch 400^3 full `0.20x` (38 vs 191 ms).
- Tests: `pytest -q` -> `1353 passed in 702.82s`; `scripts/test_py39.py` (Py 3.9.6/np 1.26.4/scipy 1.13.1/pydicom 2.4.4) -> `1418 passed, 14 warnings in 1348.15s` (0 failed, 0 error); `check_portability.py` -> 0 violations; Py3.9 AST PASS.
- Mức kiểm chứng: synthetic/unit + real Py3.9 on Mac (chưa chạy Windows/ca thật). Model: Neon / inherit.
- TIẾP: Carbon kiểm A4-02R.
