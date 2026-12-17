VERDICT: FAIL
Audited Commit SHA: 565910f
Main Base SHA: 8e231c5
Finding Counts: P0: 0 | P1: 2 | P2: 1 | P3: 2

# AUDIT-V2130 — Independent Opposite-Model Adversarial Core P0 Audit (`V2-130`)
- **Auditor:** `Neon Extra` (opposite model to `Carbon High`) · **Branch:** `team/AUDIT-V2130` · **Targets:** `XA-CORE-GEO3` `#01 P0`, `#09 P1`, `#10 P1` in `ivn/prosthetic.py` & `ivn/crown_tibase.py`.
- **Executive Summary:**
  - **`#01 P0` CLOSED (`0 P0`, `0 P1`):** Final carved Ti-base contact certification, SHA-256 digest & stage provenance, `Euler == 0` through-hole collision accuracy, and fail-closed `contacts=None` invalidation in `ivn/prosthetic.py` held against every adversarial attack (localized `0.05 mm`/`0.005 mm` bumps, vertexless edge-through-face, pin through screw hole, real self-intersection, unwelded STL soup, coplanar touching shells, sealed internal void bubble, and input-STL digest spoofing).
  - **`#09 P1` OPEN (`2 P1` BLOCKING):** `_verify_screw_channel_through_passage` in `ivn/crown_tibase.py` still falsely certifies blind pits, half-offset/fringe-grazing unseated channels, `euler == 2` full-disk blind occlusal caps (`0.04–0.20 mm`), realistic sloped-cusp occlusal overhangs (`0.27–0.37 mm`), and inter-ring / `SO(3)`-variant obstructions as `screw_channel_through=True` with `0/19` blocked rays and `0` warnings.
  - **`#10 P1` CORE CLOSED (`1 P2` sibling gap):** `ScrewChannelSpec.validate()`, `_strict_real_tb`/`_strict_int_tb`/`_strict_vec3_tb`, `_unit`, `cylinder_mesh`, and `build_crown_on_tibase` axis/channel validation passed all `bool`/`np.bool_`/`NaN`/`Inf`/`10**400`/shape/`UserList`/`deque`/`1e200`/`1e-320`/`5e-324` probes; sibling public APIs in the same two files still leak bool coercion and raw `OverflowError` (`P2-1`).

## Verification & Compliance Evidence (Sandbox Runtime)
- **Runtime & Import Isolation:** `Python 3.14.6` / `NumPy 2.5.1` / `SciPy 1.18.1` / `pytest 9.2.0`; `ivn.__file__` resolved strictly inside `AUDIT-V2130/ivn/__init__.py` (sandbox excludes `vtk`, `pydicom`, `PythonSlicer 3.9.10`, and external `real_lower`/`real_upper` demo bundles — deferred to Lead dual-runtime gate).
- **Static & Portability Gates:**
  - `python3 scripts/check_portability.py ivn slicer scripts`: `OK: 0 portability violations found.`
  - `python3 scripts/check_windows_readiness.py ivn slicer scripts`: `Windows readiness: 274 files, 0 findings (advisory)`
  - Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))`): PASS on `ivn/prosthetic.py`, `ivn/crown_tibase.py`, `tests/test_v2_130_prosthetic_and_tibase_p0_astra_hotfix.py` (all carry `from __future__ import annotations`; `0` legacy ortho branding hits).
- **Pytest (`PYTHONPATH=".:slicer/ImplantVN"`):**
  - `tests/test_v2_130_prosthetic_and_tibase_p0_astra_hotfix.py`: **`5 passed, 1 skipped`** (`test_06` skipped without external demo bundles) in `925.08s`.
  - `tests/test_crown_tibase.py` + `tests/test_crown_tibase_prosthetic.py`: **`15 passed, 1 skipped (VTK)`**.
  - `tests/e2e/test_e2e_prosthetic.py` (in-memory `pydicom` stub): **`5 passed, 1 skipped (matplotlib)`**.
  - `tests/test_v2_103_astra_w14b1_bridge_tibase_sinus_fixes.py` + `tests/test_v2_37_print_model_prosthetic.py` (in-memory `pydicom` stub): **`88 passed, 2 skipped`**.
  - **Total:** **`113 passed, 5 skipped (env), 0 failed`**.

## Blocking P1 Findings (`P1: 2`)

### P1-1 (`ivn/crown_tibase.py:1516-1555`) — Unseated / Off-Socket / Partially-Obstructed Channels & `crown_top` Blind Pits Falsely Certified `screw_channel_through=True`
- **Root Cause:**
  1. Line `1555`: `through_ok = (not channel_disjoint) and (rays_blocked == 0) and (any_socket_overlap or euler <= 0)`. The `or euler <= 0` bypass allows channels completely disconnected from the Ti-base socket (`screw_channel_socket_connected=False`) to pass whenever `chimney_reach="crown_top"` (where the chimney itself already produces `euler == 0`), or when a misplaced channel punches through the buccal crown wall or barely grazes the socket rim.
  2. Lines `1518, 1534-1549`: Each ray initializes `t_pass_start = -half_l`, only lowers it when `np.any(in_sock)` on that ray, and skips all solid intervals with `t_ex <= t_pass_start + 1e-4` (line `1545`). Rays that miss the Ti-base socket and dead-end on solid crown material below `-half_l` are never marked blocked, and the check never requires the required screwdriver disk to enter the Ti-base socket cavity.
  3. Lines `1531-1533` (VTK backend fallback `socket_phi_gap=None`): Approximates the socket as a full cylinder of radius `tb_r_max - 0.5 * socket_spacing` up to `max(tibase_top_z, chimney_top_z) + tibase_gap_mm`, over-approximating flared/tapered Ti-bases so rays outside a narrow chimney falsely report `in_sock=True` and ignore solid crown material below `-half_l`.
- **Repros (all via public `build_crown_on_tibase`, reproduced at origin AND under `SE(3) 1000 mm`):**
  1. *Blind occlusal pit with `chimney_reach="crown_top"` (`5.0 mm` solid floor, `sock_conn=False`, `euler=0`):*
     `outer = z_cylinder(4.0, 0.0, 7.0, 32)`, `tb = z_cylinder(1.25, -1.0, 3.0, 32)`, `pr = params(chimney_reach="crown_top", screw_channel_enabled=True, spacing_mm=0.1)`, `ScrewChannelSpec(1.2, 3.0, (2.6, 0.0, 6.5), (0, 0, 1))` (`z ∈ [5.0, 8.0]`) -> cuts only a `2.0 mm` blind dimple above `5.0 mm` solid crown, yet returns `screw_channel_through=True, screw_channel_blind=False, screw_channel_socket_connected=False, blk=0.0000, rays=0/19, euler=0, warnings=()` (identical under `SE(3) 1000 mm`).
  2. *Half-offset & fringe-grazing unseated channels with default `chimney_reach="tibase_top"` (`3.0 mm` solid crown floor blocking the screwdriver axis):*
     Same `outer`/`tb` (`gap=0.2` -> socket `r=1.45, z ∈ [-1.2, 4.2]`), `pr = params(chimney_reach="tibase_top", screw_channel_enabled=True, spacing_mm=0.1)`:
     - `ScrewChannelSpec(1.2, 5.0, (1.55, 0.0, 5.5), (0, 0, 1))`: channel axis (`x=1.55`) and `58%` of diameter (`x ∈ [1.45, 2.15]`) miss the socket and dead-end on `3.0 mm` solid crown `[0, 3]` -> returns `screw_channel_through=True, blk=0.0000, rays=0/19, euler=0, warnings=()`.
     - `ScrewChannelSpec(1.2, 5.0, (1.75, 0.0, 5.5), (0, 0, 1))`: **0/19 rays enter the socket** (`sock_conn=False`), dead-ending on `3.0 mm` solid crown while only the outer `0.30 mm` fringe (`x ∈ [1.15, 1.45]`) clips the socket wall (`euler=0`) -> returns `screw_channel_through=True, sock_conn=False, blk=0.0000, rays=0/19, euler=0, warnings=()` (identical under `SE(3) 1000 mm`).
  3. *Off-socket through-hole (`center=(2.8, 0.0, 3.5), L=10.0`, default `tibase_top`):*
     Completely misses socket (`r=1.45`) yet returns contradictory `screw_channel_socket_connected=False` AND `screw_channel_through=True, blk=0.0000, rays=0/19, warnings=()`.
  4. *VTK fallback (`socket_phi_gap=None`) on flared Ti-base (`tb_r_max=2.5` base, narrow chimney):*
     Direct `_verify_screw_channel_through_passage` on a `3.5 mm` solid floor (`z ∈ [0, 3.5]`, `euler=2`, `ch_center=(1.6, 0, 5.5)`, `L=4.0`) returns `screw_channel_through=True, screw_channel_blind=False, blk=0.0, rays=0/19, sock_conn=True`.
- **Recommended Fix:** Remove the `or euler <= 0` bypass; require **every** passage-disk ray (or exact cylindrical swept-volume test) to actually intersect the real Ti-base socket cavity (`phi_gap` on SDF or exact `M_gap` mesh ray-casting on VTK backends, never a bounding-radius cylinder), and measure all solid material obstructing the continuous path from the Ti-base socket interior to the coronal exterior (not starting from `-half_l` when a ray misses the socket).

### P1-2 (`ivn/crown_tibase.py:1435-1448, 1493-1510, 1550-1555`) — Sealed `euler=2` Blind Occlusal Caps (`0.04–0.20 mm`) & Partial Outer-Rim / Inter-Ring Obstructions Certified `screw_channel_through=True` (+ `SO(3)` Spin Non-Invariance)
- **Root Cause:**
  1. Line `1510`: `block_tol = max(0.5 * socket_spacing, 1e-3)` silently ignores any solid blocking thickness `<= 0.5 * spacing_mm` (`0.05 mm` at default `s=0.1`, `0.08 mm` at `s=0.16`, `0.25 mm` at valid `s=0.5`), even when **all 19/19 rays** intersect a closed membrane and the single-component final crown has `euler == 2` (genus-0 sphere).
  2. Lines `1493-1503`: `r_eff = max(0.0, ch_radius - max(1.5 * socket_spacing, 0.05 * ch_radius))` paired with a fixed 19-ray stencil at `0.45 * r_eff` (6 rays) and `0.85 * r_eff` (12 rays) anchored to arbitrary `base_ang = 0.3719` in `_rotation(d_ch)`:
     - Leaves the outer `59.4%` (`D=1.2, s=0.1`, outer ring `0.3825 mm`) to `74.0%` (`D=1.2, s=0.16`, outer ring `0.306 mm`) of the screwdriver cross-sectional area unchecked, and collapses to **1 single center ray** (`r_eff = 0.0, rays_total = 1`) for `D=0.45, s=0.16`.
     - Leaves wide blind spots in the radial ring gap `[0.45 * r_eff, 0.85 * r_eff]` and between angular rays (`30°`/`60°`), breaking `SO(3)` rotational invariance around the screw axis.
  3. Lines `1435-1448` (`_ray_solid_intervals_in_frame`): If all 4 micro-jitter offsets still yield unbalanced `sum(d_sorted) != 0`, an unclosed `depth > 0` solid interval is silently dropped instead of failing closed.
- **Repros:**
  1. *Sealed genus-0 (`euler == 2`) full-disk blind occlusal caps certified `through=True, warnings=()`:*
     - Default `spacing_mm=0.1`, `0.04 mm` cap (`z_ch ∈ [4.0, 6.96]` on crown `z ∈ [0, 7]`): `through=True, blk=0.0000, rays=0/19, euler=2`.
     - Valid `spacing_mm=0.16`, `0.07 mm` & `0.08 mm` caps (`z_ch ∈ [4.0, 6.93]` / `[4.0, 6.92]`): `through=True, blk=0.0000, rays=0/19, euler=2`.
     - Valid `min_thickness_mm=1.5, spacing_mm=0.5` (`s <= t/3`), **`0.20 mm` full-disk blind cap** (`D=2.0, L=3.0, z=5.3` -> `z_ch ∈ [3.8, 6.8]`): **`through=True, blk=0.0000, rays=0/19, euler=2, warnings=()`**.
  2. *Realistic sloped occlusal cusp overhang blocking outer `36–49%` of screwdriver radius (`0.27–0.37 mm` solid rim cap):*
     Closed cylinder crown `r=1.8, z ∈ [0, 6.5 + 1.5*x]`, `tb=z_cylinder(1.25, -1, 3, 32)`, `D=1.2`:
     - Default `s=0.1` (`L=3.6, z=5.30`, top `7.10`): buccal screwdriver rim `x=0.58` is blocked by `0.27 mm` solid cusp, yet all 19 rays inside `r <= 0.3825` clear -> `through=True, blk=0.0000, rays=0/19`.
     - `s=0.16` (`L=3.5, z=5.25`, top `7.00`): buccal rim `x=0.58` is blocked by `0.37 mm` solid cusp, yet all 19 rays inside `r <= 0.306` clear -> `through=True, blk=0.0000, rays=0/19`.
  3. *Inter-ring 100% blind spot & `SO(3)` spin non-invariance:*
     Inside a `D=2.4 mm` (`r=1.2, s=0.1, r_eff=1.05`) channel, a solid `0.25 × 0.40 × 1.0 mm` block in the radial ring gap `r ∈ [0.55, 0.80]` is **missed at `24/24` (100%) rotation angles** (`through=True`); a `0.32 × 0.30 × 1.0 mm` block is missed at `36/36` angles; and a `0.30 × 0.20 × 1.0 mm` radial fin crossing the outer ring (`r ∈ [0.75, 1.05]`) flips **`MISSED=36/72` vs `CAUGHT=36/72`** under `5°` Z-axis rotations (`missed: [0,5,10,30,35,40,...]`, `caught: [15,20,25,45,50,55,...]`).
- **Recommended Fix:** Replace the sparse 19-ray ring + `0.5*spacing` thickness tolerance with an exact basis-free geometric check: project every final crown triangle above the socket roof onto the channel-orthogonal plane and compute exact minimum radial distance from the channel axis (like `_tb_min_dist_origin_convex_poly_3d` already in `ivn/crown_tibase.py`), failing whenever ANY crown triangle intrudes inside the required clearance cylinder (`r < r_clear`) or any solid interval `> 1e-6 mm` spans the passage (plus fail-closed on unbalanced ray parity and `n_components == 1 and euler >= 2` when all rays hit a cap).

## Non-Blocking Findings (`P2: 1`, `P3: 2`)

- **P2-1 (`ivn/crown_tibase.py:182, 260-301, 388, 616-619, 973-978` & `ivn/prosthetic.py:203, 222-237, 309-316`) — Sibling Public API Bool-Coercion & Unhandled `10**400` `OverflowError` Leaks:**
  - *Repros:*
    1. `carve_meshes(*a, *b, op=True, tolerance_mm=1.0, spacing_mm=0.2)` silently runs `CARVE_INTERSECTION` (`vol=6.002`); `tolerance_mm=True` (`vol=14.411`) and `spacing_mm=True` (`vol=6.988`) are accepted; `tolerance_mm=10**400` raises raw `OverflowError`.
    2. `CrownTiBaseParams.validate()` & `EmergenceProfileSpec.validate()` raise raw `OverflowError` on `10**400` (`gap_mm`, `min_thickness_mm`, `spacing_mm`, `tibase_diameter_mm`), and `CrownTiBaseParams.validate()` accepts `max_voxels=True`, `max_pair_evals=True`, `max_voxels=-1`.
    3. `run_prosthetic_pipeline` leaks raw `OverflowError` on `ProstheticInputs(..., cement_spacer_mm=10**400)` and `CrownTiBaseInputs(..., min_thickness_mm=10**400)` (`_load_params` line `203` and `load_crown_tibase_params` line `388` omit `OverflowError`), and silently accepts `ProstheticInputs(..., axis_lps=(False, False, True))`; `emergence_profile_cutter_mesh(..., origin_lps=(False, False, True))` silently coerces bools.
  - *Fix:* Route these scalars/vectors through `_strict_real_tb`/`_strict_int_tb`/`_strict_vec3_tb` and catch `OverflowError` in `_load_params` and `load_crown_tibase_params`.
- **P3-1 (`ivn/prosthetic.py:130, 181, 327-334`) — Shared Writable Vertex Buffer & Helper Hardening:**
  - `np.shares_memory(r.crown_tibase.vertices_lps, r.contacts.crown_vertices)` is `True` with `writeable=True` (in-place mutation invalidates `contacts_mesh_digest`/`final_crown_mesh_digest`). Additionally, `_validate_closed_arbitrary_genus_mesh` does not wrap `self_intersections` `ValueError` into `CrownError` (caught by `run_prosthetic_pipeline` line `365`, but leaks if called directly) and does not re-check `_check_mesh_units_invariant` against `[min_size_mm, max_size_mm]` on `final_v`.
- **P3-2 (`ivn/crown_tibase.py:473-478`) — `_strict_vec3_tb` Iterates Disallowed Iterables Before Raising:**
  - Iterating up to 3 elements of an arbitrary `_AbcIterable` before unconditionally raising `CrownTiBaseError` lets a failing `__iter__` raise a raw non-`CrownTiBaseError` (e.g., `RuntimeError`).

## Adversarial `#01 P0` & `#10 P1` Closure Checks (PASS)
- **`#01 P0` (`ivn/prosthetic.py`):** Verified `0.05 mm` bump (`in_gap=+0.40 mm` -> `final_pen=True, depth=0.0493 mm`, `final_crown_collision_detected:`), `0.005 mm` micro-penetration (`pen=True, depth=0.005 mm`), exact tangent (`pen=False, sd=0.0 mm`), `0.10 mm` vertexless edge-through-face (`pen=True, depth=0.1 mm`), `0.20 mm` 2nd disjoint shell (`pen=True, depth=0.2 mm`), opposing box inside `Euler=0` crown wall (`pen=True, depth=0.4485 mm`) & enclosing (`pen=True, depth=4.577 mm`), pin cleanly through `Euler=0` screw hole (`in_pen=True` -> `final_pen=False, sd=+0.3149 mm`), opposing inside socket cavity (`pen=False, sd=+0.588 mm`), spoofed far-away clear input STL (`in_gap=+17.186 mm` -> `final_pen=True, depth=0.0493 mm`, `contacts_mesh_digest == final_crown_mesh_digest != input_contacts_mesh_digest`), perturbed unwelded binary STL on disk (`ProstheticError`), and fail-closed `contacts=None, contacts_stage="unknown", contacts_certified_for_final_crown=False` on real geometric self-intersection, unwelded final soup, coplanar-touching shells, and real sealed internal void bubble (`n_comp=2, euler=4`).
- **`#10 P1` (`ScrewChannelSpec.validate()`, `_unit`, `cylinder_mesh`, `build_crown_on_tibase`):** `_unit` normalized `1e200`, `(1e308,-1e308,1e308)`, `1.7976931348623157e308`, `1e-320`, `(5e-324,5e-324,5e-324)`, mixed subnormals, and `-0.0` to unit length (`norm = 1.0 ± 2e-16`); `bool`, `np.bool_`, `0-d` bool arrays, object arrays with bool/`10**400`, `NaN`/`Inf`/`-Inf`/`0`, shapes `(1,3)`/`(3,1)`/`()`, `UserList`/`deque`/subclasses/generators/masked/complex arrays, and `CrownContactInputs` bool/`10**400`/`NaN` were all rejected with `CrownTiBaseError`/`ProstheticError`.
