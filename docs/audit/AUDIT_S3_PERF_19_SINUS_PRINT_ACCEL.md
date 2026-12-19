# AUDIT S3-PERF-19 — Sinus 64³ tile BFS + decimate/Taubin/wall speedups

- Auditor: Claude Opus 5.5 (independent Step 5, separate session; did not write the code under review)
- Target: **R2 `AUDIT-S3-PERF-19 @ f424b368`** (R1 was `66e449a5`), base `main @ cd031e90`
- Date: 2026-12-20

## FINAL VERDICT (R2): **PASS** — P0: 0 · P1: 0 · P2: 0 · P3: 5

- R1 P1-1 is closed, and R1 P2-1 is closed in the documentation.
- The R2 delta is in §7. Sections 1–6 below are the original R1 report and are kept for the record.
- R1 verdict was **HOLD** (P0: 0 · P1: 1 · P2: 1 · P3: 4).

The main pipeline is safe on both real cases, and the speedup is real (real_upper `sinus_run` 7.18 s → 0.49 s, results identical). Merge is held for one reason: the tile BFS changes how seeds behave. A caller-supplied sinus mask that overlaps the bone mask can now hide FOV truncation, and this is reproducible through the public `residual_bone_height` API (P1-1). The fix is small (see P1-1).

## Verification tier

Tested at these levels:
- synthetic adversarial probes run in this session;
- `.venv` (arm64, Py 3.14, numpy/scipy 1.18.1);
- **Rosetta PythonSlicer 3.9.10** (x86_64, numpy 1.26.4, VTK, universal `libivn_bvh`/`libivn_selfint` built in `/tmp` and deleted afterwards), run on **real_upper** (sinus) and **real_lower** (print).

Not run on Windows. No clinical acceptance.

## 1. Scope

`git diff cd031e90..HEAD --name-only` shows exactly 4 files: `ivn/sinus.py`, `ivn/mesh_decimate.py`, `ivn/print_model.py`, `tests/test_s3_perf_19_sinus_print_accel.py`. There are **0** edits to `native/*`, `slicer/*` and `tests/contracts/*`. ✅

## 2. Gates and tests

| Check | Result |
|---|---|
| `.venv` pytest (`-o addopts=""`, serial) on perf_19 + perf_18 + `test_sinus*.py` (a1141, extra, lift_extra) + `test_mesh_decimate.py` | **101 passed** (299.8 s) |
| PythonSlicer 3.9.10 pytest `test_s3_perf_19_sinus_print_accel.py` (real bundles on) | **24 passed** (30.7 s) |
| `check_windows_readiness.py --strict` | 371 files, 0 findings |
| `check_portability.py` | 0 violations |
| `check_wp_gate.py --wp S3-PERF-19` | OK |

## 3. Real-case side-by-side (PythonSlicer, 1 new run vs 1 legacy `cd031e90` run)

| Case | Legacy | New | Speedup | Parity |
|---|---|---|---|---|
| real_upper `run_sinus_step` | 7.18 s | 0.49 s | **14.6×** | Identical: faces = all 6, `truncated_sinus=True`, bone 203 / air 260588, `rbh=UNKNOWN` |
| real_lower `draft_print_model(1.5)` | 12.45 s | 9.70 s | 1.28× | QC identical (`qc_hash ff44fc74…`), FAIL `wall_thickness`, measured min wall **0.0746278 mm** in both, self-intersections 0. **Mesh not byte-identical** (hash `d28f…` vs `4bca…`; see P2-1) |

## 4. Findings

### P1-1 — `ivn/sinus.py` tile BFS drops air seeds outside `allowed`, causing a false negative on FOV truncation
- Legacy behaviour: `ndimage.binary_propagation(air_mask, mask=allowed)` **keeps** seed voxels that lie outside `mask` and keeps dilating from them. Verified directly: seed `[1,0,0,0,0,0]` with mask `[0,1,1,1,1,1]` gives `[1,1,1,1,1,1]`.
- New behaviour: `seed &= allowed` (in the tile loop) throws those seeds away. A seed voxel that overlaps `bone_mask`, or whose HU is above `thr`, therefore no longer reaches the air next to it.
- Adversarial probe (`_audit_connected_air_fov`, new vs `git show cd031e90:ivn/sinus.py`):
  - The air seed block's i-face overlaps bone and is the only bridge to a corridor reaching `i_min`. Legacy `('i_min',)`, new `()`.
  - One seed voxel at −200 HU with `air_threshold=-400` sits next to a corridor reaching `i_min`. Legacy `('i_min',)`, new `()`.
  - Sparse percolation fuzz: **0/60** differences when the seeds are all inside `allowed`, **3/60** differences when bone overlaps the seed shell.
- **Public-API reproduction** through `residual_bone_height`. Input: the documented 1-voxel `floor_bone_side` floor mask (`sinus.py:1822`); partial-volume cortical floor at 300 HU, bulk bone at 1000 HU, sinus air reaching the `k_max` FOV face.

  | Field | Legacy | New |
  |---|---|---|
  | `truncated_sinus` | True | **False** |
  | `sinus_fov_faces` | `('k_max',)` | **`()`** |
  | `blocker_code` | `SINUS_FOV_TRUNCATED` | `RBH_UNCERTIFIED` |
  | `ray_has_certified_bone_cell` | False | **True** |

  The fail-closed FOV-truncation blocker is lost (rule 5 of `AGENTS.md`).
- Scope of impact: the main `run_sinus_step` / `SinusSegmentationResult` path is **not affected**. There, air ⊂ HU≤a_thr and bone ⊂ HU≥b_thr, so they are disjoint, and the real_upper result is identical. The affected inputs are caller-supplied masks (ndarray / `LabelMap`) passed to `residual_bone_height`, `sinus_lift_dome` and the graft check.
- The test reference `_ref_connected_air_fov` keeps the legacy semantics, but no test puts a seed outside `allowed`.
- **Fix:** in the tile loop, build `init_seed` from `air_mask` inside the init box. Apply `allowed |= init_seed` before `ndimage.label`, and do not AND the init seeds with `allowed`. Seeds that arrive through a face are already inside `allowed`. Add 3 regression tests: bone-overlap bridge, HU-above-threshold bridge, and the `floor_bone_side` RBH case above.

### P2-1 — The "bit-identical parity" claim is false for `decimate_quadric`, and so for the print mesh
- Synthetic icospheres (subdivision 3–5; noise, +1000 / −1e5 translation, `preserve_stl`, protected vertices, `pre_boolean_min_cosine`): **36/60** outputs are not byte-equal to legacy. For example, ico5 `kf=0.3`/`tol=0.05` gives 6218 vs 6244 faces.
- real_lower: same face count (453900→431204, 11348 collapses, all with cost 0.0, `stopped_by=target`), but a different collapse sequence. Exact surface deviation between the new and legacy final meshes is **max 0.088 mm**; p99.9 is 0.008 mm. QC is identical.
- Root cause: quadric summation order changed (`bincount` column sums added together vs sequential `np.add.at`), and the scalar quadratic expansion differs from `einsum`/`_err`. Both cause ULP-level differences, and with zero-cost ties these change which edge collapses first.
- The output contract still holds: topology/Euler/volume-sign checks, `error_bound`, `preserve_stl` and `exact_world` are all intact. Overflow guard is OK: the key is less than nv² < 2⁶², with a fallback path.
- **Action:** correct the parity claim in the DONE note and commit message to "contract-equivalent, not byte-identical", or restore legacy accumulation order if byte parity is required.

### P3
1. `stopped_by` label: initial edges whose cost exceeds tol² are left out of the heap. When only stale over-bound entries remain, new reports `"error_bound"` where legacy reported `"no_valid_collapse"`. Geometry is unaffected, and the field is informational only (`guide_body.py:2172`).
2. Taubin pre-screen: before the first `taubin_smooth` attempt, it also checks foldover against `nrm_init`, which `taubin_smooth(cur)` does not. That is stricter than legacy and may pin extra vertices. It is conservative, and `taubin_smooth` still guards every accepted step.
3. Float NaN/Inf scan set: legacy scans the grown bounding box; new scans the visited 64³ tiles plus the initial bounds. Every NaN 6-adjacent to the connected region is still caught in both (probed across a tile boundary, plus 8/8 float-NaN fuzz cases agree). Early exit is correctly disabled for float volumes. NaN that isn't adjacent to the region behaves differently in both directions, but it can't affect connectivity.
4. Ordering/ULP-only changes: `argsort` changed from mergesort to quicksort for the big-triangle ball list, and the incident-normal test changed from a scalar dot to `inc_n @ nt_vec`. Also, legacy could pick up air seeds outside `initial_bounds_kji` as its crop grew; no current caller passes such masks.

## 5. Items verified clean
- **Tile BFS connectivity:** serpentine path across tiles, diagonal corner (correctly not 6-connected), 6-connected bridge at the 64-voxel boundary, and 25 dense + 60 sparse fuzz cases all match legacy exactly. Face order `k_min,k_max,j_min,j_max,i_min,i_max` is preserved.
- **`_hit_boxes` axis-by-axis pruning:** entry only grows and exit only shrinks, so the partial test is a necessary condition. The final `ok` mask and the `(ray, box)` order match legacy exactly. `leaf_size` 32 and batch 2048 change only how much is pruned.
- **1D AABB prefilter:** uses the same `tmin−p` / `p−tmax` subtractions as the exact step-4 `d2` test, so it is strictly conservative. Moving the opposing-normal filter after it is a reorder of pure AND filters, with no effect.
- **`tri_r_cut`** (`max(1.65·median, p96)`) only moves the small/big triangle partition; both branches are still queried. **`vert_to_faces_cache`** gives the same incident face set as legacy.
- **`outer_accel` winding pass-through:** the accelerator is built on `(v_rel, f_outer, n_outer)`. Exactly one outer shell is enforced (`print_model.py:5022`), so the face set equals `f` in the solid branch.
- **Wall-thickness probe:** slabs 0.3/1.2 mm and V-notches 0.4/1.0 mm return exact analytic values. Legacy = new = new+accel at identity and at SE(3)+1000 mm.
- **Opus #119:** P3-2 (docstring: exact under native, lower bound under fallback) is closed. P3-3 (strictly monotonic `starts` check before `reduceat` in both BVH builders, raising `PrintModelError`) is closed.

## 6. Cleanup
`/tmp/audit_pf19` (universal dylibs, legacy tree export, probes, meshes) has been deleted. No product code was modified. Nothing was committed.

## 7. R2 delta re-audit (`66e449a5..f424b368`)

**Verification tier:**
- `.venv` arm64;
- Rosetta PythonSlicer 3.9.10 x86_64 (universal native libs built in `/tmp`, deleted afterwards), run on **real_upper**;
- synthetic adversarial probes run in this session.

Not run on Windows. No clinical acceptance.

### 7.1 Scope
`git diff 66e449a5..HEAD --stat` shows exactly 2 files: `ivn/sinus.py` (+35/−15) and `tests/test_s3_perf_19_sinus_print_accel.py` (+160). There are **0** edits to `tests/contracts/*`, `native/*`, `slicer/*`, `mesh_decimate.py` and `print_model.py`. ✅ The DONE note (untracked mailbox file) was also updated.

### 7.2 Fix review (`ivn/sinus.py`, read line by line)
- **Init seeds:** the tile's air-mask seeds (`init_seed`) are kept separate from incoming face seeds. On a tile's first visit, `allowed |= init_seed` is applied before `ndimage.label`, so the seeds stay True and keep dilating, as in SciPy `binary_propagation`. Face seeds are still ANDed with the tile's native `allowed`, which is correct because a neighbour voxel must itself be passable.
- **Revisits:** a later face-only revisit does not re-add `init_seed`. This is safe. Every native-`allowed` voxel 6-adjacent to a seed already belonged to that seed's component on the first visit and so is in `old_vis`. The `init_box` is always consumed on a tile's first processing, because `init_tiles.pop` runs together with `pending_faces.pop`.
- **Bounds:** `initial_bounds_kji` is now **unioned** with the tight `air_mask` bounds, so every air seed is visited.
  - This departs from legacy only in the fail-closed direction: it can add a touched face from air-mask voxels outside the caller's box, which legacy never seeded.
  - Real callers pass ROI bounds that contain the whole mask (`run_sinus_step` builds `air_mask` inside `[k0:k1, …]`; `roi_voxel_bounds_kji` comes from the same segmentation), so there is no change on the real pipeline.
  - When `initial_bounds_kji` is set, the threshold is always explicit, so the change in the derived-threshold `crop0` has no effect.

### 7.3 Adversarial probes (HEAD `f424b368` vs legacy `cd031e90`)

| Probe | Legacy | R2 | Status |
|---|---|---|---|
| Bone-overlap seed bridge → `i_min` | `('i_min',)` | `('i_min',)` | ✅ (R1 `()`) |
| Bone-overlap seeds on a 64-voxel tile boundary, bridge crossing tiles | `('i_max',)` | `('i_max',)` | ✅ |
| Above-threshold seed (−200 HU, thr −400) bridge | `('i_min',)` | `('i_min',)` | ✅ (R1 `()`) |
| Non-allowed (0 HU) seed chain spanning 2 tiles | `('i_max',)` | `('i_max',)` | ✅ |
| Partial `initial_bounds_kji`, outside air connected to inside seed | `('i_max',)` | `('i_max',)` | ✅ |
| Partial `initial_bounds_kji`, **unconnected** outside air reaching FOV | `()` | `('i_max',)` | Conservative deviation (P3-5) |
| Partial `initial_bounds_kji`, non-allowed outside air reaching FOV | `()` | `('i_max',)` | Conservative deviation (P3-5) |
| Float NaN 6-adjacent across a tile boundary | `SinusError` | `SinusError` | ✅ |
| 60-case sparse percolation fuzz (21 with partial faces), clean and bone-overlap (+1 % random bone) | — | **0/60 + 0/60 diffs** | ✅ (R1 3/60) |
| Public API `residual_bone_height` with 1-voxel `floor_bone_side` mask | `truncated_sinus=True`, `('k_max',)`, certified cell False, `SINUS_FOV_TRUNCATED` | **identical** | ✅ P1-1 closed |

The new tests (3 regression tests, the RBH case, and the 60-case fuzz) compare against a full-volume `binary_propagation` reference that keeps seeds. The RBH test also pins `rbh_lower_bound_mm is None` and `RBH_STATUS_UNKNOWN`.

### 7.4 Tests, gates, real case

| Check | Result |
|---|---|
| `.venv` pytest (`-o addopts=""`, serial) on perf_19 + `test_sinus_a1141/extra/lift_extra.py` | **86 passed** (268.6 s) |
| PythonSlicer 3.9.10 pytest `test_s3_perf_19_sinus_print_accel.py` (real bundles on) | **28 passed** (30.3 s) |
| real_upper `run_sinus_step`, PythonSlicer, legacy vs R2 | **6.55 s → 0.47 s (13.9×)**. Identical: all 6 faces, `truncated_sinus=True`, bone 203 / air 260588, `rbh=UNKNOWN` |
| `check_wp_gate.py --wp S3-PERF-19` | OK |
| `check_windows_readiness.py --strict` / `check_portability.py` | 0 findings / 0 violations |

### 7.5 Updated findings
- **P1-1: CLOSED** (see 7.2 and 7.3).
- **P2-1: CLOSED (documentation).** The DONE note now states that the decimate output is "contract-equivalent, not byte-identical" and cites the 0.088 mm / p99.9 0.008 mm deviation. The R1 commit message `66e449a5` still says "bit-identical parity". The Lead should use the corrected wording in the merge commit.
- **P3-1 … P3-4:** unchanged from §4. Note on P3-4: the "air outside `initial_bounds_kji`" sub-item is superseded by P3-5.
- **P3-5 (new):**
  - The DONE note calls the sinus BFS "bit-identical" to legacy. With the bounds union it is identical whenever `air_mask ⊆ initial_bounds_kji` (all real callers), and otherwise flags a **superset** of faces. That is fail-closed, but not bit-identical.
  - The DONE note still says "24/24" tests; there are now 28.
  - Fix the wording only. No code change is needed.

### 7.6 Cleanup
`/tmp/audit_pf19r2` (legacy export, universal dylibs, probes) has been deleted. No product code was edited. Nothing was committed.
