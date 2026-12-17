VERDICT: FAIL

Audited Commit SHA: 2f628691
Main Base SHA: c0054134
Merge-Base SHA: 34ed3887
Delta Audited: 97de9faf..2f628691
Finding Counts: P0: 1 | P1: 3 | P2: 1 | P3: 0

# AUDIT-V2156R2 — Opposite-Model Delta Sign-Off Audit of `V2-156 R3` (`team/V2-156 @ 2f628691`)

**Withhold sign-off (`VERDICT: FAIL`).** All 49 unit/regression tests pass on both `.venv` (`Python 3.14.6`) and headless `PythonSlicer` (`Python 3.9.10`), all static gates pass, `git diff --stat main...HEAD -- tests/contracts/` is empty, `97de9faf..2f628691` touches only the 3 expected V2-156 code/test files, and all 7 exact repro probes from `docs/audit/AUDIT_V2156R.md` pass. However, R3 introduces a world-coordinate `SE(3)` invariance violation (`rim_tol` computed from raw `en_raw`/`ex_raw` in the primary `float64` pass, flipping rim-notched and undersized bores from `FAIL` to `PASS` at `1000–5000 mm`), over-constrains unbounded exit clearance (`r_clear = r_min_val - 1e-5 * max(1, r_min_val)` falsely rejects valid unobstructed `r = 2.500000 mm` through-bores), and leaves residual `SE(3)`/single-slice/pre-filter bypasses in detached outer-collar culling (`P1-1`), coaxial multi-site single-bore deduplication (`P1-2`), and `<f4` dimensional recheck gating (`P2-1`).

---

## 1. New & Residual Findings at `2f628691` (Distinct Root Causes)

Line numbers refer to `ivn/guide_export_package_qc.py` unless `guide_export_package_step.py` ("Step") is stated. All probes below satisfy `is_watertight_manifold == True` and `n_self_intersections == 0`, and produce bit-identical results on `.venv` (`3.14.6`) and headless `PythonSlicer` (`3.9.10`), with `guide_export_package_diagnostics(qc)["status"] == qc.status`.

| ID | Severity | Location | Reproduction & Consequence | Root Cause & Required Fix |
|---|---|---|---|---|
| **P0-1** | **P0** | `ivn/guide_export_package_qc.py:2434-2448, 2542-2544` | `rim_notch_0.0007` removes `270°` of bore wall over `z in [0, 0.0007]` (and `rim_notch_0.00007` over `[0, 0.00007]`): both **FAIL** (`SLEEVE_BORE_MISSING_OR_OBSTRUCTED`) at the origin, then flip **`FAIL -> PASS`** (`open=1, err=0.01203818`) after a pure `SE(3)` rigid transform to `5000 mm` (`1000 mm` for `0.00007`). Likewise `short_bore_5.9992` (`z in [0.0004, 5.9996]` vs `sleeve_height_mm=6.0`, `133x` outside `_btol(6.0)`) flips **`FAIL -> PASS`** at `5000 mm` (`short_bore_5.9999` flips **`FAIL -> PASS`** at `1000 mm`). | `_evaluate_sleeve_bore` derives `rim_tol = min(0.001 * seg_len, 1.5 * spacing(float32(max_world_coord)))` directly from non-invariant world coordinates `en_raw`, `ex_raw` during the primary **`float64`** evaluation (`2.86e-6 mm` at origin vs `9.16e-5 mm` at `1000 mm`, `9.16e-4 mm` at `5000 mm`, up to `0.006 mm` at `>= 50,000 mm`), shrinking both `[z_check_lo, z_check_hi]` and the height gate `sleeve_h - max(..., 2*rim_tol)`. Keep primary `float64` evaluation strictly `SE(3)`-invariant (`rim_tol = 0.0`, using only `z_tol`/`_btol`), and isolate any `<f4` rim-spacing allowance strictly inside the `<f4` quantization recheck. |
| **P1-1** | **P1** | `ivn/guide_export_package_qc.py:2567` vs `2319` | `detached_180_collar_r12` (`H(r_out=2.7)` + detached `180°` half-collar `_make_annular_arc_mesh(th0_deg=-90, th1_deg=90, r_in=12, r_out=15, z0=0.18, z1=1.68)`): returns **`PASS`** (`open=1`) at the origin, then flips **`PASS -> FAIL`** (`SLEEVE_BORE_MISSING_OR_OBSTRUCTED`, `open=0`) under `SE(3) 1000 mm` rotation. | Step 4b's detached-collar AABB pre-filter checks strict `fx_o.min() < 0.0 < fx_o.max() and fy_o.min() < 0.0 < fy_o.max()` in the arbitrary `(e1, e2)` frame of `_orthonormal_basis(u_vec)`, while `_other_component_encloses_origin_at_z` rejects `merged_ang >= pi - 1e-6`. In identity pose `fx_o.min() == 0.0` skips Step 4b; rotation makes `fx_o.min() < 0 < fx_o.max()` and triggers `merged_ang == pi`. Pad or remove the strict `0.0` sign cull so Step 4b is `SO(2)`/`SE(3)`-invariant. |
| **P1-2** | **P1** | `ivn/guide_export_package_qc.py:2806-2841` (and `1250-1262`, Step `602-630`) | `single_bore_dyadic_2sites`: a **single** physical through-bore `layers([0.0, 5.75, 6.0, 6.25, 12.0], peak=2.5)` evaluated against two BOM sites `FDI-46` (`12.0 -> 6.25`) and `FDI-47` (`5.75 -> 0.0`) with `min_bom_sleeve_count=2` returns **`PASS` (`n_open_matched_sleeves=2`)** in both core QC and Step diagnostics, then flips **`PASS -> FAIL` (`n_open_matched_sleeves=1`)** under `SE(3) 1000 mm`. | Residual `AUDIT_V2156R` P1-2 bypass: `_bores_conflict` checks coaxial tunnel continuity at only **one unperturbed plane** `vz_m == 0.0` (`p_mid = 0.5 * (mids_map[ia] + mids_map[ib]) = (0, 0, 6.0)`), requiring `(fz_m.min() < 0.0) & (fz_m.max() > 0.0)`. Because the mesh has a vertex ring at `z = 6.0`, `strad_m` is empty (`size == 0`) and `_bores_conflict` returns `False`. Sweep vertex-free `_build_z_event_intervals` across `[0, d_norm]` between midpoints (and tighten coaxial non-overlap validation in `validate()` / Step). |
| **P1-3** | **P1** | `ivn/guide_export_package_qc.py:2626-2647` | `exact_r2.5_32to64_exit` is an unobstructed through-bore `z in [-1.0, 6.0]` where **every** inner vertex lies on the exact `r = 2.500000000 mm` cylinder (`64`-gon on `[0, 6]`, `32`-gon transition on `[-1, 0]`, max chord error `0.012038 mm << 0.05 mm`); `through_taper_2.495_exit` tapers to `r = 2.495` at `z = -1.0` (max error `0.008 mm << 0.05 mm`). Both falsely **FAIL** (`SLEEVE_BORE_MISSING_OR_OBSTRUCTED`, `open=0`) in both poses. | Step 4 computes `r_min_val` strictly inside `[0.0, seg_len]`, then Step 5 rejects the bore if any triangle anywhere in `z in (-inf, +inf)` has 2D origin distance `< r_min_val - 1e-5 * max(1, r_min_val)` (`25 nm`). Any valid unstructured/marching-cubes/voxel-CSG through-bore (`BSP!0x140df77c0`) whose exterior exit/entry chords are even `0.1 um` tighter than `[0, seg_len]`'s minimum chord (yet well inside `exp_r - max_bore_err_thr`) is falsely rejected. Enforce `r_min_val - clear_tol` inside `[0, seg_len]` and check exterior approach/exit clearance against the allowable bore clearance envelope `min(r_min_val, exp_r - max_bore_err_thr) - clear_tol` (with local guide-exit bounds so cross-arch anatomy is not spuriously intersected). |
| **P2-1** | **P2** | `ivn/guide_export_package_qc.py:2884-2897` | `f32_sloped_rim_src` (`z_base=5000.00045, dz_band=0.001`, flared `2.50 -> 2.597`) returns **`PASS` (`stl_float32_safe=True, err=0.0485`)**, whereas its binary-STL `<f4`-quantized vertices (`f32_sloped_rim_quantized`) **FAIL** `SLEEVE_BORE_RADIUS_MISMATCH` (`err=0.05058199 > 0.05`). Similarly, `p2_1_clear_src` (`r_in=2.4995` at `(5000, 5000)` + adjacent box just outside `r_clear`) returns **`PASS` (`stl_float32_safe=True, err=0.00315463`)**, while its `<f4` vertices **FAIL** `SLEEVE_BORE_MISSING_OR_OBSTRUCTED`. | Residual `AUDIT_V2156R` P2-1 numerical boundary: `recheck_idxs` skips `_evaluate_sleeve_bore` on the `<f4` mesh unless `bore_radius_error_mm + 1.05 * max_shift > max_br_thr` or `measured_bore_min_radius_mm <= 2.05 * max_shift + 1e-4`. On sloped faces (`|dr/dz| > 1.05`) straddling `z=0` or `z=seg_len`, axial `<f4` rounding shifts clipped radius by `|dr/dz| * |dz| >> 1.05 * max_shift`, and `<f4` rounding can also break `bore_open_and_unobstructed` when `err << max_br_thr`. Run the `<f4` bore recheck on all open in-tolerance sleeves whenever `max_shift > 0.0`. |

---

## 2. Disposition of All 7 Findings from `docs/audit/AUDIT_V2156R.md`

| Prior ID | Status at `2f628691` | Evidence |
|---|---|---|
| **P0-1** (`blind` floor at `z = -0.10`) | **Original probe closed; new P1-3 regression introduced** | Unbounded `bvh.intersections(..., mode="line")` + Step 5 cylinder check reject `flush` (`d=0`), `blind` (`d=0.10`), `blind-SE3-1000`, and pinhole floors, while `H(z0=-1.0)` passes. However, Step 5's `r_min_val - 1e-5 * max(1, r_min_val)` across `(-inf, +inf)` falsely rejects valid exact-radius unstructured/tapered through-bores (new **P1-3**). |
| **P0-2** (`single` `2.32..2.94` & `slots` `8 x 0.45` gaps) | **Original probes closed; rim `SE(3)` bypass in new P0-1** | `_build_z_event_intervals` sweeps every vertex-free interior interval; `single`, `sampled`, `slots`, `slots-SE3-1000`, and micro-slots (`2.50..2.52`) all fail `SLEEVE_BORE_MISSING_OR_OBSTRUCTED`. Rim intervals `[0, rim_tol]` and `[seg_len - rim_tol, seg_len]` remain exposed to world-coordinate `rim_tol` (new **P0-1**). |
| **P0-3** (`oversize` `r=3.50` & `in-band` `SE(3)` flip) | **Closed** | Normalized 2D cross-section normal (`inw_2d > 1e-6`) + continuous per-interval triangle slab clipping measure `oversize` at exact `err = 1.0` (`FAIL`, `SLEEVE_BORE_RADIUS_MISMATCH`) and keep `in-band` (`err = 0.04`) at `PASS` across identity and `SE(3) 1000–5000 mm` poses (`< 1.1e-11` drift). |
| **P1-1** (`collar0.18` detached outer collar) | **Original probe closed; residual `180°` `SE(3)` flip in new P1-1** | `collar0.0`, `collar0.18`, wide full-circle (`r=14..18`), and sheared `220°` collars fail in both poses, but a detached `180°` half-collar outside `r_capture` (`r=12..15`) skips line `2567`'s strict `< 0.0` filter in identity pose and flips `PASS -> FAIL` under `SE(3)` (new **P1-1**). |
| **P1-2** (`sites0` / `sites0.02` single-bore double count) | **Original probes closed; coaxial dyadic bypass in new P1-2** | `sites0.0` and `sites0.02` fail (`open=1`) and `sites13.0` passes (`open=2`), but coaxial sites separated across a vertex ring at `p_mid` (`[0, 5.75, 6.0, 6.25, 12.0]`) still count 1 bore as 2 matches and flip under `SE(3)` (new **P1-2**). |
| **P1-3** (`json.JSONEncoder.encode` monkeypatch + trust boundary) | **Closed** | Both `ivn/guide_export_package_qc.py` and `guide_export_package_step.py` replace `json.dumps` with import-bound pure-Python `_canonical_json_encode` (bit-for-bit equivalent to `json.dumps(..., sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)`), bind private digest functions (`_canon_manifest_sha256`, `_independent_manifest_sha256_fn`), reject `bad` under `json.JSONEncoder.encode` / `iterencode` / `json.dumps` patches, and explicitly document the in-process software trust boundary. |
| **P2-1** (`source` `0.049995` -> `<f4` `0.05001402`) | **Original probe closed; pre-filter gap in new P2-1** | `source` now fails `STL_FLOAT32_QUANTIZATION_DEGRADATION` (`stl_float32_safe=False`), while `f32` fails `SLEEVE_BORE_RADIUS_MISMATCH`. However, the `1.05 * max_shift` heuristic gate in `recheck_idxs` misses sloped-rim and clearance `<f4` crossings (new **P2-1**). |

---

## 3. Scope, Static Gates, `ReviewGraph` (`V2-138`) & Dual-Runtime Evidence

### 3.1 Git Scope & Post-Merge Compatibility (`main` `#134 V2-138`)
- `git rev-parse HEAD` -> `2f62869189381f7d3e05f52b1a874688436f6908` (`2f628691`)
- `git diff --stat main...HEAD -- tests/contracts/` -> empty (`0` files touched)
- `git diff --name-only 97de9faf..2f628691` -> strictly:
  - `ivn/guide_export_package_qc.py`
  - `slicer/ImplantVN/ImplantVNLib/logic/guide_export_package_step.py`
  - `tests/test_v2_156_guide_export_package_and_bom_qc.py`
- `git merge-tree --write-tree main HEAD` (`main = c0054134`) -> clean tree `ce5dd554ca0b7b0545291c1a251275631d7bfba9` (`0` conflicts)
- **`ReviewGraph` (`main` `#134 V2-138` `_AuditLogList` & `@property log`) immutability**: Verified by code inspection (`guide_export_package_step.py:401-402, 801-802` performs only `isinstance(review_graph, ReviewGraph)` and never reads/mutates `log`, `_log_entries`, `_events`, or `a`) and by in-memory execution against `main:ivn/review.py` on both Python `3.14.6` and `PythonSlicer 3.9.10` with populated human-approved + draft artifacts (`type(rg.log).__name__ == "_AuditLogList"`, `isinstance(ReviewGraph.log, property)`, `rg.history_digest()`, `rg.events()`, `rg.has_valid_human_approval()`, `copy.deepcopy(rg)`, and `copy.deepcopy(rg.log)` all preserved identically).

### 3.2 Static Gates & Full Suite Results
*(Note on `resource_guard.py`: inside the CLI sandbox, `resource_guard.py` invokes setuid `/usr/bin/top`, raising `PermissionError`, and external `BypassSandbox` pre-tool reviewer sessions were logged out; all heavy Python and `PythonSlicer` runs were therefore serialized sequentially using `resource_guard.THREAD_CAP_ENV` + `resource_guard.acquire_pool_slot("ivn_py_slot")` / `resource_guard.acquire_slot(SLICER_LOCK_PATH)` directly without modifying `resource_guard.py`.)*

- `git diff --check main...HEAD`: clean (exit `0`, empty output)
- `ast.parse(..., feature_version=(3, 9))` across all 3 touched `.py` files: `AST_39_OK 3`
- `scripts/check_portability.py ivn slicer scripts`: `OK: 0 portability violations found.`
- `scripts/check_windows_readiness.py ivn slicer scripts`: `Windows readiness: 276 files, 0 findings (advisory)`
- `scripts/check_wp_gate.py --wp V2-156 --base main`: `OK: WP V2-156 passed anti-shortcut & anti-overfit gate.`
- `.venv` (`Python 3.14.6`, `ivn` & `ImplantVNLib` verified inside `/AUDIT-V2156/`): `49 passed in 55.47s`
- Headless `PythonSlicer` (`Python 3.9.10`, `IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`): `PYTHON_SLICER_ALL_PASSED: 49 cases in 124.62s`

### 3.3 Repro Excerpt (Identical on Python `3.14.6` & Headless `PythonSlicer 3.9.10`)

```text
control_5000mm_16x: ALL PASS, max_metric_diff=1.091e-11
short_bore_5.9999                  status=FAIL wt=True  f32=True  open=0 err=None       reasons=['SLEEVE_BORE_MISSING_OR_OBSTRUCTED']
short_bore_5.9999-SE3-1000         status=PASS wt=True  f32=True  open=1 err=0.00301136 reasons=[]
short_bore_5.9992                  status=FAIL wt=True  f32=True  open=0 err=None       reasons=['SLEEVE_BORE_MISSING_OR_OBSTRUCTED']
short_bore_5.9992-SE3-5000         status=PASS wt=True  f32=True  open=1 err=0.00301136 reasons=[]
rim_notch_0.00007                  status=FAIL wt=True  f32=True  open=0 err=None       reasons=['SLEEVE_BORE_MISSING_OR_OBSTRUCTED']
rim_notch_0.00007-SE3-1000         status=PASS wt=True  f32=True  open=1 err=0.01203818 reasons=[]
rim_notch_0.0007                   status=FAIL wt=True  f32=True  open=0 err=None       reasons=['SLEEVE_BORE_MISSING_OR_OBSTRUCTED']
rim_notch_0.0007-SE3-5000          status=PASS wt=True  f32=True  open=1 err=0.01203818 reasons=[]
detached_180_collar_r12            status=PASS wt=True  f32=True  open=1 err=0.00301136 reasons=[]
detached_180_collar_r12-SE3-1000   status=FAIL wt=True  f32=True  open=0 err=None       reasons=['SLEEVE_BORE_MISSING_OR_OBSTRUCTED']
single_bore_dyadic_2sites          status=PASS wt=True  f32=True  open=2 err=0.01203818 reasons=[]
single_bore_dyadic_2sites-SE3-1000 status=FAIL wt=True  f32=True  open=1 err=0.01203818 reasons=['SLEEVE_BORE_MISSING_OR_OBSTRUCTED']
exact_r2.5_32to64_exit             status=FAIL wt=True  f32=True  open=0 err=None       reasons=['SLEEVE_BORE_MISSING_OR_OBSTRUCTED']
exact_r2.5_32to64_exit-SE3-1000    status=FAIL wt=True  f32=True  open=0 err=None       reasons=['SLEEVE_BORE_MISSING_OR_OBSTRUCTED']
through_taper_2.495_exit           status=FAIL wt=True  f32=True  open=0 err=None       reasons=['SLEEVE_BORE_MISSING_OR_OBSTRUCTED']
through_taper_2.495_exit-SE3-1000  status=FAIL wt=True  f32=True  open=0 err=None       reasons=['SLEEVE_BORE_MISSING_OR_OBSTRUCTED']
f32_sloped_rim_src                 status=PASS wt=True  f32=True  open=1 err=0.0485     reasons=[]
f32_sloped_rim_quantized           status=FAIL wt=True  f32=True  open=0 err=0.05058199 reasons=['SLEEVE_BORE_RADIUS_MISMATCH']
p2_1_clear_src                     status=PASS wt=True  f32=True  open=1 err=0.00315463 reasons=[]
p2_1_clear_f32                     status=FAIL wt=True  f32=True  open=0 err=None       reasons=['SLEEVE_BORE_MISSING_OR_OBSTRUCTED']
MAIN_V2_138_REVIEW_GRAPH_IMMUTABLE: OK (_AuditLogList + @property log + history_digest + deepcopy preserved)
real_lower: raw open IOS -> MESH_TOPOLOGY_INVALID; anchored guide -> PASS; SE(3) < 1e-11; ReviewGraph unchanged
real_upper: raw open IOS -> MESH_TOPOLOGY_INVALID; anchored guide -> PASS; SE(3) < 1e-11; ReviewGraph unchanged
```

---

## 4. Exact Verification Tier (`AGENTS.md` §4)

- **Verified**:
  1. **Synthetic analytical & adversarial geometry / `SE(3)` `1000–5000 mm` / `<f4` quantization / tamper-evidence probes** on both `.venv` (`Python 3.14.6`, macOS ARM64) and headless `PythonSlicer` (`Python 3.9.10`).
  2. **Local sample bundles `real_lower` & `real_upper` in headless `PythonSlicer 3.9.10`** (`IMPLANTVN_DEMO_BUNDLE_DIR`): raw open IOS meshes fail closed with `MESH_TOPOLOGY_INVALID`; synthetic watertight hollow-sleeve guides anchored at real `CBCT_LPS` arch centroids pass with `SE(3) 1000 mm` invariance `< 1e-11`, `phi_free=True`, `evidence_tier="ESTIMATED"`, `review_mode="draft_ai"`, `printer_calibration_verified=False`, and `ReviewGraph` immutable.
- **Not Verified**:
  - No end-to-end voxel-CSG surgical guide generated from `real_lower`/`real_upper` segmentation + sleeve subtraction, no interactive 3D Slicer GUI test, no Windows x64 workstation test, no physical SLA/DLP print or sleeve fit calibration, and **no clinical validation**.
