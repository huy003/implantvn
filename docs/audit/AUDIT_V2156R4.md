VERDICT: FAIL
Audited Commit SHA: c7eb0713
P0: 1 | P1: 0 | P2: 1 | P3: 0

# AUDIT-V2156R4 — V2-156 R5 Cross-Ecosystem Delta Sign-Off (`team/V2-156 @ c7eb0713`)

Hold sign-off. R5 closes the two exact `AUDIT_V2156R3` probes and passes all 60 tests on both runtimes and in the projected `main` merge tree, but two residual false-PASS defects remain in the new R5 exit-depth and `<f4` rim-BFS logic on watertight, 0-self-intersection meshes (`guide_export_package_diagnostics(qc)["status"] == qc.status` throughout).

## Open Findings (builders from `tests/test_v2_156_guide_export_package_and_bom_qc.py`, `CBCT_LPS` mm, `max_bore_radius_error_mm=0.05`)

### P0-1 — Lateral seating/irrigation window in continuous exit tunnel halts `_continuous_exit_depth` at `ext_margin`
`ivn/guide_export_package_qc.py:2406–2481, 2898–2905` stops advancing `z2_lo`/`z2_hi` at the first exterior slice where `_slice_encloses_axis` sees no 360° 2D Jordan loop enclosing `(0, 0)`, reverting to `ext_margin = max(seg_len, 2 * exp_r) = 6.0 mm`. A lateral seating/irrigation window or side vent (`ivn/guide_window.py`; even an `11.25°` `31/32`-wedge port) in `z in [-2.0, -1.0]` joins inner and outer walls into a C-loop that does not enclose `(0, 0)`, stopping the check at `6.0 mm` while the same connected guide cuff continues without any axial air gap and seals 99.96% of the bore (`r = 0.05 mm` pinhole) beyond `d = 6.05` (also `8.0`, `12.0`):
```python
d = 6.05  # identical false PASS at d = 8.0 and d = 12.0; d = 5.60 returns FAIL
v, f = _make_layered_bore_mesh([-d - 0.30, -d - 0.05, -d, -2.0, -1.0, 6.0])
inner = (v[:, 2] < -d - 0.10) & (np.linalg.norm(v[:, :2], axis=1) < 3.0)
v[inner, :2] *= 0.05 / 2.5
```
With default label/BOM and `_default_thresholds(max_mesh_volume_mm3=50000., max_bbox_extent_mm=200.)`, R5 returns **`PASS`** (`open=1`, `stl_float32_safe=True`, `err=0.01203818`) at identity and Rodrigues `(2, -3, 1), 0.813 rad` shifts `1000` and `5000 mm` on both runtimes and in the projected `main` merge tree. **Fix:** extend exterior clearance along the connected shell while shell geometry remains within the local bore neighborhood cylinder (until an actual open-air axial gap free of near-axis shell triangles separates distant cross-arch anatomy), rather than halting on the first non-360° slice.

### P2-1 — Flat counterbore shoulder severs `_quantized_rim_wall_faces` BFS when `<f4` rounding shifts flare into sleeve
`ivn/guide_export_package_qc.py:2484–2512, 2718–2730, 3263–3280` trims the `<f4` slice sweep by `rim_tol_f32` and discovers newly entering rim faces via shared-edge BFS restricted to candidates with `source_axial_span > z_tol` and `fn_nx * mx + fn_ny * my < 0`. On a stepped counterbore seat (`r = 2.50` bore above `zs = 5000.00028`, flat horizontal shoulder `r in [2.50, 2.65]` at `zs`, vertical `r = 2.65` counterbore below `zs`, BOM `exit_lps = (0, 0, 5000.0003)`), the flat shoulder (`source_axial_span == 0`, `fn_nx == fn_ny == 0`) blocks BFS while `zs` rounds to `5000.00048828125` (`+0.000188 mm` inside the sleeve, `< z_check_lo = 0.000208 mm`):
```python
z, zs = 5000.0003, 5000.00028
v, f = _merge_meshes([
    _make_hollow_cylinder_mesh(z0=z - 0.5, z1=zs, r_in=2.65, r_out=5.0, n_theta=64),
    _make_hollow_cylinder_mesh(z0=zs, z1=z + 6.0, r_in=2.65, r_out=5.0, n_theta=64),
    _make_hollow_cylinder_mesh(z0=zs, z1=z + 6.0, r_in=2.50, r_out=2.65, n_theta=64),
])
v, inv = np.unique(v, axis=0, return_inverse=True); f = inv.reshape(-1)[f]
_, ix, c = np.unique(np.sort(f, axis=1), axis=0, return_index=True, return_counts=True); f = f[ix[c == 1]]
bom = [_default_bom_entry(entry_lps=(0.0, 0.0, z + 6.0), exit_lps=(0.0, 0.0, z))]
```
Source QC returns **`PASS`** (`stl_float32_safe=True`, `err=0.00301136`), whereas `v.astype("<f4").astype(np.float64)` returns **`FAIL`** (`SLEEVE_BORE_RADIUS_MISMATCH`, `err=0.15000010 > 0.05`; `r_in=2.54` control passes both at `0.04000012`). **Fix:** sweep `<f4` 2D bore slices across all vertex-free intervals of `[0.0, seg_len]` so any enclosing quantized rim interval measures its visible wall directly, reserving `rim_tol_f32` strictly for missing axial end-coverage.

## `AUDIT_V2156R3` Replay, Projected `main` Merge Compatibility & Gates

- **Scope & git hygiene:** `HEAD == team/V2-156 == c7eb07131624b51a271de7c0442997792348fa2f`; `0` edits in `tests/contracts/`; `29210a87..c7eb0713` touches only `docs/audit/AUDIT_V2156R3.md`, `ivn/guide_export_package_qc.py`, `tests/test_v2_156_guide_export_package_and_bom_qc.py`, and `outputs/agent_mailbox/to_claude/V2-156_DONE.md`; `git diff --check main...HEAD` clean; `git merge-tree --write-tree main HEAD` clean (`main = 1a0cc9da`, tree `93349bbb008e7d168c1a740fdeaa65ffd5d5b8e6`, no merge/checkout performed).
- **R3 replay (`HEAD` & in-memory projected merge tree, both runtimes):** Unwindowed R3 P0-1 (`d = 6.05, 8.0, 12.0` with `0.05 mm` pinhole at `0, 1000, 5000 mm`) returns `FAIL` (`SLEEVE_BORE_MISSING_OR_OBSTRUCTED`), while distant disconnected cross-arch controls (`z in [-25, -21]`) return `PASS`. Tapered R3 P2-1 (`_make_tapered_exit_through_bore(2.65/2.62)` at `z = 5000.00025, 5000.00028, 5000.00030, 5000.00040, 5000.00045`) flags `STL_FLOAT32_QUANTIZATION_DEGRADATION` (`stl_float32_safe=False`) whenever `<f4` error exceeds `0.05` (`5000.00028` for `2.65`/`2.62`; `5000.00030` for `2.65`, `err_f32=0.05784006`) and passes valid controls (`5000.00030` for `2.62`, `err_f32=0.04627208`; `5000.00025`, `5000.00040`, `5000.00045`).
- **Projected `main` compatibility (`#134 V2-138` & `phi_f06_guard`):** Verified in memory on both `.venv 3.14.6` and headless `PythonSlicer 3.9.10` (`tree 5a3d8f73` / `93349bbb`): `ReviewGraph` (`_AuditLogList`, `@property log`, 8 instance fields, `copy.deepcopy(rg)` & `copy.deepcopy(rg.log)`, `history_digest()`, `events()`, `has_valid_human_approval()`) remains 100% immutable through `guide_export_package_diagnostics`, `main`'s `ivn/phi_f06_guard.py` (`0e292d08` `x.a.m_850` / `R46Xam850` blocked, `exam_123` allowed) integrates cleanly, and all **60** test cases pass (`82.44s` on `3.14.6`, `184.09s` on `PythonSlicer 3.9.10`).
- **Static & full-suite gates (`HEAD`):** Both runtimes resolved `ivn` and `ImplantVNLib` inside `AUDIT-V2156/`, passed `ast.parse(..., feature_version=(3, 9))` (`AST_39_OK 3`), `check_portability.py ivn slicer scripts` (`0` violations), `check_windows_readiness.py ivn slicer scripts` (`276` files, `0` findings), and `check_wp_gate.py --wp V2-156 --base main` (`OK`). Full suite (`-n 1`, `0` skips): `.venv 3.14.6` **`60 passed in 82.12s`**; direct headless `PythonSlicer 3.9.10` **`60 passed in 176.65s`**.
- **Verification tier:** **Synthetic analytical/adversarial probes + local headless `PythonSlicer 3.9.10` sample-bundle module smoke (`real_lower`, `real_upper` via `IMPLANTVN_DEMO_BUNDLE_DIR`) only** — raw open IOS meshes rejected with `MESH_TOPOLOGY_INVALID`; synthetic watertight guides anchored at real `CBCT_LPS` arch centroids passed (`1000 mm` `SE(3)` drift `< 1e-11`, `phi_free=True`, `ESTIMATED`, `draft_ai`, `requires_doctor_confirmation=True`, `printer_calibration_verified=False`, `ReviewGraph` unchanged). No end-to-end segmented guide CSG, Slicer GUI, Windows workstation, physical SLA/DLP print, or clinical validation.
