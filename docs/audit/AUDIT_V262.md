VERDICT: PASS
# AUDIT-V262 · Independent Adversarial Geometry Audit (Wave 8)

- **Target:** `team/AUDIT-V262` @ `98fe795` vs `main` (`4 files, +723/-28`; clean `git merge-tree` `b5fa31e8e25c8d6f741dd6be9a7ecd69430c3d5b`).
- **Findings:** **0 P0 · 0 P1 · 0 P2 · 2 P3 (non-blocking)**. Scope: RESEARCH ONLY (synthetic + headless `PythonSlicer 3.9.10`, no GUI, no clinical validation).

## 1. Exposed-Crown Band (`gram = A^T A`) & SE(3) / Anisotropic / Sheared Safety
- **Exact ellipsoid metric (`ivn/reg_auto.py:266-290`):** `rad_ijk = ceil(r_eff * sqrt(diag(gram^-1)))` and quadratic form `d_mm2 <= r_eff^2` matched brute-force Euclidean distance 100% (0 clipped/mismatched voxels) on both anisotropic `(0.35, 0.55, 0.90)` mm (`103` vox, `rad=(5,3,2)`) and strongly sheared gantry-tilt `(0.40, 0.50, 0.75)` mm (`119` vox, `rad=(5,4,3)`).
- **SE(3) invariance (`5x` random 3D rotations, `||t||=1000 mm`):**
  - Anisotropic: `17163->4932`, max pos err `1.71e-13 mm`, max nrm err `5.98e-16`.
  - Sheared: `18948->4739`, max pos err `1.63e-13 mm`, max nrm err `6.58e-16`.
  - Symmetric-jaw `v_ref` tie-breaker (`20x` SE(3) w/ & w/o bone creep): `0/20` flips.
- **Thick-slice anisotropic `(0.2, 0.2, 2.0)` mm (`reg_step.py:665-668`):** `2.54 s`, `clearance=4.0 mm`, `22040->5732`, `arch_ret=1.0`, `fp_ret=0.8`, no hang/crash. Border-touching mask (`kji=-0.5`) clamps safely (`mode="nearest"`, finite).

## 2. V2-57 R-1 Preservation & Corrupt `bone_mask` Fallbacks
- **Adversarial crown-swallowing `bone_mask` (synthetic):** `middle 8/14`, `right 7/14`, `left 9/14`, `checker 7/14`, `bilateral 4/14` (`arch_ret=1.0`, caught by `fp_ret=0.543`), `anterior 4/14` -> **6/6** safely fall back to full `21502`-pt surface (`arch_perimeter_truncated` / `insufficient_exposed_points`).
- **Degenerate `bone_mask` / `teeth_mask` (synthetic + `real_lower` + `real_upper`):** missing, empty (`empty_bone_mask`), wrong shape `(8,8,8)`, far-away (`no_bone_near_teeth`), near non-touching (`all_points_exposed`), all-buried (`insufficient_exposed_points`), `<100` pts -> **100% graceful fallback to exact full surface, 0 crashes**. Mismatched-affine `LabelMap` (bone & teeth, `exposed_crowns_only=False/True`) and non-bool flags (`1, 0, "true", None, np.bool_(True)`) -> **100% fail-closed `RegistrationError`**.
- **Default `exposed_crowns_only=False` & monkeypatches:** `real_lower` (`66776`) & `real_upper` (`44731`) match unfiltered `teeth_surface_from_mask` bit-for-bit (`0 diff`), preserving `occlusal_axis` (`[0.03574,-0.09834,0.99451]` / `[0.02037,0.14903,-0.98862]`). Positional `True` in `propose_auto_registration` preserves all `lambda *_:` monkeypatches (`test_v2_36_reg_fit_bite_ui`, `test_v2_10_crown_guard_autoplan`, `test_audit_v210`).

## 3. AST & `_materialize_iterators` / `_contains_bool` / `_pts_nrm`
- `ivn/reg_auto.py` AST: **43 unique top-level defs, 0 duplicates**, `_orient_axis_invariant` count `= 1`.
- Verified single-pass nested generators, `map`/`iter`, `Mapping` (`OrderedDict`, `MappingProxyType`), `bool`/`np.bool_`, empty/0-d/object `ndarray`, 1-char `str`/`bytes`, `50k` pts (`2.6 ms` ndarray / `318 ms` list), and `12/12` invalid/bool/set/mapping/memoryview rejections -> `AutoRegError`.

## 4. Real-Case Verification (`PythonSlicer 3.9.10`, `ivn` in `AUDIT-V262`)
| Case | Status (`draft_ai`) | Pts (full->crown) | `surface_rms` | `cov / sp / ar / ef` | SE(3) `1000mm` err / pose diff | Partial `4/14` & `5/14` (`full` + oracle) |
|---|---|---|---|---|---|---|
| `real_lower` | `ESTIMATED` (`pca_yaw`, `T!=None`) | `66776->27457` (`ret 1.00/0.93`) | `0.3547 mm` | `0.7098/0.6673/0.7022/0.7098` | `1.97e-13 mm` / `0.0000 mm` | `3/3` full **`UNKNOWN`** (`cov<=0.4258`); `8/8` oracle `min4<=0.4153` |
| `real_upper` | `ESTIMATED` (`bsr_triplet`, `T!=None`) | `44731->20725` (`ret 1.00/0.98`) | `0.3633 mm` | `0.7490/0.6578/0.7227/0.7435` | `1.97e-13 mm` / `0.0000 mm` | `3/3` full **`UNKNOWN`** (`cov<=0.3980`); `6/6` oracle `min4<=0.1975` |

- VTK `cbct_surface_from_volume` (`PythonSlicer 3.9.10`): `max_err=0.1759 mm <= 0.4 mm`.

## 5. Automated Suites & Static Gates
- `pytest -q -n 1` (`test_v2_62_autoreg_crown_band`, `test_v2_57_reg_auto_and_crown_p0_p1`, `test_reg_auto`, `slicer/.../test_reg_step`, `slicer/.../test_v2_36_reg_fit_bite_ui`, `test_v2_10_crown_guard_autoplan`, `test_audit_v210`): **188 passed, 1 skipped (VTK), 0 failed**.
- `AST_39_OK`; `check_portability.py`: `0 violations`; `check_windows_readiness.py ivn slicer scripts`: `266 files, 0 findings`; `check_wp_gate.py --wp V2-62 --base main`: `OK`.

## 6. Non-Blocking P3 Notes
- **P3-1 (`ivn/reg_auto.py:114`):** `_materialize_iterators` returns `obj` instead of `items` when no nested iterables exist; a non-`Iterator` custom single-pass `Iterable` exhausts and fails closed (`AutoRegError`). Standard `Iterator`/generators work cleanly.
- **P3-2 (`ivn/reg_auto.py:264`):** When `n_full < 100` with non-empty `bone_mask`, `exposed_crown_reason` logs `"empty_bone_mask"` (cosmetic only; fallback is safe).
