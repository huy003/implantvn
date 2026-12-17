VERDICT: FAIL
Audited Commit SHA: 1be94af5
P0: 0 | P1: 1 | P2: 0 | P3: 0

# AUDIT-V2118R4 · V2-118 R5 Cross-Ecosystem Delta Sign-Off

Hold sign-off. R5 closes `AUDIT_V2118R3` **P2-1** and **P2-2** and passes R3's three annulus-only splits, but **P1-1 remains partially open**: any coplanar split that bisects an inner-rim edge (even a single edge bisection `960 → 962` faces, or uniform 1-to-4 mesh midpoint subdivision `960 → 3,840` faces) breaks inner-rim chord sagitta estimation and flips valid `0°` / `20°` staggered scalloped crowns into false `FAIL` (`~81.35°–89.70°`).

## P1-1 · Coplanar inner-rim edge subdivision still leaks bottom wall into cameo

Reproduced identically in `.venv 3.14.6` (NumPy 2.5.5) and headless `PythonSlicer 3.9.10` (NumPy 1.26.4), on `HEAD` (`1be94af5`) and in-memory `git merge-tree` with `main` (`584ef32d`), at both the origin and SE(3) 1000 mm (`axis=(0.6,-0.8,0.4)`, `1.23 rad`, `T=(1000,-1000,1000)` mm). Take `_build_staggered_scalloped_hollow(mode=mode, stagger=s, cone_deg=ang, b=4.0 if ang == 0 else 2.0)` and bisect just **one** inner-rim edge `(240, 241)` across its two incident faces `f[3] = [240, 241, 289]` and `f[769] = [1, 240, 241]`:

```python
k = len(v)
v2 = np.vstack((v, 0.5 * (v[240] + v[241])))
# Replace f[3]=[240,241,289] -> [240,k,289],[k,241,289] and f[769]=[1,240,241] -> [240,k,1],[k,241,1]
```

| Coplanar refinement (both `watertight_cup` & `watertight_intaglio`, gap `0 mm`) | `stagger=0.25`, `0°` | `stagger=0.25`, `20°` | `stagger=0.5`, `0°` | `stagger=0.5`, `20°` |
|---|---:|---:|---:|---:|
| Unsplit / R3 3 splits (`single` 778, `centroids` 96, radial `midpoints`) / outer edge `(0,1)` | PASS `0.000000°` | PASS `20.000000°` | PASS `0.000000°` | PASS `20.000000°` |
| Bisect 1 inner-rim edge `(240, 241)` (`960 → 962` faces) | **FAIL `88.132778°`** | **FAIL `88.112362°`** | **FAIL `88.131205°`** | **FAIL `88.109945°`** |
| Uniform 1-to-4 midpoint subdivision of all faces (`960 → 3,840` faces) | **FAIL `88.132778°`** | **FAIL `81.352215°`** | **FAIL `89.693810°`** | **FAIL `89.696246°`** |

**Root cause (`ivn/crown_bottom.py:4974–5058`):** `_em_annulus_support_faces` (`3283–3336`) collapses collinear boundary vertices on `ann_pool` patches only, whereas `in_va, in_vb` (`4974`) uses raw boundary edges of `f_u[inner_mask]`. Inserting collinear midpoint `k` on `(240, 241)` forces `m1 == m2` (`v_kdown[k] = 0`), quarters `in_edge_len2`, and puts `s_hit ∈ {0, 1}` at the midpoint azimuth (`sag_u = 4*s*(1-s)*in_edge_sag = 0`), so neighboring unsplit face `f[768] = [0, 240, 1]` fails `z_vo <= z_ref + tol_z` (`5054–5055`) and leaks into `cameo_mask` (`emergence_angle_exceeds_max`). Collapse collinear interior vertices along straight 3D inner-rim chords before computing `v_kdown` / `in_edge_sag` / `_em_ray_3d_segments_profile`, keeping `sag_u = 0` on flat rims so `80°..89.5°` knife-edge controls continue to `FAIL`.

## Closed R3 Findings & Adversarial Controls

- **R3 P2-1 (CLOSED):** `nh_norm_f = np.linalg.norm(np.cross(fn_unit, u_occ), axis=1)` (`ivn/crown_bottom.py:4629`) removes cancellation near `nz = -1`. On both `.venv 3.14.6` and `PythonSlicer 3.9.10`, `-k subdivided_axis_overhangs` passes with 90° shelf mean `5.121227115289461°` (origin) vs `5.121227115289778°` (SE(3) 1000 mm), `Δ = 3.17e-13° < 1e-10°`.
- **R3 P2-2 (CLOSED):** `_EmHeightIndex` (`O(log N + K)` active-face segment tree) + `_em_simple_bore_slab` verified slab reuse cut single-call origin runtime on the 2,304-face irregular-height cup (`seed 118, ±0.01 mm`) from `1.418 s → 0.356 s` (`.venv`) and `3.050 s → 0.839 s` (`PythonSlicer`), matching the regular 2,304-face cup (`0.368 s` / `0.875 s`; 480-face regular `0.092 s` / `0.237 s`; 480-face 85° knife `0.137 s` / `0.345 s`; 2,304-face irregular + folded cameo exact fallback `0.947 s` / `2.160 s`). Complexity docstrings match actual behavior.
- **Controls retained:** Skinny near-edge interior seed (`α = 2e-4`) and two-ring scalloped centroid splits (`stagger_mid ∈ {0, 0.25, 0.5}`) pass (`0°`) at origin & SE(3). Knife edges `80°, 81°, 82°, 85°, 88°, 89°, 89.5°` (`dr ∈ {0.08, 1.0}` mm unsplit + centroid-split, and scalloped `0.08` mm) and narrow C-slots (`0.5°..10°`, `> 59°`) all `FAIL` strictly monotonically.

## Hygiene, Merge-Tree, Gates & Suites

- `HEAD == team/V2-118 == 1be94af567c4d34a41478b3e0ec2ce6a3a765dc5`; `0` edits in `tests/contracts/`; `git diff --check` clean; `git merge-tree --write-tree main HEAD` clean (`584ef32d2aa9bda8051c7ff0e230a8ee812d4389`), including merged `tooth_seg_step.py` verified in memory on both runtimes without checkout/merge.
- Python 3.9 AST (4 scoped files), `check_portability.py ivn slicer scripts` (0 violations), `check_windows_readiness.py ivn slicer scripts` (268 files, 0 findings), and `check_wp_gate.py --wp V2-118 --base main` (`OK`) passed in both `.venv` and `PythonSlicer`.
- Targeted pytest (`test_v2_118_crown_margin_astra_hotfix.py` + `test_v2_100_crown_emergence_profile_and_margin_fit_qc.py`, `IMPLANTVN_DEMO_BUNDLE_DIR`, UTF-8 locale, worktree imports verified): `.venv 3.14.6` (`-n 1`) **110 passed, 0 failed, 0 skipped** (`66.52 s`); headless `PythonSlicer 3.9.10` **110 passed, 0 failed, 0 skipped** (`160.12 s`).

**Verification tier:** Synthetic geometry + headless `.venv` / `PythonSlicer` module smoke on local `real_lower` and `real_upper` demo bundles (`ESTIMATED`, `draft_ai`, `requires_doctor_confirmation=True`). No Slicer GUI widget run, no Windows workstation run, and no clinical validation.
