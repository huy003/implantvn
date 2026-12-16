VERDICT: FAIL

# AUDIT-V253R2 · Wave 6 · V2-53 · Independent Re-Audit (`086ea35..b33702a`)

**Summary:** **0 P0, 1 new P1 (`P3-R2`), 0 open P2s** (all 3 items from `AUDIT_V253R.md` — prior P1 `P3-R` and both P2s — are **CLOSED**, but `b33702a` introduced a new P1 `SE(3)` drain-hole teleport regression at `ivn/print_model.py:516-521` that reproduces on **`real_lower` itself at `wall_mm=1.6`**).
**Environment:** Worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V253R2`, branch `team/AUDIT-V253R2` (`b33702a`). Both `PythonSlicer` 3.9.10 (`vtkFlyingEdges3D`) and `.venv` 3.14.6 (`marching_tets`) verified `ivn.__file__ == .../AUDIT-V253R2/ivn/__init__.py` via `resource_guard.py`.

## 1. New P1 Regression (`P3-R2`) · World-LPS Drain Tie-Breaker Breaks `SE(3)` on Real & Asymmetric Dental Arches

**Root cause (`ivn/print_model.py:516-521`):** When `pts = np.argwhere(clearance >= c_max - 1e-6)` spans disconnected lobes whose centroid falls outside the cavity (`c_center < c_max - 0.5` or `inner >= 0`, e.g., left/right posterior molar pads straddling the tongue space of a horseshoe dental arch) and `len(near) >= 2` (always true for any 2-pixel discrete EDT tie across two pads), lines 517-518 transform `near_local` back into **world LPS** (`near_rel = frames.apply(frame, near_local) - frame[:3, 3]`) and pass it to `_pick_canonical_direction(near_rel)` against fixed world `_CANONICAL_LPS_BASIS`. Even when `_frame` is **100% `SO(3)`-equivariant** (`max x_deg <= 7.1e-13°`, `max z_deg <= 7.5e-13°`), rotating the arch in `SE(3)` rotates `near_rel` relative to `_CANONICAL_LPS_BASIS` and teleports the drain hole from one molar pad to the opposite molar pad.

**Independent Repro (`PythonSlicer` 3.9.10, `vtkFlyingEdges3D`, 5 `SE(3)` poses `263, 301, 419, 577, 811`, `t=(1000,-1000,1000)` mm):**

| Case | `pts / near` | Flips | `max x_deg / z_deg` | `drain_shift_mm` | `surf_HD_mm` (`vtkHD`) |
|---|---|---:|---:|---:|---:|
| **`real_lower` `draft_print_model(v,f,1.6)`** | `2 / 2` (`[[22,59],[118,75]]`) | **3/5** (`301,419,811`) | `7.08e-13 / 7.51e-13` | **48.662100** | **1.613506** |
| Strictly asym horseshoe (`az=1.5,ar=0.8,dw=-0.05`, `mir_asym=1.692 mm`, hollow) | `2 / 2` | **3/5** | `1.70e-13 / 1.36e-13` | **25.0000** | **1.267792** (`1.267792`) |
| Same strictly asym horseshoe (`draft`, `sm=1,dec=0.05`) | `2 / 2` | **3/5** | `1.70e-13 / 1.36e-13` | **25.0000** | **1.274484** (`1.274484`) |
| Mirror `D1` horseshoe (`hollow` / `draft`) | `2 / 2` | **3/5** | `1.63e-13 / 9.46e-14` | **25.0000** | **1.328495 / 1.329207** (`1.329208`) |

- On `real_lower` at `wall_mm=1.6`: `F=130356`, `wall=1.536325`, `SI=0`, `Euler=2`, `c_max=sqrt(125)=11.1803`; `seed=263,577` pick `(118,75)` (`HD=0.005180 / 0.004639 mm`), while `seed=301,419,811` flip to `(22,59)` (`drain_shift=48.662100 mm`, `HD=1.613506 mm` — `>16x` the `0.1 mm` budget). `real_lower` at `wall_mm=1.5` escaped only because `pts=3` (`[[22,59],[118,75],[118,76]]`) yielded `len(near)=1`; `wall_mm=2.2` also hits `enters_else=True, len(near)=2` (`[[117,71],[118,76]]`, 2.5 mm span).
- **Required Fix:** Break ties in **canonical local coordinates** (e.g., `_pick_canonical_direction(near_local - near_local.mean(axis=0))` — non-zero whenever `len(near)>=2` — or lexicographic on `near_local`) instead of transforming `near_local` back to world LPS via `frames.apply(frame, near_local) - frame[:3, 3]`. Because `_frame` is already permutation-invariant, local tie-breaking preserves `0/32` permutation invariance while restoring `0 mm` drain shift / `SE(3)` equivariance for all arches with an `SO(3)`-unique `_frame`. Add regression tests on both a bimodal asymmetric horseshoe and `real_lower` (`wall_mm=1.6`) under `SE(3)`.

## 2. Verification of Closed `AUDIT_V253R` Findings

- **Prior P1 (`P3-R` symmetric counterexamples & X-axis permutation invariance) — CLOSED:**
  - `saddle 11x11` hollow (`1.2, 6`) `VF2531`: `x_deg=2.78e-15°`, `HD=3.08e-15 mm` (`PythonSlicer` & `.venv`). `saddle 11x11` draft (`1.5`) `V / F / VF 2531`: `HD=0 / 2.66e-15 / 3.08e-15 mm` (`PythonSlicer`; `0 / 3.08e-15 / 3.08e-15` `.venv`).
  - Duplicate-vertex 5-pose `SE(3)` (`263,301,419,577,811`, `||t||=1000 mm`): `saddle 11x11` `max_drain=4.53e-13 mm`, `max_HD=max_vtkHD=0.043903 mm` (`.venv`: `4.73e-13 mm`, `HD=0.262737 mm`); `flat 15x19` `max_drain=5.21e-13 mm`, `max_HD=max_vtkHD=0.064650 mm` (`.venv`: `8.88e-13 mm`, `HD=0.190339 mm`) — prior `0.70 / 1.49 mm` jumps eliminated.
  - 32 `VF / V / F` perms (`2530..2561`) on `saddle`, `C2`, `C3`, `C4`, `circle`, `C3+1e-4 mm`: **0/32 flips** across all 6 families & modes (`perm_HD <= 4.30e-10 mm`). `C3+1e-4 mm` separates cleanly under `SE(3)` (`max_x=5.35e-08°`, `SE3_HD=0.00000 mm`, `SE3_drain=3.75e-09 mm`).
  - Adversarial checks (`9x9` thick `2.5 mm` box, translated/odd-span saddles `9.5x9.5`, `10.5x13.5`, `12x12`, `offcenter_hole`, `center_hole`): all `max_drain <= 5.0e-13 mm`, `max_HD <= 0.0317 mm`, `SI=0`, `Euler=2`. (Non-blocking note: exact non-rectangular `C3/C5/C6/circle` under `SE(3)` have `0.246-0.565 mm` Cartesian-grid aliasing when X rotates by `120°/72°/60°/7.5°` — inherent without an external reference direction.)
- **Prior P2-1 (`_zero_stokes_up` on closed octahedron) — CLOSED:** `0/32` Z-flips and `0/32` X-flips (`max_z=0.00°`, `max_x=0.00°`) across `VF`, `V`, `F` perms (`2530..2561`) in both `PythonSlicer` and `.venv`.
- **Prior P2-2 (`tooth_isolate.py:284` boundary `1.01` under 10 `SE(3)` poses) — CLOSED:** `10/10` invariant at `sz=(0.20199999, 0.202, 0.20200001)` in `PythonSlicer` (`flying_edges`: `F=284 / 284 / 1692`, `max_apex_diff <= 3.94e-13 mm`) and `.venv` (`marching_tets`: `F=984 / 984 / 6312`, `max_apex_diff <= 4.84e-13 mm`).

## 3. Targeted Tests, Real Cases & Static Gates

- `pytest -q -n 1 tests/test_v2_53_tooth_and_print_model_p1.py` (`.venv`): **`59 passed in 506.17s`**.
- `PythonSlicer scripts/slicer_prosthetic_print_check.py`: **PASS** — `real_lower` `F=130902`, `sampled_min=1.467`, `removed=109`; `real_upper` `F=133228`, `sampled_min=1.464`, `removed=157` (`Euler=2, components=1, hits=0`). 5-pose `SE(3)` at `wall_mm=1.5`: `real_lower` `max_HD=0.005316 mm`, `real_upper` `max_HD=0.000000 mm`.
- `PythonSlicer scripts/bench_v2_22_tooth_isolate.py --real`: **PASS** — `real_lower` R46 `F=27532`, `vol=465.880`, `real_upper` R24 `F=9380`, `vol=482.215` (`flying_edges, Euler=2, hits=0, stencil_match=true, pose_match=true`).
- Static gates: `AST_39_OK` (`ivn/print_model.py`, `ivn/tooth_isolate.py`, `tests/test_v2_53_tooth_and_print_model_p1.py`), `check_portability.py` (`0 violations`), `check_windows_readiness.py` (`256 files, 0 findings`), `check_wp_gate.py --wp V2-53 --base main` (`OK`), `git diff --check 086ea35..b33702a` (clean), `git merge-tree --write-tree main HEAD` (`585f343688456d441393055794a09634e3e4fcfc`, rc=0).
- Scope note: Synthetic + local `real_lower`/`real_upper` via `PythonSlicer`/`.venv` on macOS only; no Qt GUI, Windows, or full 6150-test run. Outputs remain `ESTIMATED`.
