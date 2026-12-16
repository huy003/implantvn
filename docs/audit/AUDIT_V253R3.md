VERDICT: PASS

# AUDIT-V253R3 · Wave 6 · V2-53 · Independent Surgical Re-Audit (`3d8e658..c5c5343`)

**Summary:** **0 P0, 0 P1, 0 P2.** The surgical 2-line fix in `c5c5343` (`ivn/print_model.py:182,517`) completely closes `P3-R2` from `AUDIT-V253R2` with zero regressions.
**Environment:** Worktree `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V253R3`, branch `team/AUDIT-V253R3` (`c5c5343`). Both `PythonSlicer` 3.9.10 (`vtkFlyingEdges3D`) and `.venv` 3.14.6 (`marching_tets`) confirmed `ivn.__file__ == .../AUDIT-V253R3/ivn/__init__.py` via `resource_guard.py`.

## 1. Diff & Code Review (`git diff 3d8e658..c5c5343`)

- Scope limited strictly to `ivn/print_model.py` (`+2/-2`), `tests/test_v2_53_tooth_and_print_model_p1.py` (`+71`), and `outputs/agent_mailbox/to_claude/V2-53_DONE.md`. `git diff --check` clean; zero touches to `G1-G3`, `config/`, or `tests/contracts/`.
- `ivn/print_model.py:517`: `near_rel = near_local - near_local.mean(axis=0)` breaks ties solely in canonical local frame coordinates (removing the world-LPS `frames.apply(frame, near_local) - frame[:3, 3]` transform). Because `len(near) >= 2` consists of distinct grid points on a circle of radius `sqrt(d2.min()) > 0`, every vector in `near_rel` is strictly non-zero and distinct in XY, where `_CANONICAL_LPS_BASIS[:2, :2]` has full rank (`det = -1.236068 != 0`), guaranteeing a unique deterministic pick with zero vertex/face-index bias and exact `SE(3)` invariance whenever `_frame` is `SO(3)`-equivariant.
- `ivn/print_model.py:182`: `cands = cands / np.maximum(np.linalg.norm(cands, axis=1, keepdims=True), 1e-12)` guards against zero-norm candidates (independently verified finite unit output on `[[0,0,0],[1,0,0]]`).

## 2. Independent Verification of `P3-R2` Closure (`PythonSlicer` 3.9.10, `vtkFlyingEdges3D`)

All cases checked across 5 `SE(3)` poses (`seeds 263, 301, 419, 577, 811`, `t=(1000,-1000,1000)` mm) and `V+F` permutation (`seed 2531`); every output verified `Euler=2`, `components=1`, `SI=0`:

| Case | `pts / near` (`branch`) | `ijs` across 5 `SE(3)` | `max x / z (deg)` | `max_drain (mm)` | `max_HD (mm)` | `perm_HD (mm)` |
|---|---|---|---:|---:|---:|---:|
| **`real_lower` `wall=1.6`** (`F=130356`, `min=1.536325`) | `2 / 2` (`local_canonical`) | `[(118.0, 75.0)]` (5/5) | `7.08e-13 / 7.51e-13` | **`5.75e-13`** | **`0.005316`** | `1.10e-13` |
| **`real_lower` `wall=1.5`** (`F=130902`, `min=1.467354`) | `3 / 1` (`fallback_single`) | `[(118.0, 75.0)]` (5/5) | `7.08e-13 / 7.51e-13` | **`5.75e-13`** | **`0.005316`** | — |
| **`real_lower` `wall=2.2`** (`F=124138`, `min=2.110417`) | `2 / 2` (`local_canonical`) | `[(118.0, 76.0)]` (5/5) | `7.08e-13 / 7.51e-13` | **`7.50e-13`** | **`0.005316`** | — |
| `D1_mirror_hollow` (`F=30544`, `min=1.4843`) | `2 / 2` (`local_canonical`) | `[(64.0, 50.0)]` (5/5) | `1.63e-13 / 9.46e-14` | **`5.46e-13`** | **`0.000000`** | `7.95e-15` |
| `D1_mirror_draft` (`F=29016`, `min=1.4403`) | `2 / 2` (`local_canonical`) | `[(64.0, 50.0)]` (5/5) | `1.63e-13 / 9.46e-14` | **`5.46e-13`** | **`0.000000`** | `7.99e-15` |
| `STRICT_ASYM_hollow` (`F=31688`, `min=1.4791`) | `2 / 2` (`local_canonical`) | `[(64.0, 20.0)]` (5/5) | `1.70e-13 / 1.36e-13` | **`3.57e-13`** | **`0.000000`** | `1.79e-14` |
| `STRICT_ASYM_draft` (`F=30104`, `min=1.4484`) | `2 / 2` (`local_canonical`) | `[(64.0, 20.0)]` (5/5) | `1.70e-13 / 1.36e-13` | **`3.57e-13`** | **`0.000000`** | `1.80e-14` |

- Prior `AUDIT-V253R2` failures (`real_lower` `wall=1.6`: `48.662100 mm` drain shift / `1.613506 mm` HD; bimodal horseshoes: `25.0000 mm` drain shift / `1.27-1.33 mm` HD) are completely eliminated.
- Symmetric `C2` dumbbell (`pts=2, near=2`, `local_canonical`) across 4 `V+F` permutations (`2530..2533`): `max_drain=9.93e-17 mm`, `max_HD=0.00e+00 mm`.

## 3. Targeted Tests & Static Gates

- `pytest -q -n 1 tests/test_v2_53_tooth_and_print_model_p1.py -k "p3r2 or se3 or drain"` (`.venv`): **`21 passed in 688.06s`**.
- `AST_39_OK`: `ivn/print_model.py`, `tests/test_v2_53_tooth_and_print_model_p1.py`.
- `scripts/check_portability.py`: `OK: 0 portability violations found.`
- `scripts/check_windows_readiness.py ivn slicer scripts`: `Windows readiness: 256 files, 0 findings (advisory)`
- `scripts/check_wp_gate.py --repo "$PWD" --wp V2-53 --base main`: `OK: WP V2-53 passed anti-shortcut & anti-overfit gate.`
- `git merge-tree --write-tree main HEAD`: `fdebaceff984e515fc12fe2eb9e7f80ed9cac685` (rc=0, clean merge).
- Scope note: Verified on macOS via `PythonSlicer` 3.9.10 & `.venv` 3.14.6 (no Qt GUI, Windows, or full 6150-test run); outputs remain `ESTIMATED`.
