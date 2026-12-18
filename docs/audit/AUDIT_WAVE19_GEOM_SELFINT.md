# Independent Cross-Audit Report — `team/WAVE19-GEOM-SELFINT`

- **Auditor:** Independent Delta Cross-Auditor (Google Gemini 4)
- **Audited Commit SHA:** `757bdd4a` (`757bdd4a680bd0de9202a7780f194915dd18ebe8`)
- **Base Commit SHA:** `main @ e754939a` (`e754939a323d13547b1bac225ada6937000f8ef5`)
- **Worktree:** `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-WAVE19-GEOM-SELFINT`
- **VERDICT: FAIL**
- **Severity Summary:** `P0: 0 | P1: 1 | P2: 0 | P3: 1`

> **Verification Tier Disclaimer:** All checks below were executed on **synthetic analytic geometry and headless unit/regression tests only** (macOS `.venv` Python 3.14.6 + headless `PythonSlicer` 3.9.10). This audit does **NOT** constitute Slicer GUI / real-case (`real_lower`, `real_upper`), Windows workstation, or clinical validation.

---

## 1. Diff Scope & Governance Verification

`git show --stat 757bdd4a` (vs `main @ e754939a`) confirms exactly 4 files modified (`+379 / -19`):
- `ivn/mesh_selfint.py` (`+43 / -14`)
- `ivn/guide_body.py` (`+19 / -3`)
- `ivn/sinus.py` (`+21 / -0`)
- `tests/test_wave19_geom_selfint_and_sinus_bound.py` (`+298 / -0`)

Verified:
- **Zero** `tests/contracts/` edits.
- **Zero** weakening of clinical, F06, PHI, or self-intersection gates.
- `git diff --check main..757bdd4a`: clean (0 whitespace/conflict issues).

---

## 2. Findings

### [P1-1] Unguarded `float64` catastrophic cancellation in `_near_coplanar_shared` causes systematic false negatives on rotated elongated/sliver coplanar overlaps (`ivn/mesh_selfint.py:744-766`)

- **Location:** `ivn/mesh_selfint.py`, `_near_coplanar_shared` (lines 744–766).
- **Root Cause:** Unlike `_tri_tri` (lines 546–553) and `_coplanar_overlap` (lines 691–704) in the same module, `_near_coplanar_shared` computes `n = np.cross(e1, e2)` and `det = np.einsum("ij,ij->i", nn, rel)` **solely in unguarded IEEE-754 `float64`** without a floating-point cancellation error bound or exact rational (`Fraction`) fallback.
  - Under a general 3D rotation (`SO(3)` / `SE(3)`), an elongated triangle of edge length `L` and height `h = L / aspect` has edge components of `O(L)` on all three axes, so evaluating `n` and `det` in `float64` incurs cancellation noise of `O(eps64 * L^3)`.
  - Meanwhile, the first-order input-perturbation sensitivity `sens = (|n|_1 + |e2 × rel|_1 + |rel × e1|_1) * ulp(scale)` scales as `O(L * h * ulp(scale)) = O((L^2 / aspect) * scale * eps64)`.
  - Whenever `aspect` exceeds `~4 * (scale / L)`, `float64` evaluation error in `det` exceeds `_SHARED_COPLANAR_ULPS * sens` (`4.0 * sens`) and silently rejects genuinely coplanar overlapping triangles—even on routine elongated cap triangles (cf. `ivn/mesh_selfint.py:799`: ear-cut flat caps generate elongated slivers).
  - Note: this cancellation flaw pre-existed for `shared >= 1` folds on `main @ e754939a`, was retained in the rewritten `_near_coplanar_shared`, and now also affects the newly added `shared == 0` disjoint-vertex coplanar path.
- **Reproducible Probe Evidence (`L = 10 mm`, `check_patch=True`, exact `Fraction` oracle confirms 100% of misses have `|det_exact| / sens <= 0.20` while `|det_f64| / sens` reaches `4.17–3546.27`):**

| Pose Regime | Aspect Ratio (`L/h`) | Shared-Edge Fold Misses | Shared-Vertex Fold Misses | Disjoint Sliver+Sliver Misses | Disjoint Sliver + Collinear-Tip Normal Tri Misses | Exact-`orient3d` Recovery of Misses |
|---|---|---|---|---|---|---|
| `SO(3)` (`‖T‖=0 mm`) | `10` | `0/50` | — | `0/50` | — | — |
| `SO(3)` (`‖T‖=0 mm`) | `100` (`10×0.1 mm`) | `1/50` (2%) | — | `0/50` | — | — |
| `SO(3)` (`‖T‖=0 mm`) | `500` (`10×0.02 mm`) | `14/50` (28%) | — | `8/50` (16%) | — | — |
| `SO(3)` (`‖T‖=0 mm`) | `1,000` (`10×0.01 mm`) | `24/50` (48%) | — | `11/50` (22%) | — | — |
| `SO(3)` (`‖T‖=0 mm`) | `10,000` | `43/50` (86%) | — | `23/50` (46%) | — | `43/43`, `23/23` (100%) |
| `SO(3)` (`‖T‖=0 mm`) | `100,000` | `39/50` (78%) | `34/50` (68%) | `24/50` (48%) | `29/50` (58%) | `126/126` (100%) |
| `SE(3)` (`‖T‖=100 mm`) | `2,000` | `2/50` (4%) | — | `1/50` (2%) | — | — |
| `SE(3)` (`‖T‖=100 mm`) | `5,000` | `16/50` (32%) | — | `3/50` (6%) | — | — |
| `SE(3)` (`‖T‖=100 mm`) | `10,000` | `29/50` (58%) | — | `14/50` (28%) | — | `43/43` (100%) |
| `SE(3)` (`‖T‖=100 mm`) | `100,000` | `48/50` (96%) | `18/50` (36%) | `12/50` (24%) | `14/50` (28%) | `92/92` (100%) |
| `SE(3)` (`‖T‖=1000 mm`) | `10,000` | `0/50` | — | `2/100` (2%) | `0/100` | — |
| `SE(3)` (`‖T‖=1000 mm`) | `100,000` | `32–34/50` (64–68%) | `20–25/50` (40–50%) | `23/100` (23%) | `10/100` (10%) | `71/71` (100%) |
| `SE(3)` (`‖T‖=1000 mm`) | `1,000,000` | `48/50` (96%) | `27/50` (54%) | `35/100` (35%) | `32/100` (32%) | — |

- **Recommended Fix:** Mirror `_tri_tri`'s filtered exact-arithmetic architecture inside `_near_coplanar_shared`:
  1. Compute the `float64` cancellation bound on `det` (`det_err = 64.0 * eps64 * (um * vm) * wm + 16.0 * tiny64 * np.maximum(wm, 1.0)`) and on `n` (`n_bnd = 16.0 * eps64 * um * vm + 16.0 * tiny64`).
  2. Vectorized fast-reject when `|det| > _SHARED_COPLANAR_ULPS * sens + det_err` (and `n_l1 > n_bnd`); vectorized fast-accept when `|det| + det_err <= _SHARED_COPLANAR_ULPS * sens` (and `n_l1 > n_bnd`).
  3. For the narrow uncertain band (plus `n_l1 <= n_bnd`), evaluate exact `Fraction` `orient3d` and exact `sens` (or `|det_exact| <= _SHARED_COPLANAR_ULPS * sens_exact`), keeping `0` false positives and `0` misses across all aspect ratios and poses.

### [P3-1] Minor defensive validation gap on hand-built `ResidualBoneHeightResult` in `implant_sinus_protrusion_mm` (`ivn/sinus.py:1984-2015`)

- **Location:** `ivn/sinus.py:2000-2015`.
- **Observation:** `elif rbh_result.rbh_lower_bound_mm is not None:` does not validate `rbh_result.rbh_lower_bound_mm` with `_validate_finite_float` (a hand-built `NaN`/`inf` would silently enter the branch rather than raising `SinusError`), and a contradictory hand-built result with `rbh_lower_bound_mm=None` and `provenance={"rbh_status": "CERTIFIED"}` bypasses both `if is_uncertified` and `elif`, falling back to the display floor. Low priority (cannot occur from `residual_bone_height()` outputs), easy to harden alongside P1-1.

---

## 3. Passing Probes & Verified Components

All remaining checklist items **PASSED 100%**:

1. **P1-1 (`ivn/mesh_selfint.py`) regular & manifold geometry:**
   - Disjoint-vertex coplanar overlap (area `4.5 mm²`): `0/1` identity, `0/200` `SE(3)` (`‖T‖=1000 mm`), `0/100` `SO(3)` misses.
   - Vertical-wall & random `SE(3)` (`‖T‖=1000 mm`) disjoint coplanar consistency with `_brush_intersection_count`: `0/200` random, `0/200` near-vertical, `0/1500` vertical-wall misses.
   - Closed-manifold 2-box face-contact (45° rotated box on top face, 100 `SE(3)` poses at `‖T‖=1000 mm`): `0/100` misses for BOTH `self_intersections(..., check_patch=True)` and `ivn.mesh_ops._brush_intersection_count`.
   - Tiny-in-big disjoint coplanar triangles (`0.1 mm` down to `1e-4 mm` inside `10 mm` triangle, 100 `SE(3)` poses at `‖T‖=1000 mm` each): `0/100` misses across all sizes.
   - Zero false positives: parallel sheets `1e-3 mm` apart (`0/50` `SE(3)` poses at `‖T‖=1000 mm`), clean closed convex icosphere (`1280` faces, `0/20` `SE(3)` poses at `‖T‖=1000 mm`).
2. **P2-1 (`ivn/guide_body.py` `_iso_self_intersection_count`):**
   - Catches disjoint coplanar double sheet (`1`) and 2-box face contact (`10`) on float32-rounded STL coordinates.
   - Zero false positives on clean flat 8×8 neighbor grid (`0` identity, `0/20` random `SE(3)` poses after float32 rounding) and clean 1280-face icosphere (`0`).
3. **P2-1 (`ivn/sinus.py` `implant_sinus_protrusion_mm`):**
   - Certified path uses conservative `min(t_floor_display, t_floor_lb)` (verified for `L ∈ {9.6, 9.8, 10.2}`, subcrestal shift `+0.5 mm`, and when `lb_point` exceeds `display_floor`).
   - Fails closed to `None` when `sinus_floor_lower_bound_point_lps is None` (verified for both `L=5.0` and `L=10.5`).
   - `SE(3)` invariance at `‖T‖=1000 mm` over 100 random poses: `max_abs_err = 6.506e-14 mm`.

---

## 4. Dual-Runtime Test & Static Gate Outputs

| Gate | Command / Runtime | Result |
|---|---|---|
| Python 3.9 AST | `ast.parse(..., feature_version=(3, 9))` on 4 changed files | `PY39_AST_OK: 4/4` |
| Portability | `scripts/check_portability.py` | `OK: 0 portability violations found.` |
| Windows Readiness | `scripts/check_windows_readiness.py` | `Windows readiness: 342 files, 0 findings (advisory)` |
| Git Diff Hygiene | `git diff --check main..757bdd4a` | Clean (exit 0, empty output) |
| `.venv` Py 3.14.6 | `pytest -q -n 2 tests/test_wave19_geom_selfint_and_sinus_bound.py tests/test_v2_126*.py tests/test_audit_v208.py tests/test_v2_56*.py` (`ivn` verified in worktree) | `251 passed in 24.17s` |
| Headless `PythonSlicer` 3.9.10 | `PythonSlicer -m pytest -q -o addopts="" tests/test_wave19_geom_selfint_and_sinus_bound.py tests/test_v2_126*.py` (`ivn` verified in worktree) | `57 passed in 8.75s` |
