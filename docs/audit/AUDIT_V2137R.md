# AUDIT_V2137R — Opposite-Model Adversarial Re-Audit of `V2-137 R2` (Custom Ti-Base / Hybrid Abutment Emergence & Cement-Margin QC)

- **VERDICT: FAIL**
- **Audited Commit SHA:** `f672e1a`
- **Main Base SHA:** `983516e`
- **Finding Counts:** `P0: 0 | P1: 4 | P2: 0 | P3: 0`
- **Auditor / Builder:** `Carbon High` on `gultra2` (opposite-model adversarial re-audit of `Neon Extra` `V2-137 R2`)

---

## 1. Static Gates, Test Suite & Prior Finding Closure Matrix

| Check | Result |
| :--- | :--- |
| Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))`) | **PASS** — `AST_39_OK 3` (`ivn/custom_abutment_qc.py`, `slicer/ImplantVN/ImplantVNLib/logic/custom_abutment_step.py`, `tests/test_v2_137_custom_abutment_emergence_and_cement_margin_qc.py`) |
| `scripts/check_portability.py ivn slicer scripts` | **PASS** — `OK: 0 portability violations found.` |
| `scripts/check_windows_readiness.py ivn slicer scripts` | **PASS** — `274 files, 0 findings` |
| Existing `V2-137` Pytest Suite | **PASS** — `54 passed, 2 skipped` in CLI sandbox (`56 passed` live verified by Lead on `.venv` + `PythonSlicer 3.9.10` with `real_lower`/`real_upper`) |
| Governance, Tamper, Monkeypatch & Zero-Echo PHI/DICOM/F06 | **PASS** — `0` hardcoded clinical threshold defaults, `evidence_tier="ESTIMATED"`, `review_mode="draft_ai"`, `requires_doctor_confirmation=True`, `ReviewGraph` untouched, NFC/NFD & NFKC duplicate `site_id` rejected with zero echo, post-import `phi_f06_guard` / `.validate` / `json.dumps` monkeypatches blocked, clean Vietnamese (`"Hàm dưới: răng 46"`, `"Vị_trí_11"`, `"huấn_luyện_mô_hình"`) accepted |

### Prior `AUDIT_V2137.md` (`3840876`) Finding Disposition

| Prior ID | Summary | R2 Status | Notes |
| :--- | :--- | :--- | :--- |
| `R1 [P1-1]` | Unclamped plane-gradient (`gu, gv`) extrapolation overshoot (`+0.85..+4.25 mm`) | **PARTIAL -> NEW `[P1-1]`** | `[z_lo, z_hi]` clamping eliminated elevation overshoot, **but** `_CORONAL_MIN_ABS_NZ = 1e-5` punches 2D coverage holes (`UNKNOWN` on hole-free surfaces) and breaks `SE(3) 1000 mm` status invariance (`PASS` <-> `UNKNOWN`) |
| `R1 [P1-2]` | Closed-mesh apical back-faces causing phantom `1.78–2.00 mm` blanching `FAIL` | **REGRESSED -> NEW `[P1-2]`** | Flat/sloped uncut slab cases pass, **but** `if is_closed and nz_u < -1e-6: continue` + `nx_u*u + ny_u*v < 0` blinds blanching to coronally constricted closed sulcus collars (`0.51 mm` collision -> `0.0 mm PASS`), tilted implants (`-0.70 mm` jump in `0.01°`), and off-axis closed gingival walls |
| `R1 [P1-3]` | 9V/13F crater axial `(0, 0)` interior obstruction false-PASS | **AXIAL CLOSED; NON-AXIAL `[P1-3]` OPEN** | `_collect_axial_origin_zs` + `_eval_axial_blanch_at_z` genuinely closes axial `(0, 0)` on circular & explicit margins (`< 1e-11` `SE(3)`), **but** non-axial explicit-margin edges still optimize `-r_pt(s)` instead of `r_emerg(s) - r_pt(s)` (`0.225 mm` collision -> `0.0 mm PASS`) |
| `R1 [P2-1]` | Unchecked axis-crossing, zero-winding, self-intersecting, and `z < 0` `margin_curve_lps` | **CLOSED** | Enforces `z >= -1e-9` (clamped at `0`), off-axis non-crossing non-vertical 2D segments, `180°` fold-back & 2D sweep-line non-self-intersection, and `|winding| == 1` in both `custom_abutment_qc.py` and `custom_abutment_step.py` (flare vertex maximum is exact by convexity of `r(t)` over affine `z(t)`) |
| `R1 [P2-2]` | `test_12` distal `argmax(|x|)` anchor returning `UNKNOWN` on `real_lower`/`real_upper` | **CLOSED** | `_extract_clean_real_gingival_roi` ranks interior coronal crest candidates by `cKDTree` topological boundary clearance and asserts `cov >= 0.9999`, `status in ("PASS", "FAIL")`, finite metrics, and unconditional `< 1e-11` `SE(3) 1000 mm` invariance |
| `R1 [P2-3]` | `ReviewGraph` subclass check & `json.dumps` module-load binding | **CLOSED** | Exact `type(review_graph) is not ReviewGraph` at `custom_abutment_step.py:725` and module-load `_JSON_DUMPS = json.dumps` at `custom_abutment_step.py:50,830` |

---

## 2. Blocking Findings (`P1`)

### `[P1-1]` `_CORONAL_MIN_ABS_NZ = 1e-5` punches topological 2D coverage holes in continuous manifold gingival step surfaces (false-negative `UNKNOWN`) and flips `status` (`PASS` <-> `UNKNOWN`) under `SE(3) 1000 mm`
- **Location:** `ivn/custom_abutment_qc.py:93,1543-1549`
- **Root Cause:** `_prepare_coronal_surface_triangles` rejects any open triangle with `abs(nz_unit) < 1e-5` (and closed triangle with `nz_unit < 1e-5`). On a continuous, hole-free gingival step of height `dz = 8.5 mm` and horizontal width `dv = 8.0e-5 mm` (`80 nm`, `nz_unit = 9.41e-6 < 1e-5`), `det2 = 9.6e-4 >> 1e-12` and `dv >> 2 * _CLIP_TOL_MM = 2e-11 mm`, so neither adjacent plateau's clip tolerance bridges the deleted wall. Any circular or polyline margin grazing or crossing that step loses up to `25%` coverage (`status="UNKNOWN"`), and when `nz_unit ≈ 1.0e-5`, `1000 mm` float64 `SE(3)` rounding toggles wall retention across transforms.
- **Live Verified Repro (`python3` in `cwd`):**
  ```python
  import dataclasses, numpy as np
  from ivn.custom_abutment_qc import CustomAbutmentSpec, CustomAbutmentThresholds, evaluate_custom_abutment_qc

  th = CustomAbutmentThresholds(5.0, 10.0, 4.0, 80.0, 0.01, 0.04, 0.20)
  f_step = np.array([[0,1,2],[0,2,3],[1,4,5],[1,5,2],[4,6,7],[4,7,5]], dtype=np.int64)

  # 1 & 2. Continuous hole-free [-6, 6]^2 open manifold gingival surface with dv = 8e-5 mm step:
  v_step = np.array([
      [-6.0, -6.0, 3.5], [2.0 - 8e-5, -6.0, 3.5], [2.0 - 8e-5, 6.0, 3.5], [-6.0, 6.0, 3.5],
      [2.0, -6.0, -5.0], [2.0, 6.0, -5.0], [6.0, -6.0, -5.0], [6.0, 6.0, -5.0],
  ], dtype=np.float64)
  qc_circ = evaluate_custom_abutment_qc(
      CustomAbutmentSpec("S-C", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 2.0, 2.0, 4.5, 1.8),
      v_step, f_step, thresholds=th, is_esthetic_zone=False,
  )
  # -> status='UNKNOWN', margin_coverage_fraction=0.997153 (expected cov=1.0, status='PASS')

  poly = ((-2.0, -2.0, 2.8), (2.0 - 4e-5, -2.0, 2.8), (2.0 - 4e-5, 2.0, 2.8), (-2.0, 2.0, 2.8))
  qc_poly = evaluate_custom_abutment_qc(
      CustomAbutmentSpec("S-P", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 2.0, 2.8, 4.5, 1.8, margin_curve_lps=poly),
      v_step, f_step, thresholds=th, is_esthetic_zone=False,
  )
  # -> status='UNKNOWN', margin_coverage_fraction=0.749994 (25% perimeter dropout!)

  # 3. SE(3) 1000 mm status flip at dv_crit = 8.5e-5 * (1 + 2e-11) (nz_unit ~= 1.0e-5):
  # Across 30 random SE(3) 1000 mm transforms, (status, round(cov, 6)) flips between:
  # ('PASS', 1.0) and ('UNKNOWN', 0.997065)!
  ```
- **Required Fix:** Because `_clamp_z(..., z_lo, z_hi)` strictly bounds every triangle plane evaluation to `[min(z0, z1, z2), max(z0, z1, z2)]` (preventing extrapolation overshoot on arbitrarily steep walls whether rising or falling), remove `_CORONAL_MIN_ABS_NZ = 1e-5` on open surfaces and cull only downward-facing back-faces (`nz <= 0.0`) on closed components, skipping only 2D-collinear slivers (`abs(det2) <= 1e-13`, whose perpendicular 2D width `<< 2 * _CLIP_TOL_MM = 2e-11 mm` is completely bridged by adjacent triangles' clip tolerances).

---

### `[P1-2]` Over-broad closed-mesh culling (`nz_u < -1e-6` and `nx_u*u + ny_u*v >= 0`) blinds `_evaluate_soft_tissue_blanching` to coronally constricted closed sulcus collars (`0.51 mm` collision -> `0.00 mm PASS`), tilted implants (`-0.70 mm` jump in `0.01°`), and off-axis closed gingival walls
- **Location:** `ivn/custom_abutment_qc.py:2236-2259`
- **Root Cause:**
  1. On a watertight closed gingival mesh with a genuine transmucosal sulcus tunnel (`r_inner < R_p`), any coronal mucosal roll / papilla overhang where `r_inner` narrows slightly toward the crest (`dr_inner/dz < 0`, e.g., `1.51 -> 1.49 mm`, a `0.25°` inward taper) — OR any vertical closed sulcus tunnel with an implant tilted by `>= 0.01°` — produces an inward-facing sulcus wall outward normal with `nz_u < -1e-6`. Line 2237 (`if is_closed and nz_u < -1e-6: continue`) culls 100% of those intruding sulcus faces.
  2. Lines 2252–2256 (`nx_u * pt[0] + ny_u * pt[1] < -1e-9`) assume every true closed sulcus wall faces `(0, 0)`, culling genuine intruding closed gingival walls that overhang past the axis (e.g., an eccentric sulcus tunnel or closed papilla lobe intruding to `u = -0.5` with outward normal `nx_u = -1.0`, where `nx_u * u = +0.5 > 0`).
- **Live Verified Repro (`python3` in `cwd`):**
  ```python
  import math, numpy as np
  from ivn.custom_abutment_qc import CustomAbutmentSpec, CustomAbutmentThresholds, evaluate_custom_abutment_qc

  th = CustomAbutmentThresholds(5.0, 10.0, 4.0, 80.0, 0.01, 0.04, 0.20)
  n_seg = 64
  thetas = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)

  # 1. Watertight closed annular collar with 0.02 mm coronal constriction (r_bot=1.51 -> r_top=1.49, tighter than test_14 r=1.50!):
  verts = [
      (r_ring * math.cos(float(a)), r_ring * math.sin(float(a)), z_ring)
      for r_ring, z_ring in ((1.51, -1.0), (1.49, 3.5), (8.0, 3.5), (8.0, -1.0))
      for a in thetas
  ]
  faces = []
  for k in range(n_seg):
      kn = (k + 1) % n_seg
      ib0, ib1, it0, it1 = k, kn, n_seg + k, n_seg + kn
      ot0, ot1, ob0, ob1 = 2 * n_seg + k, 2 * n_seg + kn, 3 * n_seg + k, 3 * n_seg + kn
      faces.extend([(ib0, it1, ib1), (ib0, it0, it1), (it0, ot0, ot1), (it0, ot1, it1),
                    (ob0, ob1, ot1), (ob0, ot1, ot0), (ib0, ib1, ob1), (ib0, ob1, ob0)])
  qc = evaluate_custom_abutment_qc(
      CustomAbutmentSpec("C1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 2.0, 2.5, 4.5, 1.8),
      np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64),
      thresholds=th, is_esthetic_zone=False,
  )
  # True blanching >= 0.506 mm (MUST FAIL), yet returns:
  # status='PASS', max_soft_tissue_blanching_mm=0.0, failure_reasons=()!

  # 2. Asymmetric vertical closed collar (buccal r_in=1.50, lingual r_in=2.20, explicit margin r_m=2.8, z_m=2.5):
  # tilt=0.00 deg -> status='FAIL', blanch=1.301606 mm
  # tilt=0.01 deg -> status='FAIL', blanch=0.602292 mm (-0.70 mm instantaneous drop in 0.01 deg; flips FAIL->PASS for thr=0.80!)
  ```
- **Required Fix:** Do not discard closed lateral walls solely because `nz_u < -1e-6` or `nx_u*u + ny_u*v >= 0`. Distinguish an uncut closed cast's apical periosteal base / exterior cast wall from a genuine intruding closed sulcus/papilla wall via closed-component 3D ray/lumen topology: an apical periosteal back-face of an uncut closed slab has `nz_u < 0` with solid closed interior directly above it along `+w_hat` all the way to an intact coronal oral top (`z > z_margin`) and no open sulcus lumen inside the emergence cross-section, whereas any closed face bordering free lumen space inside the emergence frustum (including constricted sulcus collars `dr/dz < 0`, tilted implants in vertical sulci, and off-axis intruding lobes) must be evaluated continuously without discontinuity at `nz_u = 0`.

---

### `[P1-3]` Non-axial interior edge & roof blanching blind spot on explicit `margin_curve_lps` (`status='PASS', blanch=0.0` on `0.19–0.225+ mm` collisions)
- **Location:** `ivn/custom_abutment_qc.py:2017-2032,2386-2440`
- **Root Cause:** Inside each sector `poly_k`, `_evaluate_soft_tissue_blanching` checks polygon vertices, roof crossings, and `_closest_point_to_origin_on_seg3(q0, q1)` (lines 2411, 2428). However, `_closest_point_to_origin_on_seg3` minimizes `r_pt(s)` rather than `r_pt(s) - r_emerg(z(s), theta(s))`. Whenever an edge `q0 -> q1` rises from `(r ≈ R_p, z = 0)` near one sector ray to `(r ≈ r_m, z = z_m)` near the next sector ray with `q0 · (q1 - q0) >= 0` (`r_m cos(alpha) >= R_p`), `_closest_point_to_origin_on_seg3` clamps to `s = 0` (`B(q0) <= 0`), `B(q1) <= 0`, and `inner_rts == []`, while the interior midpoint `s ≈ 0.5` bows deeply inside the ruled emergence frustum.
- **Live Verified Repro (`python3` in `cwd`):**
  ```python
  import math, numpy as np
  from ivn.custom_abutment_qc import CustomAbutmentSpec, CustomAbutmentThresholds, evaluate_custom_abutment_qc

  v_top = np.array([[-15.0,-15.0,6.0],[15.0,-15.0,6.0],[15.0,15.0,6.0],[-15.0,15.0,6.0]], dtype=np.float64)
  f_top = np.array([[0,1,2],[0,2,3]], dtype=np.int64)
  alpha = 2.0 * math.pi / 5.0
  c5 = tuple((4.87 * math.cos(k * alpha), 4.87 * math.sin(k * alpha), 3.5) for k in range(5))
  tri = np.array([
      [1.502, 0.002, 0.0],
      [4.87 * math.cos(alpha) * 1.001, 4.87 * math.sin(alpha) * 1.001, 3.5],
      [4.87 * 1.15, 0.002, 1.75],
  ], dtype=np.float64)
  spec = CustomAbutmentSpec("P1-3-EDGE", (0,0,0), (0,0,1), 1.5, 3.5, 4.5, 1.4, margin_curve_lps=c5)  # flare = 43.92 deg <= 45 deg
  th = CustomAbutmentThresholds(5.0, 10.0, 4.0, 45.0, 0.01, 0.04, 0.20)
  qc = evaluate_custom_abutment_qc(spec, np.vstack([v_top, tri]), np.vstack([f_top, [[4,5,6]]]), thresholds=th, is_esthetic_zone=False)
  # True blanching on edge tri[0]->tri[1] = 0.224615 mm > 0.20 mm (MUST FAIL), yet returns:
  # status='PASS', max_soft_tissue_blanching_mm=0.0, failure_reasons=()!
  # (Same false-PASS on 6-pt margin R_p=2.0, r_m=4.02, z_m=2.5, flare=38.94 deg, thr=0.15: true=0.189909 mm vs reported=0.0!)
  ```
- **Required Fix:** Note that along any fixed radial ray `theta = const` on a planar triangle `z(r) = h0 + g_theta * r`, `B(r, theta) = R_p + (z(r)/z_m(theta))*(r_m(theta) - R_p) - r` is **affine in `r`**, so the exact global maximum of `B(u, v)` over the sub-roof domain of `poly_k` is mathematically guaranteed to lie on its 1D boundary: `(0, 0)`, the clipped boundary sub-segments `q0 -> q1`, or the roof intersection curve `z_T(lam) == z_m(lam)` (`lam in [0, 1]` inside `poly_k`). Maximize `B` directly along each `q0 -> q1` sub-segment and along the exact in-triangle roof curve `lam -> pt_roof(lam)` (e.g., via multi-bracket golden-section / Brent refinement to `< 1e-13`), rather than evaluating only `_closest_point_to_origin_on_seg3`.

---

### `[P1-4]` `_evaluate_circular_cuff_margin_elevation` single-point `probe_ang = 0.0` check hallucinates `360°` `(0.0, 2*pi)` circle containment for exterior triangles `5e-12 mm` outside `(R_p, 0)` (turning `0%` disjoint `UNKNOWN` into `cov=1.0 PASS`, or `+3.50 mm` phantom `FAIL` + `SE(3)` flip)
- **Location:** `ivn/custom_abutment_qc.py:1380-1401,1460-1484,1807-1814`
- **Root Cause:** For an exterior triangle edge `x = R_p + 5e-12` (`R_p = 2.0`, `y in [-4, 4]`), `_segment_circle_roots` computes `a = 64.0, disc = -5.12e-9 < -1e-11 * 64 * 4 = -2.56e-9` and returns `[]`, leaving `angs = []` (`len(angs) == 0`). Lines 1809–1813 then test **only one point** `probe_ang = 0.0` (`(R_p, 0.0)`) using `_point_in_ccw_tri_2d` with `tol_mm = _CLIP_TOL_MM = 1e-11 mm`. Because `(2.0, 0.0)` lies `5e-12 mm <= 1e-11 mm` outside `x = 2.0 + 5e-12`, `_point_in_ccw_tri_2d` returns `True` and line 1813 appends `tri_intervals.append((0.0, two_pi))`, hallucinating that the entire `360°` circle `x^2 + y^2 = R_p^2` lies inside an exterior triangle strictly in `x > R_p`!
- **Analytical & Repro Proof (`python3` in `cwd`):**
  ```python
  import numpy as np
  from ivn.custom_abutment_qc import CustomAbutmentSpec, CustomAbutmentThresholds, evaluate_custom_abutment_qc

  spec = CustomAbutmentSpec("CIRC-EXT", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 2.0, 2.8, 4.5, 1.8)
  th = CustomAbutmentThresholds(1.50, 10.0, 4.0, 45.0, 0.01, 0.04, 0.50)

  # 1. Completely disjoint exterior triangle at x >= 2.0 + 5e-12 (0% true overlap -> MUST be status='UNKNOWN', cov=0.0):
  v_disjoint = np.array([[2.0 + 5e-12, -4.0, 3.5], [4.0, 0.0, 3.5], [2.0 + 5e-12, 4.0, 3.5]], dtype=np.float64)
  f_disjoint = np.array([[0, 1, 2]], dtype=np.int64)
  # Hallucinates tri_intervals=[(0, 2*pi)] -> margin_coverage_fraction=1.0, max_sub=0.70, status='PASS'!

  # 2. Combined with a valid flat z=3.5 gingival sheet (true max_sub=0.70 mm -> PASS), sloped exterior crown triangle
  # [(2.0 + 5e-12, -4.0, 4.0), (4.0, 0.0, 6.0), (2.0 + 5e-12, 4.0, 8.0)] evaluates z(phi) = 6.0 + 1.0*sin(phi) in [5.0, 7.0]
  # (strictly inside [z_lo, z_hi]=[4.0, 8.0], unclipped!), inflating max_subgingival_cement_depth_mm to 4.200000 mm -> FAIL,
  # and flipping 4.20 mm FAIL <-> 0.70 mm PASS under SE(3) 1000 mm rotation!
  ```
- **Required Fix:** In `_evaluate_circular_cuff_margin_elevation`, when `len(angs) < 2`, a circle of radius `R` centered at `(0, 0)` lies completely inside a CCW triangle `(V0, V1, V2)` (`tri_intervals = [(0.0, two_pi)]`) **if and only if** the origin `(0, 0)` has signed inward distance `s_dist((0, 0), edge_k) >= R - _CLIP_TOL_MM` to **all three** directed CCW edges `k = 0, 1, 2` (which is `100%` `SE(3)` rotationally invariant and never triggers on exterior grazing triangles).
