# Independent Adversarial Clinical Audit — `V2-156` (`AUDIT-V2156`)

- **VERDICT: FAIL**
- **Audited Commit SHA:** `70a27b41` (`team/AUDIT-V2156`, auditing `V2-156` Surgical Guide STL Print-Export Package Integrity, Embossed Tag Legibility & Sleeve-BOM Manifest QC)
- **Main Base SHA:** `f3cdd988`
- **Finding Counts:** `P0: 4 | P1: 4 | P2: 3 | P3: 1`
- **Auditor:** Independent Adversarial Clinical Auditor (`Neon Extra`)

---

## Executive Summary

`V2-156` **FAILS** clinical/adversarial audit with **4 `P0`** and **4 `P1`** blocking findings (plus 3 `P2` and 1 `P3` non-blocking findings).

While input-type hardening (`EvilDict`, `EvilStr`, `EvilTuple`, `EvilFloat`, `EvilInt`, `bool`/`np.bool_`, `>u8`/`<u8`, `10**400`, `NaN`/`Inf`, dataclass subclasses, `@property` shadowing), zero-echo PHI/DICOM/F06/homoglyph guards (including clean Vietnamese `"Hàm dưới: răng 46"`), `ReviewGraph` immutability, zero hardcoded clinical defaults, permutation invariance, zero legacy ortho branding, and all static gates (`check_portability.py`, `check_windows_readiness.py`, Python 3.9 AST) are solid, the **core coaxial sleeve-bore verifier, 2D polygon distance predicate, multi-shell topology/float32 gate, and tamper/monkeypatch hardening have severe clinical-safety and numerical defects**:

1. **Clinically obstructed or non-existent sleeve bores silently return `PASS`:**
   - Completely sealed blind-hole floors (`z <= 0`) / double-sealed chambers (`z <= 0` + `z >= L`) return **`PASS`** (`P0-1`).
   - 99.96%-blocking annular diaphragms inside the uninspected `[0, 0.10L)` / `(0.90L, L]` end zones return **`PASS`** (`P0-1`).
   - A `1.8 mm` diameter solid oblique rod piercing straight through the `r = 2.5 mm` sleeve bore returns **`PASS`** because `cand_fids` filters only on vertex distance (`P0-2`).
   - A single one-sided flat wall (360° open air, zero enclosure!) returns **`PASS`** due to a `% (2*pi)` wrap-around bug; a 185° half-collar, three 6° pillars (95% missing), and a `0.1 mm` paper-thin washer (`sleeve_height_mm = 6.0` ignored!) all return **`PASS`** (`P0-4`).
2. **Valid unobstructed guides falsely fail and flip `PASS ↔ FAIL` under rigid rotation & `SE(3) 1000 mm`:**
   - `_origin_dist_to_convex_poly_2d` falsely returns `r_min = 0.0` for any completely external vertical radial flange (`r in [5.5, 18.0]`), causing **`11/36` pure Z-rotation `PASS → FAIL` flips** and **`8/8` `SE(3) 1000 mm` status flips** (`P0-3`).
3. **Topology, float32 quantization, extreme-axis crash, and tamper/monkeypatch gaps (`P1-1`..`P1-4`):**
   - Nested positive shells (`W = 2`) pass topology and double-count `mesh_volume_mm3` (`+39.8%`); concentric floating thin collars hide oversized guide bores (`P1-1`).
   - Valid `1e-320` / sub-ULP `GuideSleeveBomEntry` axes crash `evaluate_guide_export_package_qc` with an uncaught raw `ValueError` from `TriangleBVH.intersections` (`P1-2`).
   - `json.dumps` and `hashlib.sha256` are not module-load-bound in either `qc.py` or `step.py` (monkeypatching defeats `manifest_sha256` in both); `.validate()` is monkeypatchable in `qc.py`; mutating `qc.max_bore_radius_error_mm` by `<= 1e-12` bypasses both validators silently (`P1-3`).
   - `_check_stl_float32_quantization` misses `<f4`-induced self-intersections (`384` pairs at `z = 1000 mm`) and unwelded STL midpoint cracking (`6.1e-5 mm` open seam), while unreferenced vertices at `1e9` poison `vol32` into false `FAIL` (`P1-4`).

---

## Verification Matrix (Static Gates & Existing Tests)

| Check | Command / Scope | Result |
|---|---|---|
| Non-bundle unit tests | `PYTHONPATH=".:slicer/ImplantVN"` + in-memory `pydicom` stub, `pytest -q -p no:cacheprovider -k "not real_lower and not real_upper" tests/test_v2_156_guide_export_package_and_bom_qc.py` | **PASS** (`31 passed, 2 deselected in 37.64s`) |
| External `real_lower` / `real_upper` tests | Blocked by CLI sandbox (no access outside `cwd` / no `PythonSlicer`) | Not run in sandbox |
| Portability gate | `python3 scripts/check_portability.py ivn slicer scripts` | **PASS** (`OK: 0 portability violations found.`) |
| Windows readiness | `python3 scripts/check_windows_readiness.py ivn slicer scripts` | **PASS** (`276 files, 0 findings (advisory)`) |
| Python 3.9 AST | `ast.parse(..., feature_version=(3, 9))` on `guide_export_package_qc.py`, `guide_export_package_step.py`, `test_v2_156_guide_export_package_and_bom_qc.py` | **PASS** (`AST_39_OK`) |
| Legacy ortho branding | Case-insensitive scan across all 4 `V2-156` files | **PASS** (`0` hits) |
| PHI/DICOM/F06/homoglyph zero-echo + clean VI | 11 adversarial payloads + `"Hàm dưới: răng 46"` | **PASS** (`0` leaks, `"Hàm dưới: răng 46"` PASS) |
| Permutation & tilted multi-sleeve `SE(3) 1000 mm` | Random vertex/face/winding permutation; 25°-tilted 2-sleeve guide under `SE(3) 1000 mm` | **PASS** (`d_vol=0`, `d_ext=4.26e-14`, `d_err=9.46e-14`) |
| `Evil*` containers, subclasses, `@property`, `ReviewGraph` | `EvilTuple`, `EvilFloat`, `EvilInt`, `EvilStr`, `EvilDict`, subclasses, invalid `review_graph` | **PASS** (all blocked; `ReviewGraph` immutable) |

---

## Blocking Findings (`P0` and `P1`)

### `P0-1` — Blind-Hole Solid Caps Flush at Entry/Exit and 99.96%-Blocking End-Zone Diaphragms Silently `PASS`
- **Locations:**
  - `ivn/guide_export_package_qc.py:1506-1508` (`if np.any((hit_t > 1e-5) & (hit_t < 1.0 - 1e-5)):`)
  - `ivn/guide_export_package_qc.py:1525-1526` (`z_lo = 0.10 * seg_len`, `z_hi = 0.90 * seg_len`)
- **Root Cause:**
  1. The centerline segment intersection check ignores hits at `t <= 1e-5` and `t >= 1.0 - 1e-5`. A watertight blind-hole guide with a **1.0 mm thick solid floor flush at `exit_lps` (`z in [-1.0, 0.0]`)** (or a solid roof at `entry_lps`, or both simultaneously sealing the bore into a closed cavity!) hits the centerline at `t = 1.0` (and/or `t = 0.0`), which is discarded, while winding numbers are only probed in the hollow interior at `frac in (0.25, 0.50, 0.75)`.
  2. The 2D slab clearance check only analyzes triangles inside `[0.10 * seg_len, 0.90 * seg_len]`. The entire top 10% (`[0, 0.60 mm)`) and bottom 10% (`(5.40, 6.00 mm]`) of a 6.0 mm sleeve bore are completely blind to off-centerline obstructions — an annular resin diaphragm spanning `r in [0.05, 2.45]` at `z in [0.05, 0.55]` blocks **99.96%** of the bore cross-section yet misses the single `r = 0` centerline ray and falls outside `[z_lo, z_hi]`.
- **Clinical Impact:** A printed surgical guide with a sealed blind hole or resin membrane sealing the sleeve entrance/exit passes pre-print QC (`status="PASS"`, `bore_open_and_unobstructed=True`), preventing metal sleeve seating or causing the surgical drill to strike solid resin.
- **Deterministic Repro:**
  ```python
  import math, numpy as np
  from ivn.guide_export_package_qc import (
      EmbossedGuideLabelSpec, GuideSleeveBomEntry, GuideExportPackageThresholds,
      evaluate_guide_export_package_qc,
  )

  # Single watertight blind-hole cylinder: 1.0 mm solid floor sealing exit at z=0.0!
  n_theta, r_in, r_out = 64, 2.5, 5.0
  ths = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
  verts = [[r * math.cos(t), r * math.sin(t), z]
           for r, z in ((r_out, -1.0), (r_out, 6.0), (r_in, 0.0), (r_in, 6.0)) for t in ths]
  bc = len(verts); verts.append([0.0, 0.0, -1.0])
  fc = len(verts); verts.append([0.0, 0.0, 0.0])
  o0, o1, i0, i1 = 0, n_theta, 2 * n_theta, 3 * n_theta
  faces = []
  for k in range(n_theta):
      kn = (k + 1) % n_theta
      faces += [[o0+k, o0+kn, o1+kn], [o0+k, o1+kn, o1+k],
                [i0+k, i1+kn, i0+kn], [i0+k, i1+k, i1+kn],
                [o1+k, o1+kn, i1+kn], [o1+k, i1+kn, i1+k],
                [bc, o0+kn, o0+k], [fc, i0+k, i0+kn]]

  qc = evaluate_guide_export_package_qc(
      np.asarray(verts), np.asarray(faces),
      embossed_label=EmbossedGuideLabelSpec("GUIDE-46", 3.5, 0.45, 0.50),
      sleeve_bom=[GuideSleeveBomEntry("FDI-46", "SLV-500", (0, 0, 6.0), (0, 0, 0.0), 2.5, 6.0)],
      thresholds=GuideExportPackageThresholds(100, 50000, 200, 2.5, 0.30, 0.80, 0.35, 0.05, 1),
  )
  # Observed: qc.status == "PASS", qc.per_sleeve[0].bore_open_and_unobstructed == True,
  #           qc.per_sleeve[0].bore_radius_error_mm == 0.0030113594870693206
  assert qc.status == "PASS"
  ```
  *(Likewise, merging a watertight hollow cylinder `z in [0, 6], r in [2.5, 5.0]` with an annular cap `z in [0.05, 0.55], r in [0.05, 2.45]` yields `status="PASS"`, `bore_open_and_unobstructed=True`, `err=0.003011`.)*
- **Remediation:** Extend centerline & multi-ray clearance verification slightly past both ends (`[-eps_ext, seg_len + eps_ext]`) including exact hits at `t = 0` and `t = 1` (plus winding-number probes at `t = 0` and `t = 1` offset outward along `±u_vec`), and inspect full-length axial clearance across the entire `[0, seg_len]` bore (not just `[0.10L, 0.90L]`) to guarantee an unobstructed open through-cylinder of radius `exp_r - tol`.

---

### `P0-2` — Solid Oblique Rods Piercing the Bore Bypass Vertex-Only `cand_fids` Prefilter & Silently `PASS`; Off-Axis Obstacles Misclassified as Open Bore Walls
- **Locations:**
  - `ivn/guide_export_package_qc.py:1535-1538` (`cand_fids = np.flatnonzero(in_slab & (fr.min(axis=1) <= r_capture))`)
  - `ivn/guide_export_package_qc.py:1590-1599, 1615-1617` (`inward_cos > 0.5`, `r_min_val < 0.25 * exp_r`)
- **Root Cause:**
  1. Line 1538 selects candidate triangles solely by whether at least one **original unclipped triangle vertex** has radial distance `<= r_capture`. A long solid oblique rod/strut whose end vertices lie outside `r_capture` (`> 10 mm`) while its shaft passes directly through the sleeve bore (`x in [0.2, 2.0]`, diameter `1.8 mm`, completely inside `r = 2.5 mm`, zero self-intersections with the guide) has **zero** triangles admitted to `cand_fids`. Its shadow only drops a few bore-wall centroids, leaving >270° of wall visible -> returns **`status="PASS"`, `bore_open_and_unobstructed=True`, `bore_radius_error_mm=0.0030 mm`**.
  2. Even when an off-axis solid obstacle inside the bore IS admitted to `cand_fids` (e.g., a `0.8 mm` diameter solid cylinder at `x = 1.2, r = 0.4`, occupying `r in [0.8, 1.6]` inside the `r = 2.5` bore), its axis-facing faces have `inward_cos = +1.0 > 0.5` and are counted as bore-wall samples, and because `r_min = 0.8 >= 0.25 * 2.5 = 0.625`, line 1616 does **not** flag obstruction (`bore_open_and_unobstructed=True`, emitting `SLEEVE_BORE_RADIUS_MISMATCH` instead of `SLEEVE_BORE_MISSING_OR_OBSTRUCTED`, and returning `PASS` under looser radius tolerances).
- **Deterministic Repro:**
  ```python
  import math, numpy as np
  from ivn.guide_export_package_qc import (
      EmbossedGuideLabelSpec, GuideSleeveBomEntry, GuideExportPackageThresholds,
      evaluate_guide_export_package_qc,
  )
  # Watertight hollow guide (r_in=2.5, r_out=5.0, z in [0,6]) + watertight 1.8 mm diam solid oblique rod
  # from (1.1, -12, -57) to (1.1, +12, +63) piercing straight through the bore at x in [0.2, 2.0]:
  # All rod vertices have r >= 12.0 > r_capture = 10.0; rod clears guide walls (max r in slab = 2.09 < 2.5).
  # Observed: status == "PASS", is_watertight_manifold == True, n_self_intersections == 0,
  #           bore_open_and_unobstructed == True, bore_radius_error_mm == 0.0030113594870693206
  ```
- **Remediation:** Never filter slab candidates by unclipped vertex radius; clip/test against the 3D cylinder bounding box (or clip every `in_slab` triangle first / use a BVH AABB overlap query against the sleeve cylinder box `[p_en, p_ex] ± r_capture`) so any triangle whose interior/edge enters the bore cylinder is inspected. Reject any mesh geometry intersecting the open inner clearance cylinder (`r < exp_r - tol`) as `SLEEVE_BORE_MISSING_OR_OBSTRUCTED` rather than relying on the arbitrary `0.25 * exp_r` cutoff.

---

### `P0-3` — `_origin_dist_to_convex_poly_2d` Falsely Returns `r_min = 0.0` on External Radial Walls, Breaking `SE(3) 1000 mm` & Rotation Invariance (`11/36` & `8/8` Status Flips)
- **Locations:**
  - `ivn/guide_export_package_qc.py:1426-1461` (`_origin_dist_to_convex_poly_2d`, specifically lines 1440-1460)
  - `ivn/guide_export_package_qc.py:1563-1565` (`if r_min_t <= 1e-6: return _obstructed()`)
- **Root Cause:**
  For any vertical face lying in a radial plane passing through the sleeve axis — even one **completely outside the guide** (e.g., an external stiffening rib, buccal/lingual flange, or viewing-window wall at `r in [5.5, 18.0]` outside `r_out = 5.0`) — its 2D `(e1, e2)` projection is a degenerate collinear segment along a ray from `(0, 0)`. Every edge cross product `cr = x0*y1 - y0*x1` is floating-point noise `~ 1e-16..1e-15`, leaving `pos` and `neg` not both `True`, so **`if not (pos and neg):` evaluates `True` even when `pos == False and neg == False`!** Then `area2 = sum(x_i*y_{i+1} - y_i*x_{i+1})` (computed uncentered around `(0, 0)`) accumulates `O(r^2 * eps64) ~ 7e-14 > 1e-15` cancellation noise, causing `_origin_dist_to_convex_poly_2d` to falsely return **`r_min = 0.0`**. Because line 1564 executes `if r_min_t <= 1e-6: return _obstructed()` **before** line-of-sight filtering, any valid guide with an external radial plane flips erratically between `PASS` and `FAIL ('SLEEVE_BORE_MISSING_OR_OBSTRUCTED',)` depending purely on floating-point rounding of its orientation/pose.
- **Deterministic Repro:**
  ```python
  import math, numpy as np
  from ivn.guide_export_package_qc import (
      EmbossedGuideLabelSpec, GuideSleeveBomEntry, GuideExportPackageThresholds,
      evaluate_guide_export_package_qc,
  )
  # Valid hollow cylinder (r_in=2.5, r_out=5.0, z in [0,6]) + completely external box at x in [5.5, 18.0], y in [0.0, 2.0], z in [0,6]:
  # Pose 0 (identity): PASS (), bore_open=True
  # Pure 30 deg Z-rotation at SAME origin: FAIL ('SLEEVE_BORE_MISSING_OR_OBSTRUCTED',), bore_open=False
  # Sweep 0..350 deg (step 10 deg): PASS=25/36, FAIL=11/36 (angles 10, 30, 80, 100, 110, 120, 200, 280, 310, 340, 350)
  # Starting from valid 30-deg pose (FAIL) -> 8/8 random SE(3) 1000 mm poses flip to PASS!
  ```
- **Remediation:** In `_origin_dist_to_convex_poly_2d`, (1) compute `area2` centered at `poly_xy[0]` (`(x_i - x0)*(y_{i+1} - y0) - (y_i - y0)*(x_{i+1} - x0)`) and require `abs(area2) > 1e-12 * max(1.0, r_max * r_max)`, (2) require strict consistent orientation (`pos != neg` with scale-aware `cr_tol = 1e-12 * max(1.0, r_max * r_max)` and all `cr` matching the sign of `area2`), NOT `not (pos and neg)` (which fires on `pos=False, neg=False`).

---

### `P0-4` — Wrap-Around Modulo Bug Lets a Single One-Sided Flat Wall `PASS`; Missing Angular & Axial Coverage Lets Half-Collars, 3 Pillars, and `0.1 mm` Washers `PASS`
- **Locations:**
  - `ivn/guide_export_package_qc.py:1603-1613` (`gap = (nxt - wall_thetas[k]) % (2.0 * math.pi)`, `if max_gap_ang >= math.pi - 1e-6:`)
  - `ivn/guide_export_package_qc.py:495, 1464-1635` (`sleeve_height_mm` stored in manifest but never checked against bore geometry)
- **Root Cause:**
  1. **Wrap-around bug (`qc.py:1609`):** For sorted `wall_thetas`, computing the wrap-around interval via `(wall_thetas[0] - wall_thetas[-1]) % (2.0 * math.pi)` yields **`0.0` instead of `2 * pi`** whenever all sampled face centroids share the same azimuth (`wall_thetas[0] == wall_thetas[-1]`). Consequently, a single flat wall on the `+x` side only (**360° open air, 0° cylindrical enclosure!**) yields `max_gap_ang == 0.0 < pi` and returns **`status="PASS"`, `bore_open_and_unobstructed=True`, `bore_radius_error_mm=0.0020 mm`**.
  2. **Grossly weak angular enclosure (`max_gap_ang < pi`):** Accepting any max gap `< 180°` allows a **185° C-shaped half-collar** (175° of sleeve housing missing!) or **three disconnected 6° pillars at `0°/120°/240°`** (95% / 342° of the bore wall missing!) or staggered pads at disjoint Z-levels (where no Z cross-section encloses the sleeve) to return **`status="PASS"`**.
  3. **Unused `sleeve_height_mm` & zero axial coverage check:** `GuideSleeveBomEntry.sleeve_height_mm` is validated on input and serialized to the manifest, yet never checked in `_evaluate_sleeve_bore`. A **0.1 mm tall paper-thin washer** at `z in [2.95, 3.05]` (98.3% of the 6.0 mm sleeve height missing!) returns **`status="PASS"`, `bore_radius_error_mm=0.0030 mm`**.
- **Deterministic Repro (all observed `status == "PASS"`, `bore_open_and_unobstructed == True`):**
  - **One-sided wall (0° enclosure):** 3 stacked closed triangular prisms at `x in [2.5, 18.0]` whose inward faces on `x = 2.5` are isosceles triangles with `y in [-0.1, +0.1]` and apex at `y = 0` (`wall_thetas = [0.0, 0.0, 0.0]`) -> `PASS`, `vol=118.57 mm³`, `n_samp=3`, `err=0.0020 mm`.
  - **185° half-collar:** watertight annular arc `theta in [0°, 185°], r in [2.5, 5.0], z in [0, 6]` -> `PASS`, `err=0.0032 mm`.
  - **Three 6° pillars (95% missing):** 3 non-radial watertight `6°` arcs at `0°, 120°, 240°` (`r in [2.5, 11.0], z in [0, 6]`) -> `PASS`, `err=0.00021 mm`.
  - **0.1 mm washer:** watertight hollow cylinder `z in [2.95, 3.05], r in [2.5, 20.0]` with `sleeve_height_mm = 6.0` -> `PASS`, `err=0.0030 mm`.
- **Remediation:** Compute wrap-around gap explicitly as `(wall_thetas[0] + 2.0 * math.pi) - wall_thetas[-1]` (never `% (2*pi)`). Enforce angular coverage per axial slice (requiring continuous circumferential support — or explicit caller-configured max slot angle if open-slot sleeves are supported — across multiple Z slices spanning `sleeve_height_mm`), and verify `seg_len` / bore-wall axial span matches `sleeve_height_mm`.

---

### `P1-1` — Nested Positive Shells (`W = 2`) Double-Count Volume & Pass Watertight Topology; Detached Concentric Floating Collars Mask Oversized Bores
- **Locations:**
  - `ivn/guide_export_package_qc.py:1252-1281` (per-component positive volume loop without inter-component containment check)
  - `ivn/guide_export_package_qc.py:1574-1599` (radial line-of-sight hides outer bore wall behind detached floating inner tube)
- **Root Cause:**
  1. `_check_closed_manifold_and_volume` checks that each connected component has positive signed volume and zero triangle-triangle intersections, then sums `total_signed_vol = _safe_fsum(comp_vols)`. It never tests whether one positively-oriented shell lies strictly inside another (e.g., via `_winding_number_point` of one representative vertex per component against all other components). An illegal nested positive shell (`r in [3.0, 4.5], z in [1, 5]`) completely enclosed inside the solid guide wall (`r in [2.5, 5.0], z in [0, 6]`) produces `W = 2` double-material interior (which corrupts even-odd SLA slicers into unintended trapped-resin cavities!), yet passes as `is_watertight_manifold=True, n_self_intersections=0, status="PASS"`, and **corrupts `mesh_volume_mm3` from `352.86 mm³` to `493.33 mm³` (+39.8% double-count)**.
  2. A detached floating `0.2 mm` thin concentric hollow tube (`r in [2.5, 2.7], z in [0.5, 5.5]`) inside an oversized guide bore (`r in [4.0, 6.5], z in [0, 6]`) passes as `status="PASS", bore_radius_error_mm=0.0030 mm` because radial line-of-sight stops at the floating shell and ignores the oversized bore wall behind it.
- **Remediation:** For multi-component closed meshes, verify via `_winding_number_point` that no component lies inside another positively-oriented component (failing `MESH_TOPOLOGY_INVALID` if any representative vertex has `wn >= 0.5` w.r.t. another component). Consider rejecting disconnected floating shells or verifying sleeve wall thickness/attachment.

---

### `P1-2` — Uncaught Raw `ValueError` Crash on Valid `1e-320` / Sub-ULP `GuideSleeveBomEntry` Axes
- **Locations:**
  - `ivn/guide_export_package_qc.py:1487-1506` (`p_en = np.array(en_raw) - centroid`, `p_ex = np.array(ex_raw) - centroid`, `bvh.intersections(p_en, p_ex - p_en, mode="segment")`)
- **Root Cause:**
  `GuideSleeveBomEntry` and `sleeve_axis_unit_and_length` explicitly support scale-guarded axes down to `1e-320` (tested in `test_09`). However, `_evaluate_sleeve_bore` subtracts `centroid` from `en_raw` and `ex_raw` separately and passes `p_ex - p_en` to `bvh.intersections(...)`. Whenever `seg_len <= 0.5 * ULP_f64(max(|centroid|))` — e.g., `1e-320` at `centroid_z = 3.0`, or `1e-14` at `centroid_z = 1000.0` — `p_ex - p_en` suffers catastrophic cancellation to exact `[0.0, 0.0, 0.0]`, crashing `evaluate_guide_export_package_qc` with an uncaught raw `ValueError("cần hướng khác 0 và mode line/ray/segment")` from `ivn/mesh_selfint.py:144` instead of using the already-computed `u_vec * seg_len` or failing closed with `GuideExportPackageError` / `_obstructed()`. (Even when `centroid == (0, 0, 0)`, `1e-320` emits a NumPy `RuntimeWarning: overflow encountered in scalar divide` at `ivn/mesh_selfint.py:155`.)
- **Deterministic Repro:**
  ```python
  import numpy as np
  from ivn.guide_export_package_qc import (
      EmbossedGuideLabelSpec, GuideSleeveBomEntry, GuideExportPackageThresholds,
      evaluate_guide_export_package_qc,
  )
  vt = np.array([[5,5,8],[-5,-5,8],[-5,5,-2],[5,-5,-2]], dtype=np.float64) # centroid_z = 3.0
  ft = np.array([[0,1,2],[0,3,1],[1,3,2],[2,3,0]], dtype=np.int64)
  evaluate_guide_export_package_qc(
      vt, ft,
      embossed_label=EmbossedGuideLabelSpec("GUIDE-46", 3.5, 0.45, 0.50),
      sleeve_bom=[GuideSleeveBomEntry("S1", "C1", (0, 0, 0.0), (0, 0, 1e-320), 2.5, 6.0)],
      thresholds=GuideExportPackageThresholds(1, 50000, 200, 2.5, 0.30, 0.80, 0.35, 0.05, 1),
  )
  # Observed: uncaught ValueError: cần hướng khác 0 và mode line/ray/segment
  ```
- **Remediation:** Guard `seg_len` / `d = p_ex - p_en` (or pass `u_vec * seg_len` when finite and `> 1e-12`, otherwise return `_obstructed()` cleanly before calling `bvh.intersections`).

---

### `P1-3` — Monkeypatch Bypasses on `json.dumps`, `hashlib.sha256`, and Core `.validate()`, Plus Silent `max_bore_radius_error_mm` Field Tampering
- **Locations:**
  - `ivn/guide_export_package_qc.py:756-764, 952-980, 1037, 1101, 1655-1671`
  - `slicer/ImplantVN/ImplantVNLib/logic/guide_export_package_step.py:201-209, 469, 537, 581, 611`
- **Root Cause:**
  1. **Unbound `json.dumps` & `hashlib.sha256` (both `qc.py` & `step.py`):** While `ivn.phi_f06_guard` helpers are bound at module load, both `_compute_manifest_sha256` (`qc.py:757, 764`) and `_independent_manifest_sha256` (`step.py:202, 209`, plus `step.py:611`) perform dynamic module lookups on `json.dumps` and `hashlib.sha256`. Post-import monkeypatching `json.dumps` (e.g. `lambda *a, **k: "{}"`) or `hashlib.sha256` completely defeats `manifest_sha256` verification in **both** `GuideExportPackageQC.validate()` and `guide_export_package_diagnostics()`, violating `step.py`'s explicit "monkeypatch-proof" contract.
  2. **Unbound `.validate()` dispatch (`qc.py`):** `evaluate_guide_export_package_qc` (`qc.py:1655, 1659, 1671`) and `GuideExportPackageQC.validate` (`qc.py:952, 955, 965, 980`) invoke `.validate` via mutable class attributes. Monkeypatching `EmbossedGuideLabelSpec.validate` or `GuideExportPackageThresholds.validate` lets a forged PHI-tainted label (`"PatientName-NguyenVanA"`) or failing threshold (`character_height_mm=0.5 < 2.5`) produce a `status="PASS"` `GuideExportPackageQC`! *(Note: `guide_export_package_diagnostics` independently inspects raw `__dict__` snapshots and DOES reject those forged records.)*
  3. **Silent `max_bore_radius_error_mm` tamper (`qc.py:1037, 1101` & `step.py:469, 537, 581`):** Both `GuideExportPackageQC.validate()` and `guide_export_package_diagnostics()` accept `abs(act_max_err_f - exp_max_err) <= 1e-12 * max(1.0, exp_max_err)` and then hash **`exp_max_err`** (not `act_max_err_f`) into `manifest_core`. Mutating `qc.max_bore_radius_error_mm` in-place by `+5e-13` (or `0.0 -> -0.0`) silently passes **both** `GuideExportPackageQC.validate()` and `guide_export_package_diagnostics()` with no digest mismatch, producing `qc.max_bore_radius_error_mm != diag["metrics"]["max_bore_radius_error_mm"]`.
- **Deterministic Repro:**
  ```python
  import copy, hashlib, json
  # (a) Silent tamper (+5e-13):
  t = copy.copy(qc_pass)
  object.__setattr__(t, "max_bore_radius_error_mm", qc_pass.max_bore_radius_error_mm + 5e-13)
  GuideExportPackageQC.validate(t)        # SUCCEEDS!
  d = guide_export_package_diagnostics(t) # SUCCEEDS with t.max_bore_radius_error_mm != d["metrics"]["max_bore_radius_error_mm"]!

  # (b) json.dumps monkeypatch defeats BOTH qc.py and step.py:
  bad = copy.copy(qc_pass)
  object.__setattr__(bad, "manifest_sha256", hashlib.sha256(b"{}").hexdigest())
  json.dumps = lambda *a, **k: "{}"
  GuideExportPackageQC.validate(bad)        # SUCCEEDS!
  guide_export_package_diagnostics(bad)     # SUCCEEDS!
  ```
- **Remediation:** Bind `_json_dumps = json.dumps` and `_sha256 = hashlib.sha256` (and `_unicodedata_normalize = unicodedata.normalize`) at module load in both `qc.py` and `step.py`, plus bind internal `_validate_*` functions in `qc.py` instead of dispatching through mutable class `.validate` attributes. Hash `act_max_err_f` directly into `manifest_core` (requiring exact bit-level equality `act_max_err_f == exp_max_err` and rejecting `-0.0` tampering).

---

### `P1-4` — Float32 Quantization Gate Misses `<f4`-Induced Self-Intersections & Unwelded STL Midpoint Cracking, and Falsely Fails on Unreferenced Outlier Vertices
- **Locations:**
  - `ivn/guide_export_package_qc.py:1306-1356` (`_check_stl_float32_quantization`)
- **Root Cause:**
  1. **Unreferenced vertices poison `vol32` (`qc.py:1312-1318`):** Unlike `evaluate_guide_export_package_qc:1684` (which computes centroid over referenced vertices `used_v = np.unique(f_raw.ravel())`), `_check_stl_float32_quantization` computes `c32 = v32_64.mean(axis=0)` over **all** rows of `v_raw`. Appending just 10 unreferenced vertices at `(1e9, 1e9, 1e9)` to a clean origin-centered watertight guide shifts `v32_c` by `~3.8e7 mm`, causing catastrophic cancellation in `vol32` and a **false `FAIL ('STL_FLOAT32_QUANTIZATION_DEGRADATION',)` (`stl_float32_volume_sign_flipped=True`)**.
  2. **Misses `<f4`-induced self-intersections (`qc.py:1320-1356`):** Two valid float64 guide shells separated by `2e-5 mm` at `z = 1000 mm` (`< 0.5 * ULP_f32(1000)`) snap into **384 self-intersecting triangle pairs** when cast to binary STL `<f4`, yet `n_col == 0`, `n_flp == 0`, `vol_sign_flip == False` -> falsely returns `stl_float32_safe=True, status="PASS"`.
  3. **Misses unwelded STL midpoint cracking (`qc.py:1307-1356`):** An unwelded STL soup at `z = 1000 mm` whose coincident vertex copies straddle a float32 rounding midpoint by `±1e-11 mm` welds cleanly in float64 (`is_watertight_manifold=True`), but cracks open into a **non-watertight open shell with a `6.1035e-5 mm` gap** when quantized to `<f4` -> falsely returns `stl_float32_safe=True, status="PASS"`.
- **Remediation:** Compute `c64`/`c32` strictly over referenced vertices `used_v = np.unique(f_raw.ravel())`; verify that welded vertex pairs remain coincident (or export from `v_weld`) after `<f4` quantization; and re-run self-intersection / closed-manifold checks on quantized `<f4` coordinates when `is_wt` holds in float64.

---

## Non-Blocking Findings (`P2` and `P3`)

### `P2-1` — Coplanar `QhullError` Fallback in `_se3_invariant_max_extent_mm` Underestimates Diameter by 99.96% + O(M²) Memory Blowup
- **Location:** `ivn/guide_export_package_qc.py:1365-1378`
- **Details:**
  1. On a degenerate/coplanar mesh with `n_v > 1024` triggering `QhullError`, `top = np.argpartition(r2, -256)[-256:]` keeps only the 256 vertices farthest from the centroid. With 300 vertices clustered near `(50, 0, 0)`, 1699 near `(0, 0, 0)`, and 1 at `(-10, 0, 0)` (all `z = 0`), all 256 chosen vertices come from the `(50, 0, 0)` cluster, yielding `max_extent_mm = 0.0242 mm` vs true `60.01 mm` (**99.96% underestimate**, causing false negative on `BOUNDING_BOX_EXCEEDED`).
  2. Line 1376 `diff = pts[:, None, :] - pts[None, :, :]` allocates `24 * M^2` bytes; a smooth mesh with `M = 20,000` hull vertices (well within `_MAX_VERTICES = 2_000_000`) allocates `~9.6 GB` and OOMs.
- **Remediation:** For `QhullError` fallback, project onto PCA basis and compute 2D convex hull / extremal points along antipodal directions; compute pairwise max distance in fixed-size chunks (e.g., `512 x 512` tiles) instead of an `(M, M, 3)` broadcast.

### `P2-2` — Unicode Dash Lookalikes Bypass Duplicate `site_id` Detection
- **Locations:** `ivn/guide_export_package_qc.py:146-148`, `slicer/ImplantVN/ImplantVNLib/logic/guide_export_package_step.py:88-89`
- **Details:** `_normalize_dedup_key` applies `NFKC(NFC(text)).casefold()`, which does not fold Unicode hyphen/dash lookalikes (`U+2010` HYPHEN, `U+2013` EN DASH, `U+2212` MINUS SIGN) to ASCII `'-'`. Passing `site_id="FDI-46"` alongside `"FDI\u201046"`, `"FDI\u201346"`, or `"FDI\u221246"` is accepted as 2 distinct sleeves (`status="PASS"`, `n_bom_sleeves=2`), whereas `ivn/phi_f06_guard.py:103-105` already normalizes these dashes via `_DASH_MAP`.
- **Remediation:** Apply dash normalization (matching `_DASH_MAP` in `ivn/phi_f06_guard.py`) inside `_normalize_dedup_key` in both `qc.py` and `step.py`.

### `P2-3` — Standalone `_guard_id` Accepts `"image_position_patient_mm"` (Contains `"patient"`) While `evaluate_guide_export_package_qc` & `step.py` Reject It
- **Locations:** `ivn/guide_export_package_qc.py:133-143, 1791`, `slicer/ImplantVN/ImplantVNLib/logic/guide_export_package_step.py:75-85, 602`
- **Details:** `_guard_id` calls `validate_clean_identifier(...)`, which hardcodes `allow_dicom_geometry_keys=True` (`ivn/phi_f06_guard.py:516`). Thus `EmbossedGuideLabelSpec(label_text="image_position_patient_mm", ...)` and `GuideSleeveBomEntry(site_id="image_position_patient_mm", ...)` succeed at construction despite containing `"patient"`, then fail later inside `evaluate_guide_export_package_qc` (`allow_dicom_geometry_keys=False`) with `PHI_MARKER_DETECTED`.
- **Remediation:** Reject `DICOM_GEOMETRY_ALLOWLIST_KEYS` inside `_guard_id` (since embossed tags, `case_id`, `case_tag`, `site_id`, and `catalog_ref` are never DICOM geometry dict keys).

### `P3-1` — `_MAX_BOM_SLEEVES = 512` Exceeds `validate_clean_nested_payload` Default `max_nodes = 10_000`
- **Locations:** `ivn/guide_export_package_qc.py:89, 1791`, `slicer/ImplantVN/ImplantVNLib/logic/guide_export_package_step.py:61, 602`
- **Details:** Each BOM sleeve contributes 24 JSON nodes across `sleeve_bom` (13) and `per_sleeve` (11), so `>= 415` valid BOM entries (below `_MAX_BOM_SLEEVES = 512`) unconditionally fail with `GuideExportPackageError("payload: MAX_NODES_EXCEEDED")` (verified at `450` sleeves).
- **Remediation:** Either pass `max_nodes=20_000` to `_validate_clean_nested_payload` or lower `_MAX_BOM_SLEEVES` to `<= 256` (still far above any human dental arch).
