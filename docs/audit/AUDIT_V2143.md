VERDICT: FAIL

# Independent Adversarial Audit — `AUDIT-V2143` (`V2-143` @ `8dd8f3b`) · Neon Extra

- **Audited Commit SHA:** `8dd8f3b` (`team/AUDIT-V2143`)
- **Main Base SHA:** `983516e`
- **Finding Counts:** `P0: 0 | P1: 2 | P2: 3 | P3: 2` (`2` blocking P1 findings — **DO NOT MERGE** until fixed and re-audited)
- **Verification Level:** Sandboxed Python `3.14.6` (`numpy 2.5.1`, `scipy 1.18.1`, `pytest 9.2.0`, in-memory `pydicom` stub for `ImplantVNLib.logic.__init__`) synthetic analytical + adversarial probe suite & static gates strictly inside `cwd`. External paths (`.git`, `PythonSlicer 3.9.10`, `resource_guard.py`, `real_lower`/`real_upper` demo bundles) are blocked by CLI sandbox and deferred to Lead; no live Slicer GUI, Windows workstation, or clinical validation run.

---

## 1. Static Gates, Pytest Baseline & Verified Clean Invariants (PASS)

- **Static Checks (ALL PASS):**
  - Python 3.9 AST: `ast.parse(..., feature_version=(3, 9))` on `ivn/bone_reduction_qc.py`, `slicer/ImplantVN/ImplantVNLib/logic/bone_reduction_step.py`, `tests/test_v2_143_bone_reduction_alveoloplasty_qc.py` -> **`AST_39_OK 3`**.
  - Portability: `python3 scripts/check_portability.py ivn slicer scripts` -> **`OK: 0 portability violations found.`**
  - Windows readiness: `python3 scripts/check_windows_readiness.py ivn slicer scripts` -> **`Windows readiness: 276 files, 0 findings (advisory)`**.
  - Canonical guard reuse & branding: `0` `import re` / duplicated PHI/F06 regexes in `ivn/bone_reduction_qc.py` and `slicer/ImplantVN/ImplantVNLib/logic/bone_reduction_step.py` (direct `ivn.phi_f06_guard` reuse); **`0` legacy ortho branding** (only matches in `ivn/bone_reduction_qc.py:1081,1082,1511` are `_orthonormal_plane_basis`).
  - Zero hardcoded clinical defaults: `BoneReductionThresholds` requires all 7 explicit thresholds (`TypeError` on missing arg); no hardcoded clinical thresholds in `evaluate_bone_reduction_qc` or `bone_reduction_diagnostics`.
- **Pytest Baseline (synthetic subset inside sandbox):**
  - `PYTHONPATH=".:slicer/ImplantVN" python3 -m pytest -q -k "not test_real_lower_and_real_upper" -p no:cacheprovider -rs tests/test_v2_143_bone_reduction_alveoloplasty_qc.py` (with in-memory `pydicom` stub) -> **`39 passed, 2 deselected (real_lower/real_upper), 0 failed in 0.70s`**.
- **Verified Clean Paths (Independent Adversarial Probes):**
  - **Exact 3-D Analytical Geometry & `SE(3) 1000 mm`:**
    - `10°` tilted cut plane on box `[-20,20]x[-3,3]x[0,20]` (`exp_area = 240/cos(10°)`, `Wx = 40/cos(10°)`, `Wy = 6.0`, `resH = 12/cos(10°)`, `redD = 8/cos(10°)`): exact error **`0.000e+00`**; `16x SE(3) 1000 mm` `max_drift = 1.734e-12 < 1e-11`.
    - Genus-1 closed bone block with vertical through-hole (`outer [-10,10]x[-5,5]`, `hole [-2,2]x[-1,1]` -> CCW outer + CW inner loop): exact net area **`192.0 mm²`**, hole site `W=0, resH=0`, bridge site `W=4, margin=1, resH=12`, solid site `W=10, margin=4, resH=12`; `8x SE(3) 1000 mm` `max_drift = 9.095e-13 < 1e-11`.
    - Subdivided vertex ring lying directly on cut plane `z=12.0`: exact area `240.0 mm²`, `16x SE(3) 1000 mm` `max_drift = 3.809e-12 < 1e-11`.
    - Concave U-shaped horseshoe mandible arch (true area `408.0 mm²`, scanline crosses both arms): exact `408.0 mm²`, `W=6.0`, `16x SE(3) 1000 mm` `max_drift = 1.023e-12 < 1e-11`.
    - Near-parallel 3-D segment-to-segment distance (`10^-1..10^-15 rad`, 75 skew/disjoint/overlapping pairs vs exact `Fraction` KKT reference): `max_err = 2.220e-16`.
  - **Scale-Aware ULP Boundaries & Permutation Invariance:**
    - All 7 failure codes pass at `±0.5 * boundary_tol` and fail strictly with the exact single expected reason code at `±2.0 * boundary_tol`.
    - `4! = 24` site permutations and `3! = 6` vital-structure permutations produce **exact bitwise-identical** `BoneReductionQC` instances.
  - **Scaled-Norm & Input Hardening:**
    - `1e200`, `(1e305, 1e305, 1e305)`, `1e-320`, `(3e-320, 4e-320, 0)`, `5e-324` (min subnormal), `-1e-320` normalize cleanly to unit length (`|n - 1| <= 2.2e-16`); `1e306`, `1e308`, `0`, `NaN`, `Inf` fail closed with `BoneReductionQCError`.
    - Infinite generator DoS, `MaskedArray`, `uint64 >= 2^63`, `10**400`, `bool`/`np.bool_` in `UserList`/`deque`/object `ndarray`, unreferenced `NaN` vertex, pinch-vertex two-box mesh all rejected cleanly; finite unreferenced orphan vertex does not perturb results.
  - **PHI / DICOM / F06 Zero-Echo, Tamper & `ReviewGraph`:**
    - **53 PHI/DICOM/F06/homoglyph/bidi/path/phone/SSN payloads × 5 entrypoints (`265` checks):** `265/265` rejected with **`0` echo** (`0` leaks).
    - **9 clean Vietnamese & technical IDs** (`"Hàm dưới: răng 46"`, `"Hàm trên: răng 16"`, `"huấn_luyện_mô_hình"`, `"ALV-ALLON4"`, `"IMP-46"`, `"QUAD_1"`, `"ARCH-U1"`, `"thu_nghiem_1"`, `"mand_1"`): `9/9` PASS end-to-end.
    - Subclassing all 5 input/metric dataclasses, class-level `@property` shadowing on `BoneReductionQC`/`BoneReductionThresholds`/`SiteReductionMetrics`, `EvilStr` keys in dataclass/`ReviewGraph`/`Artifact` `__dict__`, `EvilTuple` fields, and simultaneous monkeypatching of `validate()`, `json.dumps`, `math.*`, `unicodedata.normalize`, and `ivn.phi_f06_guard.*` are all blocked by `bone_reduction_diagnostics()`. `ReviewGraph` remains 100% unmutated.

---

## 2. Blocking Findings (`2 P1` — Must Fix Before Merge)

### P1-1 (`ivn/bone_reduction_qc.py:1406-1439`) — Vital-structure clearance ignores `planned_implant_diameter_mm`, certifying direct lateral & apical-rim nerve collisions as `PASS`

- **Location:** `ivn/bone_reduction_qc.py:1431-1438` (`_compute_vital_structure_clearances`).
- **Root Cause:** Clearance is computed as `d_seg = _seg_to_seg_distance_3d(p_top_rel, p_apex_rel, a_seg, b_seg) - rad`, modeling the planned implant strictly as a **zero-diameter 1-D centerline segment** and ignoring `site.planned_implant_diameter_mm` (contrast repo canonical `ivn/canal.py:660-733`, `implant_canal_clearance_mm`, which subtracts implant radius `r_imp = diameter / 2`).
- **Exact Repro (Python `3.14.6`):**
  - Mesh: closed outward knife-edge ridge (`x_half=20.0, z_bot=0.0, z_top=16.0, hw_bot=10.0, hw_top=2.0`; at `z=12.0`: `W=8.0 mm`, `A=320.0 mm²`).
  - Plane: `origin_lps=(0.0, 0.0, 12.0)`, `coronal_normal_lps=occlusal_normal_lps=(0.0, 0.0, 1.0)`.
  - Thresholds: `min_plateau_width_mm=5.5, min_buccolingual_wall_margin_mm=0.8, min_plateau_area_mm2=200.0, min_residual_bone_height_mm=10.0, min_vital_structure_clearance_mm=1.5, max_plane_occlusal_tilt_deg=5.0, max_bone_reduction_depth_mm=5.0`.
  - **Case A (`Ø5.0 mm`, `R=2.5 mm`, `L=9.0 mm`, `z in [3, 12]`):** `ReductionSiteSpec("SITE-46", (0,0,12), (0,1,0), 5.0, 9.0)` with lateral vital polyline `((-15.0, 2.0, 7.0), (15.0, 2.0, 7.0))`, `safety_radius_mm=0.5`.
    - *Expected:* Nerve centerline is `0.5 mm` **inside** the titanium implant body (`r=2.0 < R=2.5`), true cylinder-to-vital clearance **`-1.0 mm`** -> **`status="FAIL"`**, `("VITAL_STRUCTURE_CLEARANCE_VIOLATION",)`.
    - *Actual:* `min_vital_structure_clearance_mm = +1.5`, **`status="PASS"`**, `failure_reasons=()` (also `PASS` in `bone_reduction_diagnostics()`).
  - **Case B (`Ø4.0 mm`, `R=2.0 mm`, `L=9.0 mm`):** Same lateral polyline at `y=2.0, z=7.0, r_v=0.5` (grazes implant wall, penetrates safety envelope by `0.5 mm`, true clearance **`-0.5 mm`**) -> Actual: **`+1.5`, `status="PASS"`**. At `y=1.8, z=7.0, r_v=0.5` (`0.2 mm` inside titanium wall, true clearance **`-0.7 mm`**) with `min_vital_structure_clearance_mm=1.2` -> Actual: **`+1.3`, `status="PASS"`**.
  - **Case C (`Ø5.0 mm`, `R=2.5 mm`, apical-rim proximity):** Vital polyline `((-15.0, 2.0, 2.5), (15.0, 2.0, 2.5))`, `safety_radius_mm=0.5` sits directly `0.5 mm` beneath the flat apical face (`y=2.0 <= R=2.5`, `z_apex=3.0`).
    - *Expected:* True flat-capped cylinder clearance `0.5 - 0.5 = 0.0 mm < 1.5 mm` -> **`status="FAIL"`**.
    - *Actual:* `min_vital_structure_clearance_mm = +1.5615528128088303`, **`status="PASS"`**.
  - **Case D (`Ø5.0 mm`, centerline transection, `safety_radius_mm=0.0`, `min_vital_structure_clearance_mm=0.0`):** Vital polyline `((-15.0, 0.0, 7.0), (15.0, 0.0, 7.0))` pierces the implant axis directly (true clearance **`-2.5 mm`**) -> Actual: **`0.0`, `status="PASS"`**.
- **Required Fix:** Compute exact signed distance from the finite flat-capped solid implant cylinder (radius `R = 0.5 * site.planned_implant_diameter_mm`, axis `[p_top_rel, p_apex_rel]`) to each vital polyline segment minus `vs.safety_radius_mm` (preserving exact `dz - rad` directly under the apex while returning negative penetration on lateral/apical-rim/axis collisions).

### P1-2 (`ivn/bone_reduction_qc.py:1057-1071, 1188`) — Strictly nested concentric outward closed shells pass topology validation, double-counting `plateau_area_mm2` into `PASS` & corrupting `residual_bone_height_mm`

- **Location:** `ivn/bone_reduction_qc.py:1057-1071` (`_validate_and_weld_closed_bone_mesh`) and `ivn/bone_reduction_qc.py:1188` (`_slice_closed_mesh_by_plane`).
- **Root Cause:** `_validate_and_weld_closed_bone_mesh` checks only per-component `vol_c > 0.0` and surface-surface `self_intersections(..., check_patch=True)`, never checking **component containment/nesting** (3-D overlap without boundary intersection) or 2-D cross-section loop winding `> 1`. Consequently, multi-shell CBCT/STL exports containing an inner outward-wound trabecular/duplicate shell strictly inside an outer cortical shell pass topology validation, and `_slice_closed_mesh_by_plane` sums every CCW loop area verbatim, double-/triple-counting the overlapping bone cross-section and hitting the inner shell bottom during vertical raycasting.
- **Exact Repro (Python `3.14.6`):**
  - Outer mesh: knife-edge ridge (`x_half=20.0, z_bot=0.0, z_top=16.0, hw_bot=9.0, hw_top=1.0`) cut at `z=15.0` (`hw(15)=1.5`, true width `3.0 mm`, true area **`120.0 mm²`** -> MUST FAIL `min_plateau_area_mm2=200.0`).
  - Inner mesh 1 (strictly inside outer ridge, zero surface intersections, outward winding `vol > 0`): box `[-19.0, 19.0] x [-1.15, 1.15] x [1.0, 15.5]` (slice area at `z=15.0`: `38 * 2.3 = 87.4 mm²`).
  - Site: `ReductionSiteSpec("S15", (0,0,15), (0,1,0), 1.0, 5.0)`; thresholds: `min_plateau_width_mm=2.0, min_buccolingual_wall_margin_mm=0.5, min_plateau_area_mm2=200.0, min_residual_bone_height_mm=10.0, min_vital_structure_clearance_mm=1.5, max_plane_occlusal_tilt_deg=5.0, max_bone_reduction_depth_mm=5.0`.
  - *Expected:* `mesh_topology_valid=False`, `status="FAIL"`, `("MESH_TOPOLOGY_INVALID",)` (overlapping solid shells invalid; true physical plateau area is only `120.0 mm² < 200.0`).
  - *Actual:* `mesh_topology_valid=True`, `n_cross_section_loops=2`, **`plateau_area_mm2 = 207.39999999999998`** (`120.0 + 87.4`), `min_residual_bone_height_mm = 14.0` (corrupted from outer `15.0` by inner bottom `z=1.0`), **`status="PASS"`**, `failure_reasons=()`.
  - Adding a second nested outward box `[-18.0, 18.0] x [-1.0, 1.0] x [2.0, 15.3]` against `min_plateau_area_mm2=250.0` yields **`plateau_area_mm2 = 279.4 mm²`** (`2.33x` true area), `resH=13.0`, **`status="PASS"`**.
- **Required Fix:** When `n_comp > 1` in `_validate_and_weld_closed_bone_mesh`, verify no closed component lies inside another component (e.g., odd-parity ray/winding containment test of one representative vertex per component against every other component whose AABB encloses it, and/or reject 2-D winding `> 1` in `_slice_closed_mesh_by_plane`) and fail closed with `MESH_TOPOLOGY_INVALID`.

---

## 3. Non-Blocking Findings (`3 P2 · 2 P3`)

### P2-1 (`ivn/bone_reduction_qc.py:1321-1322`) — Unscaled `np.abs(det) > 1e-18` vertical-face filter causes `10.88 mm` phantom `residual_bone_height_mm` collapse under `SE(3) 1000 mm`

- **Location:** `ivn/bone_reduction_qc.py:1321-1322` (`_site_vertical_bone_depths`).
- **Root Cause:** Vertical triangles are skipped via an unscaled absolute area threshold `non_vert = np.abs(det) > 1e-18`. Under `SE(3) 1000 mm`, a large vertical wall (`40 x 16 mm`, true `det = 0`) accumulates `~1e-13 mm` coordinate roundoff, yielding `|det| ~ 4e-12 >> 1e-18`; `inv_det = 1.0 / det` (`~1e12`) amplifies roundoff into spurious barycentric hits inside `[0, 1]` anywhere along the vertical wall.
- **Exact Repro (Python `3.14.6`):**
  - Box `[-20, 20] x [-3, 3] x [0, 16]`, plane `z=12.0`, site `ReductionSiteSpec("S-ON", (0.0, 3.0, 12.0), (0.0, 1.0, 0.0), 4.0, 9.0)` (on buccal wall where `site_inside_plateau=True`, `W=6.0`, exact unrotated `resH=12.0 mm`, `redD=4.0 mm`).
  - `50x SE(3) 1000 mm` (`seed in 1..50`, QR rotation from `np.random.default_rng(seed + 2000)`, translation `np.random.default_rng(seed + 2100).uniform(-1000, 1000, 3)`):
    - *Expected:* `resH = 12.0 ± 1e-11 mm` for all 50 seeds.
    - *Actual (**4/50 seeds fail by up to `10.88 mm`**):* `seed=9 -> resH = 1.116785 mm` (`err=10.883 mm`), `seed=36 -> 6.666667 mm` (`err=5.333 mm`), `seed=44 -> 3.429743 mm` (`err=8.570 mm`), `seed=46 -> 11.360000 mm` (`err=0.640 mm`).
- **Fix:** Filter vertical faces using a scale-invariant normal-cosine threshold: compute 3-D triangle cross-product norm `|n_tri|` and require `np.abs(det) > 1e-10 * n_tri_norm` (instead of fixed `1e-18`).

### P2-2 (`ivn/bone_reduction_qc.py:309-310, 877, 1485, 1502`; `slicer/ImplantVN/ImplantVNLib/logic/bone_reduction_step.py:370`) — `NFC` instead of `NFKC` allows NFKC-equivalent duplicate `site_id` & `structure_id`

- **Location:** `ivn/bone_reduction_qc.py:309-310` (`_nfc_key`), `877`, `1485`, `1502`; `bone_reduction_step.py:370`.
- **Root Cause:** Duplicate detection normalizes with `unicodedata.normalize("NFC", text).casefold()` instead of `"NFKC"`, catching NFC/NFD and ligatures (via `.casefold()`) but missing fullwidth ASCII / compatibility-equivalent Latin/digit/punctuation duplicates that pass `ivn.phi_f06_guard.validate_clean_identifier`.
- **Exact Repro (Python `3.14.6`):**
  - `sites` pairs `("SITE-34", "\uff33ITE-34")`, `("SITE-34", "SITE-\uff13\uff14")`, `("SITE-34", "SITE\uff0d34")`, `("SITE-2", "SITE-\u00b2")` -> **4/4 ACCEPTED** as `status="PASS"` by `evaluate_bone_reduction_qc()`, `BoneReductionQC.validate()`, and `bone_reduction_diagnostics()`.
  - `vital_structures` pair `("IAN-1", "IAN-\uff11")` -> **ACCEPTED** as `n_vital_structures=2`, `status="PASS"`.
- **Fix:** Normalize with `unicodedata.normalize("NFKC", text).casefold()` in both `ivn/bone_reduction_qc.py:310` and `bone_reduction_step.py:370`.

### P2-3 (`ivn/bone_reduction_qc.py:678, 813, 820, 894-906`; `slicer/ImplantVN/ImplantVNLib/logic/bone_reduction_step.py:303, 322, 406, 431-442`) — Forgery tolerance slacks allow `FAIL -> PASS` tampering of tilt, margin & aggregates + impossible loop count

- **Location:** `ivn/bone_reduction_qc.py:678, 813, 820, 894-906`; `bone_reduction_step.py:303, 322, 406, 431-442`.
- **Exact Repro (Python `3.14.6`; ALL pass both `BoneReductionQC.validate()` and `bone_reduction_diagnostics()`):**
  1. **Forged tilt (`1e-5°` slack vs `5e-9°` boundary tol):** Plane with `coronal_normal_lps=(sin(5.000008°), 0, cos(5.000008°))`, `occlusal_normal_lps=(0, 0, 1)`, `max_plane_occlusal_tilt_deg=5.0` evaluates to `FAIL` (`PLANE_OCCLUSAL_TILT_EXCEEDED`). Mutating `plane_occlusal_tilt_deg=5.0, status="PASS", passed=True, failure_reasons=()` passes `|5.0 - 5.000008| = 8e-6 <= 1e-5` and is **ACCEPTED as `PASS`**.
  2. **Forged wall margin (`1e-7` slack vs `1e-9` boundary tol):** `SiteReductionMetrics(width=6.0, diam=4.0, margin=1.0+5e-7)` exceeds exact geometric bound `0.5*(6.0 - 4.0) = 1.0`, yet passes `1e-7 * max(1, 6, 4) = 6e-7` and passes `min_buccolingual_wall_margin_mm = 1.0 + 5e-7` as **`PASS`**.
  3. **Forged aggregate (`1e-9` slack):** Single site `plateau_width_mm = 5.5 - 8.0e-9` (`< 5.5 - 5.5e-9`, strictly `FAIL`) paired with forged `min_plateau_width_mm = 5.5 - 4.0e-9` passes both aggregate check and threshold check -> **`PASS`**.
  4. **Impossible loop count:** Forging `n_cross_section_loops = 4_000_000` on a `n_bone_faces = 12` mesh is **ACCEPTED** (each closed loop requires `>= 3` faces, so `n_cross_section_loops <= n_bone_faces // 3`).
- **Fix:** Classify using exact recomputed `exp_tilt` and exact `min`/`max` of `site_metrics` (tightening tilt discrepancy to `<= 1e-10`, aggregate equality to `==` or `<= 1e-12`, geometric half-width bound slack to `<= 1e-11 * max(1.0, width, diam)`, and enforcing `n_cross_section_loops <= n_bone_faces // 3`).

### P3-1 (`ivn/bone_reduction_qc.py:1524, 1562`) — Plane-origin sliding (`1e8 mm`) degrades geometric precision to `1.7e-7`

- **Location:** `ivn/bone_reduction_qc.py:1524, 1562`.
- **Repro:** Specifying the exact same `z=12.0` plane via `origin_lps=(1e8, 0.0, 12.0)` rotated by `se3_rot(42)` + `[10, -20, 30]` yields `area_err=1.697e-7 mm²`, `W_err=5.668e-9 mm`, `resH_err=1.863e-9 mm` (at `1e3 mm`, `area_err=2.871e-12 < 1e-11` passes cleanly).
- **Fix:** Project the welded bone centroid onto the cut plane (`p_anchor = c_bone + dot(origin - c_bone, n_hat) * n_hat`) before forming `v_rel_plane` and `site_on_plane_rel`.

### P3-2 (`slicer/ImplantVN/ImplantVNLib/logic/bone_reduction_step.py:193-209`) — `_inspect_review_graph_readonly` allows extra keys in `ReviewGraph.__dict__`

- **Location:** `slicer/ImplantVN/ImplantVNLib/logic/bone_reduction_step.py:193-196`.
- **Repro:** Injecting `rg.__dict__["rogue_key"] = "PatientName:Leak"` passes `_inspect_review_graph_readonly` (zero PHI leak or mutation because extra keys are never read or emitted).
- **Fix:** Enforce `set(rg_dict.keys()) == {"a", "log"}` (matching strict dataclass `__dict__` hygiene).

---

## 4. Verdict

**`VERDICT: FAIL`** (`P0: 0 | P1: 2 | P2: 3 | P3: 2`). Do **NOT** merge `V2-143` (`8dd8f3b` against `main @ 983516e`) until **P1-1** (implant cylinder diameter in vital-structure clearance) and **P1-2** (nested outward shell containment / double-counted plateau area) are fixed and re-audited (fixing **P2-1..P2-3** & **P3-1..P3-2** in the same pass is strongly recommended).
