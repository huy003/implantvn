VERDICT: FAIL
Audited Commit SHA: 8e8d430
Main Base SHA: 83bbea4
Finding Counts: P0: 0 | P1: 2 | P2: 2 | P3: 1

# Independent Adversarial Re-Audit — `AUDIT-V2116R` (`V2-116 R2` @ `8e8d430`)

## Runtime & Static Gate Evidence
- **Host Python (`3.14.6`, in-worktree `ivn` & `drill_key_step` verified):**
  - `PYTHONPATH=".:slicer/ImplantVN" python3 -m pytest -q tests/test_v2_116_guided_mouth_opening_and_drill_key_qc.py` -> **`44 passed, 2 skipped`** (`test_12[real_lower/real_upper]` cleanly skipped inside CLI sandbox lacking external demo bundles; Lead to verify live on `PythonSlicer 3.9.10` + `real_lower`/`real_upper`).
  - `python3 scripts/check_portability.py ivn slicer scripts` -> **`OK: 0 portability violations found.`**
  - `python3 scripts/check_windows_readiness.py ivn slicer scripts` -> **`Windows readiness: 270 files, 0 findings (advisory)`**
  - Python 3.9 AST parse (`feature_version=(3, 9)`) on `ivn/drill_key_qc.py`, `slicer/ImplantVN/ImplantVNLib/logic/drill_key_step.py`, and `tests/test_v2_116_guided_mouth_opening_and_drill_key_qc.py` -> **`AST_39_OK 3`**.
  - AST audit of all `45` `raise` statements in `ivn/drill_key_qc.py` and `27` `raise` statements in `drill_key_step.py` -> **`0` untrusted input interpolation / `0` echo**.

---

## Closure Verification of Prior `AUDIT_V2116.md` Findings (7/7 Checked)
1. **`P1-1` (standalone `__main__` pytest guard + open 2-manifold crown ROI) — CLOSED (sandbox-verified; live `PythonSlicer` + `real_lower`/`real_upper` pending Lead):**
   - Clean subprocess with `sys.modules["pytest"] = None` imports `tests/test_v2_116_guided_mouth_opening_and_drill_key_qc.py` with exit `0` (`STANDALONE_NO_PYTEST_IMPORT_OK True`).
   - `_extract_clean_posterior_tooth_roi` cleanly drops pinch-vertex / non-manifold / inconsistent / degenerate faces and preserves a valid open 2-manifold crown ROI; `spec_col` uses distinct `site_id=f"{site_label}_col"` (`tests/test_v2_116_guided_mouth_opening_and_drill_key_qc.py:1297`).
2. **`P1-2` (keyless `drill_key_height_mm == 0.0` 1-Lipschitz 3D disk distance) — CLOSED:**
   - `_point_cylinder_sdf_single` / `_points_cylinder_sdf_batch` (`ivn/drill_key_qc.py:914-915,931-932`) and `poly_mid` (`ivn/drill_key_qc.py:1214-1215`) compute continuous 1-Lipschitz `hypot(max(rho - R, 0), |s - s_lo|) >= 0`.
   - Verified on `300` random keyless triangles vs Nelder-Mead (`seed=20261217`: `max(exact - ref) = 3.775e-15 mm`, `0` pruning mismatches), prior P1-2 multi-triangle repro across `16x SE(3) 1000 mm` (`seeds 500..515`: `base = 0.0`, `max_drift = 0.000e+00`, `0/16` flips), and above-disk triangle (`true = 0.25 mm`, `seeds 600..615`: `max_drift = 5.151e-14 mm`). (See new `P1-1` for general `_min_dist_origin_convex_poly_3d` false-zero affecting both normal & keyless modes.)
3. **`P1-3` (unwelded STL-soup topology welding) — CLOSED:**
   - `_check_adjacent_mesh_topology` (`ivn/drill_key_qc.py:767-895`) recenters referenced vertices via two-pass mean, welds coincident vertices via `cKDTree.query_pairs` + `connected_components`, rejects duplicate vertex-triple faces (`line 813`), and checks per-closed-component signed volume (`lines 878-893`).
   - Verified `MESH_TOPOLOGY_INVALID` on unwelded inverted box (`36v/12f`) + `1e-12` jitter, unwelded inverted box at `SE(3) 1000 mm` (`seed=701`), unwelded non-manifold edge, unwelded pinch vertex (2 tetrahedra), unwelded inconsistent winding, unwelded valid + inverted disjoint boxes, duplicate face, and 2-face pancake; valid unwelded STL soup passes at identity & `SE(3) 1000 mm`. (See minor `P3-1`.)
4. **`P1-4` (duplicate `site_id` rejection) — PARTIAL -> see new `P1-2` below:**
   - Exact (`"R46"`, `"R46"`) and NFC/NFD (`"v\u00f9ng_46"`, `"vu\u0300ng_46"`) duplicates are properly rejected (`DrillKeyStepError("qc_results: DUPLICATE_SITE_ID")`), and `spec_col` uses distinct `site_id`. However, NFKC compatibility-equivalent duplicates still slip through (`P1-2`).
5. **`P2-1` (scale-aware ULP boundary tolerance) — CLOSED:**
   - Uniform `_boundary_tol(thr) = 1e-9 * max(1.0, abs(thr))` in `ivn/drill_key_qc.py:228-230,665-680,1419-1434` and `drill_key_step.py:61,65-66,309-324`. Verified `16/16 PASS` under `SE(3) 1000 mm` at half-step (`x=3.5+0.5e-12`, `tilt=15+0.5e-12`) and exact zero thresholds (`margin=0, clr=0, tilt=0`, `seeds 7700..7715`), while `-1 ULP` opening margin and `-1e-6 mm` 3D deficit fail.
6. **`P2-2` (import-time validation bindings in `ivn/drill_key_qc.py`) — CLOSED:**
   - Verified monkeypatching BOTH class `.validate` methods AND module-level helpers (`_validate_stack_spec_dict`, `_validate_thresholds_dict`, `_validate_qc_instance`, `validate_clean_identifier`, `validate_strict_dataclass_dict`, `validate_closed_failure_reasons`, `validate_clean_nested_payload`) cannot bypass `evaluate_guided_mouth_opening_and_key_qc()`, `GuidedMouthOpeningAndKeyQC.validate()`, or `to_clean_dict()`.
7. **`P2-3` (tight physical cylinder clearance lower bound) — CLOSED:**
   - Both `ivn/drill_key_qc.py:640-647` and `drill_key_step.py:291-295` enforce `clr >= -min(R, 0.5*H) - 1e-9` (`>= -1e-9` when `H == 0`) for both `drill_key` and `handpiece` (including `drill_total_length_mm < drill_stop_thickness_mm`: `hp_span = |5 - 8| + 2 = 5`, `hp_lb = -2.5`, forged `-3.0` rejected in both layers).

---

## Blocking Findings (P1)

### `P1-1` (`ivn/drill_key_qc.py:1022-1051`, `_min_dist_origin_convex_poly_3d`) — Catastrophic `3.0–49,997 mm` False-Collision & `SE(3) 1000 mm` Verdict Flips on Valid Closed Boxes / Tooth Meshes
- **Root Cause:**
  1. Line `1043-1044` accumulates uncentered `cz = dot(cross(ra, rb), u_hat)` into `area2`, suffering catastrophic cancellation when `poly_r` is a small clipped polygon far from the cylinder axis (`||ra|| >> ||rb - ra||`).
  2. Line `1046,1049` checks `all(cz * sgn >= -1e-13 * ||ra|| * ||rb||)` without normalizing by edge length `||rb - ra||`. Since `cz = ||rb - ra|| * d_perp`, any clipped polygon with a short edge `||rb - ra|| <= 1e-13 * ||ra||` (automatically created by Sutherland-Hodgman axial slab clipping whenever a mesh face/vertex grazes `s_lo` or `s_hi`, including via `~1e-14 mm` `SE(3) 1000 mm` float64 perturbation of exact `z = s_lo` or `z = s_hi` faces!) falsely passes the containment check and returns `rho_m = 0.0` instead of the true radial distance (`8–50,000 mm`).
  3. Downstream line `1221-1223` (`s_max - s_min <= 1e-13`) and line `1214-1215` (`s_hi <= s_lo`) directly trust `rho_m = 0.0`, collapsing clearance from `+3..+49,997 mm (PASS)` to `-1.0..0.0 mm (FAIL: DRILL_KEY_ADJACENT_COLLISION / HANDPIECE_ADJACENT_COLLISION)`.
- **Exact Repros (all `mesh_topology_valid=True`, `min_adjacent_tooth_clearance_mm=0.5`, `available_inter_arch_opening_mm=50.0`, default stack `sleeve_offset=9, key_h=2, key_r=3, drill_len=20, hp_h=13, hp_r=5`):**
  - **Plain 2×2×2 mm closed box `[8,10]×[-1,1]×[7,9]`** (exact `z_top = s_lo = 9.0`, expected `key_clr = +5.0 mm`, `PASS` at identity): under `64x SE(3) 1000 mm` (`seeds 4000..4063`), **`20/64` (`31%`) flip `PASS -> FAIL`** (`DRILL_KEY_ADJACENT_COLLISION`: e.g., `seed=4001 -> key_clr=-3.55e-15`, `seed=4006 -> -1.07e-14`, `seed=4012 -> 0.0`).
  - **Plain 2×2×2 mm closed box `[8,10]×[-1,1]×[11,13]`** (`z_bot = s_hi = 11.0`, expected `key_clr = +5.0 mm`, `PASS` at identity): **`11/64` flip `PASS -> FAIL`** (`DRILL_KEY_ADJACENT_COLLISION`: e.g., `seed=4001 -> -1.42e-14`, `seed=4009 -> -1.60e-14`).
  - **Plain 2×2×2 mm closed box `[8,10]×[-1,1]×[44,46]`** (`z_bot = hp_s_hi = 44.0`, expected `hp_clr = +3.0 mm`, `PASS` at identity): **`13/64` flip `PASS -> FAIL`** (`HANDPIECE_ADJACENT_COLLISION`: e.g., `seed=4000 -> -7.11e-15`, `seed=4003 -> -1.42e-14`).
  - **Keyless stack (`sleeve_offset=10, key_h=0`) + plain box `[8,10]×[-1,1]×[8,10]`** (`z_top = hp_s_lo = 10.0`, expected `hp_clr = +3.0 mm`, `PASS` at identity): **`16/64` flip `PASS -> FAIL`** (`HANDPIECE_ADJACENT_COLLISION`: e.g., `seed=4003 -> -1.42e-14`, `seed=4004 -> 0.0`).
  - **Closed adjacent-tooth tetrahedra:** `y=8 mm, z_top=9.0` (`true key_clr = +5.0 mm`) flips **`27/64`** (`seeds 3000..3063`); equilateral `5 mm` closed tetrahedra at `y=20, 30, 60, 100, 150 mm` flip **`7/64, 12/64, 22/64, 37/64, 25/64`** (`seeds 5000..5063`).
  - **Even at identity (no `SE(3)`):** closed tetrahedron at `y=20 mm, z_top=9.0+5e-14` returns `key_clr = -2.49e-14 mm` (`FAIL`) vs expected `+17.0 mm` (`PASS`); horizontal valid triangle `[[-2e-9,50000,10],[2e-9,50000,10],[0,50005,10]]` returns `-1.0 mm` (normal) and `0.0 mm` (keyless) vs expected `+49,997.0 mm`.
- **Required Fix:** In `_min_dist_origin_convex_poly_3d`:
  1. Deduplicate consecutive coincident vertices (`||p_next - p_cur||^2 <= 1e-28`).
  2. Compute recentered signed area `area2 = sum(dot(cross(clean[i] - r0, clean[i+1] - r0), u_hat))` for `i = 1..mc-2` (zero catastrophic cancellation).
  3. Test strict interior containment using edge-difference cross products `dot(cross(ra, rb - ra), u_hat) * sgn > 0.0` for all edges (zero negative slack; whenever `0` lies on or within machine epsilon of an edge, `min_d` already returns the exact `~0` edge distance).
  - Verified locally (without modifying repo files): eliminates all flips (`0/64` across all 4 box configs, `max_SE3_err <= 7.11e-14 mm`, `0.0` error on inside / on-edge / just-outside / far-tiny unit checks). Add `64x SE(3) 1000 mm` regression tests for closed boxes touching `s_lo`, `s_hi`, `hp_s_lo`, and `hp_s_hi`.

### `P1-2` (`slicer/ImplantVN/ImplantVNLib/logic/drill_key_step.py:422`) — NFKC Compatibility-Equivalent Duplicate `site_id`s Accepted (Partial `P1-4` Closure)
- **Root Cause:** Line `422` deduplicates via `unicodedata.normalize("NFC", ser["site_id"])` instead of `"NFKC"`. `ivn.phi_f06_guard.validate_clean_identifier(..., ascii_only=False)` permits fullwidth Latin letters, Latin ligatures, superscripts, and compatibility numerals because they remain in `"LATIN"` / non-forbidden Unicode categories.
- **Exact Repro:**
  - `("R46", "\uff32\uff14\uff16")` (fullwidth `Ｒ４６`), `("fi_46", "\ufb01_46")` (ligature `ﬁ_46`), `("R46_2", "R46_\u00b2")` (superscript `²`), and `("IV_46", "\u2163_46")` (Roman numeral `Ⅳ`) all pass `GuidedHandpieceStackSpec` and are **accepted** by `guided_mouth_opening_and_key_diagnostics([q1, q2])` with `site_count=2` (`nfc_equal=False`, `nfkc_equal=True`).
- **Required Fix:** Change line `422` to `unicodedata.normalize("NFKC", ser["site_id"])` (strict superset of NFC, matching `ivn/phi_f06_guard.py:338,416` and `ivn/review.py:65`) and add NFKC duplicate regression assertions.

---

## Non-Blocking Findings (P2 / P3)
- **`P2-1` (`slicer/ImplantVN/ImplantVNLib/logic/drill_key_step.py:62,412,506`) — `_MAX_QC_ITEMS = 256` exceeds `_ORIG_VALIDATE_NESTED(summary)` default `max_nodes=10_000` on failing batches:**
  - Repro: `256` passing sites succeed (`site_count=256`), but `220` valid failing sites (`<= 256`, 6 failure reasons each) crash with `PhiF06GuardError: payload: MAX_NODES_EXCEEDED` (passes at `n=210`, fails at `n=220`).
  - Fix: align `_MAX_QC_ITEMS` with `max_nodes` (either pass `max_nodes=20_000` to `_ORIG_VALIDATE_NESTED` or lower `_MAX_QC_ITEMS = 128`).
- **`P2-2` (`slicer/ImplantVN/ImplantVNLib/logic/drill_key_step.py:379-380`) — Uninitialized `object.__new__(ReviewGraph)` raises unhandled `AttributeError`:**
  - Repro: `guided_mouth_opening_and_key_diagnostics([qc_ok], review_graph=object.__new__(ReviewGraph))` raises `AttributeError: 'ReviewGraph' object has no attribute 'a'` instead of `DrillKeyStepError`.
  - Fix: wrap `object.__getattribute__(review_graph, ...)` in `try ... except AttributeError: raise DrillKeyStepError("review_graph: INVALID_INTERNAL_CONTAINERS") from None`.
- **`P3-1` (`ivn/drill_key_qc.py:788`) — Vertex-welding `scale` uses `L_inf` (`np.max(np.abs(v_w))`) instead of `SO(3)`-invariant `L_2`:**
  - On an artificial `1.3e-9 mm` gap inside a unit box, `weld_tol` grows up to `sqrt(3)x` under rotation (`16/16` topology flips in `seeds 6600..6615`). Replace with `float(np.max(np.linalg.norm(v_w, axis=1)))` for strict `SO(3)` invariance.

---

## Verified Clean Areas
- **Exact rational stack kinematics (`Fraction`):** 0-drift exact decimal boundaries, `-1 ULP` opening/drill-length rejection, `drill_total_length < drill_stop_thickness` consistency.
- **3D KKT engine (outside `_min_dist_origin_convex_poly_3d`):** `400` random normal triangles (`max_err = 9.326e-15 mm` vs Nelder-Mead, `0` pruning mismatches) and `300` random keyless triangles (`max_err = 3.775e-15 mm`); `180 deg` antiparallel insertion tilt handled cleanly.
- **Security, PHI/F06 & `ReviewGraph` immutability:** Direct `ivn.phi_f06_guard` reuse (`0` `re` imports/regexes), `0` echo & `__cause__ is None` across PHI/DICOM/F06 payloads, `EvilArray`/`EvilDict`/`EvilStr`/`EvilFloat`/`@property`/extra-`__dict__`/module-global monkeypatch all fail closed, and valid `ReviewGraph` instances remain byte-for-byte immutable.

*Verification level: synthetic & randomized adversarial probes in host Python `3.14.6` (sandbox-isolated); live `PythonSlicer 3.9.10` + `real_lower`/`real_upper` execution to be completed by Lead outside sandbox; no code files modified.*
