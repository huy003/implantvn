# AUDIT_V2137 — Adversarial Audit of `V2-137` (Custom Ti-Base / Hybrid Abutment Emergence & Cement-Margin QC)

- **VERDICT: FAIL**
- **Severity Counts:** `P0: 0 | P1: 3 | P2: 3 | P3: 0`
- **Audited Commit SHA:** `3840876` (`3840876c56747e074d3203ef779335a087adbde6`)
- **Main Base SHA:** `34ed388` (merge-base `a698c915fce69d04496550e0a3b2b0ac3c351c5d`)
- **Auditor / Builder:** `Carbon High` (opposite-model audit of `Neon Extra`)

---

## 1. Gates, Scope & Dual-Runtime Verification

| Check | Result |
| :--- | :--- |
| Scope (`git diff --name-status main...HEAD`) | **PASS** — exact 4 NEW files (`ivn/custom_abutment_qc.py`, `slicer/.../custom_abutment_step.py`, `tests/test_v2_137_custom_abutment_emergence_and_cement_margin_qc.py`, `outputs/agent_mailbox/to_claude/V2-137_DONE.md`), `0` edits to existing files / `tests/contracts/`, `0` duplicated `re.compile` regexes (module-load-bound `ivn.phi_f06_guard`), `0` legacy ortho branding |
| Static Gates | **PASS** — `git merge-tree --write-tree main HEAD` clean (`6a36f55e...`), Py 3.9 AST `OK (3)`, `check_portability.py` `0` violations, `check_windows_readiness.py` `0` findings, `check_wp_gate.py --wp V2-137 --base main` `OK` |
| `.venv` (Python 3.14.6) Pytest | **PASS** — `49 passed, 0 failed, 0 skipped` (`test_v2_137_custom_abutment_emergence_and_cement_margin_qc.py`) |
| Adversarial Probes (`.venv 3.14.6` & headless `PythonSlicer 3.9.10`, strict in-worktree imports) | **FAIL** — all 3 `P1` defects + 3 `P2` findings reproduced bit-identically on both runtimes |
| Verified Passing Controls (both runtimes) | Flat closed slabs `[-15,+3.5]` / `[+1,+3.5]`, C-shaped multi-layer open gingiva, `0.10 mm` interproximal spike (`2.20 mm FAIL`), `20/20 SE(3) 1000 mm` exact ULP boundary `PASS` + `1e-4 FAIL`, `1e200..1e308` & `1e-300..1e-320` axes, unwelded STL soup valid `PASS` / inverted fail-closed, `deque`/`UserList`/`EvilStr` rejected, `dataclasses.replace` forged `PASS` + post-import `phi_f06_guard` monkeypatch blocked, NFC/NFD dup `site_id` rejected, clean Vietnamese `"Hàm dưới: răng 46"` `PASS`, `ReviewGraph` immutable |

---

## 2. Blocking Findings (`P1`)

### `[P1-1]` Unclamped plane-gradient (`gu, gv`) extrapolation on near-vertical gingival walls causes `+0.85..+4.25 mm` false-positive `CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL` (`FAIL`) & `SE(3)` drift
- **Location:** `ivn/custom_abutment_qc.py:1408,1417,1426-1432,1486-1565,1615-1755`
- **Root Cause:** `_prepare_coronal_surface_triangles` retains near-vertical walls whenever `abs(det2) > 1e-10` (and `nz/nlen > 1e-12` on closed slabs), producing huge plane slopes (`|gu| ~ 1e9..1e12`). Because `_clip_segment_to_ccw_tri_2d` accepts points up to `_CLIP_TOL_MM = 1e-11` outside triangle edges and both `_evaluate_polyline_margin_elevation` and `_evaluate_circular_cuff_margin_elevation` evaluate raw unclamped `h0 + gu*u + gv*v`, margins sitting strictly on a flat `z = 3.5` oral surface extrapolate multi-mm above the mesh.
- **Live Dual-Runtime Repro (`.venv 3.14.6` & `PythonSlicer 3.9.10`):**
  1. Watertight closed box `x in [-6, 2.0], y in [-6, 6], z in [-5.0, 3.5]` with bottom `+x` vertices tilted outward by `dv = 5e-11` (`nz > 1e-12`); polyline margin strictly inside the flat oral top (`x_max = 2.0 - 5e-12, z = 2.8`, true depth `0.700000 mm` -> `PASS`): reports **`max_subgingival_cement_depth_mm = 1.550098 mm -> FAIL`** (`1.5612 mm` under `SE(3) 1000 mm`, `0.011 mm` `SE(3)` drift).
  2. Open gingival step (`z=3.5` to `z=-5.0`, `dv = 1e-11`) with same `0.700000 mm` margin: reports **`4.950000 mm -> FAIL`** (`+4.25 mm` overshoot).
  3. Step-crossing circular cuff (`dv = 1e-9`, true max depth `1.500000 mm`): overshoots to **`1.500000819 mm -> FAIL`**.
- **Required Fix:** Reject near-vertical walls from horizontal elevation projection (e.g., `abs(nz)/nlen < 1e-4`) AND clamp every triangle plane evaluation `z_T` to `[min(z0, z1, z2), max(z0, z1, z2)]` in both polyline and circular margin evaluators.

### `[P1-2]` `_evaluate_soft_tissue_blanching` ignores closed-mesh apical back-faces (`is_closed_face`, `nz < 0`) -> `1.78–2.00 mm` phantom `SOFT_TISSUE_OVERCOMPRESSION` (`FAIL`)
- **Location:** `ivn/custom_abutment_qc.py:1899-1935,2134`
- **Root Cause:** `_evaluate_soft_tissue_blanching` does not receive `is_closed_face` and filters solely by `abs(nz)/nlen < 0.85`. Any `>= 31.8°`-sloped apical/periosteal underside of a watertight closed gingival cast (outward normal `nz < 0`, beneath an intact oral top strictly above the margin) is misclassified as an intruding lateral sulcus wall.
- **Live Dual-Runtime Repro (`.venv 3.14.6` & `PythonSlicer 3.9.10`):**
  1. Watertight closed gingival slab (`x in [-3, 3], y in [-6, 6]`, flat oral top `z = 3.5` above `z = 2.8` margin, `35°`-sloped apical periosteal underside `z_bot = 1.2 + 0.70*x`, outward normal `nz = -0.819 < 0`): circular cuff (`r = 2.0`) reports **`blanch = 2.000000 mm -> FAIL (SOFT_TISSUE_OVERCOMPRESSION)`** (explicit curve `r = 2.5` reports `0.285714 mm` phantom blanching).
  2. Routine `35°`-angled anterior implant (`ax = (sin 35°, 0, cos 35°)`) on a **flat** watertight closed cast slab `z in [0.5, 4.5]` (oral top strictly `>= 4.09 mm > cuff_h = 2.8 mm` everywhere; only the flat cast base `z = 0.5` with `n · ax = -0.819 < 0` crosses `z_local in [0, 2.8]`): reports **`blanch = 1.778144 mm -> FAIL (SOFT_TISSUE_OVERCOMPRESSION)`**.
- **Required Fix:** Pass `is_closed_face` into `_evaluate_soft_tissue_blanching` and cull downward-facing closed apical/periosteal back-faces (`nz <= 0`) and outward-facing exterior cast walls (`n_u*u + n_v*v >= 0` away from the emergence axis on closed components).

### `[P1-3]` `_evaluate_soft_tissue_blanching` misses strictly interior axial `(0, 0)` tissue obstructions on BOTH circular-cuff AND explicit-polyline margins (false-negative `PASS` on `2.00–2.20 mm` collisions)
- **Location:** `ivn/custom_abutment_qc.py:1923-1935,1949-1966,2031-2057`
- **Root Cause:**
  1. For `margin_uvz is None` (circular cuff, L1923–1935), only polygon vertices `pa` and boundary-edge closest points `_closest_point_to_origin_on_seg3(pa, pb)` are checked; `(u, v) = (0, 0)` strictly inside the 2D projection of `poly` is never evaluated.
  2. For `margin_uvz is not None` (explicit margin polyline, L1949–1966, L2031–2057), wedge clipping places `(0, 0, z_0)` at the wedge apex, where `_sector_margin_rz` returns `None` (`if r_p <= 1e-12: return None`) and every incident edge's `_closest_point_to_origin_on_seg3` also snaps to `(0, 0, z_0) -> None`, silently discarding the maximum obstruction at `r = 0`.
- **Live Dual-Runtime End-to-End Repro (`.venv 3.14.6` & `PythonSlicer 3.9.10`):**
  Single-component valid open manifold crater mesh (`9` vertices, `13` faces) whose central sloped floor triangle `[(2.2, 0, 2.8), (-1.1, 2.0, 0.3), (-1.1, -2.0, 0.3)]` (`|nz|/n = 0.797 < 0.85`) passes strictly through `(0, 0, 1.133333)` while all edges stay at `r >= 1.10 mm`:
  - **Circular cuff** (`R_p = 2.0, cuff_h = 2.8, max_soft_tissue_blanching_mm = 1.00`): true blanching = **`2.000000 mm`** (MUST `FAIL`), yet `evaluate_custom_abutment_qc` returns **`status='PASS', blanch=0.900000, failure_reasons=()`** (origin & `SE(3) 1000 mm`).
  - **Explicit 8-pt margin** (`r = 2.5, z = 2.8, max_soft_tissue_blanching_mm = 1.25`): true blanching at `(0, 0, 1.133)` = **`2.202381 mm`** (MUST `FAIL`), yet `evaluate_custom_abutment_qc` returns **`status='PASS', blanch=1.140626, failure_reasons=()`** (`-1.062 mm` under-report at origin & `SE(3) 1000 mm`).
- **Required Fix:** Test whether `(0.0, 0.0)` lies inside the 2D `(u, v)` projection of `poly` (on the triangle plane at `z_0`): if `0 <= z_0 <= cuff_h` (circular), evaluate `bl = platform_radius_mm`; if explicit polyline, evaluate the `r -> 0+` limit `platform_radius_mm + min(1.0, z_0 / z_m) * (r_m - platform_radius_mm)` across every sector with `0 <= z_0 <= z_m` (both ray endpoints & interior).

---

## 3. Non-Blocking Findings (`P2`)

1. **`[P2-1]` `ivn/custom_abutment_qc.py:389-424` — Unchecked non-enclosing, axis-crossing, and sub-platform `margin_curve_lps`:** Accepts axis-crossing segments `((-2,0,2),(2,0,2),(0,2,2))` (whose `w_cross == 0` sector is silently skipped in blanching L1892), off-axis loops with `0` winding around `(0, 0)` (`((1,-1,2),(3,-1,2),(3,1,2),(1,1,2))` -> `PASS, cov=1.0`), and apical sub-platform inward loops (`z = -1.0, r = 1.414 < R_p = 2.0` -> `flare = 0.0°`). Require `z >= 0`, nonzero winding around the implant axis, and reject axis-crossing / self-intersecting 2D margin loops.
2. **`[P2-2]` `tests/test_v2_137_custom_abutment_emergence_and_cement_margin_qc.py:1166,1385,1400-1403` — Real bundle test (`test_12`) silently returns `UNKNOWN` on both `real_lower` and `real_upper`:** Picking `anchor = hi_pts[argmax(|x|)]` seats the abutment on the distal scan edge (`real_lower: cov=0.388`, `real_upper: cov=0.517`, both `status='UNKNOWN'`, all depth/blanching metrics `None`), making lines 1400–1403 dead code. Anchor on an interior ridge crest so `cov >= 0.9999`, assert `status in ("PASS", "FAIL")`, and assert finite metric `< 1e-11` `SE(3)` invariance on both real bundles.
3. **`[P2-3]` `slicer/ImplantVN/ImplantVNLib/logic/custom_abutment_step.py:612,717` — `ReviewGraph` subclass & `json.dumps` binding:** Use exact type check `type(review_graph) is not ReviewGraph` (currently `isinstance` accepts subclasses) and module-load-bind `_JSON_DUMPS = json.dumps`.
