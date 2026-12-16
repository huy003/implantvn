VERDICT: PASS
Audited Commit SHA: ecc9298
Main Base SHA: 983516e
Finding Counts: P0: 0 | P1: 0 | P2: 0 | P3: 1

# Independent Adversarial Re-Audit — `AUDIT-V2116R2` (`V2-116 R3` @ `ecc9298`)

## Runtime & Static Gate Evidence
- **Host Python (`3.14.6`, in-worktree `ivn`, `ivn/drill_key_qc.py`, and `drill_key_step.py` import paths verified):**
  - `PYTHONPATH=.:slicer/ImplantVN python3 -m pytest -q tests/test_v2_116_guided_mouth_opening_and_drill_key_qc.py` -> **`51 passed, 2 skipped in 3.61s`** (`test_12[real_lower/real_upper]` cleanly skipped inside CLI sandbox lacking external demo bundles; Lead independently verified `53 passed` on `.venv` + headless `PythonSlicer 3.9.10` on `real_lower`/`real_upper` at `ecc9298`).
  - `python3 scripts/check_portability.py ivn slicer scripts` -> **`OK: 0 portability violations found.`**
  - `python3 scripts/check_windows_readiness.py ivn slicer scripts` -> **`Windows readiness: 270 files, 0 findings (advisory)`**
  - Python 3.9 AST parse (`ast.parse(..., feature_version=(3, 9))`) on `ivn/drill_key_qc.py`, `slicer/ImplantVN/ImplantVNLib/logic/drill_key_step.py`, and `tests/test_v2_116_guided_mouth_opening_and_drill_key_qc.py` -> **`AST_39_OK 3`**.
  - AST zero-echo audit across all `45` `raise` statements in `ivn/drill_key_qc.py` and `29` `raise` statements in `slicer/ImplantVN/ImplantVNLib/logic/drill_key_step.py` -> **`0` untrusted input interpolations / `0` echo**.
  - Clean subprocess import with `sys.modules["pytest"] = None` -> **`STANDALONE_NO_PYTEST_IMPORT_OK True`**.

---

## Closure Verification of Prior `AUDIT_V2116R.md` Findings (5/5 CLOSED)

1. **`P1-1` (`ivn/drill_key_qc.py:1022-1068`, `_min_dist_origin_convex_poly_3d`) — CLOSED:**
   - Consecutive + wrap-around vertex deduplication (`||dp||^2 <= 1e-28`, lines `1027-1040`), recentered signed area `area2 = sum(dot(cross(clean[i] - r0, clean[i+1] - r0), u_hat))` (lines `1060-1063`), and strict edge-difference containment `all(dot(cross(ra, d), u_hat) * sgn > 0.0)` (lines `1064-1067`) eliminate both catastrophic cancellation and short-edge false-zero containment.
   - **Exact Re-Run of ALL Prior `AUDIT_V2116R.md` Repros:**
     - `2x2x2 mm` closed boxes touching `s_lo=9.0`, `s_hi=11.0`, `hp_s_hi=44.0`, and keyless `hp_s_lo=10.0` (`seeds 4000..4063`, `SE(3) 1000 mm`): **`0/64` flips** on all 4 configs (`max_SE3_err = 5.196e-14, 6.573e-14, 7.105e-14, 4.619e-14 mm`).
     - Closed adjacent-tooth tetrahedra touching `s_lo=9.0` at `y = 8 mm` (`seeds 3000..3063`) and `y = 20, 30, 60, 100, 150 mm` (`seeds 5000..5063`): **`0/64` flips** across all 6 distances (`max_err = 6.040e-14..8.527e-14 mm`).
     - Identity sub-ULP slab-grazing tetrahedron (`y = 20 mm, z_top = 9.0 + 5e-14` -> `+17.0 mm`) and far tiny horizontal triangle (`y = 50,000 mm` -> `+49,997.0 mm` in normal & keyless modes) both pass (`test_17`).
   - **New Independent Adversarial Fuzzing (`0` failures):**
     - **Exact `Fraction` 2D Oracle (`3,507` polygons under random `SO(3)`):** random 3–6 vertex convex polygons (`1,000`), far-tiny polygons at `r = 10..316,000 mm` with `w = 1e-13..1e-2` (`1,000`), near-boundary/duplicate-vertex polygons with `eps in [-1e-9..+1e-6]` (`1,000`), radial & tangential collinear degenerate triangles (`500`), plus empty / 1-vert / 2-vert / CW / huge (`500,000 mm`) / tiny (`1e-15 mm`) / skinny-sliver checks (`7`) -> worst error `1.164e-10 mm` at `r = 275,948.378 mm` (`4.2e-16` relative, `< 2 ULPs`), **`0` false zeros / `0` missed containments**.
     - **Radial Vertical & Slab-Straddling Triangles (`SE(3) 1000 mm`):** `8,000` direct radial collinear projections (`r = 8..500,000 mm`) -> `0/8,000` failures; `300x` each of radial in-slab, slab-straddling, far `50,000 mm`, keyless, and tiny-far-horizontal triangles -> `0/1,500` failures (`max_err <= 2.91e-11 mm`).
     - **Grazing-Delta Sweep (`960` `SE(3) 1000 mm` runs):** `delta in [-1e-12..+1e-9]` around `s_lo=9.0` & `s_hi=11.0` at `r in {3.5, 8.0, 50.0, 5000.0}` -> `0` `drill_key_min_clearance_mm` false zeros (`max_err = 1.819e-12 mm`).
     - **3D KKT & Broad-Phase Cross-Check:** `1,600` random 3D triangles (`400` each of `normal`, `keyless`, `thin_1e-4`, `thin_1e-12`) vs dense barycentric grid + Nelder-Mead (`max(exact - ref) <= 1.705e-13 mm`, and every case where `exact < ref` verified via 20,001-point edge sampling to be true global optimum beating Nelder-Mead); `200` random multi-triangle meshes broad-phase vs brute-force -> **`0` mismatches (`max_diff = 0.000e+00`)**.

2. **`P1-2` (`slicer/ImplantVN/ImplantVNLib/logic/drill_key_step.py:57,434-441`) — CLOSED:**
   - Duplicate `site_id` check upgraded to import-time bound `_ORIG_UNICODE_NORMALIZE("NFKC", ser["site_id"])`.
   - Verified `DrillKeyStepError("qc_results: DUPLICATE_SITE_ID")` across all `14` exact / NFC-NFD / NFKC duplicate pairs (`"R46"` vs `"\uff32\uff14\uff16"`, `"fi_46"` vs `"\ufb01_46"`, `"fl_46"` vs `"\ufb02_46"`, `"R46_2"` vs `"R46_\u00b2"`, `"R46"` vs `"R4\u2076"` / `"R4\u2086"`, `"IV_46"` vs `"\u2163_46"`, `"R1"` vs `"R\u2460"`, `"R 46"` vs `"R\u00a046"` / `"R\u200246"`, `"IMP-46"` vs `"IMP\uff0d46"` / `"IMP\ufe6346"`, NFC/NFD Vietnamese), even after monkeypatching `unicodedata.normalize` post-import. (See advisory `P3-1` below for non-NFKC Unicode dash lookalikes.)

3. **`P2-1` (`slicer/ImplantVN/ImplantVNLib/logic/drill_key_step.py:63-64,521`) — CLOSED:**
   - `_MAX_SUMMARY_NODES = 20_000` passed to `_ORIG_VALIDATE_NESTED(summary, max_nodes=_MAX_SUMMARY_NODES)` cleanly aligns with `_MAX_QC_ITEMS = 256`.
   - Verified worst-case `256` failing sites (`6` failure reasons each -> `11,810 / 20,000` nodes; mixed `255x6 + 1x MESH_TOPOLOGY_INVALID` covering all `7` distinct reason codes -> `11,809 / 20,000` nodes) succeed and serialize via `json.dumps(..., allow_nan=False)`, while `257` sites strictly fail closed with `DrillKeyStepError("qc_results: MAX_ITEMS_EXCEEDED")`.

4. **`P2-2` (`slicer/ImplantVN/ImplantVNLib/logic/drill_key_step.py:384-397`) — CLOSED:**
   - `object.__getattribute__(review_graph, ...)` is wrapped in `try ... except AttributeError: raise DrillKeyStepError("review_graph: INVALID_INTERNAL_CONTAINERS") from None`, with `"a" in raw_rg_dict` / `"log" in raw_rg_dict` and exact `dict`/`list` checks.
   - Verified `object.__new__(ReviewGraph)`, deleted `a`/`log`, wrong types, `EvilDict`/`EvilList`, and class-level `ReviewGraph.a`/`log` monkeypatching all raise `DrillKeyStepError("review_graph: INVALID_INTERNAL_CONTAINERS")` with `__cause__ is None` (zero unhandled `AttributeError`).

5. **`P3-1` (`ivn/drill_key_qc.py:788-789`) — CLOSED:**
   - Vertex-welding `scale` switched from `L_inf` to `SO(3)`-invariant `L_2` (`max(1.0, float(np.max(np.linalg.norm(v_w, axis=1))))`).
   - Verified `0/64` topology flips across `seeds 6600..6663` (`SE(3) 1000 mm`) on jittered unwelded inverted box (`gap <= 1.24e-9 < sqrt(3)*1e-9`), plus `test_20` gap-separation stability (`0/16` flips).

---

## Blocking Findings (P0 / P1)
- **None (`P0: 0`, `P1: 0`).**

---

## Non-Blocking Findings (P2 / P3)
- **`P3-1` (`slicer/ImplantVN/ImplantVNLib/logic/drill_key_step.py:437`, advisory) — Non-NFKC Unicode dash lookalikes accepted as distinct `site_id`s:**
  - `ivn/phi_f06_guard.py:103-105` defines `_DASH_MAP` for `U+2010..U+2015` and `U+2212` because NFKC collapses `U+FF0D`/`U+FE63` to `"-"` but leaves `U+2010` (`‐`), `U+2011` (`‑`), `U+2012` (`‒`), `U+2013` (`–`), `U+2014` (`—`), and `U+2212` (`−`) unchanged. Consequently, visually lookalike pairs such as `("IMP-46", "IMP\u201046")`, `("IMP-46", "IMP\u201346")`, and `("IMP-46", "IMP\u221246")` are accepted with `site_count=2` (case differences like `("R46", "r46")` are also distinct by design).
  - Non-blocking (no PHI/F06/governance/geometric impact; NFKC matches repo convention in `review.py` and peer `*_step.py` modules). Optional follow-up: translate `_DASH_MAP` after NFKC if visual dash-spoof deduplication is desired in multi-site chairside tables.

---

## Additional Verified Clean Areas
- **Unreferenced vertices:** Stray vertex on the cylinder axis does not cause false collision (`key_clr = +5.0 mm`), while `NaN` in an unreferenced vertex still raises `DrillKeyQCError`.
- **Full post-import monkeypatch & subclass defense:** Monkeypatching `dk._validate_stack_spec_dict`, `dk._validate_thresholds_dict`, `dk._validate_qc_instance`, `dk.validate_clean_identifier`, all `.validate` methods, `unicodedata.normalize`, and `ReviewGraph` fails closed across `evaluate_guided_mouth_opening_and_key_qc()`, `to_clean_dict()`, and `guided_mouth_opening_and_key_diagnostics()`; `EvilArray`/`EvilDict`/`EvilList`/`EvilStr`/`EvilFloat` all rejected.
- **Exact boundaries & extreme kinematics:** Zero thresholds (`margin=0, clr=0, tilt=0`) yield `0/32` flips across `SE(3) 1000 mm`; `180 deg` antiparallel tilt, `0 deg` tilt, and `drill_total_length < drill_stop_thickness` tight handpiece lower bound (`-min(R, 0.5*span) - 1e-9`) verified in both layers.

*Verification level: synthetic & randomized adversarial probes in host Python `3.14.6` (sandbox-isolated, `51 passed, 2 skipped`); Lead independently verified `53 passed` on `.venv` + headless `PythonSlicer 3.9.10` (`real_lower`/`real_upper`) at `ecc9298`; live Slicer GUI, Windows workstation, and clinical validation not performed (`ESTIMATED` / `draft_ai` / `requires_doctor_confirmation=True`); strictly read-only on code (only `docs/audit/AUDIT_V2116R2.md` created).*
