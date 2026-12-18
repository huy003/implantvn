VERDICT: PASS
Audited Commit SHA: fccd196d
P0: 0 | P1: 0 | P2: 0 | P3: 0

# Independent Delta Cross-Audit — Wave B Batch 3 (`AUDIT-WAVEB-B3`)

- **Auditor:** Google Gemini 4 Neon (High) — independent cross-vendor delta auditor (`AUDIT-WAVEB-B3`)
- **Author under audit:** Anthropic `claude-opus-5-5-high` (`team/XA-INTEGRATION-MAIN @ fccd196d`, merged cleanly into `XA-VERIFY-FIXES @ 67145fd6`)
- **Base reference:** `main @ 95224e42`
- **Worktree:** `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/XA-VERIFY-FIXES` (read-only audit; only this uncommitted report file written)
- **Verification tier:** **synthetic + local headless demo smoke only — NOT Slicer GUI, Windows, or clinical validation.**

---

## 1. Scope & Clinical Governance Integrity (`git diff main...team/XA-INTEGRATION-MAIN`)

Exact diff stats (`95224e42...fccd196d`): **12 files changed, 224 insertions(+), 17 deletions(-)**.

- **Production code (1 file ONLY):**
  - `ivn/mesh_selfint.py` (`+47 / -0`)
- **Legacy test files (10 files ONLY):**
  - `tests/test_audit_a1121_22.py` (`+15 / -3`)
  - `tests/test_audit_v220.py` (`+3 / -1`)
  - `tests/test_guide_body.py` (`+21 / -7`)
  - `tests/test_k24_crown_axis.py` (`+15 / -1`)
  - `tests/test_v2_10_crown_guard_autoplan.py` (`+12 / -1`)
  - `tests/test_v2_38_final_parity_and_p2.py` (`+4 / -1`)
  - `tests/test_v2_41_report_drill_pdf.py` (`+27 / -0`)
  - `tests/test_v2_50_opus_p1_clinical_gates.py` (`+5 / -1`)
  - `tests/test_v2_57_reg_auto_and_crown_p0_p1.py` (`+6 / -1`)
  - `tests/test_v2_67_cross_wp_regressions.py` (`+4 / -1`)
- **Existing historical audit doc (1 file):**
  - `docs/audit/XA_INTEGRATION_MAIN_83bbea4.md` (`+65 / -0`)
- **Protected / governance files untouched (`0` edits confirmed):**
  - `tests/contracts/*` (0 edits)
  - `ivn/asc_emergence_qc.py`, `ivn/report_data.py`, `ivn/mesh_decimate.py`, `ivn/phi_f06_guard.py`, `ivn/guide_body.py`, `ivn/crown.py`, `ivn/mesh_qc.py`, `ivn/frames.py`, `ivn/review.py`, `ivn/report_guard.py`, and all other clinical gate modules (0 edits)

---

## 2. Production Code Audit: `ivn/mesh_selfint.py` (`+47` lines)

### Mathematical & Fail-Closed Analysis
- **Strictly additive hit routing:** Inside `self_intersections(..., check_patch=True)` (`L811-L817`), `cand = np.flatnonzero((shared >= 1) & (shared < 3) & ~h & ~c)` selects **only** currently non-hit (`~h`), non-exact-coplanar (`~c`), shared-vertex (`shared == 1`) or shared-edge (`shared == 2`) pairs. It can never clear an existing hit, and it never alters `cops` (`L819` still counts `int(c.sum())`).
- **No standalone false positives:** `_near_coplanar_shared` (`L716-L744`) never reports a hit on its own — it strictly routes near-coplanar shared-simplex pairs to `_coplanar_overlap`, which enforces strict positive-area 2D overlap (with exact rational fallback `_exact_coplanar_overlap_pair`). Clean flat fans and clean flat edge neighbours lie on opposite sides of their shared edge / disjoint wedges and remain `0` hits.
- **Scale-invariant 1-ULP Jacobian sensitivity bound:** For `det([e1, e2, rel]) = (e1 × e2) · rel`, the first-order coordinate perturbation bound for a 1-ULP rounding at coordinate magnitude `scale = max(|t1|, |t2|)` is:
  $$\text{sens} = \big(\|n\|_1 + \|e_2 \times \text{rel}\|_1 + \|\text{rel} \times e_1\|_1\big) \cdot \operatorname{ulp}(\text{scale}),$$
  with `_SHARED_COPLANAR_ULPS = 4.0`. This adapts automatically across translations (`0 / 1000 / 5000 mm`) while remaining orders of magnitude tighter than genuine macroscopic non-coplanar dihedral wedges (e.g., `5e-5 mm` off-plane tip yields `|det| / sens >> 1e7 >> 4.0`).
- **Numerical safety:** Wrapped in `np.errstate(over="ignore", invalid="ignore")`, rejects degenerate zero-area faces (`near &= n_l1 > 0.0`), and rejects non-finite coordinates/determinants (`np.isfinite(scale) & np.isfinite(det) & np.isfinite(sens)`).

### Independent `SE(3)` Adversarial Probe Results (Dual-Runtime)
Tested across 4 rigid poses — `origin` (`0 mm`), `rot_0mm` (arbitrary axis, `37.123456°`), `rot_1000mm` (`±1000 mm`, `73.7°`), `rot_5000mm` (`±5000 mm`, `141.9°`) — × 7 geometries (28 pose-geometry checks per runtime):

| Geometry | Expected (`check_patch=True`) | `.venv` Py 3.14.6 | `PythonSlicer` Py 3.9.10 |
|---|---|---|---|
| Clean closed box (`12` faces) | `0` hits (also `0` w/ `check_patch=False`) | `0` at all 4 poses (`0/1000/5000 mm`) | `0` at all 4 poses (`0/1000/5000 mm`) |
| Clean closed icosahedron (`20` faces) | `0` hits (also `0` w/ `check_patch=False`) | `0` at all 4 poses (`0/1000/5000 mm`) | `0` at all 4 poses (`0/1000/5000 mm`) |
| Clean closed revolved crown shell (`384` faces) | `0` hits (also `0` w/ `check_patch=False`) | `0` at all 4 poses (`0/1000/5000 mm`) | `0` at all 4 poses (`0/1000/5000 mm`) |
| Clean coplanar flat fan (`3` faces) | `0` hits (also `0` w/ `check_patch=False`) | `0` at all 4 poses (`0/1000/5000 mm`) | `0` at all 4 poses (`0/1000/5000 mm`) |
| Non-coplanar `5e-5 mm` off-plane shared-edge wedge | `0` hits (not misclassified as coplanar) | `0` at all 4 poses (`0/1000/5000 mm`) | `0` at all 4 poses (`0/1000/5000 mm`) |
| Rigidly-rotated coplanar **shared-edge** fold | `> 0` hits (`1`) | `1` at all 4 poses (`0/1000/5000 mm`) | `1` at all 4 poses (`0/1000/5000 mm`) |
| Rigidly-rotated coplanar **shared-vertex** fold | `> 0` hits (`1`) | `1` at all 4 poses (`0/1000/5000 mm`) | `1` at all 4 poses (`0/1000/5000 mm`) |

---

## 3. Line-by-Line Audit of All 10 Legacy Test Diffs (Zero Clinical Gates Weakened)

1. **`tests/test_audit_a1121_22.py`**: Adds explicit assertion that V2-121 refuses duck-typed stubs in `guide_pipeline._export` before writing any file (`assert not out.exists()`), then runs the relabel-failure test on a genuine `PreparedGuide` from `run_guide_pipeline(..., prepare_only=True)`. **Gate intact / test strengthened.**
2. **`tests/test_audit_v220.py`**: Supplies `actor_provider=lambda: "clinician-1"` to the test panel stub to satisfy V2-166 refusal of AI/unidentified actors on window edits. **Gate intact.**
3. **`tests/test_guide_body.py`**: Updates 4 tests for V2-135 per-iteration Taubin foldover fail-closed rejection: explicitly asserts `GuideBodyError` (`foldover|gấp ngược`) on fold-inducing `SmoothSpec(4, 0.5, -0.53)` and `bsr_observed_taubin(4.0)` on this thin phantom, then isolates post-hugging self-intersection remeasurement (via explicit piercing hook), decimation checks, dense sampling, and `require_converged=True/False` without the smoother masking them. **Gate intact / explicit foldover assertions added.**
4. **`tests/test_k24_crown_axis.py`**: Keeps `GOLDEN_SHA256` (`473b25b0...`) unchanged and strips the 4 V2-174+V2-164 optional catalog fields (`platform_diameter_mm`, `collar_height_mm`, `apex_diameter_mm`, `apical_dome_height_mm`) **only when `None`** (`if k in d and d[k] is None: del d[k]`), so any non-`None` change still breaks the digest and all poses/metrics remain bit-identical. **Gate intact.**
5. **`tests/test_v2_10_crown_guard_autoplan.py`**: Strips finished `"__vns_bsr"` suffix to pass planner-form candidate ids satisfying V2-125 P1-07 payload validation, AND adds an explicit fail-closed regression test verifying forged `"__vns_bsr"` payload ids are still refused (`refined == ()`). **Gate intact / test strengthened.**
6. **`tests/test_v2_38_final_parity_and_p2.py`**: Switches debounce/version test from `workflow_mode="demo"` to `"audit"` (with `step_available` stubbed `True`) to respect V2-161 R2 prohibition against mutating `ReviewGraph` in demo mode. **Gate intact.**
7. **`tests/test_v2_41_report_drill_pdf.py`**: Provides synthetic doctor-approved measurement/safety values (`_v241_approved_values()`, no PHI) and keeps synthetic canal slab below the 10 mm apex so V2-161 R2 mandatory nerve measurement passes and post-gate bad-kit refusals are exercised for their intended cause. **Gate intact.**
8. **`tests/test_v2_50_opus_p1_clinical_gates.py`**: Updates undo/redo assertions to verify V2-153 invariant that both undo and redo keep `user_edited=True` and `requires_doctor_confirmation=True` armed. **Gate intact / assertion strengthened.**
9. **`tests/test_v2_57_reg_auto_and_crown_p0_p1.py`**: Accepts V2-129's earlier `_validate_closed_outward_mesh` refusal (`self-intersecting|closed outward mesh`) while strictly asserting `"self-intersecting"` in `str(err.value)` or `str(err.value.__cause__)` and preserving `verts` immutability. **Gate intact.**
10. **`tests/test_v2_67_cross_wp_regressions.py`**: Same V2-129 alignment (`self-intersecting|closed outward mesh`) with explicit `"self-intersecting"` cause-chain check. **Gate intact.**

---

## 4. Dual-Runtime Verification & Static Gates

Environment: `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1`, `IMPLANTVN_DEMO_BUNDLE_DIR` & `IVN_EXTERNAL_SAMPLES_DIR` set to `/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`. Both runtimes verified `ivn.__file__ == /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/XA-VERIFY-FIXES/ivn/__init__.py`.

| Check | Runtime / Tool | Result |
|---|---|---|
| Core hardening regression suite (7 required files) | `.venv` Python 3.14.6 (`pytest -q -n 4`) | **439 passed** in 77.12s (0 failed, 0 skipped) |
| Remaining 8 edited legacy test files (100% coverage of all 10 edited test files) | `.venv` Python 3.14.6 (`pytest -q -n 2`) | **349 passed** in 1006.43s (0 failed, 0 skipped) |
| `SE(3)` adversarial probe (`ivn/mesh_selfint.py`, `0/1000/5000 mm`) | `.venv` Python 3.14.6 | **PASS** (28/28 pose-geometry checks) |
| Headless Slicer hardening regression suite (`test_v2_126_...`, `test_audit_v208.py`) | `PythonSlicer` 3.9.10 (`-q -o addopts=""`, 7-dir `PY_CACHED`) | **224 passed** in 14.69s (0 failed, 0 skipped) |
| `SE(3)` adversarial probe (`ivn/mesh_selfint.py`, `0/1000/5000 mm`) | `PythonSlicer` 3.9.10 (7-dir `PY_CACHED`) | **PASS** (28/28 pose-geometry checks) |
| Python 3.9 AST parse (`feature_version=(3, 9)`) | `.venv` `ast.parse` on all 11 edited `.py` files | **PASS** (`11/11` files) |
| Portability gate | `scripts/check_portability.py` | **PASS** (`0` violations) |
| Windows readiness gate | `scripts/check_windows_readiness.py` | **PASS** (`340` files, `0` findings) |
| Diff whitespace/conflict check | `git diff --check main...team/XA-INTEGRATION-MAIN` | **PASS** (`0` issues) |

---

## 5. Findings & Verification Tier Disclaimer

- **Findings:** `P0: 0 | P1: 0 | P2: 0 | P3: 0`.
- **Verification Tier Disclaimer:** All evidence in this audit is **synthetic + local headless demo smoke only — NOT Slicer GUI, Windows workstation, or clinical validation**. No patient PHI was accessed or stored, and no clinical approval was granted.
