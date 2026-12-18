# Independent Delta Cross-Audit — Wave20-Geom P1 (`team/WAVE20-GEOM-P1`)

- **Audited Commit SHA:** `aae9666202d7c12d45975feb6f576e2d5dfc9da7` (`aae96662`)
- **Base (`main`) SHA:** `a3603ee77f3d626c27ec214037dded565564f04a` (`a3603ee7`)
- **Author:** Anthropic Claude Opus 5.5 High
- **Independent Auditor:** Google Gemini 4 Neon (High) — Delta Cross-Auditor
- **Worktree:** `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-WAVE20-GEOM-P1`
- **VERDICT: PASS**
- **Findings:** `P0: 0 | P1: 0 | P2: 0 | P3: 0`

---

## 1. Diff Hygiene, Contract & Clinical Gate Integrity

- **Changed files (`main..aae96662`):** 11 files (`+578 / -70` lines):
  - Core modules (4): `ivn/metal_artifact_qc.py`, `ivn/overdenture_locator_qc.py`, `ivn/socket_engagement_qc.py`, `ivn/mesh_qc.py`
  - Slicer logic mirrors (2): `slicer/ImplantVN/ImplantVNLib/logic/metal_artifact_step.py`, `slicer/ImplantVN/ImplantVNLib/logic/overdenture_locator_step.py`
  - New Wave20 regression suite (1): `tests/test_wave20_geom_p1_metal_locator_socket_mesh.py` (`406` lines)
  - Adapted legacy tests (4): `test_v2_111_immediate_socket_engagement_qc.py`, `test_v2_146_cbct_metal_artifact_scatter_qc.py`, `test_v2_148_overdenture_locator_retention_qc.py`, `test_v2_171_xa_core_geo6_p0_ekb_xnav_core_hotfix.py`
- **`tests/contracts/` edits:** `0` (`git diff --name-only main..aae96662 -- tests/contracts/` empty).
- **Clinical / F06 / PHI / `ReviewGraph` gates:** Zero relaxations, zero bypassed guards, zero weakened failure thresholds.
- **Audit of the 4 adapted legacy tests:**
  1. `test_v2_111`: Widened analytical phantom mesiodistal `bone_x` `(-6, 6) -> (-7.5, 7.5)` and set `probe_max_mm=10.0` on the oblique 14 mm-wide void fixture so `±90°` rays reach the lateral wall instead of truncating at the artificial box boundary. Thresholds untouched.
  2. `test_v2_146`: Updated analytic & brute-force oracle expectations (`test_02`, `test_03`, `test_08`, `test_19`) from legacy vertical `phi - t` to Lipschitz-normalised `phi / sqrt(1 + k^2) - t` and `h_tot = h + t * L`. Thresholds untouched.
  3. `test_v2_148`: Widened fixture `available_flange_half_width_mm` on tilted PASS / divergence-isolation fixtures (`4.5 -> 5.6`, `5.0 -> 5.5`, `4.6 -> 5.6`, `7.0` for 25° divergence-only isolation) and updated closed-form rim overhead / flange-wall expectations (`test_01`, `test_05`, `test_14`). All clinical failure gates remain strict (`FAIL` tests still fail on exact reasons).
  4. `test_v2_171`: Updated `test_p1_6` `scale` from `max(1.0, offset + 20.0)` to `30.0` (true bbox extent) to match translation-invariant welding `1e-9 * max(1, extent)`.

---

## 2. Adversarial 3D Geometry & Mathematical Probes

Executed via `/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python` (`ivn.__file__` verified inside audit worktree):

| Item | Probe Scope & Independent Oracle | Key Quantitative Results | Status |
|---|---|---|---|
| **P1-1** `metal_artifact_qc.py` + `metal_artifact_step.py` | 710 point-sphere & 3D oblique segment cases across cone half-angles `0°, 10°, 20°, 30°, 44°` (core, corner, flare, `±z`) + 10,000-pt Fibonacci sphere oracle + exact 2D `(rho, |z|)` Euclidean distance oracle + `SE(3)` 1000 mm + Slicer step mirror (`_slab_clearance_and_intervals`, `metal_artifact_diagnostics`) | `false_PASS = 0 / 710`; `max_overestimate_outside_Z = 1.776e-15 mm` (strict Lipschitz lower bound `phi / L - t <= dist(x, Z) - t`); `max_step_diff = 0.000e+00 mm`; `max_se3_diff = 4.841e-14 mm` | **PASS** |
| **P1-2** `overdenture_locator_qc.py` + `overdenture_locator_step.py` | 3,600-sample 3D tilted-cylinder rim oracle across `θ ∈ {0°, 10°, 20°, 25°, 45°, 60°, 75°, 89°}`, 4 aspect ratios `(5.0, 2.75)`, `(1.0, 5.0)`, `(8.0, 2.0)`, `(0.01, 2.5)`, and in-plane (`0°`), oblique (`37°`), & out-of-plane (`90°` mesiodistal) tilt azimuths + `SE(3)` 1000 mm + step mirror (`_reach_bl`, `overdenture_locator_diagnostics`) | `max_overhead_err = 1.439e-06 mm`, `max_flange_reach_err = 5.469e-07 mm` (pure 3600-sample rim discretization); `_housing_horizontal_reach` equals exact $\max_{\|\mathbf{e}\|=1,\mathbf{e}\perp\mathbf{e}_{\text{occ}}} \max_{\mathbf{p}\in C}(\mathbf{p}\cdot\mathbf{e})$ and satisfies `reach >= max(max_bl, max_md, hous_r)` everywhere (including flat cylinder past stationary point $\sin\theta = H/\sqrt{H^2+r^2}$ via `hypot(H, r)` cap); `max_step_diff = 0.000e+00 mm`; `max_se3_diff = 6.573e-14 mm` | **PASS** |
| **P1 SE-1** `socket_engagement_qc.py` | Intact socket + 10 full-thickness dehiscence wedges (`±35°, ±45°, ±60°, ±75°, ±85°`, `±6°` wide) at identity & `SE(3)` 1000 mm + 5 sub-voxel `±2°` narrow wedges + `90°` boundary + `110°` palatal control + Nyquist ray-gap check | All `±35°..±90°` buccal wedges caught (`FAIL`, `BUCCAL_PLATE_THIN_OR_DEHISCENCE`, `plate = 0.0 mm` on voxel-clean wedges, `0.00024–0.06599 mm` on sub-voxel `±2°` wedges); `±30°` jumping gap (`1.4641 mm`) and apical engagement (`4.0000 mm`) unchanged (`< 1e-9`); palatal `110°` wedge does not leak (`plate = 2.0 mm`); Nyquist spacing strictly met (`0.1244 mm <= 0.1250 mm` at `0.25 mm` spacing, `n_nyq = 203 <= 3073`) | **PASS** |
| **P1-4** `mesh_qc.py` | `_weld_coincident_vertices_for_topology` & `check_mesh` at `T ∈ {0, 1e3, 1e6} mm` + random `SE(3)` rotations on `5e-7 mm` sliver edges, 3-sheet T-junction near-coincident seams (`extent = 30 mm` & `1 mm`), asymmetric 1004-vertex cluster, and `0.9*tol` / `1.1*tol` weld-boundary stability | Zero verdict flips across `T = 0, 1e3, 1e6 mm` and `SE(3)`: sliver stays `degenerate_faces = 0, non_manifold_edges = 0, ok = True`; near-coincident seams stay `non_manifold_edges = 1, ok = False` (including unit-extent `eps = 5e-10 mm` at `T = 1e6 mm`); `0.9*tol` welds & `1.1*tol` stays separate across all translations | **PASS** |

---

## 3. Dual-Runtime Test Suites & Static Gates

1. **`.venv` Python 3.14.6** (`IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`, `ivn` verified in audit worktree):
   - Command: `pytest -q -n 2 tests/test_wave20_geom_p1_metal_locator_socket_mesh.py tests/test_*metal_artifact*.py tests/test_*overdenture*.py tests/test_*socket_engagement*.py tests/test_*mesh_qc*.py tests/test_v2_171_xa_core_geo6_p0_ekb_xnav_core_hotfix.py`
   - Output: **`400 passed in 196.23s (0:03:16)`**
2. **Headless `PythonSlicer` 3.9.10** (`/Users/dinhphuhuy/Applications/Slicer.app/Contents/bin/PythonSlicer`, `-o addopts=""`, no `-n`, `ivn` verified in audit worktree):
   - Command: `pytest -q -o addopts="" tests/test_wave20_geom_p1_metal_locator_socket_mesh.py`
   - Output: **`13 passed in 24.59s`**
3. **Static Gates:**
   - Python 3.9 AST parse (`feature_version=(3, 9)`): **`11/11` OK**
   - `scripts/check_portability.py`: **`OK: 0 portability violations found.`**
   - `scripts/check_windows_readiness.py`: **`Windows readiness: 342 files, 0 findings (advisory)`**
   - `git diff --check main..aae96662`: **Clean (exit 0, 0 findings)**

---

## 4. Verification Tier Disclaimer

- **Verified tier:** Synthetic analytic phantoms, independent 3D mathematical oracles, static analysis, and headless dual-runtime unit/regression execution (`.venv` Python 3.14.6 + headless `PythonSlicer` 3.9.10 on macOS).
- **NOT verified by this audit:** Interactive 3D Slicer GUI / MRML session on `real_lower`/`real_upper`, Windows workstation runtime, or clinical/doctor validation.
