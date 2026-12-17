VERDICT: PASS
Audited Commit SHA: af25512e
Main Base SHA: c3d556a3
Finding Counts: P0: 0 | P1: 0 | P2: 0 | P3: 0

# AUDIT-V2174R4 · Opposite-Model Final Sign-Off (`V2-174 R5` 2-File Delta)

**Sign-off granted for technical merge consideration.** All four `AUDIT_V2174R3.md` findings (`1 P1 · 2 P2 · 1 P3`) are closed with zero regressions across both Python `3.14.6` (`.venv`, `NumPy 2.5.5`, `SciPy 1.18.1`) and headless 3D Slicer `PythonSlicer` `3.9.10` (`NumPy 1.26.4`, `SciPy 1.13.1`).

## 1. Git & Delta Provenance

- **Branch / Worktree**: `team/AUDIT-V2174` (`/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2174`)
- **Audited `HEAD`**: `af25512e2f454d68faefa810db998a288361ca97`
- **`main` Base**: `c3d556a3d78fcb4d9421d90e23be278744639a00`
- **Contract Integrity**: `git diff --stat main...HEAD -- tests/contracts/` is empty (verified empty against both merge bases `98bf9230` and `8998f54c`).
- **Clean Merge-Tree**: `git merge-tree --write-tree main HEAD` succeeded cleanly (`2f09bcc9c61c2d1bf7bbb4655fed54ff46751d88`).
- **Exact `89aa2f0a..HEAD` (`08859ba6..HEAD` source) Scope**:
  - `ivn/catalog.py` (`+35/-2`)
  - `ivn/geom/geometry.py` (`+266/-58`)
  - `tests/test_v2_174_xa_main_w16_p0_planner_catalog_slicer_hotfix.py` (`+332/-0`)
  - `outputs/agent_mailbox/to_claude/V2-174-P0-W16-PLANNER-SLICER_DONE.md` (`+9/-9`)
  - `0` edits to `tests/contracts/`, `ivn/safety_link.py`, `ivn/decision/adapter.py`, or `slicer/`.

## 2. Closure Verification of All 4 `AUDIT_V2174R3` Findings (Dual-Runtime)

Both `.venv/bin/python` (`3.14.6`) and headless `PythonSlicer` (`3.9.10`) imported `ivn` and `ImplantVNLib` strictly from this worktree under `LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1` and produced bit-identical outcomes:

- **`P1-1` (`ivn/catalog.py:989–1005,1031–1040,1315–1320,1456–1462`) — CLOSED**:
  - `_PHI_ID_GROUPED_RE` now protects 4-digit card/PAN groups (`4x3`..`4x5` across space/hyphen/slash) and `_PHI_ID_HYPHEN_CHAIN_RE` protects hyphen-chained digit runs (`>= 9` digits) prior to dimension masking (`mask_tech_dims=False`).
  - `_mask_bounded_tech_dim_match` rejects partial tail-stripping when preceded by any separator-connected digit (`_PHI_PRECEDING_DIGIT_RUN_RE`, aligned with `_GUARD_DIGIT_SEP_STRIP_RE`) or an explicit identifier/card/account/SSN/MRN/phone label (`_PHI_EXPLICIT_ID_CONTEXT_RE`).
  - Exact R3 witnesses (`ID 98-12-78-34-56 mm`, `Card 1111 2222 3333 4444 rpm`) plus 19 additional synthetic grouped/hyphenated/contextual/confusable/Unicode-dash ID, card, and phone + unit variants (tested in both JSON values and JSON keys, `42/42` probes) returned `status="INVALID_DATA"`, `phi_detected=True`, `clinic_unlock_allowed=False` with zero raw digit echo, while `15/15` valid commercial `mm`/`um`/`deg`/`Ncm`/`rpm` dimension lists passed (`READY_FOR_L6`, `phi_detected=False`, `clinic_unlock_allowed=True`).
- **`P3-1` (`ivn/catalog.py:1335`) — CLOSED**:
  - `max_int_digits` derives directly from `len(str(int(hi_val)))` (`_PHI_TECH_DIM_UNIT_MAX`), allowing `4` integer digits up to the declared inclusive `1000.0` `um`/`µm` and `5000.0` `rpm` caps while retaining `3` digits for `mm`/`cm`/`deg`/`Ncm`/`ml`/`cc`.
  - `Sizes 600, 800, 999 um`, `Sizes 600, 800, 1000 um`, `Sizes 1000, 750, 500, 250 um`, and `Sizes 200, 500, 800, 1000.0 um` all pass (`READY_FOR_L6`, `phi_detected=False`), while `Sizes 600, 800, 1001 um`, `Sizes 600, 800, 1000.01 um`, leading-zero tokens, `ID 600, 800, 1000 um`, and 4-digit card runs (`1111 2222 3333 4444 um`/`rpm`) fail closed (`9/9` negative controls).
- **`P2-1` (`ivn/geom/geometry.py:1168–1314,1846–1861,2401–2417`) — CLOSED**:
  - Replaced `blend_w`-dependent `surface_hit` branching in both `_eval_covariant_clearance_with_cache` and `clearance_to_structure(covariant=True)` with a single blend-weight- and roll-basis-independent closed-cylinder vs. voxel-Voronoi-box intersection (`_cylinder_intersects_mask_voxels` / `_box_intersects_cylinder_exact`), guarded by `d_coarse_min <= bound + 1e-6` (mathematically sound by K7 triangle + Jensen trilinear bounds whenever $\partial C \cap B_m \neq \emptyset$), plus $C^1$-blended `closest_vox`.
  - For the exact R3 `y²+z² = 0.25` witness (`101³` at `0.25 mm`, Ø4 L10, mask `[50,50,50]`, `a=(√0.75,0,0.5)`, `w=(-0.5,0,√0.75)`, `entry=(12.5,12.5,12.5)-5a-2.05w`, where analytic box-to-axis distance is `1.87925 mm < 2.0 mm`), planner, JSON replay (`ImplantPlan.from_dict`), direct covariant, and cached covariant geometry all return `0.0 mm, collision=True` and `decide` under `collision_canal == False` rejects **`9/9` SE(3) 1000 mm poses** on both runtimes.
  - Identical `9/9` pose invariance verified across `y²+z² in {0, 1e-12, 1e-6, 0.05, 0.15, 0.25-1e-15, 0.25, 0.25+1e-15}` (both grazing hit `offset_w=2.05 -> collision=True, 0 presented` and clear control `offset_w=2.25 -> collision=False, 1 presented`), a 20,000-trial 3D ULP cap/edge-graze probe (`0` false hits), and the prior `R2 P2-3` `[20,52,40]` witness (`0.390 mm, collision=False`, `0` presented at `>= 0.392 mm` across `9/9` poses).
- **`P2-2` (`ivn/geom/geometry.py:1098–1142,1634–1655,1777,2370`) — CLOSED**:
  - `_assert_covariant_cylinder_in_fov` (and mirrored collar-frustum analytic extents) computes cancellation-free closed-form radial extents via `math.hypot` on orthogonal unit-axis components **before** index clipping.
  - On the exact R3 witness (`entry=(10,1.998,5)`, `axis=(√(1-1e-12),0,1e-6)`, mask `[20,20,40]`, analytic `min y = -0.002 mm`) plus upper-bound (`y=23.002`) and tilted-z out-of-FOV controls, direct and cached covariant geometry raise `GeometryError("...FOV...")` (with and without `exact_axis_lps`) across **`9/9` SE(3) poses** on both runtimes (while planner and adapter return `(None, None)` across `9/9` poses).
  - Flush (`y=2.0`, `min y = 0.0 mm -> 0.390 mm, False`) and inside (`y=2.002`, `min y = +0.002 mm -> 0.388 mm, False`) positive controls succeed identically across **`9/9` SE(3) poses** in direct, cached, planner, and JSON replay on both runtimes.

## 3. Prior Controls, Real Demo Bundles & Gate Suites

- **Prior `AUDIT_V2174R2` Controls (Both Runtimes)**: `R2 P2-1` missing/stale `drill_mask_envelope_diameter_mm` raised `SafetyLinkError` with and without body mask while matching Ø2 (`0.247 mm, False` at `step=0.1 mm`) and default Ø4 (`0.0 mm, True`) succeeded in planner + JSON replay; `R2 P2-2` truncated `41³` sinus with Ø8 H2 collar gave `(0.0, True)` on `[11,20,26]`/`[20,20,20]` and `(None, None)` on `[0,0,0]`-only across `9/9` poses.
- **Mandatory Local BlueSky Demo Bundles (`real_lower`, `real_upper` on Both `3.14.6` & `PythonSlicer 3.9.10`)**:
  - `real_lower` (`450×550×550`, `0.2 mm`): FDI `47`, MRML IJK↔LPS/RAS affine round-trip error `0.0`, `9/9` SE(3) poses pair overlap `True`, out-of-FOV drill `(None, None)`, real canal crop Ø4 clearance `(0.304 mm, False)` across `9/9` poses and Ø8 collar `(0.0 mm, True)` at poses `0 & 8` in both planner and JSON replay.
  - `real_upper` (`262×394×394`, `0.35 mm`): FDI `25`, MRML affine round-trip error `0.0`, `9/9` SE(3) poses pair overlap `True`, out-of-FOV drill `(None, None)`, real upper-teeth crop Ø4 clearance `(2.338 mm, False)` across `9/9` poses and Ø8 collar `(1.058 mm, False)` at poses `0 & 8` in both planner and JSON replay.
- **Sequential Single-Thread Pytest & Gates**:
  - Required 6-suite sequential single-thread pytest (`test_v2_174`, `test_v2_164`, `contracts/test_de03_adapter.py`, `e2e/test_e2e_r46_r16.py`, `test_catalog.py`, `test_planner.py`): **`158 passed in 86.86s`**.
  - Extended geometry & batch equivalence sequential pytest (`tests/geom`, `tests/test_planner_equivalence.py`): **`211 passed in 62.74s`**.
  - `check_portability.py ivn slicer scripts`: `OK: 0 portability violations found.`
  - `check_windows_readiness.py ivn slicer scripts`: `Windows readiness: 286 files, 0 findings (advisory)`.
  - `check_wp_gate.py --wp V2-174-P0-W16-PLANNER-SLICER --base main`: `OK`.
  - `git diff --check main...HEAD`: clean.
  - Python `3.9` AST syntax check (`feature_version=(3, 9)`): `3/3` R5 delta `.py` files and `13/13` branch `.py` files clean.

## 4. Verification Level & Remaining Open Gates

Verified at **synthetic 9/9 SE(3) analytical regression** + **local anonymized BlueSky `real_lower`/`real_upper` demo bundles in headless `PythonSlicer 3.9.10` and Python `3.14.6`**. **Not clinical-ready**: interactive 3D Slicer GUI smoke, clinic Windows x64 workstation verification, and specialist clinical validation remain open downstream gates.
