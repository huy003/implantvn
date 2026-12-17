VERDICT: PASS
Audited Commit SHA: 61d4c53a
Main Base SHA: 928757dd
Finding Counts: P0: 0 | P1: 0 | P2: 0 | P3: 1

# AUDIT-V2173R4 · V2-173 R5 Cross-Ecosystem Final Sign-Off

**Approve technical merge.** `V2-173 R5` (`61d4c53a0df512976bf05a7f838ad3ffce0be4a8`, 1-file production delta over `9bb2b606` in `ivn/crestal_depth_qc.py` plus `test_21` in `tests/test_v2_173_xa_main_w16_p0_qc_and_mesh_ops_hotfix.py`) closes `AUDIT_V2173R3.md` `P2-1` without regressing any prior `R4` 9-pose rotated controls or `real_lower`/`real_upper` local BlueSky demo crest controls. Core QC (`evaluate_crestal_platform_depth_qc`) and Slicer diagnostics (`crestal_platform_depth_diagnostics`) agree across both `.venv` Python `3.14.6` (`numpy 2.5.5`) and headless `PythonSlicer` `3.9.10` (`numpy 1.26.4`).

## 1. Git & 1-File Delta Verification

- **Audited `HEAD`:** `61d4c53a0df512976bf05a7f838ad3ffce0be4a8` (`61d4c53a`)
- **`main` Base:** `928757dd01144f9950eb90e3f8da7af38fe58816` (`928757dd`)
- **Contract Diff (`git diff --stat main...HEAD -- tests/contracts/`):** Empty (`0` contract edits).
- **Merge Simulation (`git merge-tree --write-tree main HEAD`):** Clean exit `0`, tree `6b65cd8610c11d7a39e1e4864057e564da8d435e`.
- **Delta Scope (`9bb2b606..HEAD`):** Only `ivn/crestal_depth_qc.py` (`+34/-18`) and `tests/test_v2_173_xa_main_w16_p0_qc_and_mesh_ops_hotfix.py` (`+32`).
- **Source Audit (`ivn/crestal_depth_qc.py:1367–1380, 2156–2206`):**
  - Replaces isotropic scalar vertex/platform norms with componentwise coordinate half-ULP tuples `_half_ulps(point) = (0.5*ulp(x), 0.5*ulp(y), 0.5*ulp(z))` projected onto the world-space edge normal `normal = abs((dy_e * u_hat - dx_e * v_hat) / seg_len)` (`seg_len > 1e-14` guaranteed by `_segment_circle_roots_stable`).
  - Propagates both endpoint convex-combination normal rounding (`edge_err = max(normal @ wa_err, normal @ wb_err)`) and opposite-sign platform center rounding (`center_err = min(normal @ plat_err, plat_radial_err)`) into `world_err`, while retaining the existing `1.15 * max(hypot(...))` guard and adding `4.0 * u_64 * (local_scale + radius)` into `eps_d`.

## 2. Dual-Runtime Independent Probes (`.venv` Python 3.14.6 & Headless `PythonSlicer` 3.9.10)

Both runtimes resolved `ivn.__file__` and `ImplantVNLib.__file__` strictly inside `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2173`.

### 2.1 `AUDIT_V2173R3.md` `P2-1` Translated R2 Quad (`R = 2.0 mm`, `axis = (0, 0, -1)`, `b = -2.4 mm`)

Tested at rigid translations `(0, 0, 0)`, `(0, 300, 0)`, `(0, 500, 0)` (plus `(0, -300, 0)`, `(0, -500, 0)`, `(0, 1000, 0)`), with `a = 2 cos(pi * 1e-4 * (1 + ppm * 1e-6))`. Identical outputs observed in both Python `3.14.6` and `PythonSlicer` `3.9.10`:

| Control (`ppm`) | Translation (mm) | Stored Edge Distance (mm) | Reported Coverage | Coverage Uncertainty | Core & Slicer Diagnostics | Mean Depth (mm) |
|---|---|---|---|---|---|---|
| `-1 ppm` | `(0, 0, 0)` | `1.9999999013041543` | `0.0` | `3.2621874820051874e-12` | `UNKNOWN` / `UNKNOWN` | `null` |
| `-1 ppm` | `(0, 300, 0)` & `(0, 500, 0)` | `1.9999999013041361` | `0.0` | `3.1496975233001068e-11` | `UNKNOWN` / `UNKNOWN` | `null` |
| `0 ppm` (floor) | `(0, 0, 0)` | `1.9999999013039569` | `0.0` | `3.2621842233938509e-12` | `UNKNOWN` / `UNKNOWN` | `null` |
| `0 ppm` (floor) | `(0, 300, 0)` & `(0, 500, 0)` | `1.9999999013039087` | `0.0` | `3.1496938952006436e-11` | `UNKNOWN` / `UNKNOWN` | `null` |
| `+1 ppm` | `(0, 0, 0)` | `1.9999999013037595` | `1.0000009996061494e-4` | `3.2621809574530979e-12` | `PASS` / `PASS` | `0.5000000657974937` |
| `+1 ppm` | `(0, 300, 0)` & `(0, 500, 0)` | `1.9999999013037382` | `1.0000011075951692e-4` | `3.1496911741342751e-11` | `PASS` / `PASS` | `0.5000000657975079` |

At `+300/+500 mm` on the exact floor (`0 ppm`), the updated coverage uncertainty (`3.1497e-11`) strictly bounds the `+2.4368e-11` raw arc overshoot above `1e-4`, withholding `mean_subcrestal_depth_mm` (`None`) and returning `UNKNOWN` (`NO_CRESTAL_SURFACE_COVERAGE`) in both core QC and Slicer diagnostics.

### 2.2 Prior R4 9-Pose `SE(3) 1000 mm` Rotated Controls (Zero Regression)

Across all 9 W16 `SE(3) 1000 mm` poses (`strip` and `cap`, including Pose 5 and Pose 8) in both runtimes:

- `strip` (`0.999999`, `1.0`, `1.000001`): `UUUUUUUUU` (`mean=None`), `UUUUUUUUU` (`mean=None`), `PPPPPPPPP` (Pose 5 `mean=1.0000000041115424` / `1.000000004112809`, Pose 8 `mean=1.0000000041117356` / `1.000000004111451`).
- `cap` (`0.999999`, `1.0`, `1.000001`): `UUUUUUUUU` (`mean=None`), `UUUUUUUUU` (`mean=None`; Pose 5 `unc=7.424278e-11`, Pose 8 `unc=6.513117e-11`), `PPPPPPPPP` (Pose 5 `cov=1.00000075888e-4 > 1e-4 + 7.424273e-11`, `mean=0.500000065797475`; Pose 8 `cov=1.00000075438e-4` / `1.00000075325e-4 > 1e-4 + 6.513113e-11`, `mean=0.500000065797451`).
- 4-chord grazing ring (`0.25e-4 * 4`): `UUUUUUUUU` (`9/9 UNKNOWN`, `mean=None`).
- Witnessed local exposure violation on exact near-tangent cap: `FFFFFFFFF` (`9/9 FAIL`, `mean=None`, both `CRESTAL_EXPOSURE_EXCEEDED` and `NO_CRESTAL_SURFACE_COVERAGE`).

### 2.3 Local BlueSky Demo Bundles (`real_lower` & `real_upper`)

Verified in both `.venv` Python `3.14.6` and headless `PythonSlicer` `3.9.10` with `ReviewGraph` immutability, `ESTIMATED` / `draft_ai` / `requires_doctor_confirmation=True`, and `SE(3) 1000 mm` invariance:

- **`real_lower` (`Site-46`, `6796` faces, `34` crest hits):** `cov=0.907878`, subcrestal depth `(-1.680313, 3.444888, 7.198267) mm`, soft tissue `1.319687 mm`, `SE(3)` max metric drift `4.352e-14 mm` (Py3.14) / `4.463e-14 mm` (PythonSlicer), core & diagnostics `FAIL`.
- **`real_upper` (`Site-16`, `8860` faces, `22` crest hits):** `cov=1.000000`, subcrestal depth `(-5.488831, 1.901375, 7.161964) mm`, soft tissue `-2.488831 mm`, `SE(3)` max metric drift `1.994e-13 mm` (Py3.14) / `2.003e-13 mm` (PythonSlicer), core & diagnostics `FAIL`.

## 3. Informational Caveat (`P3-1`, Non-Blocking)

- **`P3-1` · Theoretical 3D diagonal componentwise rounding cap in `center_err` (`ivn/crestal_depth_qc.py:1372, 2163`):** `center_err = min(float(normal @ plat_err), plat_radial_err)` caps the platform-center normal half-ULP projection at `1.15 * 0.5 * ulp(hypot(*plat_center))` so that 1000 mm rotated `+1 ppm` controls (e.g., Pose 5 margin `+1.65e-12`) remain above the effective floor. In binades where `ulp(x) == ulp(y) == ulp(z) == ulp(||P||)` (such as near `(260, 260, 260)` mm with `normal = (1, 1, 1)/sqrt(3)`), `eps_d` budgets `~3.071` coordinate half-ULPs against the worst-case theoretical 6-coordinate anti-correlated corner of `2 * sqrt(3) ≈ 3.464` half-ULPs. An empirical 200-step rigid rotation + translation sweep across `[256, 295] mm` along `(1, 1, 1)/sqrt(3)` produced `0/200` flips (`UNKNOWN` throughout). Informational only; does not block merge.

## 4. Test Suites & Repository Gates

Note: `resource_guard.py` invokes `/usr/bin/top`, which is blocked (`EPERM`) inside the macOS Seatbelt sandbox while external `BypassSandbox` reviewer credentials were expired; all test and runtime executions were run sequentially in-sandbox under the identical `/tmp/ivn_py_slot_*` and `/tmp/ivn_slicer.lock` `fcntl.flock` locks and `THREAD_CAP_ENV` (`*=1`) thread caps.

- **4-Suite Targeted QC Pytest** (`tests/test_v2_173_xa_main_w16_p0_qc_and_mesh_ops_hotfix.py`, `tests/test_v2_133_crestal_platform_depth_and_soft_tissue_qc.py`, `tests/test_v2_116_guided_mouth_opening_and_drill_key_qc.py`, `tests/test_v2_115_mucosa_guide_seating_and_flange_undercut_qc.py`): **`171 passed in 54.79s`**.
- **Portability (`scripts/check_portability.py ivn slicer scripts`):** `OK: 0 portability violations found.`
- **Windows Readiness (`scripts/check_windows_readiness.py ivn slicer scripts`):** `Windows readiness: 286 files, 0 findings (advisory)`.
- **WP Gate (`scripts/check_wp_gate.py --wp V2-173-P0-W16-QC-MOPS --base main`):** `OK: WP V2-173-P0-W16-QC-MOPS passed anti-shortcut & anti-overfit gate.`
- **Whitespace / Conflict Check (`git diff --check main...HEAD`):** Clean (exit `0`, empty output).
- **Python 3.9 AST Syntax (`feature_version=(3, 9)` on all 11 changed `.py` files vs `main`):** `AST_39_OK 11`.

## 5. Verification Tier & Limitations

Verified at the **synthetic analytical + local `real_lower`/`real_upper` demo bundle (`Python 3.14.6` & headless `PythonSlicer 3.9.10` on macOS ARM64)** technical tier only. Live Slicer GUI interaction, Windows x64 clinic workstation execution, and clinical validation / clinician sign-off have **not** been performed; this prototype is **not clinical-ready** and must not be used for patient treatment.
