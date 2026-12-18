VERDICT: FAIL
Audited Commit SHA: 71b4e27f
P0: 0 | P1: 2 | P2: 1 | P3: 0

# AUDIT-V2132R7 — V2-132 R8 Cross-Ecosystem Delta Sign-Off

Hold sign-off on `team/V2-132` R8 (`71b4e27f`, merged cleanly into `AUDIT-V2132` HEAD `5c7dcd95`). Scope integrity, all static/WP gates, `187/187` pytest cases on both `.venv 3.14.6` and headless `PythonSlicer 3.9.10`, all R5 `P0-1` concave-fossa/overhang/frustum-plateau controls (`P0: 0`), and all exact `AUDIT_V2132R6` `P1-1` roof-exit ridge and sloped-canine-edge repros pass cleanly. However, independent adversarial 3D probing of R8's facial-crest walk (`_compute_facial_incisal_margin_mm`) exposes **2 P1** defects — both producing **false-safe `FAIL -> PASS` esthetic-zone flips** (plus inverted `platform_y` monotonicity and a `0.550000 mm` `SE(3)` rigid-pose cliff at the binary `45°` step-chord boundary) — alongside **1 P2** conservative fail-closed limitation on coarse 2-facet downhill roof bends / 4-sided low-angle summit wear facets, identically reproduced on both runtimes across `0`, `1000`, and `5000 mm` `SE(3)` poses.

## R6 Closure Matrix (Both Runtimes: `.venv 3.14.6` & `PythonSlicer 3.9.10`, `SE(3) 0/1000/5000 mm`)

| Prior ID | Status | Verified Behavior on `71b4e27f` |
| :--- | :--- | :--- |
| **R5 `P0-1`** | **CLOSED (UNCHANGED)** | Concave fossa overhang `y_w = 1.05 / 1.10 / 1.20` -> `0.050000 / 0.100000 / 0.150000 mm FAIL` (`drift <= 1.4e-13`); planar `19.2°` fossa cusp both outside disk (`y = 1.15`) and inside disk (`y = 0.80 -> 1.15`, `R = 1.0`) -> `0.150000 mm FAIL` (`drift <= 2.4e-14`); `10°` frustum plateau (`r_top = 0.75`) -> `0.000000 mm FAIL`; `py >= 1.039746` (`roof -> flank` shoulder) remains Coordinator-approved fail-closed `0.000000 mm FAIL`. |
| **R6 `P1-1`** | **CLOSED** (with `P2-1` note) | All 5 roof-exiting gentle ridges (`θ = 0.5°, 2.0°, 5.0°, 9.5°, 15.0°` at `y = 0.2`), symmetric `±5°` gable (`y = 0.2` & `y = 1.2`), flat ridge past rim (`y = 1.2`), opposite-side gable exit (`py = 1.6 -> 1.600000 mm PASS`), 3-facet smooth convex dome (`3.200000 mm PASS`), and mesiodistally tilted canine flank-to-roof edges (`t = -0.8, -0.5, -0.3, +0.5` -> `1.939316 / 1.941550 / 1.942467 / 1.941550 mm PASS`, plus suite `hx = 3.5/4.0` exact `2.016830 / 2.019127 / 2.020070 mm`) pass across `0/1000/5000 mm` `SE(3)` (`drift <= 2.2e-13`). Coarse 2-facet downhill bends / 4-sided chamfered flat caps remain conservative fail-closed (see `P2-1`). |
| **R6 `P1-2`** | **PARTIAL -> NEW `P1-1`, `P1-2`** | Exact R6 single-run 2-seg bulge, 5-pt smooth arc, 2-seg groove, monotonic 7-pt subgingival CEJ arc (`ADV2b`), and mid-height bulge (`ADV3a`, `z = 2.50..2.58`) climb to `(3.5, 5.2)` (`0.60 FAIL / 1.80 FAIL / 3.00 PASS`); R6 2-cusp premolar (`py = +1.05/+0.95/-1.00 -> mrg = 1.95/2.05/4.00 mm`, `-1.00 PASS`) and tapered wall (`py = 2.0/2.5/2.95/3.05 -> mrg = 0.70/0.20/0.00/0.00 mm`) are `f_exit`-independent; suite regressions (`0.10` incisor, `5.5°` bevel `1.00`, `B1a/b/c`, `15°` vault `2.50`) hold. **Fails false-safe (`FAIL -> PASS`) on 2-ripple cervical S-curve emergence contours (`P1-1`) and on `chord > 45°` two-cusp teeth (`P1-2`).** |
| **R6 `P2-1`** | **INTENTIONAL LIMIT** | Conservative air-side over-rejection on `>45°` inner fossa walls / tall oblique cusps left unchanged per Coordinator direction to preserve `P0-1` fail-closed safety (not re-filed as P0/P1). |

## Open Findings (Both Runtimes, `SE(3) 0/1000/5000 mm`, `eq=True`)

### P1-1 — Crest walk aborts at `crest = 0` on 2-ripple cervical emergence / CEJ groove contours, flipping `1.60 / 1.80 mm FAIL -> 2.10 / 2.30 mm PASS` (`ivn/asc_emergence_qc.py:2245-2266`)
- **Root cause:** At a shallow run `i..run_end`, `top` (`lines 2249-2251`) scans only the single immediately following `> 20°` run and stops at the next `<= 20°` segment. On an anatomical S-curve cervical emergence contour (subgingival convexity rising `> 20°` between a cervical margin roll and a shallow CEJ depression before the primary `4.0 mm` labial crown wall), `c_top` is evaluated at the `1.21 mm` cervical ripple rather than the `5.20 mm` labial crest. Both `step - c_base < c_top - step` (`1.16 < 0.05`) and `chord > 45°` (`9.9° > 45°`) evaluate `False`, falling through to `line 2261` (`if following > steep: break`) and terminating at `crest = 0` (`(4.00, 1.14)`), completely skipping the `4.0 mm` tall `89.7°` labial wall `(3.52, 1.21) -> (3.50, 5.20)`.
- **Repro (`ADV2a_cerv_S_curve_groove`, `prof_yz = [(-3.5,0),(4.0,0),(4.0,1.14),(3.70,1.16),(3.60,1.21),(3.52,1.21),(3.50,5.20),(-3.5,5.20)]`, `half_x=3.5, piv=1.0, α=0°, R=0.5, is_esthetic=True, min_facial_margin=2.0, min_wall=0.4, max_cos=0.1`, true crest `(3.50, 5.20)`):**
  - `py = 1.40` (true margin **`1.600000 mm` FAIL**) -> **`status = "PASS"`, `mrg = 2.100000 mm`** (`+0.50 mm` false-safe flip, `drift = 5.2e-14`).
  - `py = 1.20` (true margin **`1.800000 mm` FAIL**) -> **`status = "PASS"`, `mrg = 2.300000 mm`** (`+0.50 mm` false-safe flip, `drift = 1.8e-13`).
  - `py = 2.40` (true margin `0.600000 mm` FAIL) -> `mrg = 1.100000 mm` (`+0.50 mm` inflation, `drift = 3.0e-14`).
- **Fix direction:** Chain consecutive cervical steps (or evaluate lookahead across compound low-height emergence ripples up to the top of the primary facial wall) before testing `step - c_base < c_top - step`, and never `break` at `following > steep` while still in the cervical half below a taller facial wall segment ahead.

### P1-2 — Unbounded `chord > 45°` step rule jumps across tall buccal cusps and wide occlusal fossae onto taller palatal cusps: false-safe `0.85 mm FAIL -> 2.15 mm PASS`, inverted `platform_y` monotonicity, and `0.55 mm` `SE(3)` cliff (`ivn/asc_emergence_qc.py:2255`)
- **Root cause:** `or chord > _STEP_WALL_INCLINATION` (`45°`) fires unconditionally regardless of how tall the already-climbed primary buccal wall (`roof[i][1] - c_base`) is, whether the shallow run dips into a wide occlusal fossa (`min_c < roof[i][1]`), or how close `chord` sits to the binary `45.0°` discontinuity:
  1. **False-safe `FAIL -> PASS` at default clinical thresholds + inverted monotonicity (`ADV3b_worn_buccal_tall_pal`):** On `[(-3.5,0),(4.2,0),(4.2,3.80),(1.10,3.65),(0.20,7.85),(-3.5,7.85)]` (`half_x=3.5, piv=1.0, α=0°, R=0.5, is_esthetic=True, min_wall=0.80, min_facial_margin=2.00, max_cos=0.10`, `3.80 mm` tall buccal cusp `(4.20, 3.80)`, `3.10 mm` occlusal fossa, palatal cusp `(0.20, 7.85)`, `chord = 45.36° > 45°`), R8 jumps `crest` onto the palatal cusp `(0.20, 7.85)`. At **`py = 2.85`** (facial exit only **`0.850000 mm`** from the buccal cusp, `wall = 0.850000 mm >= 0.80 mm`, **true facial margin `0.850000 mm << 2.00 mm` FAIL**), R8 measures backward to the palatal cusp and returns **`status = "PASS"`, `mrg = 2.150000 mm`** (`+1.30 mm` false-safe error, `drift = 8.7e-14`). Moving the bore **more facially** from `py = 1.60 -> 2.20 -> 2.85` **increases** `mrg` from **`0.90 mm (FAIL) -> 1.50 mm (FAIL) -> 2.15 mm (PASS)`** (inverted monotonicity).
  2. **`0.550000 mm` `SE(3)` rigid-pose cliff (`ADV3c_buccal_subtle_groove`):** On `[(-3.5,0),(3.5,0),(3.5,5.20),(3.25,5.15),(2.95,5.75),(-3.5,5.75)]` (`py = 0.40` and `py = 2.10`), `chord = atan2(0.55, 0.55) = 45.0°` flips across `_STEP_WALL_INCLINATION` under `1000 / 5000 mm` `SE(3)` floating-point rotation, shifting `facial_incisal_margin_mm` by **`0.550000 mm` (`dm = 5.5e-01`)** between poses (`2.600000 mm` at `0 mm` vs `2.050000 mm` at `1000/5000 mm`).
- **Fix direction:** Once the walk has ascended a primary facial wall into the upper crown (`roof[i][1] - c_base >= 0.5 * (c_top - c_base)`), do not cross an occlusal fossa / downward groove onto a palatal peak via a hard `45°` chord threshold (or gate narrow mid-wall ledges without crossing fossa dips / binary `SE(3)`-sensitive angle cliffs).

### P2-1 — Coarse 2-facet downhill roof bends (`-1° -> -5°`) and 4-sided `3°`-chamfered flat wear facets fail-closed conservatively (`ivn/asc_emergence_qc.py:1774-1853`)
- On a `3.20 mm`-walled `8x8 mm` block crown, tilting R6's `P1-1` exit facet `-1.0°` downhill toward a `-5.0°` roof facet (`ADV1b`, `[(-4,0),(4,0),(4,5.6675),(0.2,6.0),(-4,6.0733)]` and `y = 1.2`) hits `height_near_bore < exit_height - tol_dist` (`line 1851`) and returns `FAIL 0.000000 / 0.400000 mm`; similarly, a `[-1, 1]^2` flat wear facet surrounded by `3°` 4-sided bevels to `[-4, 4]^2` (`ADV1d`) triggers `is_summit` and returns `FAIL 0.200000 mm`. Note that 3+-facet tessellated convex CAD domes (`ADV1c`) pass (`3.200000 mm`). Conservative fail-closed only (never false-safe); do **not** relax `is_summit` or `line 1851` in any way that weakens `frustum_plateau` or `P0-1`.

## Dual-Runtime Probe Summary (`0 / 1000 / 5000 mm` `SE(3)`)

| Probe | `.venv 3.14.6` (`st`, `wall`, `mrg`, max `SE(3)` drift) | `PythonSlicer 3.9.10` (`st`, `wall`, `mrg`, max `SE(3)` drift) | Assessment |
| :--- | :--- | :--- | :--- |
| `R6_P1_1_ridge_{0.5..15}deg` & `gable_y0.2/y1.2` | `PASS`, `w=3.200000`, `dw<=1.3e-13` | `PASS`, `w=3.200000`, `dw<=1.3e-13` | Exact R6 `P1-1` closed |
| `CANINE_flank_roof_tilt_{-0.8,-0.5,-0.3,+0.5}` | `PASS`, `w=1.939316..1.942467`, `dw<=2.1e-13` | `PASS`, `w=1.939316..1.942467`, `dw<=2.1e-13` | Exact R6 `P1-1` closed |
| `P0_1_fossa_overhang` & `19.2deg` (in/out disk) | `FAIL`, `w=0.05..0.15`, `dw<=1.4e-13` | `FAIL`, `w=0.05..0.15`, `dw<=1.4e-13` | R5 `P0-1` intact |
| `R6_P1_2_{2seg_bulge,5pt_arc,2seg_groove}` | `0.60 FAIL / 1.80 FAIL / 3.00 PASS`, `dm<=9.3e-14` | `0.60 FAIL / 1.80 FAIL / 3.00 PASS`, `dm<=9.3e-14` | Single-run bulge closed |
| `R6_P1_2_2cusp` (`py=+1.05/+0.95/-1.00`) | `m=1.95 FAIL / 2.05 FAIL(w) / 4.00 PASS` | `m=1.95 FAIL / 2.05 FAIL(w) / 4.00 PASS` | `chord=17.7°` premolar closed |
| `ADV2a_cerv_S_curve_groove` (`py=1.4 / 1.2`) | **`PASS`, `m=2.10 / 2.30`** (true `1.60 / 1.80 FAIL`) | **`PASS`, `m=2.10 / 2.30`** (true `1.60 / 1.80 FAIL`) | **OPEN `P1-1` (false-safe)** |
| `ADV3b_worn_buccal_tall_pal` (`py=2.85 / 2.2 / 1.6`) | **`PASS m=2.15` / `FAIL 1.50` / `FAIL 0.90`** | **`PASS m=2.15` / `FAIL 1.50` / `FAIL 0.90`** | **OPEN `P1-2` (false-safe + inverted)** |
| `ADV3c_buccal_subtle_groove` (`py=0.4 / 2.1`) | `m=2.60` (`0 mm`) vs `2.05` (`1000/5000 mm`), **`dm=0.55`** | `m=2.60` (`0 mm`) vs `2.05` (`1000/5000 mm`), **`dm=0.55`** | **OPEN `P1-2` (`SE(3)` cliff)** |
| `ADV1b_2facet_downhill` & `ADV1d_3deg_chamfer` | `FAIL`, `w=0.00 / 0.40 / 0.20` (3-facet `ADV1c`: `3.20 PASS`) | `FAIL`, `w=0.00 / 0.40 / 0.20` (3-facet `ADV1c`: `3.20 PASS`) | **OPEN `P2-1` (conservative)** |

## Scope, Dual-Runtime Test Suites, Static/WP Gates & Verification Tier

- **Scope & diff integrity:**
  - `team/V2-132` SHA: `71b4e27f` (merged cleanly into `AUDIT-V2132` `5c7dcd95`; `team/V2-132..HEAD` contains only `docs/audit/AUDIT_V2132R3..R6.md`).
  - `git diff --name-status acafde29..team/V2-132`: **3 files only** (`ivn/asc_emergence_qc.py`, `tests/test_v2_132_asc_emergence_and_ceramic_wall_qc.py`, `outputs/agent_mailbox/to_claude/V2-132_DONE.md`).
  - `git diff --name-status main...team/V2-132`: **0 edits** to `tests/contracts/`, `ivn/phi_f06_guard.py`, `ivn/review.py`; **0 R8 edits** to `slicer/ImplantVN/ImplantVNLib/logic/asc_emergence_step.py`. `git diff --check main...team/V2-132`: **clean (0 issues)**.
- **Dual-runtime suites & static gates (`0` installs, `0` skips):**
  - `.venv` Python `3.14.6` (`-q -n 1`): **`187 passed in 25.12s`**
  - Headless `PythonSlicer` `3.9.10` (`-q -o addopts=""`, 7-dir `PY_CACHED`): **`187 passed in 59.07s`**
  - Py3.9 AST parse (`feature_version=(3, 9)`): **`3/3 OK`**
  - `scripts/check_portability.py`: **`0 violations`**
  - `scripts/check_windows_readiness.py`: **`342 files, 0 findings (advisory)`**
  - `scripts/check_wp_gate.py --wp V2-132 --base main`: **`OK`**
- **Verification tier disclaimer:** Synthetic geometry + independent adversarial 3D probes + local headless demo smoke only — **NOT** Slicer GUI, Windows, or clinical validation.
