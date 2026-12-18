VERDICT: FAIL
Audited Commit SHA: a149b014
P0: 0 | P1: 2 | P2: 1 | P3: 0

# AUDIT-V2132R8 — V2-132 R9 Cross-Ecosystem Delta Sign-Off

Hold sign-off on `team/V2-132` R9 (`a149b014`, merged cleanly into `AUDIT-V2132` HEAD `ec4b8ebb`). Scope integrity, all static/WP gates, `196/196` pytest cases on both `.venv 3.14.6` and headless `PythonSlicer 3.9.10`, all prior R5 `P0-1` / R6 `P1-1` controls (`P0: 0`), and the 3 specific coordinate tuples from `AUDIT_V2132R7` (`ADV2a`, `ADV3b`, `ADV3c`) pass cleanly. However, mathematical audit and independent 3D adversarial probing of R9's `_compute_facial_incisal_margin_mm` (`ivn/asc_emergence_qc.py:93, 2253-2279`) expose **2 P1** defects — (1) greedy single-ripple lookahead breaking on `>= 3`-ripple cervical emergence S-curves (`FAIL -> PASS` false-safe flip at **100% default clinical thresholds**), and (2) unbounded palatal cusp span in `narrow` jumping `6.40–7.40 mm` across `<= 0.25 * crown_w` occlusal fossae onto tall palatal cusps (`+4.50` to `+4.76 mm` false-safe esthetic margin inflation + inverted `platform_y` monotonicity) combined with **four unbuffered hard binary `SE(3)` `FAIL <-> PASS` cliffs (`dm = 0.305` to `2.200 mm`)** across `0 / 1000 / 5000 mm` `SE(3)` — identically reproduced on both runtimes.

## R7 Closure Matrix (Both Runtimes: `.venv 3.14.6` & `PythonSlicer 3.9.10`, `SE(3) 0/1000/5000 mm` + 10 Random `SO(3)`)

| Prior ID | Status | Verified Behavior on `a149b014` |
| :--- | :--- | :--- |
| **R5 `P0-1` & R6 `P1-1`** | **CLOSED (UNCHANGED)** | Concave fossa overhang `y_w = 1.05` -> `0.050000 mm FAIL` (`dw <= 3.34e-13`); `9.5°` roof ridge -> `3.200000 mm PASS` (`dw <= 2.04e-13`); sloped canine flank-to-roof `z_tilt = -0.5` (`py = 0.456 -> 2.019127 mm PASS`, `py = 1.05 -> 0.000000 mm FAIL` intentional boundary). |
| **R7 `P1-1` (`ADV2a`)** | **PARTIAL -> NEW `P1-1`** | Exact 2-ripple `ADV2a` passes (`py = 1.40 / 1.20 / 2.40 / 0.00 -> mrg = 1.60 FAIL / 1.80 FAIL / 0.60 FAIL / 3.00 PASS`, `dm <= 4.55e-13`), as do `CTRL_mid_wall_ledge`, `CTRL_tapered_wall_monotone`, and `5.5°` bevel. **Fails false-safe (`1.60 / 1.80 mm FAIL -> 2.15 / 2.35 mm PASS` at default thresholds) on 3-ripple cervical emergence contours (`NEW_ADV1`).** |
| **R7 `P1-2` (`ADV3b`, `ADV3c`)** | **PARTIAL -> NEW `P1-2`** | Exact `ADV3b` (`w_g = 3.10 mm`: `py = 2.85 / 2.20 / 1.60 -> mrg = 0.85 / 1.50 / 2.10 mm`, `dm <= 8.36e-13`) and exact `ADV3c` (`chord = 45°`: `py = 0.40 / 2.10 -> mrg = 2.60 PASS / 0.90 FAIL`, `dm <= 5.35e-13`) pass. **Fails on `w_g <= 0.25 * crown_w` worn-buccal + occlusal-fossa + palatal-cusp teeth (`+4.50` to `+4.76 mm` false-safe esthetic margin inflation + inverted monotonicity) and relocates `ADV3c`'s `SE(3)` cliff onto 4 unbuffered switching surfaces (`dm = 0.305..2.200 mm`, `FAIL <-> PASS`).** |
| **R6/R7 `P2-1`** | **INTENTIONAL LIMIT** | Conservative fail-closed limits on coarse 2-facet downhill roof bends (`-1° -> -5°`), 4-sided `3°`-chamfered flat wear caps, `>45°` inner fossa walls, and `py >= 1.039746` remain intentionally preserved to protect `P0-1` (not re-filed as P0/P1). |

## Open Findings (Both Runtimes, `SE(3) 0/1000/5000 mm` + 10 Random `SO(3)`)

### P1-1 — Greedy per-ripple lookahead breaks on `>= 3`-ripple cervical emergence contours, flipping `1.60 / 1.80 mm FAIL -> 2.15 / 2.35 mm PASS` at default clinical thresholds (`ivn/asc_emergence_qc.py:2256-2267`)
- **Root cause:** In the compound cervical lookahead loop (`lines 2256-2267`), `if roof[top][1] - c_base >= roof[nxt_top][1] - roof[top][1]: break` (`line 2265`) tests `roof[top][1] - c_base` against **only the single immediate next `> 20°` segment** `nxt_top` rather than looking ahead to the primary facial wall behind a multi-ripple CEJ / subgingival S-curve. Whenever a cervical emergence zone at `z ≈ 1.0–1.25 mm` contains two small `> 20°` ripples (`0.08 mm` and `0.13 mm`) ahead of a `4.25 mm` primary labial wall, `1.10 >= 0.15` breaks at ripple 1 (`top = 2`, `c_top = 1.10`), causing `narrow` (`0.15 <= 0.04`) and `step - c_base < c_top - step` (`1.02 < 0.08`) to evaluate `False`, hitting `following > steep: break` (`line 2284`), and aborting at `crest = 0` (`(4.00, 1.00)`) while skipping the entire `4.25 mm` `89.6°` primary labial wall `(3.48, 1.25) -> (3.45, 5.50)`.
- **Repro (`NEW_ADV1_3ripple_cerv_S_curve_DEFAULT`, `profile = [(-3.5,0),(4.0,0),(4.0,1.00),(3.85,1.02),(3.75,1.10),(3.65,1.12),(3.55,1.25),(3.48,1.25),(3.45,5.50),(-3.5,5.50)]`, `half_x = 3.5, piv = 1.0, α = 0°, R = 0.5, is_esthetic_zone = True`, 100% default thresholds `min_wall = 0.80, min_facial_margin = 2.00, max_cos = 0.10`, true crest `(3.45, 5.50)`):**
  - `py = 1.35` (`wall = 1.600000 mm >= 0.80`, **true facial margin `1.600000 mm` FAIL**) -> **`status = "PASS"`, `facial_incisal_margin_mm = 2.150000 mm`, `failure_reasons = ()`** (`+0.55 mm` false-safe flip across all 13 `SE(3)` poses, `dm = 2.81e-13`).
  - `py = 1.15` (`wall = 1.800000 mm >= 0.80`, **true facial margin `1.800000 mm` FAIL**) -> **`status = "PASS"`, `facial_incisal_margin_mm = 2.350000 mm`, `failure_reasons = ()`** (`+0.55 mm` false-safe flip across all 13 `SE(3)` poses, `dm = 2.48e-13`).
- **Fix direction:** Scan through the full chain of narrow facial/cervical `(shallow_run, steep_run)` steps (while cumulative facial setback from `roof[i][0]` stays within the facial-wall envelope) and select the furthest `nxt_top` whose wall peak dominates the intermediate cervical steps (`max_step - c_base < roof[nxt_top][1] - max_step`), instead of breaking early when an intermediate ripple is shorter than `roof[top][1] - c_base`.

### P1-2 — Unbounded palatal cusp span across `<= 0.25 * crown_w` occlusal fossae (`+4.76 mm` false-safe margin inflation & inverted monotonicity) and 4 hard binary `SE(3)` `FAIL <-> PASS` pose cliffs (`ivn/asc_emergence_qc.py:93, 2268-2279`)
- **Root cause A (Occlusal fossa teleport onto palatal cusp):** `narrow` (`lines 2273-2276`) bounds only the `<= 20°` fossa-bottom width `roof[i][0] - roof[run_end][0]`, leaving the `> 20°` inner-cusp horizontal span `roof[run_end][0] - f_top` (and total setback `roof[0][0] - f_top`) completely unbounded and allowing downward occlusal fossae above an already-climbed buccal cusp wall. On a worn buccal cusp (`2.50–2.65 mm`) with an occlusal fossa floor `w_g <= 0.25 * crown_w` (`1.95–2.65 mm`) leading into an intact palatal cusp (`6.50–8.05 mm` at `f = -2.00`), `narrow` and `step - c_base < c_top - step` both fire and teleport `crest` **`6.40–7.40 mm` (`69–76%` of `crown_w`) across the tooth onto the palatal cusp**:
  - `NEW_ADV2b_worn_buccal_fossa_molar_DEFAULT` (`[(-5.4,0),(5.4,0),(5.4,2.65),(2.75,2.55),(-2.0,8.05),(-5.4,8.05)]`, `half_x = 4.5, R = 0.5`, **default `min_wall = 0.80, min_facial_margin = 2.00, max_cos = 0.10`**): at **`py = 4.08`** (`wall = 0.820000 mm >= 0.80`, **true buccal margin `0.820000 mm << 2.00` FAIL**), R9 measures backward to `(-2.0, 8.05)` and returns **`facial_incisal_margin_mm = 5.580000 mm`** (`+4.76 mm` inflation, completely suppressing `FACIAL_ESTHETIC_EXIT_VIOLATION`; flips overall `status` `FAIL -> PASS` whenever `channel_length >= min_channel_length_mm`, e.g., subgingival base `c_base = -1.0` or `piv <= 0.65`). Moving `py` **more facially** from `-1.50 -> 0.50 -> 3.60 -> 4.08` **increases** `mrg` from **`0.00 -> 2.00 -> 5.10 -> 5.58 mm`** (inverted monotonicity; identical on `8.4 mm` premolar `NEW_ADV2a` at `py = 3.45`: true `0.45 mm` -> R9 `4.95 mm`).
- **Root cause B (Four unbuffered binary `SE(3)` `FAIL <-> PASS` cliffs):** Changing `_STEP_WALL_INCLINATION` from `45°` to `63°` and adding three zero-slack rational step inequalities leaves discontinuous vertex jumps (`Lipschitz = ∞`) on four switching surfaces. Across the canonical **`0 / 1000 / 5000 mm` `SE(3)` poses alone** on both runtimes:
  - `NEW_ADV4a_cliff_quarter_crown_w` (`w_g == 0.25 * crown_w`, `[(-4,0),(4,0),(4,1.2),(2,1.2),(1.8,5.6),(-4,5.6)]`, `py = -0.50`): `0 mm` **`1.800000 FAIL`** vs `1000/5000 mm` **`4.000000 PASS`** (**`dm = 2.200000 mm`**).
  - `NEW_ADV4b_cliff_half_height_narrow` (`w_g == 0.5 * (c_top - step)`, `[(-3.5,0),(3.5,0),(3.5,5.0),(3.2,4.95),(3.195,5.6),(-3.5,5.6)]`, `py = 0.90`): `0/5000 mm` **`1.795000 FAIL`** vs `1000 mm` **`2.100000 PASS`** (**`dm = 0.305000 mm`**).
  - `NEW_ADV4c_cliff_midheight_step` (`step - c_base == c_top - step`, `[(-3.5,0),(3.8,0),(3.8,2.6),(3.5,2.6),(2.4,5.2),(-3.5,5.2)]`, `py = 0.90`): `0/1000 mm` **`2.400000 PASS`** vs `5000 mm` **`1.000000 FAIL`** (**`dm = 1.400000 mm`**).
  - `NEW_ADV4d_cliff_chord_63deg` (`chord == 63.0°`, `[(-3.5,0),(3.5,0),(3.5,5.0),(3.25,4.95),(3.0,5.0+0.5*tan(63°)),(-3.5,6.0)]`, `py = 0.80`): `0/1000 mm` **`2.200000 PASS`** vs `5000 mm` **`1.700000 FAIL`** (**`dm = 0.500000 mm`**).
- **Fix direction:** (1) Bound the **entire** facial setback `roof[0][0] - f_top <= 0.25 * crown_w` (not just `roof[i][0] - roof[run_end][0]`), and do not climb across a downward occlusal fossa (`min_c < roof[i][1]`) once a primary buccal wall has already been climbed. (2) Replace hard boolean step switches between `roof[i]` and `roof[top]` with a **continuous piecewise-linear transition weight `w ∈ [0, 1]`** across narrow transition bands on width/height/chord ratios so `(f_fi, c_fi)` is Lipschitz-continuous in vertex coordinates (`1e-13 mm` `SE(3)` rounding -> `<= 1e-11 mm` drift everywhere, mathematically **zero** binary `SE(3)` pose cliffs).

### P2-1 — Coarse 2-facet downhill roof bends (`-1° -> -5°`) and 4-sided `3°`-chamfered flat wear facets fail-closed conservatively (`ivn/asc_emergence_qc.py:1774-1853`)
- Carried forward unchanged from `AUDIT_V2132R7` (`ADV1b` / `ADV1d` conservative fail-closed only; 3+-facet convex domes pass `3.200000 mm`). Do not relax `is_summit` or `line 1851`.

## Dual-Runtime Probe Summary (`0 / 1000 / 5000 mm` `SE(3)` + 10 Random `SO(3)`)

| Probe | `.venv 3.14.6` (`0 / 1000 / 5000 mm`, max `dm`) | `PythonSlicer 3.9.10` (`0 / 1000 / 5000 mm`, max `dm`) | Assessment |
| :--- | :--- | :--- | :--- |
| `CTRL_P0_1_fossa` / `R6_ridge` / `canine_edge` | `0.05 FAIL` / `3.20 PASS` / `2.019127 PASS`, `dw<=3.3e-13` | `0.05 FAIL` / `3.20 PASS` / `2.019127 PASS`, `dw<=3.3e-13` | R5 `P0-1` & R6 `P1-1` intact |
| `R7_ADV2a_cerv_S_curve_2rip` (`py=1.4/1.2/2.4/0`) | `1.60 FAIL / 1.80 FAIL / 0.60 FAIL / 3.00 PASS`, `dm<=4.6e-13` | `1.60 FAIL / 1.80 FAIL / 0.60 FAIL / 3.00 PASS`, `dm<=4.6e-13` | Exact 2-ripple closed |
| `R7_ADV3b` (`py=2.85/2.2/1.6`) & `R7_ADV3c` (`0.4/2.1`) | `0.85 / 1.50 / 2.10` & `2.60 PASS / 0.90 FAIL`, `dm<=8.4e-13` | `0.85 / 1.50 / 2.10` & `2.60 PASS / 0.90 FAIL`, `dm<=8.4e-13` | Exact R7 tuples closed |
| `CTRL_tapered_wall` / `mid_wall_ledge` / `5.5°_bevel` | `0.70..0.00 FAIL` / `0.60,1.80 FAIL, 3.00 PASS` / `3.00 PASS` | `0.70..0.00 FAIL` / `0.60,1.80 FAIL, 3.00 PASS` / `3.00 PASS` | Monotone & `dm<=4.8e-13` |
| `NEW_ADV1_3ripple_cerv_S_curve_DEFAULT` (`py=1.35/1.15`) | **`PASS m=2.15 / 2.35`** (true `1.60 / 1.80 FAIL`), `dm<=2.8e-13` | **`PASS m=2.15 / 2.35`** (true `1.60 / 1.80 FAIL`), `dm<=2.8e-13` | **OPEN `P1-1` (false-safe)** |
| `NEW_ADV2b_worn_buccal_fossa_molar_DEFAULT` (`4.08..−1.5`) | **`m=5.58 -> 5.10 -> 2.00 -> 0.00`** (true `py=4.08` is `0.82 FAIL`) | **`m=5.58 -> 5.10 -> 2.00 -> 0.00`** (true `py=4.08` is `0.82 FAIL`) | **OPEN `P1-2` (false-safe + inv.)** |
| `NEW_ADV4a..d` (`0.25*W`, `0.5*dh`, `mid-h`, `63°` cliffs) | **`FAIL<->PASS` across `0/1000/5000 mm`, `dm=2.20 / 0.305 / 1.40 / 0.50`** | **`FAIL<->PASS` across `0/1000/5000 mm`, `dm=2.20 / 0.305 / 1.40 / 0.50`** | **OPEN `P1-2` (`SE(3)` cliffs)** |

## Scope, Dual-Runtime Test Suites, Static/WP Gates & Verification Tier

- **Scope & diff integrity:**
  - `team/V2-132` SHA: `a149b014` (merged cleanly into `AUDIT-V2132` `ec4b8ebb`; `team/V2-132..HEAD` contains only `docs/audit/AUDIT_V2132R3..R7.md`).
  - `git diff --stat 71b4e27f..team/V2-132`: **3 files only** (`ivn/asc_emergence_qc.py` `_compute_facial_incisal_margin_mm` + `_STEP_WALL_INCLINATION`, `tests/test_v2_132_asc_emergence_and_ceramic_wall_qc.py`, `outputs/agent_mailbox/to_claude/V2-132_DONE.md`).
  - `git diff --stat main...team/V2-132`: **0 edits** to `tests/contracts/`, `ivn/phi_f06_guard.py`, `ivn/review.py`; **0 R9 edits** to `slicer/ImplantVN/ImplantVNLib/logic/asc_emergence_step.py`. `git diff --check main...team/V2-132`: **clean (0 issues)**.
- **Dual-runtime suites & static gates (`0` installs, `0` skips):**
  - `.venv` Python `3.14.6` (`-q -n 1`): **`196 passed in 25.24s`**
  - Headless `PythonSlicer` `3.9.10` (`-q -o addopts=""`, 7-dir `PY_CACHED`): **`196 passed in 61.20s`**
  - Py3.9 AST parse (`feature_version=(3, 9)`): **`3/3 OK`**
  - `scripts/check_portability.py`: **`0 violations`**
  - `scripts/check_windows_readiness.py`: **`342 files, 0 findings (advisory)`**
  - `scripts/check_wp_gate.py --wp V2-132 --base main`: **`OK`**
- **Verification tier disclaimer:** Synthetic geometry + local headless demo smoke only — **NOT** Slicer GUI, Windows, or clinical validation.
