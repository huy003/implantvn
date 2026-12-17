VERDICT: FAIL
Audited Commit SHA: acafde29
P0: 0 | P1: 2 | P2: 1 | P3: 0

# AUDIT-V2132R6 — V2-132 R7 Cross-Ecosystem Delta Sign-Off

Hold sign-off on `team/V2-132` R7 (`f2077a50`, synced with `main @ edc35fda` at `acafde29`, merged into `AUDIT-V2132` HEAD `608bdffa`). Scope integrity, all static/WP gates, `139/139` pytest cases on both `.venv 3.14.6` and headless `PythonSlicer 3.9.10`, and all exact `AUDIT_V2132R5` `P0-1` repros pass cleanly (`P0: 0`). However, independent adversarial 3D geometry probing exposes **2 P1** defects (an asymmetric `roof -> roof` seed omission + sloped-edge cliff in R7's roof walk, and an unclosed multi-segment cervical bulge false-safe `FAIL -> PASS` flip + exit-dependent buccal-cusp jump regression in R7's facial-crest walk) plus **1 P2** conservative air-side over-rejection, identically reproduced on both runtimes across `0`, `1000`, and `5000 mm` `SE(3)` poses.

## R5 Closure Matrix (Both Runtimes: `.venv 3.14.6` & `PythonSlicer 3.9.10`, `SE(3) 0/1000/5000 mm`)

| R5 ID | Status | Verified Behavior on `acafde29` |
| :--- | :--- | :--- |
| **`P0-1`** | **CLOSED** | All R5 concave fossa repros (`y_w = 1.05, 1.20` for `cusp_y = 1.5, 1.8`, planar & subdivided -> exact `0.050000 / 0.200000 mm FAIL`; subdivided zero-overhang table edge `y = 1.15` -> `0.150000 mm FAIL`), fresh thin overhang `y_w = 1.10` (`0.100000 mm FAIL`), coronal overhang obstruction (`CHANNEL_BLIND_OR_NO_EXIT`), and thick safe `30°` molar fossa (`3.000000 mm PASS`) all exact (`drift <= 1.8e-13`). |
| **`P1-1`** | **PARTIAL -> NEW `P1-1`** | Exact R5 flank-exit sweep `py = 0.456, 0.65, 0.72, 0.80, 0.90, 1.00, 1.03` smoothly PASS (`2.020602, 2.150537, 2.078068, 1.995246, 1.891718, 1.788190, 1.757132 mm`, matching exact `min((3+py)cos15°-2sin15°, (3.5-py)/cos15°)-0.8`, `drift <= 2.6e-13`); Coordinator-approved `py = 1.05 > 1.039746` stays fail-closed `0.000000 mm FAIL`; both quad diagonals (`diag=0/1`) and `half_x = 3.5 / 4.0` invariant at `2.020602 mm`; `9.5°` ridge on flank exit passes (`2.020602 mm`). **Fails on roof-exiting gentle ridges and mesiodistally sloped flank-to-roof edges (see `P1-1`).** |
| **`P1-2`** | **OPEN / REGRESSED -> `P1-2`** | Exact 1-segment R5 steps (`ADV_cerv_ledge`, `ADV_cerv_bulge` at `0.60 / 1.80 / 3.00 mm`, and `test_39b` taller palatal cusp at `py = 1.5 -> 1.500000 mm`) pass. **Still traps on ANY 2+-segment / smooth-arc cervical bulge or groove (flipping `1.80 mm FAIL -> 2.30 mm PASS`), and R7's `f_exit` check jumps over the buccal cusp onto a taller palatal cusp with a `1.95 mm` discontinuity cliff (see `P1-2`).** |

## Open Findings (Both Runtimes, `SE(3) 0/1000/5000 mm`, `same=True`)

### P1-1 — R7 roof walk omits `roof -> roof` seeding (breaking ALL roof-exiting gentle occlusal ridges) and cliffs on mesiodistally sloped canine/premolar incisal edges (`ivn/asc_emergence_qc.py:1773, 1785`)
1. **Asymmetric `roof -> roof` omission (`line 1773`):** Although `lines 1779-1782` intend any fold between two `roof` faces (`<= 20°` from coronal axis) to be stitched as occlusal anatomy while blocking `roof -> flank` (`not roof[nb]`), `line 1773` initializes `pending = deque(fid for fid in table if not roof[fid])`. When the bore exits directly on a roof facet (`roof[seed] == True`), `pending` is empty so `roof -> roof` never runs, while `continues_surface` rejects any 2-facet convex fold (requiring 3 consecutive bends in `supports_bend`).
   - **Repro (`half_x=4.0, plat=(0,0,0), piv=1.0, α=0°, R=0.8, min_wall=0.8, is_esthetic=False`, true ceramic wall `3.200000 mm` everywhere):**
     - `prof_yz = [(-4,0),(4,0),(4, 6.0 - 3.8*tan(θ)),(0.2, 6.0),(-4, 6.0)]` for **`θ = 0.5°, 2.0°, 5.0°, 9.5°, 15.0°`** -> **ALL FIVE return `FAIL wall = 0.000000 mm`** (`RESTORATIVE_WALL_TOO_THIN`, drift `0.0`).
     - Symmetric `±5°` occlusal gable roof `[(-4,0),(4,0),(4,5.6675),(0.2,6.0),(-4,5.6325)]` -> **`FAIL 0.000000 mm`** (inside disk); even moving the `±5°` ridge OUTSIDE the bore disk to `y = 1.2` (`[(-4,0),(4,0),(4,5.755),(1.2,6.0),(-4,5.545)]`, true wall `3.20 mm`) -> **`FAIL 0.400000 mm`** (drift `9.7e-14`), treating an internal `5°` occlusal ridge as an outer crown wall.
2. **Full-edge `min(heights)` canine cliff (`line 1785`):** Checking `min(heights[u], heights[v]) <= exit_height + tol_dist` on the full edge endpoints rejects flank-to-roof stitching whenever a distant proximal vertex dips below `exit_height`, even when the edge is strictly coronal to `exit_height` across the entire bore disk.
   - **Repro (`prof_r5` at `py = 0.456, piv=1.0, α=15°, R=0.8`, linear mesiodistal roof tilt `z += z_tilt * (x / 4.0)` for `z > 1`):** `z_tilt = -0.3` (`2.1°`) -> **`PASS 2.020070 mm`** (drift `4.4e-14`), then `z_tilt = -0.5` (`3.6°`, edge height `6.00 > exit_height = 5.56` at `x = 0`) -> **`FAIL 0.000000 mm`** (`2.02 mm` cliff).
- **Fix:** Seed the roof-stitching walk for `roof -> roof` transitions from roof faces in `table` (keeping `not roof[nb]` blocked so `roof -> flank` shoulder breaches in `test_24`/`test_36` and `py >= 1.039746` remain strictly fail-closed at `0.00 mm`), and evaluate the `exit_height` check at the portion of edge `(u, v)` intersecting/closest to the bore disk rather than `min(heights[u], heights[v])` at distant proximal corners.

### P1-2 — Facial-crest walk traps on multi-segment/curved cervical bulges (`FAIL -> PASS` false-safe flip) and R7's `f_exit` rule jumps over buccal cusps onto taller palatal cusps (`ivn/asc_emergence_qc.py:2161-2180`)
1. **Unclosed multi-segment cervical bulge/groove trap (`lines 2169-2170`, FALSE-SAFE `FAIL -> PASS`):** Because `following = slopes[i + 1]` only inspects a single segment ahead, ANY curved/subdivided cervical emergence bulge or cervical groove (2+ consecutive segments `<= 20°` before the steep facial wall — universal on real tessellated dental STL crowns) breaks immediately at `crest = 0` (`(4.0, 1.2)`), inflating `facial_incisal_margin_mm` by `+0.50 mm` and passing esthetic-zone violations.
   - **Repro (`plat=(0, 1.2, 0), piv=1.0, α=0°, R=0.5, is_esthetic=True, min_facial_margin=2.0, min_wall=0.4, max_cos=0.1`, true crest `(3.5, 5.2)`, true margin `1.800000 mm FAIL`, `exit_facial_cos = 0.0`):**
     - 2-segment cervical bulge `[(-3.5,0),(3.5,0),(4.0,1.2),(3.85,1.23),(3.7,1.25),(3.5,5.2),(-3.5,5.2)]` -> **`status = PASS`, `mrg = 2.300000 mm`** (`+0.50 mm`, drift `2.3e-13`; at `py = 2.4`, true `0.60 mm` -> `1.100000 mm`).
     - Smooth 5-point anatomical cervical arc `[(-3.5,0),(3.5,0),(4.0,1.2),(3.92,1.22),(3.82,1.25),(3.70,1.30),(3.58,1.38),(3.5,5.2),(-3.5,5.2)]` -> **`status = PASS`, `mrg = 2.300000 mm`** (drift `2.3e-13`).
     - 2-segment cervical groove `[(-3.5,0),(3.5,0),(4.0,1.2),(3.85,1.15),(3.7,1.20),(3.5,5.2),(-3.5,5.2)]` -> **`status = PASS`, `mrg = 2.300000 mm`** (drift `2.3e-13`).
2. **Exit-dependent `f_exit` jump over buccal cusp & discontinuity cliff (`lines 2170-2177`):** Using `roof[top][0] >= f_exit - tol` couples anatomical crest detection to the bore exit position (contradicting `line 2089`), jumping OVER the facial/buccal cusp onto a taller palatal cusp whenever `f_exit <= f_palatal_cusp`, and snapping back down to the cervical collar on a tapered facial wall whenever `f_exit > f_crest`.
   - **Repro A (2-cusp premolar `[(-3.5,0),(3.5,0),(3.5,5.2),(2.0,4.9),(1.0,6.0),(-3.5,6.0)]`, buccal cusp `(3.5, 5.2)`, palatal cusp `(1.0, 6.0)`, `R=0.5, is_esthetic=True, min_facial_margin=2.0, min_wall=0.4, max_cos=0.1`):**
     - `py = +1.05` -> `mrg = 1.950000 mm` (true buccal crest `(3.5, 5.2)`).
     - `py = +0.95` (`0.10 mm` more palatal!) -> **`mrg = 0.000000 mm`** (`1.95 mm` discontinuity cliff; true `2.05 mm`).
     - `py = -1.00` (clean palatal exit, `exit_facial_cos = 0.0`, `wall = 1.50 mm`, true margin **`4.000000 mm` PASS**) -> jumps onto `(1.0, 6.0)`, **`FAIL (FACIAL_ESTHETIC_EXIT_VIOLATION)` at `mrg = 1.500000 mm`** (`-2.50 mm`, drift `6.0e-14`).
   - **Repro B (tapered facial wall + cervical collar `[(-3.5,0),(3.8,0),(3.8,1.0),(3.6,1.05),(3.0,5.2),(1.0,5.2),(-3.5,6.0)]`, `R=0.3`):** `py = 2.95` -> `mrg = 0.000000 mm`, while **more facial** `py = 3.05` snaps down to cervical collar `(3.8, 1.0)` -> `mrg = 0.450000 mm` (non-monotone).
- **Fix:** Separate cervical-margin emergence profile from occlusal table purely geometrically on the sagittal contour (independent of `f_exit`), climbing past low-height cervical bulges/collars/grooves up the primary facial wall (spanning any multi-segment smooth bulge/undercut) and terminating at the first coronal facial-incisal crest atop the facial wall without crossing an occlusal table/fossa onto an opposite cusp.

### P2-1 — Removing the upper clip entirely causes conservative false-FAIL on steep (`>45°`) inner fossa walls / tall palatal cusps cleared in open air (`ivn/asc_emergence_qc.py:1994-2024`)
Because Loop 2 applies no upper clip above `s_out` and `_COS_APERTURE_TURN = 45°` excludes steep inner cusp walls from `exit_table`, thick safe molars (`>= 2.25 mm` ceramic wall around the bore) can falsely fail on air-side inner cusp geometry:
- `FOSSA_30to50deg_ABOVE_SOUT` (`[(-4,0),(4,0),(4,6.9),(2.0,6.9),(1.5,6.1732),(1.2,6.0),(-1.2,6.0),(-1.5,6.1732),(-2.0,6.9),(-4,6.9)]`, `R=1.0`, `3.0 mm` wall): **`FAIL 0.500000 mm`** (drift `3.0e-14`).
- `OBLIQUE15_TALL_PAL_CUSP_AIRGAP` (`[(-4.5,0),(4.5,0),(4.5,7.0),(1.5,7.0),(0,6.0),(-2.5,6.0),(-3.2,8.0),(-4.5,8.0)]`, `α=15°, R=0.8`, bore clears palatal cusp in air with `>= 2.25 mm` ceramic wall): **`FAIL 0.320719 mm`** (drift `1.7e-14`).
Conservative (never false-safe), so non-blocking relative to `P1-1`/`P1-2`, but worth addressing if clinical molar/premolar STLs exhibit `>45°` fossa slopes or tall oblique cusps.

## Scope, Dual-Runtime Suites, Gates & Verification Tier
- **Scope (`git show --stat f2077a50`):** Exactly 3 files (`ivn/asc_emergence_qc.py`, `tests/test_v2_132_asc_emergence_and_ceramic_wall_qc.py`, `outputs/agent_mailbox/to_claude/V2-132_DONE.md`). Across `main...acafde29` (7 files total): **0 edits** to `tests/contracts/`, `ivn/phi_f06_guard.py`, `ivn/review.py`; **0 edits** to `slicer/ImplantVN/ImplantVNLib/logic/asc_emergence_step.py` in R7. `git diff --check main...acafde29` clean; `acafde29..HEAD` has 0 non-audit diffs.
- **Test suites & static gates (`0` installs, `0` skips):**
  - `.venv` Python 3.14.6 (`-q -n 1`): **`139 passed in 23.47s`**
  - Headless `PythonSlicer` 3.9.10 (`-q -o addopts=""`, 7-dir `PY_CACHED`): **`139 passed in 55.44s`**
  - Py3.9 AST parse: **`3/3 OK`** (`asc_emergence_qc.py`, `asc_emergence_step.py`, `test_v2_132_asc_emergence_and_ceramic_wall_qc.py`)
  - `scripts/check_portability.py`: **`0 violations`**
  - `scripts/check_windows_readiness.py`: **`342 files, 0 findings (advisory)`**
  - `scripts/check_wp_gate.py --wp V2-132 --base main`: **`OK`**
- **Verification tier:** Synthetic geometry + independent adversarial 3D probes + local headless macOS demo smoke only — **NOT** Slicer GUI, Windows workstation, or clinical validation.
