VERDICT: PASS
Audited Commit SHA: 4fe5fa3f
P0: 0 | P1: 0 | P2: 1 | P3: 2

# AUDIT-V2132R10 — V2-132 R11 Cross-Ecosystem Delta Sign-Off

Sign off **PASS** (`0 P0 | 0 P1 | 1 P2 | 2 P3`) on `team/V2-132` R11 (`4fe5fa3f`, merging `main @ e85ea6c6` cleanly onto R11 fix commit `23a9d365`, merged cleanly into audit worktree `team/AUDIT-V2132 @ e81b23b1`). R11 replaces the forward greedy step/ripple loops in `_compute_facial_incisal_margin_mm` (`ivn/asc_emergence_qc.py:2246-2346`) with the backwards-DP convex-blend recursion `crest_pts[j]`, closing both `AUDIT_V2132R9` `P1-1` (compound cervical-emergence + occlusal-fossa false-safe) and `P1-2` (all six `lo`/`hi`/chain `SE(3)` pose cliffs) across `0 / 1000 / 5000 mm` `SE(3)` translations + 10 random `SO(3)` rotations (`dm <= 7.39e-12 mm`) identically on `.venv` Python `3.14.6` and headless `PythonSlicer` `3.9.10`, with `238/238` tests passing on both runtimes and all static/portability/WP gates green.

## 1. Scope, Diff Integrity & Mathematical Verification of Backwards-DP `crest_pts[j]`

- **Scope & diff integrity:**
  - `team/V2-132` HEAD: `4fe5fa3f` (`4fe5fa3f35e8b558c93279d76eeaef935ecc3ffc`), clean merge of `main @ e85ea6c6` into R11 commit `23a9d365`.
  - `git show --stat 23a9d365`: **3 files only** (`118 insertions(+), 85 deletions(-)`):
    1. `ivn/asc_emergence_qc.py` — **only** `_compute_facial_incisal_margin_mm` (`lines 2253-2336`).
    2. `tests/test_v2_132_asc_emergence_and_ceramic_wall_qc.py` — adds `test_48` and `test_49` (`+24` parametrized cases; `214 -> 238`).
    3. `outputs/agent_mailbox/to_claude/V2-132_DONE.md` — appends 1-line R11 summary (`24` lines total, `<= 25`).
  - `git diff --name-status main...team/V2-132`: **0 edits** to `tests/contracts/`, `ivn/phi_f06_guard.py`, `ivn/review.py`, or any non-V2-132 module; **0 R11 edits** to `slicer/ImplantVN/ImplantVNLib/logic/asc_emergence_step.py`. `git diff --check main...team/V2-132`: **clean (`0` issues)**.
- **Mathematical audit of `crest_pts[j]` (`ivn/asc_emergence_qc.py:2261-2336`):**
  1. **Unbounded R9 lookahead deleted & strict termination:** R9's unbounded `while top < n_seg` and crisp-index `while scan < n_seg` loops are completely deleted. From any shallow index `j` (`slopes[j] <= steep`), `wall = next_steep[pos] > pos` and `peak = next_shallow[wall] > wall`, so `pos` advances by `>= 2` per inner step (`<= n_seg // 2` iterations guaranteed).
  2. **Recursive `crest_pts[peak]` blending & exact zero-weight loop cutoffs:** Starting from `(f_cur, c_cur) = crest_pts[j + 1] if is_bevel else roof[j]`, each reachable steep-ascent `peak` blends `(f_cur, c_cur) <- (1 - w_k) * (f_cur, c_cur) + w_k * crest_pts[peak]` using `w_k = min(w_runs, w_total, _ramp_down(tread, 0.5 * rise, 0.05 * max(rise, 0)), max(_ramp_down((c_before - c_base) / span, 0.5, 0.05), _ramp_up(chord, 60°, 3°)))`. Because `w_runs` (cumulative `min`) and `w_total` (`f_face - f_pk` strictly increasing along `roof`) are monotonically non-increasing in `k`, breaking at `w_runs <= 0.0` or `w_total <= 0.0` (`0.30 * crown_w`) introduces **zero** boundary jump: every omitted downstream `w_{k'}` is identically `0.0`, and `w_k = 1.0` smoothly reaches `crest_pts[peak]` (including any downstream bevel/vault) rather than `roof[peak]`.
  3. **Clinical soundness of `R10_ADV3b -> 1.000000 mm FAIL`:** On `R10_ADV3b` (`W = 16.0 mm`), both `0.2 mm` buccal ledges climb cleanly (`w_1 = w_2 = 1.0`) to the upper buccal crest `(6.8, 6.0)` while the palatal cusp `(3.2, 13.0)` at exact setback `8.0 - 3.2 = 4.8 = 0.30 * W` receives `w_total = 0.0`, preserving `(6.8, 6.0)` (`margin = 6.8 - 5.3 - 0.5 = 1.000000 mm FAIL`, `dm = 2.10e-12 mm`) instead of collapsing to `(8.0, 1.0)` (`2.20 mm PASS`).

## 2. R9 Closure Matrix (`0 / 1000 / 5000 mm` `SE(3)` + 10 Random `SO(3)`, Both Runtimes)

| Prior ID | Status | Verified Behavior on `4fe5fa3f` (`.venv 3.14.6` & `PythonSlicer 3.9.10`) |
| :--- | :--- | :--- |
| **R9 `P1-1`** (`R10_ADV1` 1-rip & 2-rip cervical + fossa) | **CLOSED** | Both 1-ripple and 2-ripple compound crowns retain primary buccal crest `(5.25, 4.15)` when palatal cusp `(-2.00, 8.60)` gets `w_total = 0.0`, returning **`1.100000 mm FAIL`** (`FACIAL_ESTHETIC_EXIT_VIOLATION`, `dm = 7.66e-13 mm`) across all 13 poses on both runtimes. |
| **R9 `P1-2`** (`R10_ADV2a..c` & `R10_ADV3a..c` `SE(3)` cliffs) | **CLOSED** | All 6 former `FAIL <-> PASS` pose cliffs (`dm = 0.80..1.60 mm` in R10) are eliminated: `ADV2a = 0.800000 FAIL` (`dm = 3.92e-12`), `ADV2b = 0.800000 FAIL` (`dm = 7.39e-12`), `ADV2c = 0.700000 FAIL` (`dm = 6.52e-12`), `ADV3a = 1.600000 FAIL` (`dm = 8.44e-13`), `ADV3b = 1.000000 FAIL` (`dm = 2.10e-12`), `ADV3c = 1.100000 FAIL` (`dm = 7.67e-13`), all `<= 1e-11 mm`. |
| **R5 `P0-1`, R6 `P1-1`, R8 `NEW_ADV1/2b/4a..d`** | **CLOSED (UNCHANGED)** | Concave overhang fails closed (`RESTORATIVE_WALL_TOO_THIN`); `9.5°` ridge, sloped canine (`test_24`/`test_38`), `5.5°` bevel (`3.00 PASS`), `15°` vault (`2.50 PASS`), mid-wall ledge (`0.60/1.80 FAIL, 3.00 PASS`), tapered wall (`0.70 FAIL`), 3/4/5-ripple S-curves (`1.60/1.80 FAIL, 2.95 PASS`), molar monotonicity (`0.82 -> 1.30 -> 4.40 -> 6.40`), and `ADV4a..d` (`dm <= 2.90e-12`) all pass identically. |
| **R6/R7/R8/R9 `P2-1`** | **INTENTIONAL LIMIT** | Conservative fail-closed boundaries on coarse 2-facet downhill roof bends (`-1° -> -5°`), 4-sided `3°`-chamfered flat wear facets, `>45°` air-side inner fossa walls (Loop 2), and `py >= 1.039746 -> 0.00 FAIL` (`test_24`) remain intentionally preserved to protect `P0-1`. |

## 3. Dual-Runtime 13-Pose `SE(3)` Adversarial Probe Summary

| Probe | `.venv 3.14.6` (`0 / 1000 / 5000 mm`, 13-pose `dm`) | `PythonSlicer 3.9.10` (`0 / 1000 / 5000 mm`, 13-pose `dm`) | Result |
| :--- | :--- | :--- | :--- |
| `R10_ADV1` (1-rip & 2-rip, `py=3.65`) | `1.100000 FAIL` (`dm=7.66e-13`) | `1.100000 FAIL` (`dm=7.66e-13`) | **Closed (`P1-1`)** |
| `R10_ADV2a / 2b / 2c` (`lo`-edge + `15°` vault) | `0.800000 / 0.800000 / 0.700000 FAIL` (`dm<=7.39e-12`) | `0.800000 / 0.800000 / 0.700000 FAIL` (`dm<=7.39e-12`) | **Closed (`P1-2`)** |
| `R10_ADV3a / 3b / 3c` (mid-h / `0.30W` / `0.25W`) | `1.600000 / 1.000000 / 1.100000 FAIL` (`dm<=2.10e-12`) | `1.600000 / 1.000000 / 1.100000 FAIL` (`dm<=2.10e-12`) | **Closed (`P1-2`)** |
| `NEW_ADV1` (3-, 4-, 5-rip, `py=1.35 / 1.15 / 0.0`) | `1.600000 FAIL / 1.800000 FAIL / 2.950000 PASS` (`dm<=7.42e-13`) | `1.600000 FAIL / 1.800000 FAIL / 2.950000 PASS` (`dm<=7.42e-13`) | Intact |
| `NEW_ADV2b` molar (`py=4.08 / 3.60 / 0.50 / -1.50`) | `0.82 / 1.30 / 4.40 / 6.40` monotone (`dm<=1.22e-12`) | `0.82 / 1.30 / 4.40 / 6.40` monotone (`dm<=1.22e-12`) | Intact |
| `NEW_ADV4a..d` (`0.25W` / `0.5rise` / `midh` / `63°`) | `2.90 PASS / 1.795 FAIL / 1.00 FAIL / 1.70 FAIL` (`dm<=2.90e-12`) | `2.90 PASS / 1.795 FAIL / 1.00 FAIL / 1.70 FAIL` (`dm<=2.90e-12`) | Intact |
| `CTRL` (`5.5°` bevel, `15°` vault, ledge, tapered, `P0-1`) | `3.00 PASS / 2.50 PASS / 0.60,1.80,3.00 / 0.70 FAIL / P0-1 FAIL` | `3.00 PASS / 2.50 PASS / 0.60,1.80,3.00 / 0.70 FAIL / P0-1 FAIL` | Intact (`dm<=1.15e-12`) |
| `H1b/c/d` (`W=10.8..14 mm` facial & palatal `15°–18°` ASC + fossa) | All `FAIL` (`H1b` Loop-2 thin-wall guard; `H1c=0.943`, `H1d=0.288`) | All `FAIL` (`H1b` Loop-2 thin-wall guard; `H1c=0.943`, `H1d=0.288`) | Safe on anatomical `W<=14 mm` |
| `H2a / H2b` (2-step + bevel mid-ramp; 3-rip + `0.275W` fossa) | `1.583240 FAIL` (`dm=7.27e-12`) / `0.000000 FAIL` (`dm=0.00`) | `1.583240 FAIL` (`dm=7.27e-12`) / `0.000000 FAIL` (`dm=0.00`) | Smooth & fail-closed |
| `H3a / H3c` (clean `20.0°` & clean `6.0°` facets) | `3.300000 PASS` (`dm=6.98e-13`) / `3.300000 PASS` (`dm=6.34e-13`) | `3.300000 PASS` (`dm=7.06e-13`) / `3.300000 PASS` (`dm=6.34e-13`) | Clean angles `SE(3)`-exact |
| `H1a` (`W=16.4 mm` non-anatomical block) & `H3b/d` (`+1e-10 rad`) | `H1a: 2.10 PASS` (`W>=16.4 mm`); `H3b/d` split at `+1.0e-10 rad` | `H1a: 2.10 PASS` (`W>=16.4 mm`); `H3b/d` split at `+1.0e-10 rad` | Non-blocking `P3-1` / `P3-2` |

## 4. Carried-Forward P2 & Non-Blocking P3 Hygiene Notes

- **`P2-1` (Carried forward, intentional conservative boundary):** Coarse 2-facet downhill roof bends (`-1° -> -5°`), 4-sided `3°`-chamfered flat wear caps, `>45°` air-side inner fossa walls (`ivn/asc_emergence_qc.py:1774-1853`), and `py >= 1.039746 -> 0.00 FAIL` remain intentionally fail-closed so Loop 2's unclipped cylinder guard continues blocking concave overhangs (`P0-1`) and rising lingual-fossa walls (`H1b`).
- **`P3-1` (Non-anatomical `W >= 16.4 mm` buccolingual cross-bore walk, `ivn/asc_emergence_qc.py:2315`):** Because `w_total` bounds facial setback proportionally (`0.25..0.30 * crown_w`) without clamping `f_pk >= f_exit_facial`, a synthetic block with buccolingual slice width `W >= 16.4 mm` (`> 2x` human esthetic-zone BL width `6–9.5 mm`), `is_esthetic_zone=True`, a worn `4.15 mm` buccal half, and a `10.0 mm` lingual tower inside `0.25 * W` (`H1a`) can blend `(f_fi, c_fi)` lingual to a vertical bore (`0.95 FAIL -> 2.10 PASS`). All tested anatomical single-tooth widths (`W <= 14.0 mm`, `H1b/c/d`) fail closed. Optional future hygiene: gate `peak` with `_ramp_down` against the bore's facial exit coordinate.
- **`P3-2` (Pre-existing R6 `+1.0e-10 rad` bevel/steep classification step, `ivn/asc_emergence_qc.py:2262, 2292`):** Clean `20.0°` and `6.0°` facets are `SE(3)`-invariant (`dm <= 7.06e-13 mm`), as are all step/ripple/setback/chord gates; only synthetic facets tuned to 10 decimal places to equal `20° + 1.0e-10 rad` (`H3b`) or `6° + 1.0e-10 rad` (`H3d`) straddle R6's discrete `steep` / `is_bevel` classifier.

## 5. Dual-Runtime Test Suites, Static/WP Gates & Verification Tier

- **Runtime import & pytest verification (`0` installs, `0` failures, `0` skips):**
  - `.venv` Python `3.14.6` (`ivn.__file__ = .../AUDIT-V2132/ivn/__init__.py`, `-q -n 1`): **`238 passed in 31.83s`** (includes headless `real_lower` and `real_upper` demo bundle smoke).
  - Headless `PythonSlicer` `3.9.10` (`/Users/dinhphuhuy/Applications/Slicer.app/Contents/bin/PythonSlicer`, `ivn.__file__ = .../AUDIT-V2132/ivn/__init__.py`, exact 7-dir `PY_CACHED`, `-q -o addopts=""`): **`238 passed`** (`exit 0`).
- **Static & WP gates:**
  - Py3.9 AST parse (`feature_version=(3, 9)` on `ivn/asc_emergence_qc.py`, `asc_emergence_step.py`, `test_v2_132_...py`): **`3/3 OK`**
  - `scripts/check_portability.py`: **`OK: 0 portability violations found.`**
  - `scripts/check_windows_readiness.py`: **`Windows readiness: 342 files, 0 findings (advisory)`**
  - `scripts/check_wp_gate.py --wp V2-132 --base main`: **`OK: WP V2-132 passed anti-shortcut & anti-overfit gate.`**
  - `git diff --check main...team/V2-132`: **`OK` (`0` whitespace/conflict issues)**
- **Verification tier disclaimer:** Synthetic geometry + local headless demo smoke only — **NOT** Slicer GUI, Windows workstation, or clinical validation.
