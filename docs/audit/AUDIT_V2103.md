VERDICT: FAIL

# Independent Cross-Model Audit — `AUDIT-V2103` (`V2-103 @ bfce8ec`)
- **Counts:** `P0: 0 | P1: 3 | P2: 2 | P3: 0` (3 blocking `P1`s require remediation before merge to `main`).
- **Scope, Gates & Tests (ALL PASS):** Exact 8 allowed files, `0` `tests/contracts/` edits, `0` binary files, `0 legacy ortho branding`, clean `git merge-tree --write-tree main HEAD` (`dfabaf20a99938538ed1cee4730636e32931d9c8`); `AST_39_OK 7`, `check_portability.py` (`0`), `check_windows_readiness.py` (`0` / 267 files), `check_wp_gate.py --wp V2-103 --base main` (`OK`); bare `pytest -q -n 1 --tb=short tests/test_v2_103*.py tests/test_v2_91*.py tests/test_v2_96*.py` -> **`323 passed`** (`0` failed).
- **Dual-Runtime Verification (in-worktree `ivn` & `ImplantVNLib` confirmed on `.venv 3.14.6` & `PythonSlicer 3.9.10`):** Ran all 6 Claude Opus probes (`/tmp/aud2103/probe_{bridge,bridge2,tb,tb2,phi,phi2}.py`), custom sinus/twist/SE(3) probes, and headless `PythonSlicer 3.9.10` `real_lower` (`[450,550,550]`, `PASS`) & `real_upper` (`[262,394,394]`, `PASS`).
- **Astra `XA-W14B1` (`#98`/`#99`) Closures Confirmed Clean:** `P1-01` (exact XZ overlap catches `0.02 mm` sliver, skew ridge, `SE(3) 1000 mm`, tetra sliver), `P1-03` (`0.01 mm` gap & face/vertex/edge-touching disconnected shells rejected), `P1-04` (exact 2-D entry/exit overlay + circle-arc `r_star_ov` hits exact `0.800`/`0.600`/`0.700` & `0.600` minima across identity & `SE(3) 1000 mm`), `P1-11`, `P2-01`, `P2-02`, `P2-04` (forged `I=200/50/21.5` blocked), `P2-08` (`0/20` fails across 20 random 3-D `SE(3) 1000 mm` poses on bridge & Ti-base; `4.0-1e-8` still `FAIL`).

## Blocking Findings (`P1`)
1. **`[P1-1]` `ivn/bridge.py:2087-2089` (`P1-02` dense-mesh neck bypass):** `if len(uniq_vx) > 512` uniform-index subsampling drops sharp connector necks when another span region has dense triangulation.
   - **Dual-runtime repro (`3.14.6` & `3.9.10`, `probe_bridge.py:neck_sharp_dense4000`):** Bridge with 4000 rings on `x in [6,12]` and a 75%-area-loss neck at `x=3.0` (`A=4.0, Z=1.333, h=2.0`) skips `x=3.0` and **FALSE-PASSES** (`A=15.9981, Z=10.6647, h=3.9998`).
   - **Fix:** Replace blind index subsampling with `O(V log V)` active-edge Y/Z envelope sweep retaining all local envelope minima + high-gradient vertex planes (or evaluate all unique vertex planes, failing closed if budget exceeded).
2. **`[P1-2]` `ivn/bridge.py:2138-2163` (`P1-02` interior height-kink bypass):** Unchanged-topology intervals optimize only quadratic `A(t)` and cap BFS subdivision at `depth <= 5` (`span/64`), missing piecewise-linear convex `h(x)` kinks at edge crossings `y_i(x)=y_j(x)`.
   - **Dual-runtime repro (`3.14.6` & `3.9.10`, `probe_bridge2.py`):** Valid convex twisted beams `(1.0,3.0,-0.30->0.40)` (`trueH=1.8811@5.18`, measured `1.9055 PASS` at `req=1.9011`) and `(0.8,4.0,-0.30->0.38)` (`trueH=1.5097@5.32`, measured `1.5415 PASS` at `req=1.5297`).
   - **Fix:** Evaluate exact pairwise edge-track crossing planes `y_i(x)=y_j(x)` (and/or 1-D golden-section refinement for `h(x)` & `Z(x)`) on non-prismatic intervals.
3. **`[P1-3]` `ivn/bridge.py:581-645`, `ivn/crown_tibase.py:1359-1425`, `multi_implant_step.py:595-645`, `ivn/graft_region.py:1174`, `sinus_step.py` (`P1-09`/`P2-09` residual PHI & Vietnamese F06):**
   - **Dual-runtime repro (`3.14.6` & `3.9.10`, `probe_phi.py`):** `bridge`, `tibase`, and `multi_implant_step` accept verbatim (`phi_free=True`) 9–10 digit grouped IDs (`123:456:7890`, `123 456 7890`, `123:456:789`), Vietnamese F06 density (`mật độ xương`, `Mật_Độ_Xương_850`, `matdoxuong`), and `tên_BN`; all 7 entry points accept ISO/DMY birth dates (`SITE-1980-05-12`, `12.05.1980`) and `SoBenhAn_99`/`so_ho_so_12`.
   - **Fix:** Unify compact/folded validator across all 5 modules enforcing `re.search(r"\d{9,}", compact)`, blocking `matdoxuong`/`tenbn`/`sobenhan`/`sohoso`, and rejecting ISO/DMY date patterns.

## Non-Blocking Findings (`P2`)
4. **`[P2-1]` `ivn/sinus_lift.py:1565-1635`, `sinus_step.py:731-775` (`P2-03` slope-rewrite bypass):**
   - **Dual-runtime repro (`3.14.6` & `3.9.10`):** (a) `5x5` needle spike (`du=dv=1, n=15, area=12, vol=5.11, peak=5.0`, real slope `81.93° FAIL`) passes BOTH validators after slope-only `replace(qc, max_slope_deg=45.0, status='PASS', failure_reasons=())` (`max_drop_span=6.0>=4.995` skips continuity check); (b) Astra `3x3` Spike (`peak=3, vol=3`, real `76.74° FAIL`) also passes after rewriting `n=6, area=2.0, diam=2*sqrt(2/pi), aspect=3/diam, slope=45.0, status='PASS'`.
   - **Fix:** Enforce discrete Lipschitz-cone volume lower bound `V_min(peak, tan(slope))` for all `n_lifted >= 2` and/or recompute from the source height grid at `sinus_step`.
5. **`[P2-2]` `ivn/{bridge,crown_tibase,graft_region}.py`, `multi_implant_step.py`, `sinus_step.py` (`P2-09` clean-ID false positives):**
   - **Dual-runtime repro (`probe_phi.py`):** `d[-_.]*[1-5](?![A-Za-z0-9])` falsely rejects clean dental IDs `QUAD_1`, `QUAD_2`, `PAD_3`, `GRID_5` across all 7 entry points as F06 bone density. Fix: require word boundary before `d` when followed by a separator (`(?:^|[^A-Za-z0-9])d[-_.\s]*[1-5](?![A-Za-z0-9])|(?<![0-9])d[1-5](?![A-Za-z0-9])`).

*Verification level: headless dual-runtime (`Python 3.14.6` + `PythonSlicer 3.9.10`), 6 Opus probes + custom adversarial probes + `real_lower`/`real_upper`; no Slicer GUI launched.*
