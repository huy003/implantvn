VERDICT: FAIL
Audited Commit SHA: dc12b71e
Main Base SHA: c0054134
Delta Base SHA: d45a772e
Finding Counts: P0: 0 | P1: 2 | P2: 1 | P3: 0
Verification Tier: local macOS synthetic + real_lower/real_upper smoke; NOT clinical validation

## AUDIT-V2137R4 · Opposite-Model Delta Sign-Off Withheld

`V2-137 R4` (`dc12b71e`, delta `d45a772e..dc12b71e`) touches only the 3 expected WP files (`ivn/custom_abutment_qc.py`, `tests/test_v2_137_custom_abutment_emergence_and_cement_margin_qc.py`, `outputs/agent_mailbox/to_claude/V2-137_DONE.md`), leaves `tests/contracts/` untouched (`0` diff vs `main`), passes all static gates, and **cleanly closes both `AUDIT_V2137R3` blocking repros (`P1-1` slanted steep-edge barycentric clamping across `1000–5000 mm` and `P1-2` circular-cuff `tan_tol` overhangs / shifted tangent controls)**.

However, full 66-item execution on **headless `PythonSlicer 3.9.10`** and adversarial probing of the `R4` delta across `1000–5000 mm` `SE(3)` transforms on **both** `.venv/bin/python` (`3.14.6`) and `PythonSlicer` (`3.9.10`) uncovered **2 P1 defects and 1 P2 defect**:

1. **`P1-1` (`R4` circular-cuff `1e-10 rad` cross-edge root deduplication):** silently drops certified Zone-3 protruding coronal arcs (`r_in < d <= ~9e-9 mm`), producing a **`3.911 mm` false `PASS`** (`1.2894 mm PASS` vs exact `5.2000 mm FAIL`) on a 1-component genus-0 watertight closed gingival cast and silent **`PASS <-> FAIL` flips** under `SE(3) 1000 mm` with zero `CustomAbutmentError`.
2. **`P1-2` (unconditioned `atan2(dr, 0.0)` platform-flush flare singularity):** **breaks the WP's own test suite on headless `PythonSlicer 3.9.10` (`65 passed, 1 failed` at `test_16` line `1987`)** with a **`+90.0°` analytical error** (`90.0°` vs exact `0.0°`), and silently flips **`0.0° PASS <-> 90.0° FAIL ('EMERGENCE_FLARE_ANGLE_EXCEEDED',)`** under `SE(3) 1000–5000 mm` on `.venv 3.14.6`.
3. **`P2-1` (`R4` polyline open-border `_CLIP_TOL_MM = 1e-11 mm` hard coverage cutoff):** toggles entire parallel margin segments in/out of `covered_len` near open IOS scan borders, causing **`0.25` discontinuous `margin_coverage_fraction` jumps** (`0.75 <-> 1.00`) and silent **`PASS (passed=True) <-> UNKNOWN (passed=False)`** verdict flips under `SE(3) 1000–5000 mm`.

Verification tier: `local macOS synthetic + real_lower/real_upper smoke; NOT clinical validation` (executed locally in `.venv 3.14.6` and headless `PythonSlicer 3.9.10` on macOS only — NOT Windows-workstation-verified and NOT clinically validated).

---

### Findings (`dc12b71e`)

| ID | Severity | Reproduction & Consequence (verified on `.venv 3.14.6` & `PythonSlicer 3.9.10`) | Root Cause & Required Fix |
|---|---|---|---|
| **P1-1** | **P1** | **Circular-cuff `1e-10 rad` cross-edge root deduplication silently drops certified Zone-3 protruding coronal arcs (`3.911 mm` false `PASS` on a genus-0 watertight closed cast + silent `PASS <-> FAIL` `SE(3) 1000 mm` flips).**<br>On a single connected genus-0 watertight closed gingival polyhedron (`V=14, F=24, E=36, V-E+F=2`, positive signed volume, 0 self-intersections, min 3D vertex spacing `0.10 mm`) with coronal base `z = 3.50 mm` (`cuff_z = 2.80 mm`, `R = 2.0 mm`) and upward papilla triangle `T = ((-0.05, -2.5, 3.6), (0.05, -2.5, 3.6), (0.0, 2.0 + d_lobe, 8.0))` (`\|det2\| = 0.45 mm^2 >> 1e-13`, gentle slope `\|\|grad z\|\| = 0.978`, `dist_o = 0.0`, `rad_margin = 0.5005 mm >> r_in` -> certified Zone 3):<br>• At `d_lobe = 8.0e-9 mm` (`8.0 nm = 2,250 x pos_unc` past `R = 2.0`), `(0.0, 2.0)` lies strictly inside `T` with exact analytical `max_sub = 5.1999999922 mm` (`FAIL` at `sub_thr = 1.50 mm`). Both runtimes report **`1.2893716816 mm PASS`** across Poses `X`, `Y` (`1000 mm`), and `X5K` (`5000 mm`) (**`-3.911 mm` analytical error / false `PASS`**; Pose `I` raises `ILL_CONDITIONED` only when an unrelated base breakpoint lands at `pi/2`, and on the 3-triangle open control `I, X, Y, X5K` all return `1.2893716816 mm PASS`).<br>• At `d_lobe = 9.00002e-9 mm`, `1000 mm` `SE(3)` transforms flip silently between **`5.1999999912 mm FAIL ('CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL',)`** (`I, X, Y, X5K`, `rand1..5, 7..11`) and **`1.2893716815 mm PASS`** (`rand6` on both runtimes; `rand0` on `.venv`) with zero `CustomAbutmentError`. | `ivn/custom_abutment_qc.py:3047–3096, 3114–3142, 3279–3356`: `T` is classified as certified Zone 3 (`rad_margin = 0.5005 mm >> r_in`), and `extra_bps` (`3093–3096`) ignores vertex `V2` because `\|R - r(V2)\| = 8e-9 > r_in` (`8.88e-12 mm`). In `3116–3128`, `abs(ang - angs[-1]) > 1e-10` merges the two distinct circle crossings on edges `V1->V2` and `V2->V0` (`Delta_ang ≈ 8.89e-11 rad <= 1e-10`) into a single angle, parity-deleting the entire upper arc near `(0, 2.0)` while retaining only the low bottom arc near `(0, -2.0)`.<br>**Fix:** Do not discard narrow multi-edge circle chords (`Delta_ang <= 1e-10` or `a1 - a0 <= 1e-11`) without recording their midpoint/vertex angles (`r_v >= R - r_in`) as exact point/arc envelope candidates and propagating their elevation range into `[sub_lo, sub_hi]` / `[sup_lo, sup_hi]`. |
| **P1-2** | **P1** | **Platform-flush explicit margin `atan2(dr, 0.0)` `0/0` singularity breaks `test_16` on headless `PythonSlicer 3.9.10` (`65 passed, 1 failed`) and flips `0.0° PASS <-> 90.0° FAIL` under `SE(3) 1000–5000 mm` on `.venv 3.14.6`.**<br>• Running all 66 items of `tests/test_v2_137_custom_abutment_emergence_and_cement_margin_qc.py` under headless `PythonSlicer 3.9.10` fails at `test_16` line `1987` (`AssertionError`): on `flush_curve = {(2.0 cos t, 2.0 sin t, 0.0)}` (`R_p = 2.0 mm`, analytical flare `0.0°`), `PythonSlicer` computes `max_emergence_flare_angle_deg = 90.0°` at Identity pose `I`.<br>• At clinical threshold `flare_thr = 45.0°`, `PythonSlicer 3.9.10` reports **`90.000000° FAIL ('EMERGENCE_FLARE_ANGLE_EXCEEDED',)`** at `I, X, Y, X5K`, while `.venv 3.14.6` reports **`0.000000° PASS`** at `I` and flips **`+90.0°` to `90.000000° FAIL ('EMERGENCE_FLARE_ANGLE_EXCEEDED',)`** at `X`, `Y` (`1000 mm`), and `X5K` (`5000 mm`) with zero `CustomAbutmentError`. (`test_16` masked the `.venv` `SE(3)` jump by setting `max_emergence_flare_angle_deg=90.0` on line `1980` and omitting the flare assertion on `qc_fl_r` at line `1992`.) | `ivn/custom_abutment_qc.py:459–468` (`_eval_flare_at`) and `slicer/ImplantVN/ImplantVNLib/logic/custom_abutment_step.py:266–274` (`_flare_at`): `dr = math.hypot(u, v) - platform_radius_mm` is tested against `dr <= 0.0` without coordinate-uncertainty tolerance before `math.atan2(dr, z_eff)`. At `z_eff = 0.0` (or `0 <= z_eff ~ pos_unc`), `+1 ULP` in `hypot(2 cos t, 2 sin t)` (`+4.44e-16 mm` on `x86_64` `libm` at `I`, or `~1e-13 mm` under `SE(3) 1000 mm` on `arm64`) jumps `atan2(dr, z_eff)` discontinuously from `0.0°` to `90.0°`.<br>**Fix:** Clamp sub-uncertainty radial ULP noise (`dr <= radial_unc`) to `0.0` identically in `ivn/custom_abutment_qc.py` and `custom_abutment_step.py`, bound `[flare_lo, flare_hi]` over `(dr ± pos_unc, z ± pos_unc)` so genuinely indeterminate near-platform flare threshold comparisons fail closed with `CustomAbutmentError`, and verify all 66 tests pass under headless `PythonSlicer 3.9.10`. |
| **P2-1** | **P2** | **Open-boundary `_CLIP_TOL_MM = 1e-11 mm` boolean clipping switch causes `0.25` coverage jumps and silent `PASS (passed=True) <-> UNKNOWN (passed=False)` flips under `SE(3) 1000–5000 mm`.**<br>On an open gingival scan patch `[-2, 6] x [-6, 6]` at `z = 2.5 mm` with explicit margin loop `[(-2 - eps, -2, 2), (2, -2, 2), (2, 2, 2), (-2 - eps, 2, 2)]` (`4.0 mm` left edge = `25%` of perimeter, running parallel to open border `x = -2.0`), on **both** runtimes:<br>• At `eps = 9.95e-12 mm`: Poses `I, X, Y, X5K` and 11/12 random `1000 mm` poses return **`PASS` (`cov = 1.00000000`, `passed = True`)**, while `1000 mm` Pose `r5` flips to **`UNKNOWN` (`cov = 0.75000000`, `passed = False`, `'NO_GINGIVAL_SURFACE_OVERLAP'`)**.<br>• At `eps = 1.00002e-11 mm`: Poses `I, X, Y` return **`UNKNOWN` (`cov = 0.75000000`, `passed = False`)**, while 6–7/12 random `1000 mm` poses and `X5K` (`5000 mm`) flip to **`PASS` (`cov = 1.00000000`, `passed = True`)** with zero `CustomAbutmentError`. | `ivn/custom_abutment_qc.py:2645–2648, 2719–2721, 5243`: `_clip_segment_to_ccw_tri_2d[_dec]` applies a hard `s >= -_CLIP_TOL_MM` (`-1e-11 mm`) cutoff on open mesh boundary edges without tracking `[cov_lo, cov_hi]` across `pos_unc`. While internal triangle seams share an adjacent triangle, an open scan border has no neighbor, so `1 ULP` of `SE(3) 1000–5000 mm` rounding toggles the entire parallel segment (`25%`–`100%` of perimeter) across `1.0 - _COVERAGE_COMPLETE_TOL`.<br>**Fix:** Compute certified `[cov_lo, cov_hi]` (shrinking open-boundary inclusion by `pos_unc` for `cov_lo` and expanding by `_CLIP_TOL_MM + pos_unc` for `cov_hi`, or restricting `_CLIP_TOL_MM` halo coverage to shared interior seams) and fail closed when `1.0 - _COVERAGE_COMPLETE_TOL` falls inside `(cov_lo, cov_hi)`. |

---

### Disposition of `AUDIT_V2137R3` Findings, Scope & Static/Runtime Gates

1. **`AUDIT_V2137R3 P1-1` (`R3_P1_1` out-of-triangle plane extrapolation across slanted steep edges):** **CLOSED.** `_project_point_to_ccw_tri_2d[_dec]`, `_voronoi_split_segment_t_{2d,dec}`, strict-interior dominance, and `_point_env_z_bounds` eliminate the `+0.450 / +0.498 mm` overshoot. `d = 8e-5` (`sub_thr = 0.1250003`) and `d = 1e-10` (`sub_thr = 0.30`) at `eps = 9e-12` and `1.00002e-11` all report exact `0.1250000000 mm PASS` (`mean = 0.0000000000 mm`) across `I, X, Y` (`1000 mm`) and `X5K, Y5K` (`5000 mm`) on both `.venv 3.14.6` and `PythonSlicer 3.9.10`.
2. **`AUDIT_V2137R3 P1-2` (`R3_P1_2_circ_1e-10`, `R3_P1_2_circ_8e-5`, `R3_P1_2_tan_shift`):** **CLOSED FOR THE AUDITED TANGENCY REGIME (new `1e-10 rad` cross-edge dedup defect in `P1-1` above).** `R3_P1_2_circ_1e-10` (`~1.00001..1.00046 mm FAIL`), `R3_P1_2_circ_8e-5` (`~2.124e-6..2.127e-6 mm FAIL`), and `R3_P1_2_tan_shift` (`~3.20000447 mm FAIL`) match on `I, X, Y` (`1000 mm`) and fail closed with `CustomAbutmentError: margin_elevation: ILL_CONDITIONED_*` at `5000 mm` (`X5K, Y5K`) on both runtimes.
3. **Additional controls (`float32` quantization, concave lumen, tamper/PHI/F06/ReviewGraph, live demo bundles) & repo gates:**
   - `git rev-parse HEAD` = `dc12b71e1933748eb6a572b84dffc864e40090ee`; `git rev-parse main` = `c005413417a26419e3e9e103e7c82edf30e8d65b`; `git rev-parse d45a772e` = `d45a772e45d95fb5c34d21bcb7880fc04364e29a`.
   - `git diff --stat main...HEAD -- tests/contracts/` = empty (`0` contract edits).
   - `git merge-tree --write-tree main HEAD` = `b729341344325b5c7bfafe0f529e794357560215` (clean merge).
   - `git diff --numstat d45a772e..dc12b71e` = `ivn/custom_abutment_qc.py` (`+1329/-291`), `outputs/agent_mailbox/to_claude/V2-137_DONE.md` (`+8/-7`), `tests/test_v2_137_custom_abutment_emergence_and_cement_margin_qc.py` (`+427/-1`).
   - Static gates: `AST_39_OK 3`; `scripts/check_portability.py ivn slicer scripts` -> `OK: 0 portability violations found.`; `scripts/check_windows_readiness.py ivn slicer scripts` -> `Windows readiness: 274 files, 0 findings (advisory)`; `scripts/check_wp_gate.py --wp V2-137 --base main` -> `OK: WP V2-137 passed anti-shortcut & anti-overfit gate.`; `git diff --check main...HEAD` -> clean.
   - `float32`-quantized closed slab (`R4_f32_slab`) reports exact `0.8000000000 mm PASS` across `I, X5K, Y5K` on both runtimes.
   - Full test suite on `.venv 3.14.6`: `66 passed in 28.46s`.
   - Full 66-item test suite on headless `PythonSlicer 3.9.10`: **`65 passed, 1 failed in 49.33s`** (`FAIL: test_16_audit_p2_1_margin_curve_axis_winding_selfint_and_subplatform`, see `P1-2`).
   - Live `real_lower` and `real_upper` demo bundles (`IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`): `test_12` passed on **both** `.venv 3.14.6` and headless `PythonSlicer 3.9.10`.

---

<details>
<summary>Reproducible commands & key outputs · `.venv 3.14.6` and `PythonSlicer 3.9.10`</summary>

```zsh
cd /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2137
export GIT_CONFIG_GLOBAL=/dev/null
export IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles
export PYTHONPATH="$PWD:$PWD/slicer/ImplantVN"
export LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS="-p no:cacheprovider"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1 ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
V=/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin
S=/Users/dinhphuhuy/Applications/Slicer.app/Contents/bin/PythonSlicer

git rev-parse HEAD main d45a772e
git diff --stat main...HEAD -- tests/contracts/
git diff --numstat d45a772e..dc12b71e
git merge-tree --write-tree main HEAD
git diff --check main...HEAD
"$V/python" scripts/check_portability.py ivn slicer scripts
"$V/python" scripts/check_windows_readiness.py ivn slicer scripts
"$V/python" scripts/check_wp_gate.py --wp V2-137 --base main
"$V/python" -c 'import ast, pathlib; ps=["ivn/custom_abutment_qc.py","slicer/ImplantVN/ImplantVNLib/logic/custom_abutment_step.py","tests/test_v2_137_custom_abutment_emergence_and_cement_margin_qc.py"]; [ast.parse(pathlib.Path(p).read_text(encoding="utf-8"), filename=p, feature_version=(3,9)) for p in ps]; print("AST_39_OK", len(ps))'
"$V/pytest" -q tests/test_v2_137_custom_abutment_emergence_and_cement_margin_qc.py
```

```text
dc12b71e1933748eb6a572b84dffc864e40090ee
c005413417a26419e3e9e103e7c82edf30e8d65b
d45a772e45d95fb5c34d21bcb7880fc04364e29a
1329	291	ivn/custom_abutment_qc.py
8	7	outputs/agent_mailbox/to_claude/V2-137_DONE.md
427	1	tests/test_v2_137_custom_abutment_emergence_and_cement_margin_qc.py
b729341344325b5c7bfafe0f529e794357560215
OK: 0 portability violations found.
Windows readiness: 274 files, 0 findings (advisory)
OK: WP V2-137 passed anti-shortcut & anti-overfit gate.
AST_39_OK 3
..................................................................       [100%]
66 passed in 28.46s
```

Self-contained probe script executed on both `"$V/python"` (`3.14.6`) and `"$S"` (`3.9.10`):

```python
import sys, os, math, numpy as np, ivn
from pathlib import Path
from ivn.frames import assert_rigid
from ivn.custom_abutment_qc import *
from ImplantVNLib.logic.custom_abutment_step import custom_abutment_diagnostics as diag

print("RUNTIME:", sys.version.split()[0], ivn.__file__)
assert Path(ivn.__file__).resolve().parent == Path.cwd().resolve() / "ivn"
I, X, Y, X5K = (1., 0., 0.), (.8, .6, 1000.), (5/13, 12/13, 1000.), (.8, .6, 5000.)

def pose_rt(p):
    c, s, x = p
    R = np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])
    t = np.array([x, 0., 0.])
    M = np.eye(4); M[:3, :3], M[:3, 3] = R, t; assert_rigid(M)
    return R, t

def rand_se3(seed, scale=1000.):
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    d = np.sign(np.diag(r)); d[d == 0] = 1.
    rot = q * d[None, :]
    if np.linalg.det(rot) < 0: rot[:, 0] *= -1.
    td = rng.standard_normal(3); tv = (td / np.linalg.norm(td)) * scale
    M = np.eye(4); M[:3, :3], M[:3, 3] = rot, tv; assert_rigid(M)
    return rot, tv

def run_rt(lbl, v, f, R, t, h=2.8, p=(), sub_thr=1.5, sup_thr=10., flare_thr=80., blanch_thr=10.):
    a = CustomAbutmentSpec("Audit", tuple(float(x) for x in t), tuple(float(x) for x in R[:, 2]),
                           2., h, 4.5, 1.8, margin_curve_lps=tuple(tuple(float(c) for c in (R @ np.asarray(u) + t)) for u in p))
    th = CustomAbutmentThresholds(sub_thr, sup_thr, 4., flare_thr, .01, .04, blanch_thr)
    try:
        q = evaluate_custom_abutment_qc(a, np.asarray(v, float) @ R.T + t, np.asarray(f, np.int64), thresholds=th, is_esthetic_zone=True)
        assert diag([q])["overall_status"] == q.status
        print(lbl, q.status, f"cov={q.margin_coverage_fraction:.8f}", f"sub={q.max_subgingival_cement_depth_mm}",
              f"sup={q.max_supragingival_margin_exposure_mm}", f"flare={q.max_emergence_flare_angle_deg:.6f}", q.failure_reasons)
    except CustomAbutmentError as exc:
        print(lbl, "FAIL_CLOSED_ERROR", exc)

# P1-1: 1-component genus-0 watertight closed gingival cast (V=14, F=24, E=36, V-E+F=2)
def closed_papilla(d_lobe):
    v = [(-6,-6,-2),(6,-6,-2),(6,6,-2),(-6,6,-2), (-6,-6,3.5),(6,-6,3.5),(6,6,3.5),(-6,6,3.5),
         (-.05,-2.6,3.5),(.05,-2.6,3.5),(0,-2.4,3.5), (-.05,-2.5,3.6),(.05,-2.5,3.6),(0,2.+d_lobe,8.)]
    f = [(0,2,1),(0,3,2),(0,1,5),(0,5,4),(1,2,6),(1,6,5),(2,3,7),(2,7,6),(3,0,4),(3,4,7),
         (4,5,9),(4,9,8),(5,6,10),(5,10,9),(6,7,10),(7,8,10),(7,4,8),
         (8,9,12),(8,12,11),(9,10,13),(9,13,12),(10,8,11),(10,11,13),(11,12,13)]
    return v, f

for dl in (8.0e-9, 9.00002e-9):
    vp, fp = closed_papilla(dl)
    for pn, po in (("I", I), ("X", X), ("Y", Y), ("X5K", X5K)):
        run_rt(f"P1_1_d{dl:.5e}-{pn}", vp, fp, *pose_rt(po))
for sd in (1, 6):
    vp, fp = closed_papilla(9.00002e-9)
    run_rt(f"P1_1_d9e-9_rand{sd}", vp, fp, *rand_se3(9900 + sd))

# P1-2: Platform-flush explicit margin curve (test_16 flush_curve, exact analytical flare = 0.0 deg)
vg = [(-10,-10,3),(10,-10,3),(10,10,3),(-10,10,3)]; fg = [(0,1,2),(0,2,3)]
fc = [(2.*math.cos(float(t)), 2.*math.sin(float(t)), 0.) for t in np.linspace(0., 2.*math.pi, 24, endpoint=False)]
for pn, po in (("I", I), ("X", X), ("Y", Y), ("X5K", X5K)):
    run_rt(f"P1_2_flush_flare-{pn}", vg, fg, *pose_rt(po), h=2.2, p=fc, sub_thr=4., flare_thr=45.)

# P2-1: Open gingival border _CLIP_TOL_MM = 1e-11 mm coverage switch
vo = [(-2,-6,2.5),(6,-6,2.5),(6,6,2.5),(-2,6,2.5)]; fo = [(0,1,2),(0,2,3)]
po_m = [(-2.-1.00002e-11,-2.,2.),(2.,-2.,2.),(2.,2.,2.),(-2.-1.00002e-11,2.,2.)]
for pn, po in (("I", I), ("X", X), ("X5K", X5K)):
    run_rt(f"P2_1_open_cov-{pn}", vo, fo, *pose_rt(po), h=2., p=po_m)
for sd in (0, 3):
    run_rt(f"P2_1_open_cov_rand{sd}", vo, fo, *rand_se3(8800 + sd), h=2., p=po_m)
```

Key output lines (identical across `.venv 3.14.6` and `PythonSlicer 3.9.10`, except `P1_2_flush_flare-I` which is `0.0° PASS` on `.venv 3.14.6` vs `90.0° FAIL` on `PythonSlicer 3.9.10`):

```text
P1_1_d8.00000e-09-I FAIL_CLOSED_ERROR margin_elevation: ILL_CONDITIONED_SUBGINGIVAL_THRESHOLD_COMPARISON
P1_1_d8.00000e-09-X PASS cov=1.00000000 sub=1.2893716816 sup=0.0 flare=0.000000 ()
P1_1_d8.00000e-09-Y PASS cov=1.00000000 sub=1.2893716816 sup=0.0 flare=0.000000 ()
P1_1_d8.00000e-09-X5K PASS cov=1.00000000 sub=1.2893716816 sup=0.0 flare=0.000000 ()
P1_1_d9.00002e-09-I FAIL cov=1.00000000 sub=5.1999999912 sup=0.0 flare=0.000000 ('CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL',)
P1_1_d9.00002e-09-X FAIL cov=1.00000000 sub=5.1999999912 sup=0.0 flare=0.000000 ('CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL',)
P1_1_d9.00002e-09-Y FAIL cov=1.00000000 sub=5.1999999912 sup=0.0 flare=0.000000 ('CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL',)
P1_1_d9.00002e-09-X5K FAIL cov=1.00000000 sub=5.1999999912 sup=0.0 flare=0.000000 ('CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL',)
P1_1_d9e-9_rand1 FAIL cov=1.00000000 sub=5.1999999912 sup=0.0 flare=0.000000 ('CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL',)
P1_1_d9e-9_rand6 PASS cov=1.00000000 sub=1.2893716815 sup=0.0 flare=0.000000 ()
P1_2_flush_flare-I PASS cov=1.00000000 sub=3.0 sup=0.0 flare=0.000000 ()            # .venv 3.14.6
P1_2_flush_flare-I FAIL cov=1.00000000 sub=3.0 sup=0.0 flare=90.000000 ('EMERGENCE_FLARE_ANGLE_EXCEEDED',)  # PythonSlicer 3.9.10 (also fails test_16:1987)
P1_2_flush_flare-X FAIL cov=1.00000000 sub=3.0 sup=0.0 flare=90.000000 ('EMERGENCE_FLARE_ANGLE_EXCEEDED',)
P1_2_flush_flare-Y FAIL cov=1.00000000 sub=3.0 sup=0.0 flare=90.000000 ('EMERGENCE_FLARE_ANGLE_EXCEEDED',)
P1_2_flush_flare-X5K FAIL cov=1.00000000 sub=3.0 sup=0.0 flare=90.000000 ('EMERGENCE_FLARE_ANGLE_EXCEEDED',)
P2_1_open_cov-I UNKNOWN cov=0.75000000 sub=None sup=None flare=22.500000 ('NO_GINGIVAL_SURFACE_OVERLAP',)
P2_1_open_cov-X UNKNOWN cov=0.75000000 sub=None sup=None flare=22.500000 ('NO_GINGIVAL_SURFACE_OVERLAP',)
P2_1_open_cov-X5K PASS cov=1.00000000 sub=0.5 sup=0.0 flare=22.500000 ()
P2_1_open_cov_rand0 PASS cov=1.00000000 sub=0.5 sup=0.0 flare=22.500000 ()
P2_1_open_cov_rand3 UNKNOWN cov=0.75000000 sub=None sup=None flare=22.500000 ('NO_GINGIVAL_SURFACE_OVERLAP',)
LIVE_REAL_BUNDLE_OK: real_lower -> real_lower
LIVE_REAL_BUNDLE_OK: real_upper -> real_upper
```

</details>
