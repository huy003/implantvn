VERDICT: FAIL
Audited Commit SHA: 3752081b
Main Base SHA: c3d556a3
Finding Counts: P0: 0 | P1: 2 | P2: 0 | P3: 0

## AUDIT-V2137R3 · Independent Opposite-Model Final Sign-Off Withheld

`V2-137 R3` (`3752081b`) cleanly closes `AUDIT_V2137R2` `P1-1` (eccentric closed-sulcus diagonal invariance) and `P1-2` (uncut stepped/undercut cast underside risers), and handles the original `d = 0.0` / `+5e-12` tangent probes (`P1-3`) and `step` equality probe (`P2-1`). However, independent adversarial probing of the 1-file delta `a8a2a076..3752081b -- ivn/custom_abutment_qc.py` on **both** `.venv/bin/python` (`3.14.6`) and headless `PythonSlicer` (`3.9.10`) uncovered **2 P1 defects** where tolerance clipping (`_CLIP_TOL_MM = 1e-11 mm`) and circular tangency collapsing (`tan_tol = 2e-11 mm`) interact with steep triangles without barycentric clamping or boundary-transition conditioning bounds, producing up to **`0.50 mm` analytical / false-`PASS` / false-`FAIL` errors** and silent **`PASS <-> FAIL` verdict flips** under `SE(3) 1000 mm` with zero `CustomAbutmentError`.

Verification tier: **synthetic probes + local `real_lower` / `real_upper` demo bundle module checks in `.venv` and headless `PythonSlicer` on macOS only** — NOT clinical-ready, NOT Windows-workstation-verified, and NOT clinically validated.

---

### New Findings in `ivn/custom_abutment_qc.py` (`3752081b`)

| ID | Reproduction & Consequence (both runtimes identical) | Root Cause & Required Fix |
|---|---|---|
| **P1-1** | **Out-of-triangle plane extrapolation across slanted steep edges causes `+0.450 mm` analytical error at Identity pose and silent `PASS <-> FAIL` SE(3) flips on watertight closed casts.** On a watertight closed `C^0` heightfield cast with steep strip `x in [-2-d, -2]` (`Z: 0.25y - 3 -> 0.25y + 2`) joining gentle plateau `x >= -2` (`Z = 0.25y + 2`, `\|grad Z\| = 0.25`), explicit margin loop `p` on `x in [-2+eps, 2], y in [-0.5, 0.5], z = 2.0` (`eps > 0`) lies **100% over the gentle plateau**, so exact analytical `max_sub = 0.1250000000 mm` (`mean = 0.0`) for all `eps >= 0, d > 0`.<br>• At Identity pose `I` (`eps = 9e-12`, `d = 1e-10`, `\|det2\| = 1.2e-9 >> 1e-13`, `sub_thr = 0.30 mm`), measured `max_sub = 0.5749955591 mm` (**`FAIL`**, `+0.450 mm` phantom overshoot).<br>• At `eps = 1.00002e-11`: for `d = 1e-10` (`sub_thr = 0.30 mm`), Poses `I, Y` return **`0.1250000000 mm PASS`** while Pose `X` returns **`0.6232510591 mm FAIL`** (`+0.498 mm` jump, no `CustomAbutmentError`); for `d = 8e-5` (the `AUDIT_V2137R2` step width, `sub_thr = 0.1250003 mm`), Poses `I, Y` return **`0.1250000000 mm PASS`** while Pose `X` returns **`0.1250006230 mm FAIL`** (no `CustomAbutmentError`). | Lines `1458–1495`, `1532–1536`, `1735–1737`, `1805–1895`, `1935–1967`, `4229–4236`: `_clip_segment_to_ccw_tri_2d` expands every 2D triangle edge outward by `_CLIP_TOL_MM = 1e-11 mm`, while `_clamp_z` clamps only to global vertex bounds `[min(z0,z1,z2), max(z0,z1,z2)]` (`[-4.5, +3.5]`). Across any slanted-in-`z` edge (`z_lo < z\|_edge < z_hi`), points up to `1e-11 mm` outside the triangle extrapolate the steep plane by `eps * \|\|grad z\|\|`. Because `e_raw = (1 + best_g) * pos_unc` only bounds `pos_unc ≈ 3.55e-12 mm < 1e-11 mm`, crossing `-1e-11 mm` under `SE(3)` pushes `sub_lo` directly above `thr_sub + tol_sub`, bypassing `ILL_CONDITIONED_*`.<br>**Fix:** Project/clamp 2D evaluation points barycentrically onto each triangle (`lambda_i >= 0, sum lambda_i = 1`) before evaluating `z`, and propagate edge-inclusion spatial uncertainty (`pos_unc`) into `[sub_lo, sub_hi]` / `[sup_lo, sup_hi]`. |
| **P1-2** | **Circular-cuff `tan_tol` root-collapsing silently drops overhanging steep arcs (`0.50 mm` false `PASS` on watertight closed casts) and shifts the `2.50 mm` tangent depth jump to `d = -1.99998e-11 mm`.**<br>1. *False `PASS` on closed `C^0` cast (`R3_P1_2_circ_1e-10`):* With circular cuff `R = 2.0, z = 2.0` overhanging crease `x_c = -2 + 2.00002e-11` onto steep ramp `[x_c - 1e-10, x_c]` (`\|det2\| = 1.2e-9 >> 1e-13`), exact analytical exposure at `(-2, 0)` is `1.0000100000 mm` (`FAIL` at clinical threshold `sup_thr = 0.75 mm`). Pose `I` reports **`1.0000133227 mm FAIL`**, whereas Poses `X` & `Y` report **`0.5000000000 mm PASS`** (`0.50 mm` missed exposure, zero `CustomAbutmentError`).<br>2. *Closed `8e-5 mm` flat-roof step (`R3_P1_2_circ_8e-5`, `x_top = 2 - 2.00002e-11`, `cuff_h = 3.5`, `sup_thr = 1e-6`):* Poses `I, Y` report `0.0000021250 / 0.0000021266 mm FAIL`; Pose `X` drops the steep wall and reports `0.0000000000 mm PASS`.<br>3. *Shifted `R2 P1-3` jump (`R3_P1_2_tan_shift`):* On the `R2 P1-3` exterior triangle at `d = -1.99998e-11`, Pose `I` reports **`0.7000000000 mm PASS`** while Poses `X, Y` jump `+2.50 mm` to **`3.2000044758 / 3.2000044732 mm FAIL`** (zero `CustomAbutmentError`). | Lines `1498–1529`, `2071–2125`, `2279–2295`, `4229–4236`: `_segment_circle_roots` collapses two chord roots into a single tangent root whenever `\|R - d_perp\| <= tan_tol` (`2e-11 mm` at `R = 2`), while `strict_in_tol = 1e-11 mm < tan_tol` and `[sub_lo, sub_hi]` / `[sup_lo, sup_hi]` inspect only surviving `arcs` with `pos_unc ≈ 3.55e-12 mm`. When `SE(3)` rounding nudges `R - d_perp` from `2.00002e-11` to `1.996e-11 <= tan_tol`, the steep triangle collapses to `len(angs) == 1` and is discarded from `arcs`, while the adjacent plateau triangle (`len(angs) == 1`, antipodal midpoint inside) claims full `[0, 2*pi]` coverage with `best_g <= 0.25`, hiding all steep-wall conditioning uncertainty.<br>**Fix:** Propagate the full radial tangency/clipping uncertainty band (`tan_tol + pos_unc`) across all candidate triangles near `r = R` (with barycentric clamping onto each triangle) into `[sub_lo, sub_hi]` and `[sup_lo, sup_hi]` so steep overhangs cannot vanish into a silent false `PASS` and indeterminate near-tangent transitions fail closed. |

---

### Disposition of `AUDIT_V2137R2` Findings & Scope Gates

1. **`R2 P1-1` (`collar` / `redrawn` / `redrawn-X` diagonal swap):** **CLOSED.** `_classify_closed_comp_oral_faces` partitions closed components via coronal-prism surface-edge adjacency + exact 2D polygon subtraction visibility + exterior-parity-checked free-space bridges. `collar`, `redrawn-I`, `redrawn-X`, `redrawn-Y`, and additional adversarial bulging closed sulci with tiny `0.10 x 0.10 mm` eccentric openings + diagonal swaps all report exact analytical blanching `0.466216216 mm` (`0.510000000 mm` on bulge) `FAIL` across `I, X, Y`.
2. **`R2 P1-2` (`base` / `base-Y` uncut stepped riser):** **CLOSED.** `_classify_closed_comp_oral_faces` is applied uniformly to all closed lateral faces (`nz_u < 0`, `nz_u == 0`, `nz_u > 0`). `base-I`, `base-X`, `base-Y`, and an adversarial C-shaped undercut notch on the underside of an uncut closed cast all report `0.000000000 mm PASS` across `I, X, Y`.
3. **`R2 P1-3` (`0.0` / `0.0-X` tangent + `+5e-12` control):** **PARTIALLY CLOSED (regressed at `d ≈ -tan_tol`).** `tan0.0` and `tan5e-12` report `0.7000000000 mm PASS` across `I, X, Y`, but the hard boolean switch at `delta_r = tan_tol` (`2e-11 mm`) reproduces the `2.50 mm` `PASS <-> FAIL` jump at `d = -1.99998e-11` (`P1-2` above).
4. **`R2 P2-1` (`step` / `step-X` `8e-5 mm` steep step):** **PARTIALLY CLOSED (bypassed at clip/tangency boundaries).** On the original `step` polyline, `thr_sup = 3.55` fails closed (`CustomAbutmentError: margin_elevation: ILL_CONDITIONED_EXPOSURE_THRESHOLD_COMPARISON`) across `I, X, Y`, while `3.54` (`FAIL`) and `3.56` (`PASS`) agree on verdict, coverage (`1.0`), depth (`0.70`), exposure (`3.5500000000 / 3.5500000045 / 3.5499999979..80`), and mean (`-0.3625159376 / -0.3625159387 / -0.3625159371`). Conditioning bounds are bypassed at `_CLIP_TOL_MM` / `tan_tol` transitions (`P1-1`, `P1-2` above).
5. **Prior controls, real demo bundles & repo gates:**
   - `git rev-parse HEAD` = `3752081bd973e8b6a0766ec2c4f35bfc3fbac1a8`; `git rev-parse main` = `c3d556a3d78fcb4d9421d90e23be278744639a00`.
   - `git diff --stat main...HEAD -- tests/contracts/` = empty (`0` contract edits).
   - `git merge-tree --write-tree main HEAD` = `4e2b0ec8f2742fa348c12f745e0ba715eccef66b` (clean merge).
   - `git diff --numstat a8a2a076..HEAD` = `ivn/custom_abutment_qc.py` (`+1149/-224`), `outputs/agent_mailbox/to_claude/V2-137_DONE.md` (`+11/-11`), `tests/test_v2_137_custom_abutment_emergence_and_cement_margin_qc.py` (`+427/-0`).
   - `roof2.6` (`0.200000000 mm PASS`) and `roof2.5999` (`0.200100000 mm FAIL`) match across `I, X, Y` on both runtimes.
   - Live local `real_lower` and `real_upper` demo bundles (`IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`) passed `test_12` assertions (finite metrics, `cov >= 0.9999`, `< 1e-11` `SE(3) 1000 mm` invariance, read-only `ReviewGraph` preservation) on **both** `.venv/bin/python` (`3.14.6`) and headless `PythonSlicer` (`3.9.10`).
   - Sequential single-thread `.venv/bin/pytest -q tests/test_v2_137*.py`: `64 passed in 21.53s`.
   - `check_portability.py` (`0 violations`), `check_windows_readiness.py` (`0 findings`), `check_wp_gate.py --wp V2-137 --base main` (`OK`), `git diff --check main...HEAD` (clean), Python 3.9 AST parse (`AST_39_OK 3`).

---

<details>
<summary>Exact verification commands & reproducible output · `.venv 3.14.6` and `PythonSlicer 3.9.10`</summary>

```zsh
cd /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2137
export GIT_CONFIG_GLOBAL=/dev/null
export IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles
export PYTHONPATH="$PWD:$PWD/slicer/ImplantVN"
export LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS="-p no:cacheprovider"
V=/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin
S=/Users/dinhphuhuy/Applications/Slicer.app/Contents/bin/PythonSlicer

git rev-parse HEAD main
git diff --stat main...HEAD -- tests/contracts/
git merge-tree --write-tree main HEAD
git diff --numstat a8a2a076..HEAD
"$V/pytest" -q tests/test_v2_137*.py
"$V/python" scripts/check_portability.py ivn slicer scripts
"$V/python" scripts/check_windows_readiness.py ivn slicer scripts
"$V/python" scripts/check_wp_gate.py --wp V2-137 --base main
git diff --check main...HEAD
"$V/python" -c 'import ast, pathlib, subprocess
paths = subprocess.check_output(["git", "diff", "--name-only", "main...HEAD", "--", "*.py"], text=True).splitlines()
for p in paths: ast.parse(pathlib.Path(p).read_text(encoding="utf-8"), filename=p, feature_version=(3, 9))
print("AST_39_OK", len(paths))'
```

```text
3752081bd973e8b6a0766ec2c4f35bfc3fbac1a8
c3d556a3d78fcb4d9421d90e23be278744639a00
4e2b0ec8f2742fa348c12f745e0ba715eccef66b
1149	224	ivn/custom_abutment_qc.py
11	11	outputs/agent_mailbox/to_claude/V2-137_DONE.md
427	0	tests/test_v2_137_custom_abutment_emergence_and_cement_margin_qc.py
................................................................         [100%]
64 passed in 21.53s
OK: 0 portability violations found.
Windows readiness: 274 files, 0 findings (advisory)
OK: WP V2-137 passed anti-shortcut & anti-overfit gate.
AST_39_OK 3
```

Unified probe script executed on both `"$V/python"` (`3.14.6`) and `"$S"` (`3.9.10`), exits `0` on both (columns: `coverage`, `max_sub`, `max_sup`, `mean_depth`, `max_blanching`):

```python
import sys, os, math, json, dataclasses, numpy as np, ivn
from pathlib import Path
from copy import deepcopy
from ivn.frames import assert_rigid
from ivn.custom_abutment_qc import *
from ivn.review import Artifact, ReviewGraph
from ImplantVNLib.logic.custom_abutment_step import custom_abutment_diagnostics as diag

print(sys.version.split()[0], ivn.__file__)
_REPO_ROOT = Path.cwd()
assert Path(ivn.__file__).resolve().parent == _REPO_ROOT / "ivn"
I, X, Y = (1., 0., 0.), (.8, .6, 1000.), (5/13, 12/13, 1000.)

def show(label, v, f, pose=I, h=2.5, p=(), sub_thr=1.5, sup_thr=10.):
    c, s, x = pose
    R = np.array([[c, 0, s], [0, 1., 0], [-s, 0, c]])
    t = np.array([x, 0., 0.])
    M = np.eye(4); M[:3, :3], M[:3, 3] = R, t
    assert_rigid(M)
    a = CustomAbutmentSpec("Audit", tuple(t), tuple(R[:, 2]), 2., h, 4.5, 1.8, margin_curve_lps=tuple(tuple(R @ u + t) for u in p))
    th = CustomAbutmentThresholds(sub_thr, sup_thr, 4., 80., .01, .04, .2)
    try:
        q = evaluate_custom_abutment_qc(a, np.array(v, dtype=float) @ R.T + t, np.array(f), thresholds=th, is_esthetic_zone=True)
        assert diag([q])["overall_status"] == q.status
        print(label, q.status, "%.8f %.10f %.10f %.10f %.9f" % (q.margin_coverage_fraction, q.max_subgingival_cement_depth_mm, q.max_supragingival_margin_exposure_mm, q.mean_cement_margin_depth_mm, q.max_soft_tissue_blanching_mm), q.failure_reasons)
    except CustomAbutmentError as exc:
        print(label, "FAIL_CLOSED_ERROR", str(exc))

def close_strip(xs, z_fn, xb=(-6.0, -3.5, 3.5, 6.0), ys=(-6.0, 6.0), z_bot=-10.0):
    v = [(x, y, z_fn(x, y)) for x in xs for y in ys] + [(x, y, z_bot) for x in xb for y in ys]
    f = []
    for k in range(3):
        a, b, c, d = 2*k, 2*k+1, 2*k+2, 2*k+3
        ab, bb, cb, db = 8+2*k, 8+2*k+1, 8+2*k+2, 8+2*k+3
        f.extend([(a, c, d), (a, d, b), (ab, db, cb), (ab, bb, db), (a, ab, cb), (a, cb, c), (b, d, db), (b, db, bb)])
    f.extend([(0, 1, 9), (0, 9, 8), (6, 15, 7), (6, 14, 15)])
    return v, f

# R2 probes + controls
v, f = [], []
for a, b, c, d, z in [(-1.95, 2.3, -1.95, 1.95, -1), (-1.95, 1.49, -1.95, 1.95, 2.7), (-.65, .65, .1, 1.8, 3.), (-5, 5, -5, 5, 3.), (-5, 5, -5, 5, -1)]:
    v.extend([(a, c, z), (b, c, z), (b, d, z), (a, d, z)])
for i in range(20):
    j = i // 4 * 4 + (i + 1) % 4
    u, w = (i + 4) % 20, (j + 4) % 20
    f.extend([(i, w, j), (i, u, w)])
show("collar", v, f)
f[2:4] = [(1, 5, 2), (5, 6, 2)]
for pn, po in (("I", I), ("X", X), ("Y", Y)): show(f"redrawn-{pn}", v, f, po)

v = [(x, y, z) for y in (-5, 5) for x, z in [(-5, .4), (1.5, .4), (1.5, 1.6), (5, 1.6), (5, 3.5), (-5, 3.5)]]
f = [(0, 1, 2), (0, 2, 5), (2, 3, 4), (2, 4, 5)]
f += [(a + 6, c + 6, b + 6) for a, b, c in f]
for i in range(6):
    j = (i + 1) % 6
    f.extend([(i, i + 6, j + 6), (i, j + 6, j)])
for pn, po in (("I", I), ("X", X), ("Y", Y)): show(f"base-{pn}", v, f, po)

d = 8e-5
v = [(-6, -6, 3.5), (2 - d, -6, 3.5), (2 - d, 6, 3.5), (-6, 6, 3.5), (2, -6, -5), (2, 6, -5), (6, -6, -5), (6, 6, -5)]
f = [(0, 1, 2), (0, 2, 3), (1, 4, 5), (1, 5, 2), (4, 6, 7), (4, 7, 5)]
p = [(-2, -2, 2.8), (2 - d/2, -2, 2.8), (2 - d/2, 2, 2.8), (-2, 2, 2.8)]
for sup_t in (3.55, 3.54, 3.56):
    for pn, po in (("I", I), ("X", X), ("Y", Y)): show(f"step@{sup_t}-{pn}", v, f, po, 2.8, p, 1.5, sup_t)

for d_t in (5e-12, 0.):
    v = [(-6, -6, 3.5), (6, -6, 3.5), (6, 6, 3.5), (-6, 6, 3.5), (2 + d_t, -4, 4), (4, 0, 6), (2 + d_t, 4, 8)]
    f = [(0, 1, 2), (0, 2, 3), (4, 5, 6)]
    for pn, po in (("I", I), ("X", X), ("Y", Y)): show(f"tan{d_t}-{pn}", v, f, po, 2.8)

p_r = [(2.8, 0, 2.5), (0, 2.8, 2.4), (-2.8, 0, 2.5), (0, -2.8, 2.6)]
for a in (2.6, 2.5999):
    v[4:] = [(a, -.5, .25), (a, .5, .25), (a, 0, 3.2)]
    for pn, po in (("I", I), ("X", X), ("Y", Y)): show(f"roof{a}-{pn}", v, f, po, 2.5, p_r)

# R3 new P1 findings
for d1, sthr in ((8e-5, 0.1250003), (1e-10, 0.30)):
    v1, f1 = close_strip([-6.0, -2.0 - d1, -2.0, 6.0], lambda x, y, d1=d1: (0.25*y - 3.0) if x <= -2.0 - 0.5*d1 else (0.25*y + 2.0))
    for eps in (9.0e-12, 1.00002e-11):
        p1 = [(-2.0 + eps, -0.5, 2.0), (2.0, -0.5, 2.0), (2.0, 0.5, 2.0), (-2.0 + eps, 0.5, 2.0)]
        for pn, po in (("I", I), ("X", X), ("Y", Y)): show(f"R3_P1_1_d{d1:.0e}_e{eps:.5e}-{pn}", v1, f1, po, 2.0, p1, sthr, 10.0)

d2, xc = 1e-10, -2.0 + 2.00002e-11
v2, f2 = close_strip([-6.0, xc - d2, xc, 6.0], lambda x, y: (0.25*y - 3.0) if x <= xc - 0.5*d2 else (0.25*y + 2.0))
for pn, po in (("I", I), ("X", X), ("Y", Y)): show(f"R3_P1_2_circ_1e-10-{pn}", v2, f2, po, 2.0, (), 1.5, 0.75)

d3, xt = 8e-5, 2.0 - 2.00002e-11
v3, f3 = close_strip([-6.0, xt, xt + d3, 6.0], lambda x, y: 3.5 if x <= xt + 0.5*d3 else -5.0, xb=(-6.0, xt, xt + d3, 6.0))
for pn, po in (("I", I), ("X", X), ("Y", Y)): show(f"R3_P1_2_circ_8e-5-{pn}", v3, f3, po, 3.5, (), 1.5, 1.0e-6)

d4 = -1.99998e-11
v4 = [(-6, -6, 3.5), (6, -6, 3.5), (6, 6, 3.5), (-6, 6, 3.5), (2 + d4, -4, 4), (4, 0, 6), (2 + d4, 4, 8)]
f4 = [(0, 1, 2), (0, 2, 3), (4, 5, 6)]
for pn, po in (("I", I), ("X", X), ("Y", Y)): show(f"R3_P1_2_tan_shift-{pn}", v4, f4, po, 2.8, (), 1.5, 10.0)

custom_abutment_diagnostics = diag
src = next(Path("tests").glob("test_v2_137*.py")).read_text(encoding="utf-8").splitlines(True)
for lo, hi in [(64, 77), (227, 260), (1151, 1456), (1458, 1527)]:
    exec("from __future__ import annotations\n" + "".join(src[lo - 1 : hi]))
for case in ["real_lower", "real_upper"]:
    assert _find_demo_bundle_dir(case) == Path(os.environ["IMPLANTVN_DEMO_BUNDLE_DIR"]) / case
    test_12_real_lower_and_real_upper_smoke_via_get_real_bundle(case)
    print(case, "test_12 assertions OK")
```

Runtime header lines:

```text
3.14.6 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2137/ivn/__init__.py
3.9.10 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2137/ivn/__init__.py
```

Output lines (identical across both runtimes; `step-Y` exposure last digit `79` on `3.14.6` vs `80` on `3.9.10`, `R3_P1_1_d1e-10_e9e-12-Y` sub `42321` vs `41171`):

```text
collar FAIL 1.00000000 0.5000000000 0.0000000000 0.5000000000 0.466216216 ('SOFT_TISSUE_OVERCOMPRESSION',)
redrawn-I FAIL 1.00000000 0.5000000000 0.0000000000 0.5000000000 0.466216216 ('SOFT_TISSUE_OVERCOMPRESSION',)
redrawn-X FAIL 1.00000000 0.5000000000 0.0000000000 0.5000000000 0.466216216 ('SOFT_TISSUE_OVERCOMPRESSION',)
redrawn-Y FAIL 1.00000000 0.5000000000 0.0000000000 0.5000000000 0.466216216 ('SOFT_TISSUE_OVERCOMPRESSION',)
base-I PASS 1.00000000 1.0000000000 0.0000000000 1.0000000000 0.000000000 ()
base-X PASS 1.00000000 1.0000000000 0.0000000000 1.0000000000 0.000000000 ()
base-Y PASS 1.00000000 1.0000000000 0.0000000000 1.0000000000 0.000000000 ()
step@3.55-I FAIL_CLOSED_ERROR margin_elevation: ILL_CONDITIONED_EXPOSURE_THRESHOLD_COMPARISON
step@3.55-X FAIL_CLOSED_ERROR margin_elevation: ILL_CONDITIONED_EXPOSURE_THRESHOLD_COMPARISON
step@3.55-Y FAIL_CLOSED_ERROR margin_elevation: ILL_CONDITIONED_EXPOSURE_THRESHOLD_COMPARISON
step@3.54-I FAIL 1.00000000 0.7000000000 3.5500000000 -0.3625159376 0.000047252 ('MARGIN_EXPOSED_SUPRAGINGIVAL',)
step@3.54-X FAIL 1.00000000 0.7000000000 3.5500000045 -0.3625159387 0.000047252 ('MARGIN_EXPOSED_SUPRAGINGIVAL',)
step@3.54-Y FAIL 1.00000000 0.7000000000 3.5499999980 -0.3625159371 0.000047252 ('MARGIN_EXPOSED_SUPRAGINGIVAL',)
step@3.56-I PASS 1.00000000 0.7000000000 3.5500000000 -0.3625159376 0.000047252 ()
step@3.56-X PASS 1.00000000 0.7000000000 3.5500000045 -0.3625159387 0.000047252 ()
step@3.56-Y PASS 1.00000000 0.7000000000 3.5499999980 -0.3625159371 0.000047252 ()
tan5e-12-I PASS 1.00000000 0.7000000000 0.0000000000 0.7000000000 0.000000000 ()
tan5e-12-X PASS 1.00000000 0.7000000000 0.0000000000 0.7000000000 0.000000000 ()
tan5e-12-Y PASS 1.00000000 0.7000000000 0.0000000000 0.7000000000 0.000000000 ()
tan0.0-I PASS 1.00000000 0.7000000000 0.0000000000 0.7000000000 0.000000000 ()
tan0.0-X PASS 1.00000000 0.7000000000 0.0000000000 0.7000000000 0.000000000 ()
tan0.0-Y PASS 1.00000000 0.7000000000 0.0000000000 0.7000000000 0.000000000 ()
roof2.6-I PASS 1.00000000 1.1000000000 0.0000000000 1.0000000000 0.200000000 ()
roof2.6-X PASS 1.00000000 1.1000000000 0.0000000000 1.0000000000 0.200000000 ()
roof2.6-Y PASS 1.00000000 1.1000000000 0.0000000000 1.0000000000 0.200000000 ()
roof2.5999-I FAIL 1.00000000 1.1000000000 0.0000000000 1.0000000000 0.200100000 ('SOFT_TISSUE_OVERCOMPRESSION',)
roof2.5999-X FAIL 1.00000000 1.1000000000 0.0000000000 1.0000000000 0.200100000 ('SOFT_TISSUE_OVERCOMPRESSION',)
roof2.5999-Y FAIL 1.00000000 1.1000000000 0.0000000000 1.0000000000 0.200100000 ('SOFT_TISSUE_OVERCOMPRESSION',)
R3_P1_1_d8e-05_e9.00000e-12-I FAIL 1.00000000 0.1250005625 0.1250000000 0.0000000562 0.000000000 ('CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL',)
R3_P1_1_d8e-05_e9.00000e-12-X FAIL 1.00000000 0.1250005607 0.1250000000 0.0000000561 0.000000000 ('CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL',)
R3_P1_1_d8e-05_e9.00000e-12-Y FAIL 1.00000000 0.1250005613 0.1250000000 0.0000000561 0.000000000 ('CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL',)
R3_P1_1_d8e-05_e1.00002e-11-I PASS 1.00000000 0.1250000000 0.1250000000 0.0000000000 0.000000000 ()
R3_P1_1_d8e-05_e1.00002e-11-X FAIL 1.00000000 0.1250006230 0.1250000000 0.0000000623 0.000000000 ('CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL',)
R3_P1_1_d8e-05_e1.00002e-11-Y PASS 1.00000000 0.1250000000 0.1250000000 -0.0000000000 0.000000000 ()
R3_P1_1_d1e-10_e9.00000e-12-I FAIL 1.00000000 0.5749955591 0.1250000000 0.0449995559 0.000000000 ('CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL',)
R3_P1_1_d1e-10_e9.00000e-12-X FAIL 1.00000000 0.5734341156 0.1250000000 0.0448359151 0.000000000 ('CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL',)
R3_P1_1_d1e-10_e9.00000e-12-Y FAIL 1.00000000 0.5740841171 0.1250000000 0.0449042269 0.000000000 ('CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL',)
R3_P1_1_d1e-10_e1.00002e-11-I PASS 1.00000000 0.1250000000 0.1250000000 0.0000000000 0.000000000 ()
R3_P1_1_d1e-10_e1.00002e-11-X FAIL 1.00000000 0.6232510591 0.1250000000 0.0498176094 0.000000000 ('CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL',)
R3_P1_1_d1e-10_e1.00002e-11-Y PASS 1.00000000 0.1250000000 0.1250000000 -0.0000000000 0.000000000 ()
R3_P1_2_circ_1e-10-I FAIL 1.00000000 0.5000000000 1.0000133227 -0.0000009490 0.000000000 ('MARGIN_EXPOSED_SUPRAGINGIVAL',)
R3_P1_2_circ_1e-10-X PASS 1.00000000 0.5000000000 0.5000000000 -0.0000000000 0.000000000 ()
R3_P1_2_circ_1e-10-Y PASS 1.00000000 0.5000000000 0.5000000000 -0.0000000000 0.000000000 ()
R3_P1_2_circ_8e-5-I FAIL 1.00000000 0.0000000000 0.0000021250 -0.0000000000 0.000000000 ('MARGIN_EXPOSED_SUPRAGINGIVAL',)
R3_P1_2_circ_8e-5-X PASS 1.00000000 0.0000000000 0.0000000000 0.0000000000 0.000000000 ()
R3_P1_2_circ_8e-5-Y FAIL 1.00000000 0.0000000000 0.0000021266 -0.0000000000 0.000000000 ('MARGIN_EXPOSED_SUPRAGINGIVAL',)
R3_P1_2_tan_shift-I PASS 1.00000000 0.7000000000 0.0000000000 0.7000000000 0.000000000 ()
R3_P1_2_tan_shift-X FAIL 1.00000000 3.2000044758 0.0000000000 0.7000035617 0.000000000 ('CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL',)
R3_P1_2_tan_shift-Y FAIL 1.00000000 3.2000044732 0.0000000000 0.7000035596 0.000000000 ('CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL',)
real_lower test_12 assertions OK
real_upper test_12 assertions OK
```

</details>
