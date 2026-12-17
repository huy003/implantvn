VERDICT: PASS
Audited Commit SHA: c7620150
Main Base SHA: 0a457c3d
Finding Counts: P0: 0 | P1: 0 | P2: 0 | P3: 0

# AUDIT-V2163R2 · Final Cross-Ecosystem Delta Sign-Off (`V2-163` R3)

**Technical sign-off granted for merge review (research-only; NOT clinically validated and NOT for clinical use).** All three open findings in `docs/audit/AUDIT_V2163R.md` (`P1`, `P2`, `P3`) are closed in lockstep across `ivn/provisional_pickup_qc.py` and `slicer/ImplantVN/ImplantVNLib/logic/provisional_pickup_step.py` without weakening any clinical threshold or boundary tolerance (`_btol`), without special-case fixture matching, and with `0` edits to `tests/contracts/`.

## 1. Git & R3 Delta Scope (`8937587b..c7620150`)

- **`HEAD` (`team/AUDIT-V2163`):** `c76201509e703655ede466deba1d72c0a36d86b9` (parent `8937587b`, recording `AUDIT_V2163R.md` on `833f3745`).
- **`main`:** `0a457c3d4a87c9000d4bb04a670b6f07fa4a86e9` (`merge-base`: `34ed38875ab3dada90ee68eaa36bb67b52f91376`).
- **`git diff --stat main...HEAD -- tests/contracts/`:** empty (`0` contract edits).
- **`git merge-tree --write-tree main HEAD`:** `20e3477d0d69d83736480b3ca4e85ba89b28d904` (exit `0`, clean merge against live `main`).
- **`git diff --stat 8937587b..HEAD`:** touches ONLY the 4 declared files (`4 files changed, 612 insertions(+), 45 deletions(-)`):
  - `ivn/provisional_pickup_qc.py` (`+247 / -20`)
  - `slicer/ImplantVN/ImplantVNLib/logic/provisional_pickup_step.py` (`+227 / -20`)
  - `tests/test_v2_163_provisional_pickup_cylinder_qc.py` (`+168 / -0`)
  - `outputs/agent_mailbox/to_claude/V2-163_DONE.md` (`+10 / -5`)

## 2. Closure Verification of All 3 `AUDIT_V2163R.md` Findings

Verified identically on **`.venv/bin/python` (`3.14.6`, NumPy `2.5.5`)** and headless **`PythonSlicer` (`3.9.10`, NumPy `1.26.4`)** with `ivn.__file__` and `ImplantVNLib.__file__` confirmed inside `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2163`:

| Prior `AUDIT_V2163R.md` item | R3 mechanism (`ivn/provisional_pickup_qc.py` / `provisional_pickup_step.py`) | Independent dual-runtime probe evidence (`3.14.6` & `3.9.10`) | Status |
|---|---|---|---|
| **P1 · Coronal boundary pose flip on `(1, 0, 1e-6)`** | `_is_strictly_coronal_exact` (`317–331` / `208–221`) enforces exact `Fraction` inequality `(a·n)^2 * 10^28 > 100_000_001^2 * (a·a)(n·n)` with `a·n > 0` (`cos > 1e-6 + 1e-14`) whenever `axis_dot_occ <= 1e-6 + 1e-11` (`834–839` / `543–552`), absorbing `O(1e-16)` float64 `SO(3)` input rounding. | Axis `(1,0,1e-6)`, normal `+Z`, `H=20`, `r=1.8`, plane `z=9`: **both** identity (`deg=0`) and `Ry(1°) + (1000,0,0) mm` (`deg=1`) raise `MUST_POINT_CORONALLY` in core AND independently in `provisional_pickup_diagnostics` on forged `__dict__` snapshots. Boundary sweep around `1e-6 + 1e-14` (`0.9e-14` FAIL vs `1.1e-14` PASS) and extreme `1e200` / `1e-300` scales agree in both runtimes. | **CLOSED** |
| **P2 · Degenerate labial `(1.01e-6, 0, -1)` wall decision flip** | `_orthogonalize_labial_unit` (`334–396` / `224–280`) uses exact `Fraction` projection `nn*l - (l·n)*n` + isolated 80-digit `Decimal` unit normalization whenever `||lab_proj|| < 0.1` (and 2-pass Gram-Schmidt for `>= 0.1`), keeping `_btol(threshold)` unchanged at `1e-9 * max(1.0, abs(threshold))`. | Labial `(1.01e-6,0,-1)`, axis `(0.15,0,√0.9775)`, `H=8`, `r=1.8`, `w=4.499999998`: **both** `deg=0` and `deg=1` (+1000 mm) return `FAIL` (`PROVISIONAL_ACRYLIC_WALL_TOO_THIN`) with `min_acrylic_wall_mm = 1.499999998000` (`< 1.4999999985`) and `|dot(labial_unit, occ_unit)| = 0` (`< 1e-15`); `w=4.499999999` remains `PASS` (`_btol` preserved). Transition at `sin=0.1` across 32 `SO(3)+1000 mm` poses drifts by `1.11e-15` / `1.55e-15 mm`. | **CLOSED** |
| **P3 · Residual near-parallel distance drift (`1.927e-11 mm` at `4e-11 rad`)** | `_segment_to_segment_distance_3d_exact` / `_seg_seg_dist3_exact` (`398–489` / `282–372`) evaluates unit axes, Lagrange triple products, and all 4 segment edges in isolated 100-digit `Decimal` whenever `denom < 1e-6`, `max_scale > 1e3`, or `denom < 1e-8 * max_scale^2` (`519–526` / `391–396`). | At `L=5.5 mm`, `r=1.8 mm`, `theta=4e-11 rad`, `gap=0`: identity error is `0 mm` (`FAIL`, `-3.6 mm`), and `Rz(9°) Ry(19°) + (1000,0,0) mm` error drops from `1.927e-11 mm` to **`5.773e-15 mm`** (`< 1e-11 mm`) in both `3.14.6` and `3.9.10`. Dispatch-boundary & nearly anti-parallel coronal (`(±1,0,2e-6)`) sweeps stay within `1.25e-13` / `1.70e-13 mm`. | **CLOSED** |

- **Adversarial Context & Monkeypatch Isolation:** Module-load-bound `_FRACTION_CLS`, `_DECIMAL_CLS`, `_DECIMAL_CTX_CLS`, and `_DECIMAL_LOCALCONTEXT` with explicit fresh `_DecimalContext(prec=80/100, Emax=999999, Emin=-999999)` remained immune when caller `decimal.getcontext()` was poisoned (`prec=1`, all 8 traps enabled) and module `_Fraction` / `_Decimal` attributes were monkeypatched to `None`.

## 3. Regression Controls, Real Sample Bundles & Static Gates

- **64 Four-Cylinder Controls vs `8ee7dd71` Baseline:** `36 PASS` / `28 FAIL` with `100%` identical statuses and `failure_reasons` in both runtimes; max float metric delta `4.26e-14` (`3.14.6`) / `2.84e-14` (`3.9.10`).
- **Prior `1e-5 rad` Pairs, 6-Way Exact Limits, `32×64` Batch & PHI/F06 Parity:**
  - `1e-5 rad` across identity + 32 `SO(3)+1000 mm` poses: `L=1e6, g=0` -> `-0.500000 mm FAIL` (max err `3.74e-11` / `4.08e-11 mm`, improved from `1.09e-10` / `1.47e-10 mm`); `L=5.5, g=0` -> `-3.600000 mm FAIL` (`8.66e-14` / `8.70e-14 mm`); `L=100, g=5.6` -> `2.000000 mm PASS` (`1.20e-13 mm`); `L=7, g=5.59` -> `1.990000 mm FAIL` (`1.20e-13 mm`).
  - `32/32` exact-limit poses `PASS`; `32/32` tightened poses emit all `6` failure reasons in canonical order; `32 × 64 = 2048` cylinder batch serializes cleanly; `3/3` ISO/Vietnamese ID round-trips and `10/10` zero-echo DICOM-key/PHI/F06 rejections pass in core and step.
- **Local Real Sample Bundles (`IMPLANTVN_DEMO_BUNDLE_DIR=/Users/dinhphuhuy/Desktop/implant/implantvn/outputs/demo_bundles`):**
  - `real_lower` (`mandible`, `234,459` vertices): `PASS`, 4-pose `SE(3)+1000 mm` max drift `8.97e-14` (`3.14.6` & `3.9.10`).
  - `real_upper` (`maxilla`, `146,269` vertices): `PASS`, 4-pose `SE(3)+1000 mm` max drift `6.39e-14` (`3.14.6` & `3.9.10`).
  - `ReviewGraph` `100%` immutable, `json.dumps(..., allow_nan=False)` clean, `not_for_clinical_use=True` enforced.
- **Pytest & Static Gates (all exit `0`):**
  - `pytest -q -p no:cacheprovider tests/test_v2_163_provisional_pickup_cylinder_qc.py`: **`24 passed in 13.82s`**
  - `scripts/check_portability.py ivn slicer scripts`: **`OK: 0 portability violations found.`**
  - `scripts/check_windows_readiness.py ivn slicer scripts`: **`Windows readiness: 276 files, 0 findings (advisory)`**
  - `scripts/check_wp_gate.py --wp V2-163 --base main`: **`OK: WP V2-163 passed anti-shortcut & anti-overfit gate.`**
  - `git diff --check main...HEAD`: **clean** (no output)
  - Python 3.9 AST (`ast.parse(..., feature_version=(3, 9))` on all 3 changed `.py` files): **`AST_39_OK 3`**

## 4. Verification Tier & Limitations

- **Verification tier achieved:** Synthetic analytical/adversarial verification + headless `PythonSlicer` `3.9.10` and `.venv` Python `3.14.6` smoke verification anchored on local `real_lower` and `real_upper` CBCT/IOS bundles on macOS ARM64. *(Note: `ivn_team/resource_guard.py`'s internal `top` subprocess is blocked by macOS sandbox `Operation not permitted: 'top'` while `BypassSandbox` external reviewer auth was expired; all Python, `PythonSlicer`, and `pytest` runs were executed strictly sequentially with `resource_guard.py`'s single-thread environment caps `OPENBLAS/OMP/MKL/VECLIB/NUMEXPR/VTK_SMP/ITK=1`.)*
- **Not clinically validated:** No interactive 3D Slicer GUI test, no Windows clinic workstation run, and no clinical specialist validation have been performed. Prototype remains strictly `RESEARCH ONLY — NOT FOR CLINICAL USE`.

<details>
<summary>Exact Dual-Runtime Probe Output (`Python 3.14.6` & Headless `PythonSlicer 3.9.10`)</summary>

```text
# .venv/bin/python (3.14.6 / NumPy 2.5.5)
RUNTIME 3.14.6 2.5.5 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2163/ivn/__init__.py
P1_axis deg=0 CORE=MUST_POINT_CORONALLY STEP=MUST_POINT_CORONALLY
P2_wall deg=0 status=FAIL wall=1.499999998000 orth=0
P1_axis deg=1 CORE=MUST_POINT_CORONALLY STEP=MUST_POINT_CORONALLY
P2_wall deg=1 status=FAIL wall=1.499999998000 orth=0
P3_near identity status=FAIL err=0
P3_near Rz9_Ry19_1000mm status=FAIL err=5.773e-15
ADV_PROBES_OK lab_trans_drift=1.11e-15 disp_err=1.25e-13
pair 1000000.0 0 FAIL -0.500000 3.74e-11
pair 5.5 0 FAIL -3.600000 8.66e-14
pair 100 5.6 PASS 2.000000 1.2e-13
pair 7 5.59 FAIL 1.990000 1.2e-13
limits 32 PASS / 32 six failures
batch 32 2048 6
IDs 3 round trips / 10 clean rejections
real_lower mandible 234459 PASS 8.97e-14
real_upper maxilla 146269 PASS 6.39e-14
old vs new 36 28 4.26e-14
ALL_AUDIT_V2163R2_PROBES_OK

# /Users/dinhphuhuy/Applications/Slicer.app/Contents/bin/PythonSlicer (3.9.10 / NumPy 1.26.4)
RUNTIME 3.9.10 1.26.4 /Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-V2163/ivn/__init__.py
P1_axis deg=0 CORE=MUST_POINT_CORONALLY STEP=MUST_POINT_CORONALLY
P2_wall deg=0 status=FAIL wall=1.499999998000 orth=0
P1_axis deg=1 CORE=MUST_POINT_CORONALLY STEP=MUST_POINT_CORONALLY
P2_wall deg=1 status=FAIL wall=1.499999998000 orth=0
P3_near identity status=FAIL err=0
P3_near Rz9_Ry19_1000mm status=FAIL err=5.773e-15
ADV_PROBES_OK lab_trans_drift=1.55e-15 disp_err=1.7e-13
pair 1000000.0 0 FAIL -0.500000 4.08e-11
pair 5.5 0 FAIL -3.600000 8.7e-14
pair 100 5.6 PASS 2.000000 1.2e-13
pair 7 5.59 FAIL 1.990000 1.2e-13
limits 32 PASS / 32 six failures
batch 32 2048 6
IDs 3 round trips / 10 clean rejections
real_lower mandible 234459 PASS 8.97e-14
real_upper maxilla 146269 PASS 6.39e-14
old vs new 36 28 2.84e-14
ALL_AUDIT_V2163R2_PROBES_OK
```

</details>
