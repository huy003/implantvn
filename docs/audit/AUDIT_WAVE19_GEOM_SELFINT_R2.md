# Independent Delta Cross-Audit Report (R2) — `team/WAVE19-GEOM-SELFINT`

- **Auditor:** Independent Delta Cross-Auditor (Google Gemini 4, R2)
- **Audited Commit SHA:** `430ae3a6` (`430ae3a6` on `team/WAVE19-GEOM-SELFINT`, delta `757bdd4a..430ae3a6`; worktree HEAD `56f56062` merges `430ae3a6` with R1 report `docs/audit/AUDIT_WAVE19_GEOM_SELFINT.md` only — zero code/test diff vs `430ae3a6`)
- **Base Commit SHA:** `main @ e754939a`
- **Worktree:** `/Users/dinhphuhuy/Desktop/implant/implantvn-team-wt/AUDIT-WAVE19-GEOM-SELFINT`
- **VERDICT: PASS**
- **Severity Summary:** `P0: 0 | P1: 0 | P2: 0 | P3: 1`

> **Verification Tier Disclaimer:** All checks below were executed on **synthetic analytic geometry and headless unit/regression tests only** (macOS `.venv` Python 3.14.6 + headless `PythonSlicer` 3.9.10). This audit does **NOT** constitute Slicer GUI / real-case (`real_lower`, `real_upper`), Windows workstation, or clinical validation.

---

## 1. Delta Diff & Governance Verification (`757bdd4a..430ae3a6`)

`git diff --stat 757bdd4a..430ae3a6` confirms 3 files changed (`+214 / -5`):
- `ivn/mesh_selfint.py` (`+66` lines changed): adds `_exact_tip_near_plane` (exact `Fraction` evaluation of `|det| <= _SHARED_COPLANAR_ULPS * sens`) and rigorous `float64` forward error bounds (`n_bnd`, `det_err`, `sens_err`, `lim_hi`, `lim_lo`, `clear_rej`, `clear_acc`, `n_unc`) inside `_near_coplanar_shared`, matching `_tri_tri`'s filtered exact-arithmetic architecture.
- `ivn/sinus.py` (`+14` lines changed): enters the certified branch on `rbh_lower_bound_mm is not None or provenance.get("rbh_status") == RBH_STATUS_CERTIFIED`, fails closed (`None`) when `rbh_lower_bound_mm is None`, and validates `rbh_lower_bound_mm` via `_validate_finite_float` (catching `SinusError` -> `None`).
- `tests/test_wave19_geom_selfint_and_sinus_bound.py` (`+139` lines): adds sliver-regime, exact-oracle parity, `1e-3 mm` parallel-sheet, and contradictory `CERTIFIED` sinus regression tests.

Governance checks across the full branch (`e754939a..430ae3a6`, 4 files, `+589 / -20`):
- **Zero** `tests/contracts/` edits (`git diff --stat e754939a..430ae3a6 -- tests/contracts/` is empty).
- **Zero** weakening of clinical, F06, PHI, or self-intersection gates.
- `git diff --check e754939a..430ae3a6`: clean (exit 0, empty output).

---

## 2. R1 Finding Closure Verification

| R1 ID | Summary | R2 Verification Result | Status |
|---|---|---|---|
| `[P1-1]` | Float64 catastrophic cancellation in `_near_coplanar_shared` on rotated slivers (`ivn/mesh_selfint.py`) | **0/1440 misses** across all R1 failure regimes (`SO(3)` aspect `100..1e5`, `SE(3) 100 mm` aspect `2000..1e5`, `SE(3) 1000 mm` aspect `1e4..1e6`, all 4 topologies: shared-edge, shared-vertex, disjoint sliver+sliver, disjoint sliver+normal); **0/1500 mismatches** vs independent pure-`Fraction` oracle; **0/375 false positives** on `1e-3 mm` separated sliver sheets. | **CLOSED** |
| `[P3-1]` | Unvalidated / contradictory hand-built `CERTIFIED` `ResidualBoneHeightResult` (`ivn/sinus.py`) | **30/30 checks pass**: `CERTIFIED` with `rbh_lower_bound_mm ∈ {None, NaN, +inf, -inf, True, False, np.bool_(True), np.bool_(False), "9.6"}` across `L ∈ {5.0, 9.8, 10.5}` returns `None`; `UNKNOWN + NaN` returns `None`; valid `CERTIFIED` (`9.6`) returns exact `0.4 mm`; missing `sinus_floor_lower_bound_point_lps` returns `None`. | **CLOSED** |

---

## 3. Adversarial Re-Probe Results (Worktree `ivn` Verified)

Executed via `/Users/dinhphuhuy/Desktop/implant/implantvn/.venv/bin/python` (`ivn.__file__ = .../AUDIT-WAVE19-GEOM-SELFINT/ivn/__init__.py`):

1. **Exact R1 Sliver Failure Regimes (`L = 10 mm`, `check_patch=True`, 30 random poses per cell):**
   - `SO(3)` (`‖T‖ = 0 mm`), `aspect ∈ {100, 500, 1e3, 1e4, 1e5}` × `{edge, vertex, disjoint, normal}`: **0/600 misses**.
   - `SE(3)` (`‖T‖ = 100 mm`), `aspect ∈ {2000, 5000, 1e4, 1e5}` × `{edge, vertex, disjoint, normal}`: **0/480 misses**.
   - `SE(3)` (`‖T‖ = 1000 mm`), `aspect ∈ {1e4, 1e5, 1e6}` × `{edge, vertex, disjoint, normal}`: **0/360 misses**.
   - **Total:** **`0/1440` misses (100% recall)**.
2. **Independent Pure-`Fraction` Oracle Parity (`_near_coplanar_shared`):**
   - 1,500 randomized adversarial pairs spanning `aspect ∈ [10^0.5, 10^7]`, all 4 topologies, Sterbenz-violating near-zero mixed-sign coordinates, `‖T‖` up to `1e5 mm`, and threshold-straddling perturbations (`1e-16..1e-5 mm`): **`0/1500` mismatches** (`true=1153, false=347`, **100% exact parity**).
3. **Extreme Edge-Case Sweep on `_near_coplanar_shared`:**
   - Exact collinear, duplicate vertex, 1-ULP near-zero rotated normal, huge coordinates (`1e100`, `1e160`, `1e250`, `1e307`, opposite-sign `1e308` overflowing `e1`), tiny/subnormal coordinates (`1e-160`, `1e-300`, `1e-315`), non-finite (`NaN`, `+inf`, `-inf` in `t1` and `t2`), and all-zeros: **`18/18` exact oracle match, 0 crashes**.
   - Literal IEEE-754 `DBL_MAX` (`1.7976931348623157e+308`): triggers non-blocking `[P3-1 (R2)]` below (`self_intersections` on `DBL_MAX` still returned `(1, 1)` without crashing).
4. **Parallel Sliver Sheet Separation (`1e-3 mm` gap):**
   - `aspect ∈ {1e2, 1e3, 1e4, 1e5, 1e6}` × `‖T‖ ∈ {0, 100, 1000} mm` × 25 poses: **`0/375` false positives**.
5. **Sinus P3-1 Contradictory `CERTIFIED` Probes:**
   - **`30/30` checks passed** (all invalid/contradictory inputs fail closed to `None`; valid certified bound unchanged).

---

## 4. Residual Findings

### [P3-1 (R2)] Direct `_near_coplanar_shared` call with literal `DBL_MAX` overflows `np.spacing(scale)` (`ivn/mesh_selfint.py:773,790,741`)

- **Location:** `ivn/mesh_selfint.py:773` (`idx = np.flatnonzero(np.isfinite(scale))`) and `ivn/mesh_selfint.py:741` (`Fraction(float(ulp))`).
- **Observation:** While `1e100..1e308` and all non-finite (`NaN`/`±inf`) inputs are handled cleanly with 0 crashes, at the literal IEEE-754 maximum finite double (`DBL_MAX ≈ 1.7976931348623157e+308`), `np.isfinite(scale)` is `True` but `np.spacing(DBL_MAX)` overflows to `+inf`, causing `Fraction(float(ulp))` in `_exact_tip_near_plane` to raise `OverflowError`.
- **Impact / Severity:** **P3 (non-blocking nit)** — unreachable for any physical/geometric mesh (`1e308` itself has finite spacing `1.996e+292` and passes cleanly). Optional 1-line hardening if touched later: guard `ulp` finiteness (`np.isfinite(np.spacing(scale))` or `if not math.isfinite(ulp): return False`).

---

## 5. Dual-Runtime Test & Static Gate Outputs

| Gate | Command / Runtime | Result |
|---|---|---|
| Python 3.9 AST | `ast.parse(..., feature_version=(3, 9))` on 4 changed files | `Py3.9 AST check: 4/4 PASS` |
| Portability | `scripts/check_portability.py` | `OK: 0 portability violations found.` |
| Windows Readiness | `scripts/check_windows_readiness.py` | `Windows readiness: 342 files, 0 findings (advisory)` |
| Git Diff Hygiene | `git diff --check e754939a..430ae3a6` | Clean (exit 0, empty output) |
| `.venv` Py 3.14.6 | `pytest -q -n 2 tests/test_wave19_geom_selfint_and_sinus_bound.py tests/test_v2_126*.py tests/test_audit_v208.py tests/test_v2_56*.py` | **`286 passed in 36.00s`** |
| Headless `PythonSlicer` 3.9.10 | `PythonSlicer -m pytest -q -o addopts="" tests/test_wave19_geom_selfint_and_sinus_bound.py tests/test_v2_126*.py` | **`92 passed in 19.26s`** |
