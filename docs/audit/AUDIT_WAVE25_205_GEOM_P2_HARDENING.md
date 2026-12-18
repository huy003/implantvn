# AUDIT — Wave 25 Slice 8 `#205 GEOM-P2-HARDENING-BATCH` (Step 5, independent cross-ecosystem)

- **Audited SHA:** `1b077d2c` (`team/AUDIT-WAVE25-205` worktree = `team/WAVE25-GEOM-P2` tip)
- **Base `main` SHA:** `ff86e5dd`
- **Implementer:** `Gemini 4 Neon High` · **Auditor:** `Claude Opus 5.5 High · max5x`
- **Date:** 2026-12-19
- **Mode:** read-only. I changed no code or tests and made no commit. The only file written is this report.
- **Runtime:** `/Users/dinhphuhuy/Desktop/implant/implantvn/.venv` (CPython 3.14.6, numpy). This is synthetic and analytic verification only. It is **not** PythonSlicer on `real_lower`/`real_upper`. Per 205-4, the Lead runs that A/B separately.

## VERDICT: PASS

**P0: 0 | P1: 0 | P2: 0 | P3: 3**

---

## 1. Findings

| ID | Sev | Location | Finding |
|---|---|---|---|
| F-1 | P3 | `ivn/mesh_selfint.py:1285-1287`, `:1335-1342` | **On the `:1548` path, Stage B now accepts more rows than before.** Opus 205-1 asked that `exact_coplanar_rows=True` keep today's behaviour with "zero perf change". Stage A is bit-identical, but Stage B is not. Before (main), Stage B accepted only rows whose `argmax(\|n\|)` was strictly separated (old A-5 `drop_cert`). Now, with `exact_coplanar_rows=True`, `drop_cert = ~proj_unc`, so every row with a certified non-zero `n[drop]` enters vectorized Stage B.<br>**Why it is still correct:** `:1548` rows are exactly coplanar. `cop_certain` (`:1029-1032`) uses only exact equality or same-axis tests, and the other `cop` sources are exact sign certificates or `_exact_tri_tri_pair`. For such rows, projecting along any axis with `n_k ≠ 0` is an affine bijection, so the verdict is the same.<br>**Measured effect:** on a 45° bevel mesh, the hit pair-set is identical to main, and Fraction calls drop **374 → 0**. This is a strict perf gain and not a defect. **Ask:** document it in DONE/DECISIONS, and keep it covered by the Lead's real-arch A/B. |
| F-2 | P3 | `ivn/mesh_selfint.py:1288-1296`, `:1422-1423` | **Default mode sends every exact-tie row to `Fraction`.** This is by design (205-1): Tier B cannot certify an exact tie, so the remainder goes to the exact oracle. My synthetic stress run on tie-plane rows that are exactly coplanar but not flagged as such (default mode) made **2440 Fraction calls per 2983 rows, versus 205 on main**.<br>**Why this matters little in production:** only `:1557` (`_near_coplanar_shared`) and direct calls reach this mode. Rotated or rounded meshes made 0 Fraction calls in every probe. **Ask:** the 205-4 real-arch A/B must report the `:1557` row count and the Fraction call count, as Opus required. Real-arch perf for this mode has not been measured. |
| F-3 | P3 | `tests/test_v2_205_geom_p2_hardening.py:270-340`, `:372-457` | **Test design notes (not defects):**<br>(a) The 45° bevel test asserts `cop_in_1548 == 0`. That pins the relaxed Stage-B gate from F-1, which is an implementation detail, rather than only "no *extra* calls versus main".<br>(b) The A1 grazing fixture depends on the exact median-split leaf partition. It checks this itself (`lmin_old[leaf0,0] == -1e-9`), so a future change to `_build_leaf_clusters` fails loudly instead of silently.<br>(c) No in-repo test runs Tier B with extreme magnitudes. My probe log below covers this. |

**Other checklist items:** no P0, P1 or P2 issue found. Tier C (7-limb tie-break) is fully absent: the diff adds no `_minor2_limbs` or `_limbs_sign` use in `_coplanar_overlap`.

---

## 2. Checklist verification

### 2.1 SHA and diff hygiene: PASS
- `git rev-parse --short HEAD` → `1b077d2c`. `git log ff86e5dd..HEAD` contains exactly 1 commit.
- `git diff --stat ff86e5dd..HEAD` touches exactly 3 files:
  - `ivn/mesh_selfint.py` (+113/−25 lines across both files)
  - `ivn/print_model.py` (+6 −1)
  - `tests/test_v2_205_geom_p2_hardening.py` (new, 446 lines)
- No edits to `tests/contracts/`, `test_v2_192*`, `test_v2_194*` or `slicer/` (grep on the name list is empty).
- `ast.parse(..., feature_version=(3, 9))` succeeds on all 3 files, and all 3 have `from __future__ import annotations`.
- The worktree stays clean apart from this report.

### 2.2 Fix 1: `#192 P2-2` A1 leaf pad (`ivn/print_model.py:2092-2099`): PASS
- **Only the A1 call site changed.** It is inside `if use_bvh:` (`m > 128`) and uses:
  `max_span = float(np.max(tri_max - tri_min))`
  `eff_pad = max(1e-6, 4.0 * _BARY_EPS * max_span) if math.isfinite(max_span) else 1e-6`
  - The dead `if m > 0 else 0.0` is gone (205-5).
  - The `math.isfinite` guard catches NaN and Inf spans, falling back to `1e-6`.
  - `math` is already imported (`:13`).
- **The form matches the audited A4 pattern** at `:1816`.
- **The bound is sound.** A Möller–Trumbore acceptance with `u, v ≥ −ε` and `u + v ≤ 1 + ε` lies at most about `3ε·span` outside the triangle AABB per axis, and `4ε·span` (with a `1e-6` floor) covers that.
  - A larger pad only produces a **superset** of leaf and super-box candidates. Super-boxes are built from the padded leaves (`:2106`).
  - The `t_enter < global_min_t + 1e-6` prune is monotone, and the per-pair arithmetic is unchanged.
  - So results can change only when a real accepted hit was previously missed.
- **`_build_leaf_clusters` default `pad=1e-9` is untouched** (`:1707`). A2 (`:2486`) still calls it with no pad, so it is bitwise unchanged.
- **`test_v2_192_print_readiness_perf.py` passes unmodified**, including the bitwise `t_new == t_old` tests (part of the 77 passed below).
- **The new `m = 258` grazing fixture discriminates between old and new code:**
  - On **main @ ff86e5dd** it **FAILS** with `assert 5.0 == 2.0`: A1 misses the grazing hit and returns the filler-box thickness.
  - On **HEAD** it passes, with `t_a1 == t_bf == 2.0`, matching the in-test brute-force Möller–Trumbore.

### 2.3 Fix 2: `#194 P3-1` drop-axis parity (`ivn/mesh_selfint.py:1253-1424`): PASS
- **Keyword argument:** `_coplanar_overlap(a, b, *, exact_coplanar_rows: bool = False)`. `True` is passed **only** at `:1613` (the former `:1548`). The `_near_coplanar_shared` call at `:1622` (former `:1557`) and all direct calls use the default `False`.
- **Stage A with `False`:**
  - `drop_cert` requires strict separation: `n_max − n_bnd > |n_o| + n_bnd` for both other axes, plus finiteness of every `|n|` component and of `n_bnd`.
  - `proj_unc = ~drop_cert`, so the float 2D tests run only on rows whose float drop axis is certified equal to the exact `argmax`.
  - The bound `16·eps·um·vm + 16·tiny` dominates the float cross-product error, including the rounding of `u` and `v`.
- **Tier B (`:1345-1381`):**
  - **Input:** `_cross_dd` returns a double-double `n_h + n_l` with a per-component bound `err_n = 256·eps²·um·vm`. This function was already audited in `#194`.
  - **Absolute values:** with `|n_l| ≤ |n_h|` enforced, the sign-adjusted `al` gives `|n_dd,k| = ah_k + al_k` exactly. A row with `n_h = 0` forces `n_l = 0`.
  - **Gap:** `gap = TwoDiff(max_h, ah_o) + (max_l − al_o)`. Its rounding error is at most about `eps·|d_h| + O(eps²·scale²)`.
  - **Certification:** `gap > 4·err_n + 4·eps·|d_h|` implies the double-double gap is greater than `2·err_n`. That in turn implies the exact `|n_max| > |n_o|` strictly, so the certified axis equals the oracle's first-index `argmax`.
  - **Other cases:** exact ties are never certified, and they fall through to the exact oracle.
  - **Gate failures:** a failed gate (magnitudes outside `[2^-400, 2^400]`, scale² outside `[2^-800, 2^800]`, or any non-finite value) makes `cert_b` False, so the row goes to the exact oracle.
  - **Re-projection:** certified rows are re-projected with `dr_b` and run through the existing `_orient2d_stage_b(stage_c=True)`.
- **The remainder goes to `_exact_coplanar_overlap_pair`**, called through the module global at `:1423`. It is not bound at import, so monkeypatching intercepts it.
  - The `test_v2_194` `counts["cop"] == 0` gates pass.
  - The `test_v2_205` reproducer counts `cop == 1` through the monkeypatch.
- **Zero-area and collinear rows:**
  - Stage A: `tri_unc` makes the row uncertain.
  - Stage B: `area_dec & area_sgn == 0` gives `c_sep`, which means False, consistent with the oracle's `area2 == 0 → False`.
  - Exact-zero normal: `n_max = 0 ≤ n_bnd`, and the oracle returns False.
- **Tier C has been dropped (Trim 1).**

### 2.4 Tests (unmodified, `-o addopts=""`)

| Suite | Result |
|---|---|
| `test_v2_205_geom_p2_hardening.py` + `test_v2_192_print_readiness_perf.py` + `test_v2_194*.py` + `test_wave19_geom_selfint_and_sinus_bound.py` | **77 passed** in 20.8 s |
| `test_v2_205` with `-W error::RuntimeWarning` | 6 passed |
| `test_v2_172` + `test_v2_126` + `test_v2_01` (205-4 regression set) | **67 passed** in 69 s |
| `test_v2_205` run against the **main @ ff86e5dd** source tree (`git archive` into `/tmp`) | **4 failed / 2 passed**. Reproducer: `True is False`. Tier B: `0 == 1`. Bevel: missing kwarg. A1: `5.0 == 2.0`. This confirms the new tests catch both bugs. |

---

## 3. Adversarial verification log (my own probes, scripts in `/tmp/a205_probe/`, outside the repo)

### 3.1 Opus `X, Y` hex reproducer
- HEAD: `_coplanar_overlap → False`; oracle → `False`.
- Main: `True`. This is the bug, and it is fixed.

### 3.2 Random near-tie and exact-tie pairs against `_exact_coplanar_overlap_pair`
- **How the rows were built:** triangles on 11 integer tie-planes (`(1,1,0)`, `(1,1,1)`, `(1,-1,0)`, `(2,2,1)`, …), with dyadic lattice coordinates, then either:
  - left exactly coplanar,
  - perturbed by 1–4 ulp (near-coplanar), or
  - perturbed by a relative `k·2^-50` (near-tie inside the Stage-A band).
- **Extra set:** 3000 randomly rotated, rounded near-coplanar pairs.
- **Seeds:** 205, 1, 2 and 3, each with about 36,000 rows (12,000 mixed + 3000 rotated + 12 scaled sets).

| Set (seed 205) | rows | mismatches | RuntimeWarnings | Fraction calls | `_cross_dd` calls |
|---|---|---|---|---|---|
| tie-planes mixed, default | 12000 | **0** | 0 | 4144 | 1 |
| exact-coplanar subset, `exact_coplanar_rows=True` | 2983 | **0** | 0 | 110 (main 205) | 0 |
| exact-coplanar subset, default | 2983 | **0** | 0 | 2440 (main 205) | 1 |
| rotated, rounded, near-coplanar | 3000 | **0** | 0 | 0 | 0 |
| scaled `2^-1060`, `2^-1000`, `2^-900` (mixed + rotated) | 4000 each | **0** | 0 | all of them (gate off) | 1 |
| scaled `1e150`, `2^400` | 4000 each | **0** | 0 | ≤ 2104 | ≤ 1 |
| scaled `1e290` | 4000 | **0** | 0 | all of them (gate off) | 1 |

- **Total mismatches on HEAD: 0** for every seed.
- **Power check:** the same probe against main finds **2 mismatches** plus the `X, Y` failure, so it can detect the P3-1 defect.
- **Extreme floats:** 0 RuntimeWarnings across every set and magnitude.

### 3.3 `self_intersections` with `check_patch=True`, main vs HEAD
The meshes are a 45° bevel (planes `x+y=0`, `x+y+z=10` and `x−z=0`, plus overlapping patches) and 4 rigid-rotated copies of it.

| mesh | main hits / cops / Fraction | HEAD hits / cops / Fraction | identical pair sets |
|---|---|---|---|
| `bevel_exact` | 132 / 1660 / **374** | 132 / 1660 / **0** | ✅ |
| `bevel_rot0..3` | 209, 221, 215, 214 / … / 0 | same / same / 0 | ✅ ×4 |

- **`:1548`:** **0** `_cross_dd` calls and **0** Fraction calls on the bevel (the in-repo test confirms this too). See F-1 for why this is fewer Fraction calls than main.

---

## 4. Pass/fail reasoning
- Both fixes are minimal, stay within scope, and match the Opus Step-2 overrides:
  - 205-1: keyword-only flag, Tier B only, remainder to the exact oracle, Tier C dropped.
  - 205-2: module-global dispatch.
  - 205-3: all 3 required tests are present and proven to fail on main.
  - 205-5: dead branch removed.
- The `_cross_dd` `argmax` certificate is analytically sound:
  - It certifies only strict separation.
  - Ties and gate failures go to the exact `Fraction` oracle.
  - Overflow and underflow are gated, so no warnings are raised.
- The A1 pad widening can only add candidates. A2 and all 5 `test_v2_192` bitwise fixtures are unchanged.
- Independent probes found **0 oracle mismatches over about 144,000 rows**, with 0 RuntimeWarnings from `2^-1060` to `1e290`, and identical `self_intersections` hit sets against main.
- With **0 P0 and 0 P1**, the verdict is **PASS**.
- **Still open, owned by the Lead:** the 205-4 PythonSlicer A/B on `real_lower` and `real_upper`, reporting hit-count parity, wall time, the `:1557` row count and Fraction calls. F-1 and F-2 should be checked there.
