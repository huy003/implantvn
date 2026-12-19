# AUDIT — HOTFIX-CPP-BVH-SLIVER (Step 5, independent, cross-ecosystem)

- **Auditor:** Claude Opus 5.5 (High, max5x), separate session; did not write the code under review
- **Date:** 2026-12-19
- **Target:** `4766595a03aba226cfc250dd6afd47fbf605fd1d` (base `3376c22e`)
- **Commits:** `6f3e4164` (error-bounded fast path + exact expansions), `4766595a` (local rescale of segment/halfspace/normal expansions, tighter bound)
- **Mode:** read-only on source and tests. The only file written is this report, and it is not committed.
- **Host:** macOS arm64 (Darwin 27.2.0), Apple clang 21.0.0, venv `implantvn/.venv`

## VERDICT: **PASS** — P0 = 0 · P1 = 0 · P2 = 1 (pre-existing, out of scope, non-blocking) · P3 = 3

---

## 1. Scope and hygiene

| Check | Result |
|---|---|
| `git rev-parse HEAD` | `4766595a03ab…` ✅ |
| Files changed vs `3376c22e` | Exactly 2: `M native/ivn_bvh/ivn_bvh.cpp` (+~610/−250), `M tests/test_s3_perf_4_bvh_native.py` (+231) ✅ |
| `tests/contracts/*` touched | none ✅ |
| Tracked binaries (`.dylib/.so/.dll/.o`) | none in diff, none tracked ✅ |
| Working tree | clean before this report ✅ |
| Py3.9 AST (`ast.parse(feature_version=(3,9))`) of the test file | OK ✅ |
| Bare `except:` handlers | 0. Line 185 contains the string `"except: pass"` inside an assertion message, not a handler ✅ |

## 2. Native compile (strict, sanitizers)

Common flags: `-std=c++17 -ffp-contract=off -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror -shared -fPIC`

| Build | Result |
|---|---|
| `-O3` | 0 warnings, built ✅ |
| `-O3 -ffp-contract=fast` (FMA contraction allowed, to stress the `two_sum`/`two_prod` assumptions) | 0 warnings, built ✅ |
| `-O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all` | 0 warnings, built ✅ |
| Extra `-Wsign-conversion -Wdouble-promotion -Wfloat-equal` (syntax-only) | 0 warnings ✅ |
| `-Weverything` (informational) | Only cosmetic warnings: C++98 `long long` compatibility, a missing prototype on the `extern "C"` entry point, and a `/usr/local/include` cross-compile note |

**ASan/UBSan:** a driver that includes the TU directly and calls `point_triangle_dist_sq`, `point_triangle_dist_exact` and the public `ivn_bvh_batch_unsigned_distance` ran over 70,004 cases × 14 evaluations. It produced 0 ASan reports, 0 UBSan reports and 0 leaks, with exit 0 and empty stderr.

## 3. Independent exact-rational fuzz (Fraction ground truth)

**Harness.** Written independently of the hotfix test: `/tmp/aud_bvh/fuzz.py`, `driver.cpp`, `fuzz2.py`.

- **Reference.** Inputs are converted exactly with `Fraction(float)`. The reference uses the interior test via signs of `(e×(p−v))·n` and the exact clamped-segment distance on all 3 edges. The final square root is taken with `Decimal` at 60 digits and an Emin/Emax of ±999999, so subnormal and 1e300 results are measured exactly.
- **Evaluations per case (14):**
  - all 6 vertex permutations × {fast `sqrt(point_triangle_dist_sq)`, `point_triangle_dist_exact`};
  - the public API at `max_dist = 1e100` and at `max_dist = 1e300`. The 1e300 value forces the `query_range_safe` path.
- **Fast-kernel domain.** The fast kernel is checked only inside its dispatch domain, `|coord| ≤ 1e60`. Outside it, the API routes to the exact kernel by design.
- **Case generators:**
  - the Codex family (`k = 10..60`, random small-integer perturbation directions, 5 point recipes, plus 1e-17..1 offsets);
  - in-plane and off-plane slivers;
  - needles (aspect 1e4..1e15);
  - near-180° obtuse angles at a vertex;
  - points near vertices and edges at 1e-17..1;
  - exactly collinear and collapsed triangles;
  - mixed-scale triangles with long edges up to 1e15 and short ones down to 1e-12;
  - random general triangles.
- **Transforms.** 80% of cases get a random SE(3) rotation and a ±1500·s translation. 25% are kept raw (untransformed).
- **Scales.** Scale `s` is drawn from 10^U(−12, 200) in the main runs and 10^U(−300, 300) in run 21.
- **Fail-open criterion:** `cpp − exact > 1e-13·max(1, s) + 1e-13·exact`. At mm scale this is the mandated `cpp ≤ exact + 1e-13 mm`.

**Mandated Codex case** (`A=0, B=[1.7,1.1,1.2], C=B/2+[1,−2,1]·2⁻⁴⁴, P=(B+C)/4`):

- With the literal floats `1.7, 1.1, 1.2`: exact distance = 4.850031802067433e-18 mm, and all 14 cpp evaluations return 4.850031802067434e-18. The difference is ≤ 1 ulp, with no overestimation.
- With `B=[17,11,12]·0.1` (the variant the hotfix test uses): exact distance = 0, and all 14 cpp evaluations return exactly `0.0`.
- The pre-fix overestimate of 1.828e-4 mm is gone.

| Run (seed) | Builds | Cases | Evals | FAIL-OPEN | Worst over (scaled abs) | Worst under (non-clamp, rel) |
|---|---|---|---|---|---|---|
| 7 | O3 / fp-contract=fast / ASan+UBSan | 30,002 | 420,028 ×3 | **0** | 3.71e-15 | 4.4e-15 |
| 11 | O3 / fma | 50,002 | 700,028 ×2 | **0** | 3.78e-15 | 3.9e-15 |
| 12 | O3 / fma | 50,002 | 700,028 ×2 | **0** | 5.54e-15 | 1.0e-14 |
| 13 | O3 / fma | 50,002 | 700,028 ×2 | **0** | 5.51e-15 | 5.0e-15 |
| 14 | O3 / fma | 50,002 | 700,028 ×2 | **0** | 4.45e-15 | 4.7e-15 |
| 21 (scale 1e-300..1e300) | O3 / ASan+UBSan | 40,002 | 560,028 ×2 | **0** | ulp-level (8.5e-3 on distances ≈1e14, i.e. ≈1e-16 rel) | 2.1e-15 |

**Total: about 270k cases and about 7.5M kernel evaluations across the three builds, with zero fail-open overestimations.**

Results per kernel (run 21):

- **`point_triangle_dist_exact`:** worst relative overestimate is 1.6e-15, including subnormal distances near 3e-309. This is effectively correctly rounded.
- **Fast path:** worst relative overestimate is 3.4e-7, on a 2.4e-9 mm distance, which is an absolute error of 8.3e-16 mm. It comes from the documented edge-residual band, `kEdgeExactRelSq = 1e-20`, meaning d ≥ 1e-10·|edge|. See P3-1.
- **API:** when the exact distance is at or above `max_dist`, the output equals `max_dist` (the asserted clamp semantics). No other underestimate exceeds 1e-14 relative.

The output was not bit-identical between `-ffp-contract=off` and `-ffp-contract=fast`. The only difference I saw was in the fast-path worst relative error on nanometre distances (e.g. 2.44e-7 vs 1.78e-7). Both builds had 0 fail-open and the same worst absolute error. So `two_prod` (explicit `std::fma`) and `two_sum` stay sound under FMA contraction on arm64.

### Code review notes (core geometry: read line by line)

- **Fast-path interior.** The bound `h_err2 = (8ε)²·s2·ap2` covers the rounding of the edge differences, the cross-product terms and the dot accumulation. The worst case is ≈ (2ε + 3u)·|s|·|ap|, so the bound is conservative. The `s2 ≤ 1024·n2` conditioning gate keeps the relative error of `n2` at or below about 64ε. Any violation falls through to the exact kernel.
- **Region signs.** `err_vc` / `err_vb` / `err_va` (64ε·max_edge2·max(|p−v|²)) are valid bounds for the Binet–Cauchy region determinants, and ambiguous signs fall through to the exact kernel. A misclassified vertex region (unguarded `d1 ≤ 0 && d2 ≤ 0`) gives only O(ε²·|ap|) distance error, and the fuzz confirms this (cat 4/5).
- **Exact kernel.**
  - **Rescaling:** global power-of-2 rescaling (`e1`, `e2`) plus local per-operand rescaling (`rescale_vec2_unit`, `exact_rescale_vec_exp16`) keeps Shewchuk expansions in range.
  - **Underflow:** `two_prod` detects underflow, and when underflow taints a halfspace sign it either adds a widened margin (`uf_err`) or rejects. Rejection can only remove the interior candidate, never return less than the closed-edge distance. Not taking the interior shortcut is the conservative choice, because the closed-edge distance is always an upper bound.
  - **Capacity:** `Exp<16>/<32>/<192>` cover the worst-case term counts (cross: 8 products → ≤16 terms; dot: 12 → ≤24; Two×Exp16 dot: 3×16×4 = 192). A capacity overflow sets `overflow` and falls back. I found no silent truncation.

## 4. Mandated commands

| Command | Result |
|---|---|
| `PYTHONPATH=… .venv/bin/pytest -o addopts='' -q tests/test_s3_perf_4_bvh_native.py` (serial, no `-n`) | **12 passed in 10.73s** ✅ |
| Hotfix test output | 1000 adversarial SE(3) triangles: `worst_abs = 8.882e-16`, `worst_over = 8.882e-16`, `python_cross_cancel_cases = 317` |
| Equivalence summary | `se3_*` max_abs_err ≤ 3.8e-14 |
| real_upper benchmark (V=45504, F=90234, 500k queries) | 1T 1107.7 ms; auto-MT 207.0 ms, 24.8× vs VTK; `spot_err = 2.72e-15 mm` |
| `.venv/bin/python scripts/check_portability.py` | `OK: 0 portability violations found.` ✅ |
| `.venv/bin/python scripts/check_windows_readiness.py --strict` | `353 files, 0 findings (strict)` ✅ |

Verification level: synthetic/fuzz plus the `real_upper` ROI benchmark, run under pytest with the venv Python on macOS arm64. This was **not** run under PythonSlicer, **not** on Windows, and is **not** clinically validated.

## 5. Findings

**P0 = 0, P1 = 0.**

- **P2-1 (pre-existing, outside this hotfix's 2-file scope; non-blocking for this merge).** The pure-Python `ivn/mesh_offset.py::unsigned_distance_to_mesh` (uncompensated `np.cross`) still overestimates on sliver triangles.
  - My probe on mm-scale coordinates (≤ 2000 mm) found a worst overestimate of **2.34e-3 mm** (in-plane sliver, cat 1). The hotfix test itself reports 317/1000 cases where Python disagrees with exact.
  - This function is the production path today: it is used by `ivn/guide_body.py`, `guide_hug.py`, `guide_pipeline.py`, `print_model.py`, `tooth_isolate.py` and `slicer/…/guide_export_step.py`.
  - Recommendation: open a follow-up WP to port the error-bounded fallback (or route through the native kernel) and attach a Fraction regression to it.
- **P3-1.** The header comments describe `point_triangle_dist_sq` as "Fast exact". In fact the fast edge path accepts up to about 2e-6 relative error when d ≈ 1e-10·|edge|, which is ≤ 1e-15 mm absolute at mm scale. That is harmless against the 1e-13 mm contract, but the wording overclaims. Suggested rewording: "error-bounded (abs ≤ ~ε·|edge|)".
- **P3-2.** The native kernel (`ivn/_bvh_native.py`) is still referenced only by tests and the audit doc. No production consumer is wired to it yet (CLAUDE.md rule 2 on pipeline integration). This is a tracking item, not part of the hotfix.
- **P3-3.** In the test, the Codex case is built as `[17,11,12]*0.1`, whose exact distance is 0. The literal `[1.7,1.1,1.2]` variant (exact 4.85e-18) is covered separately as `codex_literal`. Both pass. The note is only so readers don't assume the two are the same floats.

## 6. Reproduction

```
/tmp/aud_bvh/driver.cpp   # #includes native/ivn_bvh/ivn_bvh.cpp; 6 perms × {fast, exact} + API@1e100/1e300
/tmp/aud_bvh/fuzz.py N SEED ./drv_O3 ./drv_fma ./drv_san
/tmp/aud_bvh/fuzz2.py N SEED ...   # scale 1e-300..1e300, per-kernel worst-rel, clamp-aware
```

**VERDICT: PASS (P0 0 · P1 0 · P2 1 [pre-existing, out of scope] · P3 3).**
