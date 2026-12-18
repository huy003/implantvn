# AUDIT — Wave 23 Slice A (#194 FAST-COPLANAR-MESH-SELFINT)

- Target Commit SHA: bc427c49c8b0bb9981d2d3d779c86d8fac010399
- Base Main SHA: 585a7296
- Auditor: Claude Opus 5.5 High (max5x)
- Implementer: Gemini 4 Neon High (`gultra3`); this auditor is from a different session and a different vendor
- Date: 2026-12-18
- Scope: `git diff main..HEAD`. Exactly 2 files: `ivn/mesh_selfint.py` (+801/−73) and `tests/test_v2_194_fast_coplanar_selfint.py` (new, 618 lines)
- Baseline: Step 2 review `wave23_opus_review.md` (A-1..A-8, T-1, T-3)
- **VERDICT: PASS**
- **Findings Summary: P0=0, P1=0, P2=0, P3=3**

## 1. What was run (this audit)

| Check | Result |
|---|---|
| `pytest -q -o addopts="" tests/test_v2_194_fast_coplanar_selfint.py tests/test_wave19_geom_selfint_and_sinus_bound.py` (main `.venv`, numpy 2.5.5) | **63 passed in 6.56 s** |
| `ast.parse(..., feature_version=(3, 9))` on both owned files | pass |
| `git diff main..HEAD -- tests/contracts/` | empty: no contract edits, no gate weakened |
| Untracked files in worktree after audit | none. All probes ran from `/tmp/aud23` (outside the repo). |
| Heavy real-arch runs | Not re-run, per the brief. I accept the Lead's measurements: `real_lower` and `real_upper` are bit-exact against main; 608.55 s → 249.64 s. |

All probes below ran with `warnings.simplefilter("error")`. Any numpy `RuntimeWarning` escaping the module would have aborted the probe. **None did**, including at the extreme scales. Every mismatch count is against the Fraction oracles `_exact_tri_tri_pair` / `_exact_coplanar_overlap_pair`, or against direct `Fraction` / Python-int arithmetic.

| Probe | Rows checked | Mismatches |
|---|---|---|
| P1. `_two_sum` / `_two_diff` / `_two_prod` vs Fraction. Scales 1e-300..1e150, operand ratios up to 1e±10. Normal-range products for `_two_prod`. | ~51k | **0** |
| P1. `_split4` reconstruction: ±(2^62−512), ±2^52, ±2^48±1, 0xFFFF, −0x10000 | 15 | **0** |
| P1. `_minor2_limbs` + `_limbs_sign`: full 4-tuple product over 14 adversarial values (±(2^62−512), ±(2^62−513), ±2^61, ±2^52, 2^53−1, ±1, 0, 3) | 38,416 | **0** |
| P1. 10-limb 3×3 det via the Stage C limb loop: random \|V\|<2^62−512 with 6,766 exact-zero dets (W=U, W=−V, saturated rows). Max observed \|limb\| = 2^50.1 (bound 2^55). | 20,000 | **0** |
| P1. `_vec_to_exact_i64`: zero-component mask, −0.0, subnormals 5e-324/1e-323, spread 9 (ok) vs 10 (rejected), spread ~1080 (rejected), inf/nan (rejected), nonzero tail (rejected). Exact reconstruction `vec == V·2^(e_min−53)` checked. | 8 | **0** |
| P2. `_orient3d_stage_b` (stage_c False and True), `_orient2d_stage_b`, `_cross_nonzero_stage_bc`. Scales 2^-1060, 1e-308, 1e-200, 1e-105, 1e-89, 1e-20, 1, 1e5, 1e89, 1e155, 1e290. Families: rounded-coplanar, exact grid (Stage C exact zeros), exact collinear, mixed exponent spread 9/10 with zero components, random. NaN/Inf rows are never decided. | 70,983 decided | **0** |
| P3. `_tri_tri` both argument orders, 13 adversarial families: shared-edge tiny tilt (1e-16..1e-8), shared-edge folds, shared-vertex grazing, near-parallel planes (1e-12), rounded coplanar, exact axis-plane and tilted-plane grids, 1-ulp off-plane, duplicate-vertex, collinear, disjoint-AABB coplanar, identical permuted, extreme scales 1e-308..1e290 | 11,568 | **0** |
| P10. `_tri_tri` both orders on 12k integer-plane pairs, scaled 2^±25 and 30% rotated: nearly-parallel planes, shared edge + lift, shared vertex + tiny crossing, vertex on edge line, transverse, exact-collinear t1 | 24,000 | **0**. Fraction calls drop from **15,670 (main) to 1,340**. Output is **bit-identical to main @ 585a7296**. |
| P4/P6/P11. `_coplanar_overlap` both orders, on near-tie normals (gap 0..1e-10), integer tilted planes with vertices exactly on edge lines, shared vertices, near-coplanar lifts (1e-13, 1e-9, 2^-30), scales 2^-1060..2^900. **12,480 + 4,740 rows went through the new Stage-B `orient2d` resolver.** | 16,500 | **0** attributable to the new code. 1 mismatch in older code that is also on main: see P3-1. |

## 2. Checklist verdicts

**A-1. Stage B DD primitives and bound: PASS.**
- `_two_sum` is the Knuth form, `_two_diff` is the Shewchuk Two_Diff_Tail form, and `_two_prod` is the Dekker form with `_SPLIT = 134217729.0 = 2^27+1`. All formulas and signs are correct (P1: 0 mismatches).
- `err_B = 4096·eps64²·scale3`. `um/vm/wm = max(|hi|+|lo|)`.
- The docstring derivation is present (`ivn/mesh_selfint.py:745-759`). My own count gives ≈20u² ≈ 5·eps² per minor and well under 96·eps²·scale3 for the triple product, so 4096 leaves more than 40× margin.
- `decided = isfinite(dh) & isfinite(dl) & isfinite(eb) & (eb > 0) & (|dh| > eb)` (`:823-826`). 2D minors and the cross product use 256·eps² against ≤ 9·eps²·scale2.

**A-2. Product gate and warnings: PASS.**
- Each row requires `coord_max < 2^400` and `um, vm, wm ∈ [2^-400, 2^400]`; `scale3` (or `scale2`) must lie in `[2^-800, 2^800]`. All terms are finite.
- Split operands stay ≤ 2^829. `um·vm ≥ 2^-800` keeps the minors normal.
- Residual absolute underflow error is ≤ ~2^-1070·wm, while `err_B ≥ 2^-892·wm`. So `err_B` can never underflow to 0 and certify a wrong sign. P2 confirms this empirically at 2^-1060, 1e-308, 1e-105 and 1e-89.
- Every Stage B/C block, and the outer `_tri_tri` / `_coplanar_overlap`, runs under `errstate(over/invalid/under="ignore")`. 0 warnings.

**Stage C (A-4/T-1): PASS. No bug found.**
- `frexp(0)` is masked from both `e_min` and `e_max` through `nz` (`:539-541`).
- All tails must be `== 0.0` and all components finite (`tails_zero`), and the nonzero spread must be ≤ 9. That bounds `|V| ≤ (2^53−1)·2^9 < 2^62`.
- Limbs: L0..L2 ∈ [0, 65535] and L3 ∈ [−2^14, 2^14). Each cross limb is < 2^35 and each det limb < 12·2^51 < 2^55. No int64 overflow.
- Carry: `tot>>16` / `tot&0xFFFF` is exact for negative values. Final sign: top carry < 0 → −1; > 0 or any nonzero remainder → +1; otherwise 0. This is correct because value = Σ rem·2^16i + carry·2^16n with rem ≥ 0.
- Per-vector power-of-two scaling is positive, so it preserves the sign of the det and the 2×2 minors, and whether the cross product is nonzero.
- A zero vector is decided exactly (det 0, or a degenerate cross product).
- Rows that fail any of these conditions stay undecided and go to Fraction.
- `stage_c=True` is justified on correctness grounds: it is exact, and P1/P2/P10 show 0 mismatches. On speed, P10 shows Stage C absorbs most exact-zero grid cases (Fraction calls 15,670 → 1,340). See P3-2 for the evidence gap.

**A-3 and T-3. DD interval refinement and cheap D bound: PASS.**
- `ob = |dl| + err_B` (`:1255`, `:1266`), and `+4·eps64` is kept in `dt` (`:958`).
- `_interval_bounds` now also requires `|o_i| > ob_i` and `|o_j| > ob_j`. The `Δt ≤ (ob_i+ob_j)/den_min + 4eps` bound re-derives correctly.
- Every nonzero `o` is recomputed in DD (`k_v` loop over both triangles). A row is accepted only if the DD sign equals the certified exact sign (`sg == s_ok`) and `|dh| > ob`.
- `D = n1_h × n2_h`, with bound `8·eps·n1m·n2m + 2(n1m·dn2 + n2m·dn1 + dn1·dn2)` where `dn = max|n_l| + err_n`. This is sound. I re-derived it component-wise.
- Using `ax_dd` instead of the exact argmax is valid: an affine bijection of the intersection line preserves open-interval overlap whenever D_ax ≠ 0 exactly.
- The near-parallel, grazing shared-vertex and folding families broke neither `def_hit` nor `def_miss` (P3, P10).

**A-5. Drop-axis parity on `near` pairs: PASS for the new code.**
- The vectorized orient2d resolver decides a row only when `~proj_unc` holds and `|n_drop| − n_bnd > |n_k| + n_bnd` for both other axes. That makes the float `drop` the strict unique exact argmax, so the first-index tie-break is respected.
- The exact semantics are preserved: any zero area or separating edge gives False, which is order-independent; on-edge endpoints count as "out".
- Rows that already had a float decision are untouched, so output stays bit-identical.
- A tie-related mismatch does exist in the **older Stage-A float path**, on lines this diff did not change, and it reproduces on main. See P3-1.

**A-6 and A-7. Order, disjoint-AABB coplanarity, shared edge: PASS.**
- Stage B checks in this order:
  1. n1, then n2 (exact zero → (F,F), the same for both)
  2. coplanarity re-evaluated (`all_same_axis | eq2.all | eq1.all`)
  3. o2 sep, then o2 all-zero
  4. o1 sep, then o1 all-zero
  5. `one2` / `one1`, each requiring that side to be certified
- An uncertain o2 cannot flip the result: if o1 is exactly separated or all-zero, o2 is forced into a consistent case.
- `unc2`/`unc1` now force uncertainty when the corresponding normal is uncertain (`n1_unc[:, None]`), so Stage-A float signs are never used against an uncertain normal.
- Only certified non-degenerate, non-coplanar rows reach the AABB prune. In P3, 382/400 disjoint-AABB coplanar pairs return `(False, True)` and match the oracle.
- The shared-edge shortcut fires only on candidate rows, which have exactly nonzero n1/n2 and certified s1/s2, with `eq2.sum()==2 & eq1.sum()==2 & exactly one nonzero s` on each side. Duplicate-vertex and collinear triangles are degenerate, so they never get there (P3 `dup_vertex` and `collinear`: 0 mismatches).

**Governance and Py3.9: PASS.**
- 2 files in scope; `tests/contracts/` untouched.
- Py3.9 AST is clean.
- The new tests use counter-based Fraction gates and a lenient `< 10 s` wall time (A-8).

## 3. Findings

- **P3-1 (older code, also on main; outside the diff).** `_coplanar_overlap` Stage-A float decision (unchanged lines `:1270-1301`) uses the float `argmax|n|` as the drop axis even when the exact normal has a tie. On a near-coplanar (non-coplanar) pair the 2D verdict depends on the drop axis, so it can disagree with `_exact_coplanar_overlap_pair`'s first-index tie-break.
  - Repro, with `_coplanar_overlap(X[None], Y[None])`:
    - X = `[[0x1.e00000003f0fbp+19, -0x1.00000005e978cp+16, 0x1.7ffffffe85a1dp+18], [0x1.8p+20, 0x1p+19, 0], [0x1.8p+20, 0x1p+17, 0x1.8p+18]]`
    - Y = `[[-393216,-393216,262144],[2359296,262144,524288],[393216,-393216,524288]]`
  - The exact normal has |n_y| == |n_z|, so the exact drop axis is 1 and the result is False. The float drop axis is 2 and gives True.
  - Main @ 585a7296 returns the same True. Neither the exact-oracle nor the Stage B path is called for this row.
  - The Step 2 baseline explicitly required leaving these decisions untouched for bit-identity, so this does not block #194.
  - Recommended follow-up WP: certify `drop` in Stage A too, or route rows that are not drop-certified to Fraction. Do this with a real-arch A/B, because it can change outputs.
- **P3-2 (evidence/documentation).** Stage C was kept even though T-1 said to keep it only with measured evidence. Correctness is proven: 0 mismatches across all probes. But the A-8 per-path survivor counts (path 1/2/3/coplanar, before and after, on `real_lower` in PythonSlicer) are not recorded in the repo. The Lead's report gives total wall time and bit-exact outputs only. Add the counts to the merge note or `docs/metrics.csv`.
- **P3-3 (nits).**
  - `assert cops >= 0` in `test_tilted_20k_hollow_shell_counter_gate_and_lenient_timing` is vacuous.
  - `_orient2d_stage_b` defaults to `stage_c=True` while `_orient3d_stage_b` defaults to `False`. That is harmless, since every call site passes or relies on the intended value, but the inconsistency invites mistakes later.

## 4. Conclusion

I found no P0, P1 or P2 issues. Every new numerical path matches the exact rational oracles:
- 0 mismatches over more than 200k adversarial rows and limb tuples.
- 0 RuntimeWarnings at scales from 2^-1060 to 1e290.
- Stage C int64 multi-limb arithmetic is exact and inside its overflow bounds.
- `_tri_tri` output is bit-identical to main on 24k stress rows, with about 11.7× fewer Fraction fallbacks.

**PASS for merge**, subject to the Lead's own line-by-line core-geometry review required by CLAUDE.md. P3-1 should be logged as a follow-up WP.
