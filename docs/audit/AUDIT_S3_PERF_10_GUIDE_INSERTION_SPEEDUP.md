# AUDIT — S3-PERF-10-GUIDE-INSERTION-SPEEDUP

- **Auditor:** Claude Opus 5.5 (independent cross-ecosystem Step 5, max5x), read-only on source/tests
- **Date:** 2026-12-19
- **Audited SHA:** `c503ec49` (HEAD of worktree `AUDIT-S3-PERF-10`), base `7779b0aa`
- **Commits:** `4d97056c` perf(insertion) exact speedup · `c503ec49` fix(insertion) pre-audit fail-closed float->int64, ULP pad, uint64 guards

## VERDICT: **PASS** — P0 = 0 · P1 = 0 · P2 = 0 · P3 = 4

## 1. Scope & hygiene

| Check | Result |
|---|---|
| `git rev-parse HEAD` | `c503ec490d6e9328df8767b44ee5d0518db43599` ✅ |
| Files changed vs `7779b0aa` | exactly 2: `M ivn/insertion.py` (+1573/−576 net), `A tests/test_s3_perf_10_guide_insertion_speedup.py` (+797) ✅ |
| `tests/contracts/*` edits | none ✅ |
| Tracked binaries (`numstat` `-`) | none ✅ |
| Py3.9 AST (`ast.parse(feature_version=(3,9))`, both files) | clean; no `match`, no bare `except` ✅ (no 3.9 interpreter on host; parsed with venv 3.14 parser in 3.9 mode) |
| Private-symbol consumers outside module | none of the changed internals (`_Grid2D`, `_ShadowMesh2D`, `_check_closed_outward`, `_face_undercut_area`, …) imported elsewhere; `ivn/mucosa_guide_qc.py` has its own `_Grid2D` ✅ |
| Working tree after audit | clean except this report (not committed) ✅ |

## 2. Commands run (UTF-8, host Mac, `.venv` CPython 3.14)

```
PYTHONPATH=... .venv/bin/pytest -o addopts='' -q tests/test_s3_perf_10_guide_insertion_speedup.py tests/test_insertion*.py \
    tests/test_v2_122_insertion_shadow_and_tripod_dedup_astra_hotfix.py
  -> 61 passed, 5 skipped in 19.06s   (skips: 2 real-bundle tests w/o env + 3 pre-existing VTK-C++-only-in-Slicer skips)
IMPLANTVN_DEMO_BUNDLE_DIR=outputs/demo_bundles pytest ... -k real_bundle
  -> 2 passed (real_lower, real_upper) in 110.9s
.venv/bin/python scripts/check_portability.py            -> "OK: 0 portability violations found." rc=0
.venv/bin/python scripts/check_windows_readiness.py --strict -> "370 files, 0 findings (strict)" rc=0
```

## 3. Independent differential parity probe (HEAD vs base loaded from `git show 7779b0aa:ivn/insertion.py`)

Probes are auditor-written (in `/tmp`, not in repo); base module imported side-by-side under a separate name.

### 3.1 `_check_closed_outward` (packed int64 key + lexsort fallback)
403 trials (icosphere: duplicated face, removed face, all-flipped/inward, triple edge, even-count padding, single-face winding flip, permuted/rolled faces, `uint32/uint64/int32` dtypes): **0 accept/reject disagreements**.
Analytic: `lo < n_v`, `hi < n_v` ⇒ key `lo·n_v+hi < 4·10¹⁸ < 2⁶³` for `n_v ≤ 2·10⁹`; sorted `keys[0::2]==keys[1::2]` ∧ `keys[1:-1:2]!=keys[2::2]` ⇔ every edge multiplicity exactly 2 (≡ base `np.unique(...)==2`); odd `3m` rejected up front. Negative/out-of-range indices cannot reach it (`_mesh` rejects and casts to int64), so the uint64/lexsort branches are defensive only.

### 3.2 `_Grid2D` CSR + `query_box_above_z` vs brute force
30 random grids (k ≤ 3000, scales 1e-3…1e3, offsets to ~3e3, 2 % "large" >64-cell boxes, 5 % zero-width slivers), 6000 queries incl. queries pinned exactly on cell boundaries and half-widths down to 1e-12: **0 misses** for `query_box` and `query_box_above_z` (zmax-DESC early `break`), **0 duplicates** (epoch stamp).
Analytic: per-cell items sorted by `lexsort((-zmax, cid))` → descending zmax per cell, `cell_zmax = first item`; `large_arr` sorted DESC ⇒ every `break`/`continue` on `zmax <= z_thr` is exact. Float clip before `astype(int64)` + finiteness guard removes overflow/NaN UB. Pad now scales with `|coords|` (1500 mm safe).

### 3.3 `point_hit` / `disk_covered` (vectorized single-cell + large + Python multi-cell paths)
icosphere(3), multi-tooth arch, and both under random SE(3) at |t| = 1500 mm, 4 random axes each, eps ∈ {0.01, 0.05, 0.2}, points = vertices + jittered vertices: **0 mismatches** vs base for both `point_hit` and `disk_covered`.
Analytic: all three paths together visit exactly the base candidate set (single-cell → cell items; all non-hit points incl. out-of-grid → large items; multi-cell → cell items, large already done). Edge tests/plane eval are the same IEEE expressions as base.

### 3.4 Public API (synthetic): `undercut_map`, `insertion_direction_check_ratio_only`, `search_insertion_direction`
Meshes: icosphere, multi-tooth arch, bulbous revolved tooth, overhang box + each at SE(3) 1500 mm; 3 random axes × eps ∈ {0.02, 0.05, 0.1}; whole-mesh map, map+depth+faces, `region_faces` (ROI-cull path) check & map+depth, footprint (clipped sub-triangle path) check & map+depth; search 17 dirs.
**152 comparisons: 0 `is_undercut` / `face_is_undercut` / `above_limit` mismatches, `depth_mm` bit-identical (NaN pattern identical), 0 optimal-axis drift.** ROI paths exercised with real undercuts (bulb/arch region maps: 40–72 undercut vertices, 26–63 above-limit, 0 mismatch).
Max fraction diff = **1.25e-12** (bulb, region, H ≥ B); all search rows ≤ 5.7e-13.

### 3.5 Real cases (`real_lower` 77 577 V / 155 166 F, `real_upper` 45 117 V / 90 234 F; closed guide-pose mesh as in the test)

| Case / axis | fp-undercut V | full-mesh undercut V | bool mismatches (fp / full / face / above) | depth | frac H − B |
|---|---|---|---|---|---|
| lower, plan axis | 0 | – | 0/–/0/0 | identical | −9.1e-16 |
| upper, plan axis | 0 | – | 0/–/0/0 | identical | 0 |
| upper tilt 12/20/25/30/35/45° | 0–16 | 16 029–21 052 | 0/0/0/0 | identical | ≤ 3.8e-14 |
| lower tilt 35/45° | 2–11 | 40 166–45 368 | 0/0/0/0 | identical | ≤ 1.2e-14 |

Search17 (footprint): **identical best axis** both jaws (lower: tilt 10°, frac 3.518e-4; upper: tilt 0°, frac 0); row max diff 4.3e-14.
Wall-clock speedup measured on a host concurrently running other probes (indicative only): check 4.7–6.2×, map 5.0–6.3×, search17 9.5–10.5× (upper 14.30 s → 1.51 s, lower 10.75 s → 1.02 s). Consistent with the claimed 6.6–12.9× order of magnitude.

**Conclusion §2 requirement: ZERO fail-open undercut misses, ZERO optimal-axis drift observed; all vertex/face classifications and depths bit-identical to base.**

## 4. Findings

### P0 — none. ### P1 — none. ### P2 — none.

### P3-1 — "exact" is FP-reassociation-exact, not bit-exact for area fractions
`_face_undercut_area` now feeds occluder polygons to `_covered_area_in_convex_tri` in occluder-index order (base: grid-cell order), rewrites `d = tz − (a·u+b·v) − (c+eps)` (base `− (…+c) − eps`), and accumulates `_vertex_normals` via `bincount`. Result: fraction differs from base by ≤ 1.25e-12 abs (synthetic), ≤ 3.8e-14 (real), sometimes H < B. Clinically irrelevant, but `search_insertion_direction` ties on `round(fraction, 12)` → a near-tie exactly at a 1e-12 rounding boundary could flip to the other tilt. Recommend wording "exact up to FP reassociation (≤1e-11 rel.)" in docs/DECISIONS.

### P3-2 — `disk_covered` gap tolerance now also applies when no covering interval exists (`ivn/insertion.py` ~L1470–1530)
Base: `if not cov_ivs: covered_all = False`. HEAD: no intervals ⇒ `reach = s0`, then `reach < s1 − gap_tol` — an uncovered in-disk edge sub-segment with `1e-11·eps < s1−s0 ≤ 1e-9·max(eps, seg)` is now treated as covered (⇒ vertex flagged undercut). Direction is **fail-closed** (more undercut, never fewer) and at 1e-9·eps scale; makes the tolerance semantics consistent. Not observed in any probe. Document only.

### P3-3 — ROI z-floor has zero ULP slack when `extra_xy == 0`
`_ShadowMesh2D` ROI: `rz_floor = min(rz) + eps + tol_z − z_slack` with `z_slack = 0` unless a depth cap is set; `rz` is computed by a separate `(n,3)@(3,)` matvec on the stacked ROI array (and for vertical subjects in `_face_undercut_area`, `z_vals = tri3 @ r` vs ROI `sz*`). If BLAS rounds the same row 1 ULP differently, an occluder with `zmax ∈ (z_thr, z_thr+1 ulp]` could be culled where base tested it — a 1-ULP window where a hit would additionally require `plane > z_thr`, i.e. practically unreachable. Recommend `z_slack = max(z_slack, 8·eps_mach·max(scale, |coords|))` unconditionally for belt-and-braces.

### P3-4 — `alive` pre-filter reorders base's "full-coverage-before-clip" check
Base tested full coverage for every bbox candidate before `_clip_tri_linear_ge_zero`; HEAD first drops pairs with `max(d) ≤ tol_z`. Since `D = plane_j − plane_i − eps` is affine and the subject lies inside the occluder, `max_subject D ≤ max_occluder D`, so the only divergence window is ULP/`ctol`-scale (subject vertex coinciding with occluder vertex at `D ≈ tol_z`). Not observed. Informational.

### Informational (not counted)
- Verification level: synthetic + host `.venv` CPython 3.14 on `real_lower`/`real_upper` (via `bench_a11_21_guide_speed.prepare`); **not** run under `PythonSlicer`, not on Windows, not clinically accepted. VTK backend path (`_VtkOccluder` + ROI shadow) only code-reviewed; all probes used `backend="numpy"`, and the 3 VTK tests skip outside Slicer — a `PythonSlicer` run of `backend="vtk"` on `real_lower`/`real_upper` is still owed before clinical-level sign-off (not a merge blocker for this perf WP).
- `real_bundle` test asserts speed/finiteness only, not base parity — parity evidence for real meshes comes from this audit (§3.5).
- uint64 / `n_v > 2e9` lexsort branches are unreachable from public API (`_mesh` casts to int64); harmless defensive code.

## 5. Gate summary
- Scope: 2 files ✅ · contracts untouched ✅ · no binaries ✅ · Py3.9 AST ✅ · bare except 0 ✅
- pytest 61 passed / 5 skipped ✅ · real-bundle tests 2 passed ✅ · portability 0 ✅ · Windows strict 0 ✅
- Independent parity: 0 fail-open misses, 0 axis drift, bit-identical classifications/depths ✅

**VERDICT: PASS (P0 0 · P1 0 · P2 0 · P3 4)**
