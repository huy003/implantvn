# Independent audit: S3-PERF-11 multi-bridge papilla speedup

**Audited revision:** `18064d270c24bf1310603f609133e792c5beee63`  
**Base:** `7779b0aa`  
**Scope:** `ivn/mesh_selfint.py`, `ivn/bridge.py`, `tests/test_s3_perf_11_multi_bridge_papilla_speedup.py`  
**Updated verdict: PASS — P0: 0, P1: 0, P2: 1, P3: 0.**

## Findings

- **P2 — Reported speedup figures were not independently reproduced.** The changed tests verify exactness and a reduction in one `build_bridge` self-intersection call, but do not time the connector/pontic or papilla paths, assert 5.86x / 2.46x, or count 7,949-to-0 `exact_coplanar_calls` over a benchmark corpus. Those figures remain unverified by this audit.

## Checks passed

- `HEAD` is exactly the audited SHA. The base-to-HEAD diff contains only the three owned files; no `tests/contracts/*` or tracked binary changes. Initial working tree was clean; `git diff --check 7779b0aa..18064d27` is clean.
- Python 3.9 grammar parsing passed (`ast.parse(..., feature_version=(3, 9))`) for all three changed files. No bare `except:` was found in the changed files.
- The interval index was reviewed against its brute-force predicate: `lo < upper`/`<=` and `hi >= lower`/`>` bounds are preserved, output indices are sorted, NaN comparisons remain false, and `fmax` prevents a NaN high endpoint from poisoning other intervals in its block. Tests cover infinities, signed zero, degenerate/inverted intervals, NaNs, exact ties, block sizes, and indexed-vs-unindexed slice parity.
- The seven-limb helpers operate on signed base-2^16 digits. `_limbs_sign` propagates carries before sign selection; `_limbs_abs` negates only bounded limbs produced by `_minor2_limbs` (whose products/sums are far below int64 limits), and `_limbs_cmp_abs` subtracts bounded magnitude digits. Exact Python-integer oracle checks include near-`2^62` inputs, ties, and least-significant-limb perturbations. `_unique_sorted_int64` matches `np.unique`, including int64 extrema and dtype checks.
- Bridge QC checks include analytic prism/loft results, area/modulus/height/compression failure thresholds, and an arbitrary rigid transform with a 1500 mm translation. No tolerance or threshold loosening was observed in the changed QC decision predicates.
- Requested available suite (the repository contains no `tests/test_bridge*.py`, so explicit existing bridge/papilla/self-intersection tests were supplied): **71 passed, 1 skipped in 48.41s**. The skipped test is the optional real-case smoke when no bundle environment variable is set.
- `scripts/check_portability.py`: **0 violations**. `scripts/check_windows_readiness.py --strict`: **370 files, 0 findings**.
- Supplementary local-bundle smoke with UTF-8 environment and repository Python: **1 passed in 106.79s**, iterating over `real_lower` and `real_upper`. This is not a Slicer run and does not establish clinical acceptance.
- PythonSlicer 3.9.10 (`/Users/dinhphuhuy/Applications/Slicer.app/Contents/bin/PythonSlicer`), UTF-8 environment, local bundles: focused bridge/papilla/self-intersection regression selection **84 passed in 512.00s**. The real-case smoke passed for both bundles. Timed per-bundle replay of that smoke: `real_lower` papilla status `FAIL`, bridge `n_components=1`, Euler characteristic `2`, self-intersections `0`, **109.974s**; `real_upper` papilla status `UNKNOWN`, the same bridge invariants, **95.499s**. Both papilla statuses are explicitly accepted by the smoke test; these results are technical checks, not clinical judgments.
- The focused selection adds this worktree's `scripts/` directory to `PYTHONPATH` for `slicer_multi_implant_check`. An initial broader selection using only `$PWD:$PY_CACHED` could not import that helper; its optional native subset fixture also could not compile x86_64 under the installed Rosetta/Xcode toolchain. Those environment-specific tests were excluded from the final focused selection.

## Cross-ecosystem note

The BSR prosthetic mesh dossier (`/Users/dinhphuhuy/Desktop/blue/x/kb/K9_prosthetic_mesh_dossier.md`, §E9) records occlusal intersection functionality but says its algorithm is unverified; it does not provide an equivalent exact triangle self-intersection or bridge-section algorithm to compare. The inspected OSS sources `DentCraft/crates/dentcraft-mesh/src/bvh.rs` and `Dental-CBCT-Viewer/src/core/meshSlice.ts` provide AABB/BVH pruning and mesh-plane slicing respectively, but not exact coplanar triangle overlap or bridge QC. The implementation's exact predicate therefore remains validated here by its Python-integer/Fraction oracle and analytic tests, rather than by porting those OSS implementations.

**Verification level:** synthetic analytic/differential tests passed; both local sample bundles passed in repository Python and PythonSlicer 3.9.10; no clinical acceptance claimed.
