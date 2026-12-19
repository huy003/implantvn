# S3-PERF-12 · Independent Step 5 audit of prepare_pose

**HOLD · P0 = 0 · P1 = 1 · P2 = 2 · P3 = 1**

Target `8668dfe5de1abbf9e0a642570b376d93f8e593cd` against merge base `02e5e62c47e4149bf1b24519a81365da6f23f281`. Independent Codex review, 2026-12-19. Synthetic and local technical validation only. No workstation or clinical acceptance.

Both local previews ran faster. The lower preview failed bitwise parity. The blocking regression is the order in which directed boundary edges reach loop tracing. It can also change which rim determines the crop normal and which diagonal closes a planar hole.

## Findings

### P1-1 · CSR changes the selected rim and cap triangulation

`ivn/ios_close.py:348–425` reconstructs all forward pairs, then all reverse pairs in sparse matrix order. The base and both NumPy fallbacks filter the original edge stream without reordering. Its three blocks follow face columns (0,1), (1,2), (2,0). `boundary_loops` takes the first inserted key and pops neighbors. `ivn/ios_crop.py:348–360` takes the first longest loop and runs an SVD on the points in traversal order. `_cap_planar_loops` passes this order to ear clipping. The sorted comparison in `tests/test_s3_perf_12_prepare_pose_speedup.py:412–416` discards this signal.

Two reproductions succeeded on both runtimes.

* Make two disjoint 20-triangle fans. For angles 2πi/20, use rims (cos θ, sin θ, 0) and (5 + cos θ, 0, sin θ), with apices (0, 0, 0.5) and (5, 0.5, 0). Number the first fan 0–20 and the second 21–41. List the second fan's faces first, each as (i, next, apex). With up hint (0, 0.6, 0.8), base selects +Y and HEAD selects +Z, a 90° change. With hint +Z, the base crop plan includes the orthogonal rim candidate and HEAD omits it.
* Give `close_open_scan` vertices [(0,0,0), (0.8,0,0), (0.8,0.6,0), (0,0.6,0), (0.4,0.2,2)] and faces [(1,2,4), (2,3,4), (3,0,4), (0,1,4)]. Use `IOSCloseParams(10.,None,0,10.,0,"numpy","synthetic")`, `CropROI((0.,0.,1.),2.)` and strict cut. The loop changes from [2,1,0,3] to [1,0,3,2]. The two final triangles use diagonal (1,3) on base and (0,2) on HEAD. Both volumes equal the analytic 0.32 mm³. Forcing the NumPy path restores the complete base result.

Preserve original directed-edge occurrence order, including repeated unmatched edges, when gathering CSR results. Compare the ordered stream, loops, caps and full preview against base. Include the equal-rim case. Recheck timings after correction.

### P2-1 · No-split refinement can return unusable face indices

At `ivn/ios_close.py:967,1107–1110`, only the tail is cast to int64. Stacking a uint64 head with it promotes the faces to float64 even when either slice is empty. With an 8 mm square, uint64 faces `[[0,1,2],[2,1,3]]`, `max_edge=50.` and `start` either 0 or 2, base returns uint64. Using HEAD's result in `vertices[faces]` raises `IndexError` on both runtimes. Int32 and uint32 no-split outputs also change to int64. The uint64 problem after an actual split already existed on base. The normal pipeline casts faces to int64 at entry.

Keep the original face dtype when nothing splits. Use compatible checked integer types for both slices when inserting indices. Assert indexability and dtype, since numerical array equality misses this regression.

### P2-2 · PythonSlicer float32 split decision differs at a strict threshold

At `ivn/ios_close.py:1036–1037`, a vector comparison replaces scalar comparisons. With float32 points [(0,0,0), (0.1,0,0), (0.05,0.05,0), (0.05,−0.05,0)], int64 faces [[0,1,2],[1,0,3]], `start=0`, Python float `max_edge=0.1` and labels [0,1], the stored edge length is 0.10000000149011612. NumPy 1.26.4 on base splits it into 5 vertices, 4 faces and labels [0,0,1,1]. HEAD rounds the threshold for the array comparison and keeps 4 vertices, 2 faces and labels [0,1]. A unit edge with `float(np.nextafter(1.,0.))` reproduces it. NumPy 2.5.5 keeps 4 vertices on both revisions for these float32 inputs. The production float64 path agreed on both runtimes, including exact equality.

Match the runtime's scalar promotion rule when comparing candidate lengths. Test both sides of a representable length on both NumPy versions.

### P3-1 · The weld fallback loses first-occurrence zero signs

At `ivn/ios_close.py:248–285`, the float64 fast path explicitly picks the earliest representative. The fallback inherits the unstable ordering of `np.unique(..., axis=0, return_inverse=True)`. Start with 17 zero rows of width three, set `v[:,1] = np.arange(17) % 2` and `v[:2,0] = -0.`. Both first representatives have negative zero in column zero. Both runtimes return signs [−,−] on the float64 fast path and [−,+] for float32 or float64 with `v[-1,0] = np.nan`. The base NumPy call also gives [−,+]. Exact legacy bits and first-occurrence signs conflict here. The fallback matches the base and misses the requested first-occurrence property. Use first indices for the fallback if that property governs. No changed connectivity was observed. Public input checks reject nonfinite vertices and convert finite coordinates to float64.

## Real-bundle comparison

I used the specified UTF-8 locale, local demo root and cached PythonSlicer packages. The worktree supplied `ivn`. Base modules came from `git show 02e5e62c:<path>` compiled in memory with the original preset paths. Switching the full set of `ios_close`, `ios_crop`, `guide_pipeline` and `guide_export_step` bindings covered dynamic imports. The two revisions used the same registered input, teeth, plan and preset for each case. I timed only `prepare_pose(..., preview=True)` with `perf_counter`, in base, HEAD, HEAD, base, base, HEAD order. I checked array shapes, dtypes and bytes and recursively compared returned dataclass fields, including floating-point bits. The three repeats of each revision agreed. Timings are local observations.

| Sample | Base runs in s | HEAD runs in s | Median before → after | Speedup | Bitwise parity |
|---|---|---|---|---|---|
| `real_lower` | 26.288, 27.134, 26.900 | 20.159, 20.828, 20.303 | 26.900 → 20.303 s | 1.325× | Failed |
| `real_upper` | 7.306, 6.843, 6.938 | 4.653, 4.553, 4.606 | 6.938 → 4.606 s | 1.506× | Passed |

* Lower had 77,577 vertices and 155,166 identical faces, χ = −6 and 10 crop attempts. Of the coordinate scalars, 50,492 differed in 29,190 vertices. Maximum absolute coordinate difference was 2.061 × 10⁻¹³ mm and maximum vertex displacement was 2.455 × 10⁻¹³ mm. Crop normal, levels, footprint and report fields changed. Signed volume moved from 746.4887094925074 to 746.4887094925076 mm³.
* Upper had 45,117 vertices, 90,234 faces, χ = 0 and one crop attempt. All fields matched, including 1272.5867282440342 mm³ signed volume.
* Both revisions reported closed meshes with zero added self-intersections for both samples. A separate PythonSlicer run replacing **only** HEAD's `_boundary_directed_edges` in memory with the base occurrence-order filter restored exact equality of every returned field on both bundles. This isolates P1-1. The lower displacement alone is below 10⁻¹² mm. The equal-rim and cap examples show why magnitude alone does not settle the ordering issue.

## Verification and scope

`git diff 02e5e62c...HEAD` contained only `ivn/ios_close.py` (+394/−85), `ivn/guide_pipeline.py` (+56/−4) and `tests/test_s3_perf_12_prepare_pose_speedup.py` (+602). No contract edits, binaries, config or dependency changes. `git diff --check` passed. All three files parsed with `ast.parse(..., feature_version=(3,9))`. `scripts/check_windows_readiness.py --strict` exited 0 with 371 files, 0 findings. No relaxation of CS-2, PHI, F06, ReviewGraph, approval, closure, pinch, intersection, orientation, area or volume checks was identified in the diff. The ordering defect changes geometry reaching those checks.

All pytest runs used `-o addopts="" -q` with no xdist, no cache provider and bytecode writes disabled. Both runtimes resolved `ivn.__file__` to `AUDIT-S3-PERF-12/ivn/__init__.py`.

| Runtime | Suites | Result |
|---|---|---|
| Shared .venv Python 3.14.6, NumPy 2.5.5, SciPy 1.18.1 | `test_s3_perf_12_prepare_pose_speedup.py`, `test_audit_v201.py`, `test_v2_126_mesh_selfint_ios_close_offset_astra_hotfix.py` | 77 passed, 96.76 s |
| PythonSlicer 3.9.10, NumPy 1.26.4, SciPy 1.13.1, VTK available | `test_s3_perf_12_prepare_pose_speedup.py`, `test_audit_v201.py` | 43 passed, 167.65 s |

The supplemental PythonSlicer run of `tests/test_guide_pipeline_real.py` had **7 passed, 1 failed** on both revisions (HEAD 230.97 s, base 210.49 s). `test_real_backend_ab_identical_results_and_faster` stopped in `_fill_small_loops` with `ivn.ios_close.IOSCloseError: vòng vá tự cắt khi chiếu` before its backend comparisons. A fresh PythonSlicer process importing both changed modules directly from base reproduced the identical failing node, exception and text in 61.12 s. The unchanged raise moved from line 326 to 502. This inherited failure is outside the finding counts. The export-or-fail-closed test passing does not establish a successful export.

### Independent probes

I ran in-memory probes on each runtime. Counts below are per runtime. Test oracles used direct tuple counts, analytic geometry, NumPy and code from the base commit.

| Check | Expected and observed |
|---|---|
| Weld, seed 20261219 | 1,080 cases matched numerical coordinates, inverse face mapping and removal count. Included equal-x runs, signed zeros, NaN and ±Inf, subnormals, up to 10³⁰⁰ scale, read-only strided input, rigid poses and float32/int32. The first-sign exceptions are detailed in P3-1. For unsorted unique vertices plus collapsed faces, HEAD correctly keeps original vertex order when it keeps original indices. Base could sort without remapping. |
| Edge incidence, seed 147025 | 756 cases agreed on duplicate flags, directed multiplicities and ordered undirected singletons. 99 differed in directed sequence. Covered loops, mixed winding, 129–4,097 repetitions, forced SciPy failure, signed and unsigned 32/64-bit IDs, out-of-range values, both sides of 65,536 and 3,037,000,499, and vertex counts 2³², 2⁶³ and 2⁶⁴. Structured `searchsorted` matched direct membership on both NumPy versions. With at most 2³¹−1 contributions, neither packed count can carry into the other lane or the sign bit. |
| Closure | Across CSR, packed sorting and lexsort, 180 rotated/translated tetrahedra returned χ = 2 and signed volume ±1/6 within 10⁻¹². All 54 malformed cases and 8 additional sparse open/duplicate cases were rejected. A guard detected no huge CSR construction. A 65,537-vertex input with only four used vertices passed. |
| Refinement, seed 8605 | 340 comparisons covering packed and forced lexsort routes matched base bytes for int64 faces in the main differential sweep, including ordered midpoints, triangles, labels, start offsets, non-manifold edges, zero-area and collinear faces, and repeated buffer growth to 3,305 vertices and 6,604 faces. All eight edge masks preserved winding and analytic area, emitting 1, 2, 3 or 4 children. Integer coordinates promoted to float64 after splitting. A zero-stride 2³²-row degenerate input exercised the actual large-count no-split path. P2-1 and P2-2 came from additional dtype and threshold probes. |

**Inherited limits.** The CSR guard applies to the sparse matrix. On a closed tetrahedron with a virtual 2³²-row vertex array, an allocation sentinel stopped both revisions at `mesh_ops._pinch_vertices` requesting `bincount(minlength=2**32)`. HEAD's new used-vertex masks also scale with vertex count. No multi-gigabyte allocation was attempted. On both revisions, direct private `_validate_closed` with uint64 tetrahedron faces raised a type error in the pinch path, and [[0,0,1]] alone gave zero volume. Public input normalization, degenerate removal and zero-area/volume rejection remain active. These baseline behaviors are separate from the four findings.

### Clean-room references

* `~/Desktop/blue/x/kb/K9_prosthetic_mesh_dossier.md` and read-only `x/tech/functions.sqlite` checks covered CAD 0x1805283f0 and BSP 0x1402f74e0, 0x140302f90, 0x14093f710 and 0x14093f630. I cross-checked `x/tools/output/inventory/unique_binaries.csv`, the Anatomy change log and the executable, DLL, wizard and model entries in `01_Original_Archive-004.7z`. The archive inventory establishes provenance only.
* `~/Desktop/implant/parity_audit/ALGORITHM_TRANSFER_MATRIX.csv` row D08 and `docs/research/` R-07 §2, R-09 §4, R-15, R-28 and R-33 distinguish edge incidence, orientation, pinches, intersection tests and strict edge comparisons.
* `~/Desktop/implant/opensource/DentCraft/crates/dentcraft-mesh/src/` files `repair.rs`, `topology.rs` and `fill.rs` provided independent checks on earliest representatives, edge multiplicity, orientation and rim preservation. The project-specific ordering oracle remains the base pipeline. No raw research or sample assets were copied.

---

# R2 delta audit · `aaa2f1e9` vs R1 `8668dfe5` vs base `02e5e62c`

**R2 VERDICT: HOLD · P0 = 0 · P1 = 0 · P2 = 1 · P3 = 0**

Independent cross-ecosystem Step 5 R2 auditor (Claude Opus 5.5, separate session from the developer and from Codex/Astra R1), 2026-12-19. Read-only on source, tests and config; only this file was edited. Synthetic plus local `PythonSlicer` real-bundle validation only. No workstation, Windows or clinical acceptance.

Three of the four R1 findings are closed (P1-1, P2-1, P3-1). P2-2 is **not** closed. The fix moved the parity break from NumPy 1.26.4 to NumPy 2.5.5 instead of removing it. The production pipeline is unaffected (its only caller passes float64), so the real-bundle preview is bit-identical to base. The remaining item is the WP's exact-parity contract for the public `refine_long_interior_edges`.

## Scope and hygiene

| Check | Result |
|---|---|
| `git diff --name-only 8668dfe5...aaa2f1e9` | `ivn/ios_close.py` and `tests/test_s3_perf_12_prepare_pose_speedup.py` only. Cumulative `02e5e62c...aaa2f1e9` adds `ivn/guide_pipeline.py` (unchanged since R1). |
| `tests/contracts/*` | 0 files changed |
| `git diff --check 02e5e62c...aaa2f1e9` | clean |
| `ast.parse(..., feature_version=(3,9))` on all 3 changed files | clean |
| `scripts/check_windows_readiness.py --strict` | 371 files, 0 findings, exit 0 |

## R1 finding status

### P1-1 · CSR boundary-edge order — CLOSED

`ivn/ios_close.py:367–377` now builds a directed count CSR from `(u, v)` and keeps `~(mat[v, u] != 0)` **in the original `d` stream order**, so repeated unmatched edges keep their multiplicity and position and self-loops (`mat[a, a] ≥ 1`) are dropped, exactly like `~np.isin(k, rk)` in base. The R2 tests no longer sort before comparing (`_ref_boundary_directed_edges` and `test_edge_and_used_vertex_helpers_match_reference`).

Independent probes, both runtimes (.venv Py 3.14.6/NumPy 2.5.5 and PythonSlicer 3.9.10/NumPy 1.26.4), base code compiled from `git show 02e5e62c:ivn/ios_close.py`:

| Probe | Result (each runtime) |
|---|---|
| Ordered directed stream vs base `d[~isin(k, rk)]`, seed 20261219: 600 random meshes × {int64, int32}, with repeated faces, reversed faces and forced self-loop edges | 1,200 / 1,200 byte-identical |
| `boundary_loops` vs base (loop lists or identical exception text) | 1,200 / 1,200 identical |
| NumPy fallback with SciPy import blocked | 200 / 200 identical |
| Astra's equal-rim 2-fan repro (fan B faces first), `rim_up` with hints (0, 0.6, 0.8) and +Z | bitwise equal to base (`[-0, 1, -0]`, `[0, -1, 0]`). `crop_plan` lists identical (12 = 12 entries, labels, normals and depths) |
| Astra's planar pyramid repro, `close_open_scan(..., CropROI((0,0,1), 2), strict_cut=True)` | loop `[[2, 1, 0, 3]]` = base. Caps `[[3,2,1],[1,0,3]]` (diagonal 1–3) = base. V/F bytes and report identical |

**Real bundles, PythonSlicer 3.9.10 (UTF-8 locale).** Base and HEAD trees came from `git archive` into `/tmp` (with `IMPLANTVN_ROOT` set per tree). The same registration, teeth, plan and preset were used, so input V/F bytes were asserted equal. `prepare_pose(..., preview=True)` was timed with `perf_counter`, 3 runs per process, in base → HEAD → HEAD → base process order. Every returned field (`vertices, faces, report, roi, site, cap_h, footprint_points_lps, extension_mm, levels, attempts`) was compared recursively: ndarray dtype/shape/bytes and float bits.

| Sample | Base runs (s) | HEAD runs (s) | Median base → HEAD | Speedup | Bitwise parity (all fields) |
|---|---|---|---|---|---|
| `real_lower` | 26.258, 25.889, 25.566, 25.688, 25.900, 26.687 | 20.574, 19.363, 19.323, 20.228, 20.876, 19.612 | 25.895 → 19.920 | 1.30× | **PASS** (0 diffs, base1/head1 and base2/head2) |
| `real_upper` | 6.675, 6.617, 6.575, 6.554, 6.468, 6.468 | 4.400, 4.482, 4.375, 4.384, 4.390, 4.412 | 6.565 → 4.395 | 1.49× | **PASS** (0 diffs) |

Lower: closed, 0 loops, χ = −6, signed volume 746.4887094925074 mm³ (equal to R1's base value). Upper: closed, 0 loops, χ = 0, 1272.5867282440342 mm³. Base/base and HEAD/HEAD repeats were also bit-identical. The R1 lower-parity failure is gone and the speedup holds. Timings are local observations.

### P2-1 · No-split face dtype — CLOSED

On no-split, `fout = f.copy()` (`ivn/ios_close.py:1095–1097`). On split, both slices are cast to int64 (`:1088–1093`). The uint64 branch for indices ≥ 2⁶³ is unreachable in practice and harmless.

* No-split: {uint64, int32, uint32, int64, int16, uint8} × start {0, 1, 2}. dtype and values equal base, `vertices[faces]` indexable, C-contiguous, `vout is v`. Both runtimes.
* Split (5-vertex mesh, `max_edge=1.5`, labels, start 0/1): int32/uint32/int64 heads give the same int64 faces, bytes-equal vertices and labels as base. uint64 now gives int64 where base produced float64 (the pre-existing base defect noted in R1). That is an improvement, and no float64 promotion remains.

### P2-2 · float32 threshold vs Python-float `max_edge` — NOT CLOSED (re-rated R2 P2-1 below)

### P3-1 · Weld fallback first-occurrence zero signs — CLOSED

`ivn/ios_close.py:293–296`: when the fallback path merges rows and any −0.0 exists, `u = v[np.unique(inv, return_index=True)[1]]`. `return_index` uses a stable sort, so this selects the first occurrence of every group and changes only ±0 sign bits relative to `np.unique`'s representative. Astra's 17-row repro now gives first signs [−, −] on the float64 fast path, on float32, and on float64 + NaN, on both runtimes. A 300-case differential (values in {±0, ±1}, float32/float64, with and without NaN rows) on both runtimes matched base in values, inverse face mapping and removed-face count. It always kept first-occurrence sign bits. The only intended differences from base are sign bits, plus the already-accepted R1 fix where base returned a sorted `u` without remapping when nothing merged. The production float64-finite path is the fast path, and the real bundles are bit-identical.

## R2 finding

### R2 P2-1 · `refine_long_interior_edges` float32 split decision now differs from base on NumPy 2.5.5

`ivn/ios_close.py:1016–1018` always compares `cln.astype(np.float64) > float(max_edge)`. Base compares element-wise `l > max_edge`, where `l` is a NumPy scalar of the vertex dtype and `max_edge` a Python float. That promotion is **runtime-dependent**. Legacy NumPy 1.26.4 promotes to float64. NEP 50 NumPy 2.x treats the Python float as weak and compares in float32. Forcing float64 therefore matches base on PythonSlicer/NumPy 1.26.4 but breaks it on .venv/NumPy 2.5.5. The fix inverts the R1 symptom instead of matching "the runtime's scalar promotion rule" as R1 recommended.

| Probe (base = `02e5e62c` compiled in-process) | NumPy 2.5.5 (.venv) | NumPy 1.26.4 (PythonSlicer) |
|---|---|---|
| Astra's float32 case: points (0,0,0), (0.1,0,0), (0.05,0.05,0), (0.05,−0.05,0); faces [[0,1,2],[1,0,3]]; start 0; `max_edge=0.1`; labels [0,1] | base 4 vertices, **HEAD 5** → FAIL | base 5, HEAD 5 → OK |
| Unit edge, `max_edge=float(np.nextafter(1., 0.))` | base 4, **HEAD 5** → FAIL | base 5, HEAD 5 → OK |
| Sweep, 900 cases: float32/float64 strips; thresholds = representable length, ±1 ulp (float64), `float(np.float32(l))`, `np.float32(l)`, `np.float64(l)` | **33 diffs**, all float32 vertices + Python-float threshold | 0 diffs |

The new test `test_astra_r2_refine_face_dtypes_and_float32_threshold` asserts "always split" on both runtimes. It passes on NumPy 2.5.5 only because it encodes the non-base behavior. This is not a regression in production: the only caller (`ivn/ios_close.py:1386`) passes float64 vertices from `_check_input` and the `CAP_MAX_EDGE_MM` constant. For float64 inputs and for `np.float32`/`np.float64` thresholds, all 900 sweep cases matched on both runtimes, and the real bundles are bit-identical. It stays P2, the same severity Astra gave the original issue, because the function is public and this WP's contract is an exact speedup across both shipped runtimes.

**Fix guidance.** Derive the comparison dtype from the same scalar promotion base uses on the running NumPy. For example, take `cmp_dt = (cln.dtype.type(0) - max_edge).dtype` (or the dtype of `np.greater`'s scalar loop), then compare `cln.astype(cmp_dt) > cmp_dt.type(max_edge)`. Alternatively, special-case float32 `cln` with a Python-float threshold. Change the R2 test to assert **equality with a base-semantics reference** (`[l > max_edge for l in cln]`) on each runtime, not an unconditional split. Re-run this table on both runtimes.

## Tests (R2)

All runs used `-o addopts="" -p no:cacheprovider -q`, no xdist, `PYTHONDONTWRITEBYTECODE=1`, and `IMPLANTVN_DEMO_BUNDLE_DIR` set (so the real-bundle smoke test ran).

| Runtime | Suite | Result |
|---|---|---|
| .venv Python 3.14.6, NumPy 2.5.5 | `tests/test_s3_perf_12_prepare_pose_speedup.py` | 20 passed, 86.14 s |
| PythonSlicer 3.9.10, NumPy 1.26.4 (UTF-8 locale, cached site packages) | same | 20 passed, 123.00 s |

## Summary

| ID | R1 severity | R2 status |
|---|---|---|
| P1-1 CSR edge order | P1 | **Closed.** Ordered stream, loops, 2-fan rim, pyramid caps and real_lower/real_upper all fields bitwise = base. Speedup 1.30× / 1.49× |
| P2-1 face dtype | P2 | **Closed** |
| P2-2 float32 threshold | P2 | **Open → R2 P2-1.** Now diverges on NumPy 2.5.5 instead of 1.26.4. Production path unaffected |
| P3-1 weld signs | P3 | **Closed** |

**Final R2 verdict: HOLD · P0 = 0 · P1 = 0 · P2 = 1 · P3 = 0.** A narrow R3 is sufficient: a runtime-promotion-matched threshold, a per-runtime base-equality test, and a re-run of the P2-2 probe table on both runtimes. No re-run of real-bundle parity is needed unless other code changes.

---

# R3 delta audit · `5c352154` vs R2 `aaa2f1e9`

**R3 VERDICT: PASS · P0 = 0 · P1 = 0 · P2 = 0 · P3 = 0**

Same independent auditor as R2 (Claude Opus 5.5), 2026-12-19. Read-only on source and tests; only this file was edited. Synthetic plus local validation only. No workstation, Windows or clinical acceptance.

## Delta and hygiene

* `git diff aaa2f1e9 5c352154` touches only `ivn/ios_close.py` (+4/−3) and `tests/test_s3_perf_12_prepare_pose_speedup.py` (+16/−10). There are 0 changes under `tests/contracts/*`.
* `git diff --check 02e5e62c...5c352154` is clean. Py 3.9 AST parsing is clean. `check_windows_readiness.py --strict` reports 371 files, 0 findings.
* `ivn/ios_close.py:1018–1019` now sets `cmp_dt = np.asarray(cln.dtype.type(0) - max_edge).dtype` and compares `cln.astype(cmp_dt) > cmp_dt.type(max_edge)`. This derives the dtype from the same scalar-vs-scalar promotion that base's `l > max_edge` uses on the running NumPy: float32 under NEP 50 for a Python float, float64 under legacy 1.26.
* The test no longer asserts an unconditional split. It asserts equality with `_ref_refine_long_interior_edges`, a verbatim copy of base's scalar `l > max_edge` loop. The cases cover float32/float64 strips × {`float`, `np.float32`, `np.float64`} thresholds.

## R2 P2-1 (ex-R1 P2-2): CLOSED

The base oracle was compiled in-process from `git show 02e5e62c:ivn/ios_close.py`, independent of the test's reference.

| Probe | .venv Py 3.14.6 / NumPy 2.5.5 | PythonSlicer 3.9.10 / NumPy 1.26.4 |
|---|---|---|
| Astra float32 `max_edge=0.1` case | base 4 = HEAD 4 vertices | base 5 = HEAD 5 |
| Unit edge, `float(np.nextafter(1., 0.))` | 4 = 4 | 5 = 5 |
| R2 900-case sweep (float32/float64; py-float, ±1 ulp, `float(np.float32(l))`, `np.float32`, `np.float64`) | **0 diffs** (R2: 33) | 0 diffs |
| Extended 1,200-case sweep (adds Python `int` and `np.float16` thresholds) | 0 diffs | 0 diffs |

Each comparison covered vertex bytes and dtype, face bytes and dtype, and labels. The full R2 probe script was re-run at R3 HEAD on both runtimes with 0 failures. That includes the P1-1 ordered-stream, loop, 2-fan and pyramid checks, the P2-1 dtype checks and the P3-1 weld differential, so there is no regression in the closed items. Real bundles were not re-run: the only production caller passes float64 vertices with a Python-float constant, so `cmp_dt` is float64 on both runtimes, the same as the R2 comparison that was bit-identical on `real_lower`/`real_upper`.

## Tests (R3)

All runs used `-o addopts="" -p no:cacheprovider -q`, no xdist, `PYTHONDONTWRITEBYTECODE=1` and `IMPLANTVN_DEMO_BUNDLE_DIR` set.

| Runtime | Suite | Result |
|---|---|---|
| .venv Python 3.14.6, NumPy 2.5.5 | `tests/test_s3_perf_12_prepare_pose_speedup.py` | 20 passed, 85.01 s |
| PythonSlicer 3.9.10, NumPy 1.26.4 (UTF-8 locale) | same | 20 passed, 117.24 s |

## Final status

| ID | Status |
|---|---|
| R1 P1-1 CSR boundary-edge order | Closed (R2). Real bundles bitwise = base, 1.30× / 1.49× |
| R1 P2-1 face dtype | Closed (R2) |
| R1 P2-2 → R2 P2-1 float32 threshold | **Closed (R3)** on both runtimes |
| R1 P3-1 weld first-occurrence signs | Closed (R2) |

**Final R3 verdict: PASS · P0 = 0 · P1 = 0 · P2 = 0 · P3 = 0.** Merge still requires the Lead gate (`check_wp_gate.py --wp S3-PERF-12`), which this audit did not run.
