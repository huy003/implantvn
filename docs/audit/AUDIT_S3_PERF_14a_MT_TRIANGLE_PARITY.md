# AUDIT S3-PERF-14a — Native MT Kuhn triangle/diagonal parity (closes S3-PERF-6b P2-1)

**Auditor:** Claude Opus 5.5 (independent, cross-session). **Date:** 19/12/2026. **Target:** detached `d70f7cfd` vs merge-base `20d8c191` (`main`).
**Host:** macOS arm64. `.venv` = Python 3.14. PythonSlicer = 3.9.10, x86_64 under Rosetta, with VTK.

## Verdict: **PASS** — P0 0 / P1 0 / P2 0 / P3 4

The change fixes S3-PERF-6b P2-1. On `real_upper` (as pipeline, spacing 0.23, MT), native and Python now produce the **same set of oriented triangles (0 differ)**, and **|Δmin_thickness| = 8.4e-15 mm**. Before the fix these were 11,864 triangles and 0.016 mm.
**Merge precondition (P3-1):** `check_wp_gate.py --wp S3-PERF-14a` FAILs because the DONE file is missing. The Lead must add it or record a waiver, the same way S3-PERF-6b P3-4 was handled.

## 1. Scope and gates

| Check | Result |
|---|---|
| Files changed | `native/ivn_guide_vox/ivn_guide_vox.cpp` (+19/−5), `tests/test_s3_perf_6_guide_vox_native.py` (+215), `tests/test_s3_perf_6b_guide_vox_wiring.py` (+62/−3). In scope. |
| `tests/contracts/*` edits | 0 |
| Compiled binaries tracked | 0 (`git ls-files` with dylib/so/dll/o/obj/a/lib/pyd/exe filter) |
| `scripts/check_windows_readiness.py --strict` | 371 files, 0 findings |
| `scripts/check_portability.py` | 0 violations |
| `scripts/build_windows_native_dlls.py --host-verify --strict-warnings --json` | `status: PASS` (darwin-clang, strict warnings) |
| `scripts/check_wp_gate.py --wp S3-PERF-14a` | **FAIL — missing `outputs/agent_mailbox/to_claude/S3-PERF-14a_DONE.md`** (P3-1) |

## 2. Mathematical check (independent script; tables parsed directly from the `.cpp`, not hand-copied)

- **Tetrahedra vs Python `_KUHN`.** `kKuhnTets` is identical to `ivn/mesh_offset.py::_KUHN` for all 6 permutations: same corner order, 000→…→111. Each tet's `det([v1−v0, v2−v0, v3−v0])` is `[+1, −1, −1, +1, +1, −1]`, which matches `kKuhnNegDet = {F, T, T, F, F, T}`.
- **Triangle sets.** Python's rule was implemented independently: stable inside-first sort, quads split into (q0q2, q0q3, q1q3) + (q0q2, q1q3, q1q2), and winding set by the sign of `dot(n, c_out − c_in)`. It was compared with the native rule (`kTetTable` lookup, then a 1↔2 swap on negative-det tets).
  - Coverage: 6 tets × 16 masks × 50 random corner magnitudes in [0.05, 2] = **4,800 cases**, including **1,800 two-in/two-out quad cases**.
  - Result: **0 differences** in the oriented edge-keyed triangle set, so the quad diagonals match exactly.
  - Every native triangle satisfies `dot(n, c_out − c_in) > 0`, so all normals point outward and none are inverted.
- **Whole-surface check.** For all 255 non-empty 2×2×2 sign configurations (random magnitudes, padded with +1), a native replica mesh is a **closed, consistently oriented 2-manifold** (every half-edge has exactly one twin) with **signed volume > 0** (minimum 0.069). 0 failures.

## 3. Build and tests

- **Dylib.** `build_guide_vox.py --arch universal --out-dir /tmp/audit_perf14a_lib`. `lipo` reports x86_64 + arm64; sha256 `d6669bfe179b6295…`.
- **pytest.** `IVN_GUIDE_VOX_LIB=<dylib> .venv/bin/pytest -o addopts="" -q tests/test_s3_perf_6_guide_vox_native.py tests/test_s3_perf_6b_guide_vox_wiring.py` gives **29 passed** in 758 s, with 0 failures and 0 skips. The new `test_mt_canonical_oriented_triangle_parity_vs_python` asserts that all 96 (tet, mask) pairs are hit and that the diff is 0 on spheres (f32/f64/tie), a torus, a checkerboard, random fields and the guide-shell SDF. The 6b wiring tests now tighten tmin to < 1e-9 (was 0.05) and volume to < 1e-12 (was 5e-3).

## 4. Real-case PythonSlicer probe

**Setup.** PythonSlicer 3.9.10 under Rosetta, `LANG/LC_ALL=en_US.UTF-8`, `PYTHONUTF8=1`. The prebuilt universal dylib was passed through `IVN_GUIDE_VOX_LIB`; nothing was built inside Rosetta.

**Method.**
1. The exact `build_guide_body` kwargs were captured from `run_guide_from_pose`: spacing 0.23, opening, footprint, sleeves, seats, windows, hugging, undercut.
2. Each case was replayed with `iso_method="marching_tets"`, once with native MT and once with `IVN_DISABLE_NATIVE_GUIDE_VOX=1` (Python MT). CSG is `python_inflated` in both runs.
3. The two meshes were compared via a cKDTree vertex bijection and a canonical oriented triangle set.

| Case | Native vs Python | V / F | Vertex bijection, max Δ | Oriented tri-set diff | min_thickness (nat / py) | |Δtmin| | Δvol / Δgap |
|---|---|---|---|---|---|---|---|
| `real_upper` as pipeline, MT | both exported | 79,174 / 158,348 | yes, 1.0e-14 mm | **0** | 2.628407014442214 / …206 | **8.4e-15 mm** | 4.5e-13 mm³ / 3.7e-15 mm |
| `real_upper` `final_opening=False`, MT | both exported | 79,054 / 158,108 | yes, 1.0e-14 mm | **0** | same | **8.4e-15 mm** | 0 / 3.7e-15 mm |
| `real_lower` as pipeline, MT (± final_opening) | both rejected by the thickness gate | — | — | — | identical message: `đo 0.2680 mm < 3.0 mm` | 0 (as printed) | — |

- **`real_upper`.** This closes the S3-PERF-6b row "as pipeline, MT: tri-set diff 11,864, Δmin_thickness 0.016 mm".
- **`real_lower`.** S3-PERF-6b reported that the stated tmin diverged here because `fail_fast` stopped on a different sample. Both backends now report the same value. The rejection itself is pre-existing; the pipeline run on the default FE path also rejects (2.5812 mm < 3.0 mm).

## 5. Clean-room cross-check

- **`blue/x/kb/K3_guide_dossier.md`.** BSR builds the guide body as a volume followed by marching cubes (`CGuideVolume`/`CMCVolume`, E12, P6). It contains no marching tetrahedra.
- **`parity_audit/ALGORITHM_TRANSFER_MATRIX.csv` D03/F11.** Kuhn MT is recorded as `CAI_TIEN (khác BSR)` (an improvement that deviates from BSR) versus `vtkFlyingEdges3D`.
- **`opensource/` (13 repos).** No marching-tetrahedra or Kuhn-subdivision implementation exists. The only "kuhn" hits are Hungarian / Kuhn–Munkres trackers in detectron2, which are unrelated.
- **Conclusion.** This WP aligns two internal ImplantVN backends with each other. It does not change the BSR transfer status, and no BSR or OSS algorithm is contradicted.

## 6. Findings

- **P3-1 — WP gate (merge precondition).** `check_wp_gate.py --wp S3-PERF-14a` FAILs because `S3-PERF-14a_DONE.md` is missing. Before merge, the Lead must add it, citing §4, or record a waiver in `DECISIONS.md`. Precedent: S3-PERF-6b P3-4.
- **P3-2 — Parity is set-level, not byte-level.** The `real_upper` mesh sha256 differs between backends (`6316c558…` vs `4fad5de1…`) because vertex and face ordering differ. Order-dependent float reductions differ at about 1e-15: gap Δ 3.7e-15, tmin Δ 8.4e-15. This is harmless today, but anything that hashes meshes across backends must canonicalise first.
- **P3-3 — Orientation rule asymmetry (pre-existing, informational).**
  - Python picks winding numerically from `sign(dot(n, c_out − c_in))`; native picks it topologically.
  - On near-degenerate slivers (t ≈ 0 or 1), Python's sign could in principle flip. Native is the more robust of the two.
  - No divergence was seen in 4,800 random cases, any pytest case, or either real case.
- **P3-4 — Exact-zero nodes (pre-existing, documented in the test).**
  - Native clamps edges with `kMinEdgeT = 1e-4`, while Python substitutes `_TIE_EPS·s`. Vertices therefore differ by up to 1e-4·s·√3 when the input has exact zeros.
  - The test codifies this with an edge-key comparison.
  - The production path runs `_condition_iso_nodes` first, so no zeros remain there.
- **Nit (not counted).** `_canonical_oriented_triangle_diff` is duplicated verbatim in both test files.

## 7. Level of verification

| Done | Not done |
|---|---|
| Synthetic + analytic tests | Full `pytest -q` |
| Direct PythonSlicer probes on `real_upper` and `real_lower` (macOS) | Windows/MSVC run (host-verify only) |
| | Clinical sign-off |

Output remains RESEARCH ONLY and needs physician review (`ReviewGraph == approved`).

Temporary artefacts (`/tmp/audit_perf14a_lib`, `/tmp/audit_perf14a_probe`, `/tmp/audit_perf14a_math`, `/tmp/audit_perf14a_pytest.log`, `/tmp/audit_perf14a_hv.json`) were deleted after the audit.
